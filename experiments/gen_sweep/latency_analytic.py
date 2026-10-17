"""Batch-one CPU latency of the training-free selector, measured with the same
protocol as experiments/tvt_cpu/benchmark.py: single-thread BLAS, one pinned core,
warm medians, table construction reported separately as an offline cost."""
from __future__ import annotations
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '1'
import argparse, json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--report', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--repeats', type=int, default=1000)
    ap.add_argument('--batch', type=int, default=200)
    ap.add_argument('--core', type=int, default=0)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(1)
    try:
        os.sched_setaffinity(0, {a.core})
    except Exception as exc:
        print('affinity failed:', exc)
    from threshold_predictors import AnalyticThreshold, FastAnalyticThreshold
    rep = json.loads(Path(a.report).read_text())
    run = rep['runs'][0]
    lam_all = np.asarray(run['lam'], float)
    out = {'cpu': os.uname().machine, 'affinity': sorted(os.sched_getaffinity(0)),
           'config': {k: run[k] for k in ('bits', 'M', 'd', 'K', 'nrf')}, 'repeats': a.repeats}

    def timing(fn, count, arg):
        for _ in range(20):
            fn(arg)
        ts = []
        for _ in range(count):
            t0 = time.perf_counter(); fn(arg); ts.append((time.perf_counter() - t0) * 1e6)
        ts = np.array(ts)
        return dict(median_us=float(np.median(ts)), mean_us=float(ts.mean()),
                    p95_us=float(np.percentile(ts, 95)))

    t0 = time.time()
    A = AnalyticThreshold(run['bits'], run['K'], run['d'], branch='ucd')
    out['exact_table_build_s'] = time.time() - t0
    t0 = time.time()
    F = FastAnalyticThreshold(run['bits'], run['K'], run['d'], branch='ucd')
    out['table_build_s'] = time.time() - t0
    out['table_points'] = int(len(A.TF.gk))
    out['closed_form'] = timing(A.closed_form, a.repeats, lam_all[0])
    out['closed_form_newton4'] = timing(lambda e: A.newton(e, 4), a.repeats, lam_all[0])
    out['closed_form_brent'] = timing(A.local_root, a.repeats, lam_all[0])
    for it in (3, 5, 6):
        out[f'fast_newton{it}'] = timing(lambda e, it=it: F.root_fast(e, iters=it), a.repeats, lam_all[0])
    out['fast_newton5_batch%d' % a.batch] = timing(
        lambda L: [F.root_fast(e, iters=5) for e in L], max(a.repeats // 10, 50), lam_all[:a.batch])
    out['q_proxy_bisection'] = timing(lambda e: A.qproxy(e, 'ucd'), max(a.repeats // 4, 100), lam_all[0])
    lam_b = lam_all[:a.batch]
    out['closed_form_brent_batch%d' % a.batch] = timing(
        lambda L: [A.local_root(e) for e in L], max(a.repeats // 10, 50), lam_b)
    out['flops_per_call'] = dict(
        closed_form='O(Kd) log/exp: 1 min, 1 geometric mean, 2 log, 1 exp',
        closed_form_brent='<=12 gap evaluations, each 2*(Kd+K) table interpolations',
        table_lookups_per_brent_call=int(12 * 2 * (run['K'] * run['d'] + run['K'])))
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != 'affinity'}, indent=2))


if __name__ == '__main__':
    main()
