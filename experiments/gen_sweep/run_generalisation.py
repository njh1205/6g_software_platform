"""Parameter-generalisation study of the training-free switching threshold.

For every configuration (modulation order M, streams per user d, users K) the
script
  1. builds the unchanged repository chain (shared phase-extraction RF + BD,
     SVD parallel, GMD/UCD data-domain THP) on the pinned CDL-A pool,
  2. predicts the switching threshold with the training-free predictors
     (closed form, closed form + local Brent refinement, old Q proxy),
  3. simulates the physical receiver rate on a grid that brackets the prediction,
  4. reports the reference crossing (interpolated simulated rate difference)
     and every predictor's error against it, plus the rate-model error.

No predictor sees any simulated rate: the tables are pure constellation
quadrature and eta is derived from the THP folding power.
"""
from __future__ import annotations
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import argparse, hashlib, json, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / 'classical'))
sys.path.insert(0, str(ROOT / 'experiments/wcl_cpu'))
sys.path.insert(0, str(ROOT / 'experiments/xeon_review'))

_CFG = None
_H = None


def init_worker(cfg):
    global _CFG, _H
    _CFG = cfg
    z = np.load(cfg['pool'])
    _H = np.asarray(z['channels'], dtype=np.complex128)


def job(ci):
    """Simulate one channel over the configured SNR grid (unchanged chain code)."""
    from multiuser_simulation_environment import MultiUserSimulationEnvironment
    from sic_sample_average import build_multiuser_sample_average
    from evaluate import evaluate_chain, features
    cfg = _CFG
    h = np.asarray(_H[ci], dtype=np.complex128)[:cfg['K']]
    K = h.shape[0]
    Nr, Nt = h.shape[1], h.shape[2]
    d, bits = cfg['d'], cfg['bits']
    env = MultiUserSimulationEnvironment(K, Nt, Nr, cfg['nrf'], d, 'rayleigh')
    batches = build_multiuser_sample_average(env, bits, cfg['samples'], cfg['repeats'],
                                             cfg['eval_seed'] + 10000 * ci, 'gray_standard')
    rng = np.random.default_rng(cfg['seed'] + ci + 900000)
    cal = rng.integers(0, 2 ** bits, (K, cfg['cal_samples'], d))
    rf = env.build_analog_precoder(h)
    feat = features(env, h, rf, 0.0, 'perfect')
    lam = np.exp(2 * np.asarray(feat[:K * d], float)).reshape(K, d)
    rows = []
    for snr in cfg['snrs']:
        rho = 10 ** (snr / 10) / (K * d)
        rec = {'snr_db': float(snr), 'methods': {}}
        for st in ('svd', 'gmd', 'ucd'):
            ch = env.build_structured_digital_chain(h, rf, rho, st)
            try:
                r = evaluate_chain(env, h, h, rf, ch.f_bb, ch.q_chains, rho, bits, batches,
                                   cal, st != 'svd', True, cfg['radius'])
                rec['methods'][st] = {'rate': float(r['rate']), 'ber': float(r['ber']),
                                      'tri_res': float(r['tri_res']), 'iui': float(r['iui_ratio']),
                                      'raw_waveform_ratio': float(r['raw_waveform_ratio'])}
            except Exception as exc:                     # ill-conditioned chains are recorded, not hidden
                rec['methods'][st] = {'rate': None, 'error': f'{type(exc).__name__}: {exc}'}
        rows.append(rec)
    return ci, {'lam': lam.tolist(), 'features': np.asarray(feat, float).tolist(), 'rows': rows}


def build_lambdas(pool, indices, K, d, nrf):
    """Parent-side lambda extraction (no Monte Carlo): RF + BD + whitened SVD."""
    from multiuser_simulation_environment import MultiUserSimulationEnvironment
    from evaluate import features
    z = np.load(pool)
    H = np.asarray(z['channels'], dtype=np.complex128)
    out = []
    for ci in indices:
        h = np.asarray(H[ci], complex)[:K]
        k, Nr, Nt = h.shape
        env = MultiUserSimulationEnvironment(k, Nt, Nr, nrf, d, 'rayleigh')
        rf = env.build_analog_precoder(h)
        feat = features(env, h, rf, 0.0, 'perfect')
        out.append(np.exp(2 * np.asarray(feat[:k * d], float)).reshape(k, d))
    return np.array(out)


def crossing(snrs, ra, rb):
    y = np.asarray(rb, float) - np.asarray(ra, float)
    if not np.all(np.isfinite(y)):
        return np.nan, 0
    c = np.where((y[:-1] < 0) & (y[1:] > 0))[0]
    if len(c) == 0:
        return np.nan, 0
    j = c[0]
    return float(snrs[j] - y[j] * (snrs[j + 1] - snrs[j]) / (y[j + 1] - y[j])), int(len(c))


def err_stats(pred, ref):
    p = np.asarray(pred, float); r = np.asarray(ref, float)
    ok = np.isfinite(p) & np.isfinite(r)
    if ok.sum() == 0:
        return dict(n=0)
    e = p[ok] - r[ok]
    return dict(n=int(ok.sum()), mae_db=float(np.abs(e).mean()), bias_db=float(e.mean()),
                std_db=float(e.std()), max_db=float(np.abs(e).max()),
                rmse_db=float(np.sqrt(np.mean(e ** 2))),
                pred_mean_db=float(p[ok].mean()), ref_mean_db=float(r[ok].mean()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pool', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--configs', default='6:4:8,4:4:8,8:4:8,6:2:8')
    p.add_argument('--n-ch', type=int, default=100)
    p.add_argument('--split', default='test')
    p.add_argument('--nrf', type=int, default=32)
    p.add_argument('--samples', type=int, default=256)
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--cal-samples', type=int, default=4096)
    p.add_argument('--radius', type=int, default=1)
    p.add_argument('--workers', type=int, default=48)
    p.add_argument('--seed', type=int, default=20261008)
    p.add_argument('--eval-seed', type=int, default=721083)
    p.add_argument('--step', type=float, default=1.25)
    p.add_argument('--span', type=float, default=6.25)
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    z = np.load(a.pool)
    key = a.split + '_indices'
    if key in z.files:
        indices = np.asarray(z[key], int)[:a.n_ch].tolist()
    else:
        indices = list(range(min(a.n_ch, len(z['channels']))))
    report = {'config_cli': vars(a), 'pool_sha256': hashlib.sha256(Path(a.pool).read_bytes()).hexdigest(),
              'indices': indices, 'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'runs': []}
    from threshold_predictors import AnalyticThreshold
    for spec in a.configs.split(','):
        bits, d, K = (int(x) for x in spec.split(':'))
        t0 = time.time()
        print(f'=== config bits={bits} d={d} K={K}', flush=True)
        lam = build_lambdas(a.pool, indices, K, d, a.nrf)
        A = AnalyticThreshold(bits, K, d)
        cf = np.array([A.closed_form(e)[0] for e in lam], float)
        lr = np.array([A.local_root(e) for e in lam], float)
        qp = np.array([A.qproxy(e, 'gmd') for e in lam], float)
        centre = float(np.nanmedian(lr))
        half = int(round(a.span / a.step))
        snrs = [round(centre + a.step * k, 4) for k in range(-half, half + 1)]
        cfg = dict(pool=str(Path(a.pool).resolve()), K=K, d=d, bits=bits, nrf=a.nrf,
                   samples=a.samples, repeats=a.repeats, cal_samples=a.cal_samples,
                   radius=a.radius, seed=a.seed, eval_seed=a.eval_seed, snrs=snrs)
        res = {}
        with ProcessPoolExecutor(max_workers=a.workers, initializer=init_worker, initargs=(cfg,)) as ex:
            futs = [ex.submit(job, ci) for ci in indices]
            for n, f in enumerate(as_completed(futs), 1):
                ci, r = f.result(); res[ci] = r
                if n % 20 == 0:
                    print(f'   {n}/{len(futs)} channels, {time.time()-t0:.0f}s', flush=True)
        rows = [res[ci] for ci in indices]
        lam_sim = np.array([r['lam'] for r in rows])
        print('   lambda match parent/worker:', float(np.abs(lam_sim - lam).max()), flush=True)
        rates = {m: np.array([[rr['methods'][m]['rate'] if rr['methods'][m]['rate'] is not None else np.nan
                               for rr in r['rows']] for r in rows]) for m in ('svd', 'gmd', 'ucd')}
        diag = {m: {k: np.array([[rr['methods'][m].get(k, np.nan) for rr in r['rows']] for r in rows])
                    for k in ('tri_res', 'iui', 'raw_waveform_ratio')} for m in ('svd', 'gmd', 'ucd')}
        fails = {m: int(np.sum(~np.isfinite(rates[m]))) for m in rates}
        ref = {}
        for br in ('gmd', 'ucd'):
            c = [crossing(snrs, rates['svd'][i], rates[br][i]) for i in range(len(rows))]
            ref[br] = dict(tau=[x[0] for x in c], n_crossings=[x[1] for x in c])
        rho = 10 ** (np.asarray(snrs) / 10) / (K * d)
        model = {'svd': np.array([A.rate_svd(rho, e) for e in lam]),
                 'thp': np.array([A.rate_thp(rho, e) for e in lam])}
        run = dict(bits=bits, M=2 ** bits, d=d, K=K, nrf=a.nrf, snrs=snrs, centre_db=centre,
                   elapsed_s=time.time() - t0, fails=fails,
                   eta=A.eta, C_fin=A.TF.C, C_mod=A.TM.C, C_ratio=A.TM.C / A.TF.C,
                   L_ratio=A.L / (A.L - 1),
                   measured_raw_waveform_ratio={m: float(np.nanmean(diag[m]['raw_waveform_ratio']))
                                                for m in ('svd', 'gmd', 'ucd')},
                   measured_tri_res_mean={m: float(np.nanmean(diag[m]['tri_res'])) for m in ('svd', 'gmd', 'ucd')},
                   rate_model_error={
                       'svd_mae_bit': float(np.nanmean(np.abs(model['svd'] - rates['svd']))),
                       'svd_bias_bit': float(np.nanmean(model['svd'] - rates['svd'])),
                       'thp_vs_gmd_mae_bit': float(np.nanmean(np.abs(model['thp'] - rates['gmd']))),
                       'thp_vs_gmd_bias_bit': float(np.nanmean(model['thp'] - rates['gmd'])),
                       'thp_vs_ucd_mae_bit': float(np.nanmean(np.abs(model['thp'] - rates['ucd']))),
                       'thp_vs_ucd_bias_bit': float(np.nanmean(model['thp'] - rates['ucd']))},
                   predictors={})
        for br in ('gmd', 'ucd'):
            tau = np.array(ref[br]['tau'], float)
            run['reference'] = run.get('reference', {})
            run['reference'][br] = dict(mean_db=float(np.nanmean(tau)), std_db=float(np.nanstd(tau)),
                                        finite=int(np.isfinite(tau).sum()),
                                        unique_crossings=int(np.sum(np.array(ref[br]['n_crossings']) == 1)),
                                        tau=tau.tolist())
            preds = {'closed_form': cf, 'closed_form_plus_brent': lr, 'q_proxy': qp,
                     'fixed_at_centre': np.full_like(tau, centre)}
            run['predictors'][br] = {k: err_stats(v, tau) for k, v in preds.items()}
            run.setdefault('predictor_predictions', {})[br] = {
                k: dict(pred=np.where(np.isfinite(v), v, np.nan).tolist()) for k, v in preds.items()}
        run['lam'] = lam.tolist()
        run['rates'] = {m: rates[m].tolist() for m in rates}
        run['diag'] = {m: {k: diag[m][k].tolist() for k in diag[m]} for m in diag}
        report['runs'].append(run)
        (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
        for br in ('gmd', 'ucd'):
            print(f'   [{br}] ref mean {run["reference"][br]["mean_db"]:.3f} dB '
                  f'(n={run["reference"][br]["finite"]}, unique={run["reference"][br]["unique_crossings"]})')
            for nm, st in run['predictors'][br].items():
                if st.get('n'):
                    print(f'       {nm:24s} MAE={st["mae_db"]:.4f} bias={st["bias_db"]:+.4f} max={st["max_db"]:.4f}')
        print(f'   rate model: svd MAE {run["rate_model_error"]["svd_mae_bit"]:.4f} bit, '
              f'gmd MAE {run["rate_model_error"]["thp_vs_gmd_mae_bit"]:.4f} bit, '
              f'ucd MAE {run["rate_model_error"]["thp_vs_ucd_mae_bit"]:.4f} bit', flush=True)
    print('WROTE', out / 'report.json')


if __name__ == '__main__':
    main()
