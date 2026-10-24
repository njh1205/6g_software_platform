"""Estimation-aware closed-form threshold: shrink the estimated spectrum by the
deterministic LMMSE posterior error trace ratio tr(R_e)/tr(R_h) before evaluating the training-free closed form.

Key enablement: for the Wiener LMMSE estimator used in the archived sweep, the
posterior error variance is a deterministic function of the prior covariance and
the pilot SNR only (evaluate.py: ptrace = sum eig*nv/(eig+nv) / sum eig).  That
value is stored per (mode, SNR) in feature slot 34 of final_results.npz, and is
constant across channels by construction (verified ~1e-16).  So the shrinkage

    lam_tilde = lam_hat / (1 + rho * lam_hat * eps),   eps = kappa * ptrace

is fully deployable (receiver knows prior + pilot SNR), non-iterative, and has no
trained parameter.  kappa=1 is the pure closed form; other kappas are sensitivity.

Pure numpy/scipy; runs locally in ~1 min.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from threshold_predictors import AnalyticThreshold
from imperfect_csi import crossing, stats

DATA = Path(__file__).resolve().parents[2] / 'paper/wcl/data/final_results.npz'


def _stats_safe(pred, ref, keep):
    # evaluate only on the channels where the simulated reference has a crossing
    p, r = np.asarray(pred, float), np.asarray(ref, float)
    p, r = p[keep], r[keep]
    ok = np.isfinite(p) & np.isfinite(r)
    if ok.sum() == 0:
        nan = float('nan')
        return dict(n=0, mae_db=nan, bias_db=nan, std_db=nan, max_db=nan,
                    pred_mean_db=nan, ref_mean_db=nan)
    e = p[ok] - r[ok]
    return dict(n=int(ok.sum()), mae_db=float(np.abs(e).mean()), bias_db=float(e.mean()),
                std_db=float(e.std()), max_db=float(np.abs(e).max()),
                pred_mean_db=float(p[ok].mean()), ref_mean_db=float(r[ok].mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=str(DATA))
    ap.add_argument('--out', default='results/imperfect_csi_estaware.json')
    ap.add_argument('--kappa', default='0,0.5,1,2,4')
    a = ap.parse_args()

    z = np.load(a.data)
    snrs = np.asarray(z['snrs'], float)
    methods = [str(x) for x in z['methods']]
    i_svd, i_gmd, i_ucd = (methods.index(m) for m in ('svd', 'gmd', 'ucd'))
    idx = np.asarray(z['test_indices'], int)
    ch_ids = np.asarray(z['channels'], int)
    if len(ch_ids) == len(idx) and np.array_equal(np.sort(ch_ids), np.sort(idx)):
        _id2 = {int(c): p for p, c in enumerate(ch_ids)}
        sel = np.array([_id2[int(c)] for c in idx])
    else:
        sel = idx
    modes = [str(x) for x in z['modes']]
    K, d, bits = 8, 4, 6
    kappas = [float(x) for x in a.kappa.split(',')]
    rho = 10 ** (snrs / 10) / (K * d)                      # (13,)

    report = {'modes': modes, 'snrs': snrs.tolist(), 'n_test': len(idx),
              'kappa': kappas, 'data': str(a.data), 'branches': {}}

    for mi, mode in enumerate(modes):
        feat = z['features'][mi, sel, :, :32]               # (n,13,32) log-singular values
        lam_hat = np.exp(2 * feat)                          # estimated squared gains
        ptrace = z['features'][mi, sel, :, 34].mean(axis=0)  # (13,) deterministic posterior error trace ratio
        rate = z['rate'][mi][sel]                           # (n,13,5)
        print(f'== mode {mode}: ptrace[0,5,12]={np.round(ptrace[[0,5,12]],5)}')
        me = dict(mode=mode, ptrace_by_snr=ptrace.tolist(), kappas={})
        for br, j in (('gmd', i_gmd), ('ucd', i_ucd)):
            A = AnalyticThreshold(bits, K, d, branch=br)
            ref = np.array([crossing(snrs, rate[i, :, j] - rate[i, :, i_svd])
                            for i in range(len(idx))])
            keep = np.isfinite(ref)                     # fixed channel set across kappas
            print(f'    [ref finite channels: {int(keep.sum())}/{len(ref)}]')
            for kap in kappas:
                eps = ptrace * kap                            # (13,) per-SNR shrinkage
                pred = np.full(len(idx), np.nan)
                for i in range(len(idx)):
                    lam = lam_hat[i]                          # (13,32)
                    lam_t = lam / (1.0 + rho[:, None] * lam * eps[:, None])  # shrink
                    ms = np.array([A.rate_svd(rho[s], lam_t[s].reshape(K, d))[0]
                                   for s in range(len(snrs))])
                    mt = np.array([A.rate_thp(rho[s], lam_t[s].reshape(K, d))[0]
                                   for s in range(len(snrs))])
                    pred[i] = crossing(snrs, mt - ms)
                st = _stats_safe(pred, ref, keep)
                st['no_ref_crossing'] = int(np.sum(~keep))
                me['kappas'].setdefault(br, {})[kap] = st
                kstr = 'pure' if kap == 1 else ('none' if kap == 0 else f'{kap:g}')
                print(f'  [{mode}/{br}] kappa={kstr:<4} MAE={st["mae_db"]:.4f} '
                      f'bias={st["bias_db"]:+.4f} std={st["std_db"]:.4f} '
                      f'max={st["max_db"]:.4f} pred_mean={st["pred_mean_db"]:.3f} '
                      f'ref_mean={st["ref_mean_db"]:.3f}')
        report['branches'][mode] = me

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print('WROTE', out)


if __name__ == '__main__':
    main()
