"""Imperfect-CSI threshold accuracy from the archived perfect/fixed/tracking sweep.

Uses only paper/wcl/data/final_results.npz (no new simulation). For every channel
of the held-out test split and every CSI mode, it
  - extracts the simulated SVD/UCD(-THP) crossings,
  - extracts the per-SNR estimated spectrum lam_hat from the stored features,
  - evaluates the training-free predictor (closed form + fixed Newton) on lam_hat,
  - reports MAE/bias/FM and the NMSE of the estimator.

For the tracking mode the design channel depends on the operating SNR itself, so the
model crossing is taken from Delta_model(s) built with the estimate of that SNR (a
self-consistent root), not from a single lam_hat.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from threshold_predictors import AnalyticThreshold, FastAnalyticThreshold
from scipy.optimize import brentq

DATA = Path(__file__).resolve().parents[2] / 'paper/wcl/data/final_results.npz'


def crossing(snrs, y):
    c = np.where((y[:-1] < 0) & (y[1:] > 0))[0]
    if len(c) == 0:
        return np.nan
    j = c[0]
    return float(snrs[j] - y[j] * (snrs[j + 1] - snrs[j]) / (y[j + 1] - y[j]))


def stats(pred, ref):
    p, r = np.asarray(pred, float), np.asarray(ref, float)
    ok = np.isfinite(p) & np.isfinite(r)
    e = p[ok] - r[ok]
    return dict(n=int(ok.sum()), mae_db=float(np.abs(e).mean()), bias_db=float(e.mean()),
                std_db=float(e.std()), max_db=float(np.abs(e).max()),
                pred_mean_db=float(p[ok].mean()), ref_mean_db=float(r[ok].mean()))


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=str(DATA))
    ap.add_argument('--out', default='results/imperfect_csi.json')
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
    report = {'modes': modes, 'snrs': snrs.tolist(), 'n_test': len(idx),
              'data': str(a.data), 'branches': {}}
    for mi, mode in enumerate(modes):
        rate = z['rate'][mi][sel]                      # (n,13,5)
        feat = z['features'][mi][idx, :, :32]          # (n,13,32) log singular values of design channel
        lam_hat = np.exp(2 * feat)                     # (n,13,32) per-channel per-SNR squared gains
        nmse = z['nmse'][mi][sel]
        iui = z['diag'][mi][sel][:, :, i_ucd, 0]
        tri = z['diag'][mi][sel][:, :, i_ucd, 1]
        me = dict(mode=mode,
                  nmse_mean_db=float(10*np.log10(nmse.mean())) if nmse.mean()>0 else float('nan'),
                  nmse_mean=float(nmse.mean()),
                  nmse_by_snr=nmse.mean(axis=0).tolist() if nmse.ndim>1 else float(nmse.mean()),
                  iui_ucd_mean=float(iui.mean()), tri_ucd_mean=float(tri.mean()),
                  mean_rate=float(rate.mean()), branches={})
        # prediction model per branch: use self-consistent lam_hat(s) at each SNR
        for br, j in (('gmd', i_gmd), ('ucd', i_ucd)):
            A = AnalyticThreshold(bits, K, d, branch=br)
            rho = 10 ** (snrs / 10) / (K * d)
            pred = np.full(len(idx), np.nan)
            ref = np.array([crossing(snrs, rate[i, :, j] - rate[i, :, i_svd]) for i in range(len(idx))])
            for i in range(len(idx)):
                # model branch rates at every grid SNR, using that SNR's estimate
                ms = np.array([A.rate_svd(rho[s], lam_hat[i, s].reshape(K, d))[0] for s in range(len(snrs))])
                mt = np.array([A.rate_thp(rho[s], lam_hat[i, s].reshape(K, d))[0] for s in range(len(snrs))])
                pred[i] = crossing(snrs, mt - ms)
            st = stats(pred, ref)
            st['no_crossing'] = int(np.sum(~np.isfinite(ref)))
            me['branches'][br] = st
            print(f'[{mode}/{br}] MAE={st["mae_db"]:.4f} dB bias={st["bias_db"]:+.4f} '
                  f'std={st["std_db"]:.4f} max={st["max_db"]:.4f} '
                  f'pred_mean={st["pred_mean_db"]:.3f} ref_mean={st["ref_mean_db"]:.3f} n={st["n"]}')
        report['branches'][mode] = me
        report.setdefault('modes_detail', {})[mode] = me
    from pathlib import Path as P
    out = P(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=True))
    print('WROTE', out)


if __name__ == '__main__':
    main()
