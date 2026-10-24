"""Score the training-free threshold predictors on the paper's archived test set.

Uses paper/wcl/data/final_results.npz (1000 CDL-A groups, perfect CSI, SNR
5:2.5:35 dB, 200 held-out test channels) exactly as the attention benchmark did,
so MAE and regret are directly comparable with experiments/tvt_cpu/results.
No rate is used by any predictor; the archived rates only define the reference
crossing and the oracle envelope.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
sys.path.insert(0, str(Path(__file__).resolve().parent))
from threshold_predictors import AnalyticThreshold, FastAnalyticThreshold, channel_quantities

DATA = Path(__file__).resolve().parents[2] / 'paper/wcl/data/final_results.npz'


def crossing(snrs, ra, rb):
    y = np.asarray(rb, float) - np.asarray(ra, float)
    c = np.where((y[:-1] < 0) & (y[1:] > 0))[0]
    if len(c) != 1:
        return np.nan, len(c)
    j = c[0]
    return float(snrs[j] - y[j] * (snrs[j + 1] - snrs[j]) / (y[j + 1] - y[j])), 1


def regret(snrs, r_svd, r_thp, tau):
    sel = np.where(snrs[None, :] >= np.asarray(tau, float)[:, None], r_thp, r_svd)
    return float((np.maximum(r_svd, r_thp) - sel).mean(axis=1).mean())


def residual_threshold(A, lam, tri_db, branch='ucd'):
    """Exact deficits + uncancelled triangular residual treated as noise."""
    xs, ts = tri_db
    def gap(s):
        rho = 10 ** (s / 10) / (A.K * A.d)
        tr = float(np.interp(s, xs, ts))
        r_thp = A.rate_thp(rho, lam, residual=tr)[0]
        r_svd = A.rate_svd(rho, lam)[0]
        return float(r_thp - r_svd)
    lo, hi = 0.0, 42.0
    if not (gap(lo) < 0.0 < gap(hi)):
        return np.nan
    return float(brentq(gap, lo, hi, xtol=1e-6))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', default=str(DATA))
    p.add_argument('--split', default='test')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    z = np.load(a.data)
    snrs = np.asarray(z['snrs'], float)
    methods = [str(x) for x in z['methods']]
    i_svd, i_gmd, i_ucd = (methods.index(m) for m in ('svd', 'gmd', 'ucd'))
    idx = np.asarray(z[a.split + '_indices'], int)
    ch_ids = np.asarray(z['channels'], int)
    if len(ch_ids) == len(idx) and np.array_equal(np.sort(ch_ids), np.sort(idx)):
        _id2 = {int(c): pos for pos, c in enumerate(ch_ids)}
        sel = np.array([_id2[int(c)] for c in idx])
    else:
        sel = idx
    rate = z['rate'][0][sel]                       # (n, 13, 5)
    lam = np.exp(2 * z['features'][0][sel, 0, :32]).reshape(len(idx), 8, 4)
    tri_ucd = z['diag'][0][sel][:, :, i_ucd, 1]    # (n, 13)
    tri_gmd = z['diag'][0][sel][:, :, i_gmd, 1]
    K, d, bits = 8, 4, 6
    A_gmd = AnalyticThreshold(bits, K, d, branch='gmd')
    A_ucd = AnalyticThreshold(bits, K, d, branch='ucd')
    F_gmd = FastAnalyticThreshold(bits, K, d, branch='gmd')
    F_ucd = FastAnalyticThreshold(bits, K, d, branch='ucd')
    ref = {}
    for br, j in (('gmd', i_gmd), ('ucd', i_ucd)):
        c = [crossing(snrs, rate[i, :, i_svd], rate[i, :, j]) for i in range(len(idx))]
        ref[br] = dict(tau=np.array([x[0] for x in c], float),
                       unique=int(np.sum([x[1] == 1 for x in c])))
    out = dict(data=str(a.data), split=a.split, n_channels=len(idx), snrs=snrs.tolist(),
               eta=A_gmd.eta, C_fin=A_gmd.TF.C, C_mod=A_gmd.TM.C,
               C_ratio=A_gmd.TM.C / A_gmd.TF.C,
               mean_raw_waveform_ratio_note='see gen_sweep report', branches={})
    print(f'analytical predictor: eta={A_gmd.eta:.6f} C_fin={A_gmd.TF.C:.5f} C_mod={A_gmd.TM.C:.5f} '
          f'ratio={A_gmd.TM.C/A_gmd.TF.C:.6f} (L/(L-1)={A_gmd.L/(A_gmd.L-1):.6f})')
    for br, j in (('gmd', i_gmd), ('ucd', i_ucd)):
        A = A_gmd if br == 'gmd' else A_ucd
        F = F_gmd if br == 'gmd' else F_ucd
        cf = np.array([A.closed_form(e)[0] for e in lam])
        lr = np.array([A.local_root(e) for e in lam])
        nw = np.array([A.newton(e, 4)[0] for e in lam])
        centre = float(np.nanmedian(lr))
        tau = ref[br]['tau']
        res = np.array([np.nan] * len(idx))
        fst = np.array([F.root_fast(e, iters=5) for e in lam])
        rules = {'closed_form': cf, 'closed_form_newton4': nw,
                 'closed_form_fast_newton5': fst, 'closed_form_brent': lr,
                 'q_proxy_bisection': np.array([A.qproxy(e, br) for e in lam]),
                 'fixed_cut_median': np.full(len(idx), centre),
                 'fixed_cut_22p5db': np.full(len(idx), 22.5)}
        out['branches'][br] = dict(reference_mean_db=float(np.nanmean(tau)),
                                   reference_std_db=float(np.nanstd(tau)),
                                   unique_crossings=ref[br]['unique'], rules={})
        print(f'\n[{br}] reference crossing mean {np.nanmean(tau):.3f} dB std {np.nanstd(tau):.3f} '
              f'unique {ref[br]["unique"]}/{len(idx)}')
        print(f'{"rule":30s} {"MAE dB":>8s} {"bias":>8s} {"max":>7s} {"regret bit":>11s}')
        for nm, pred in rules.items():
            ok = np.isfinite(pred) & np.isfinite(tau)
            e = pred[ok] - tau[ok]
            rg = regret(snrs, rate[:, :, i_svd], rate[:, :, j], np.where(np.isfinite(pred), pred, 1e9))
            out['branches'][br]['rules'][nm] = dict(
                n=int(ok.sum()), mae_db=float(np.abs(e).mean()), bias_db=float(e.mean()),
                std_db=float(e.std()), max_db=float(np.abs(e).max()),
                rmse_db=float(np.sqrt(np.mean(e ** 2))), regret_bit=rg,
                pred_mean_db=float(np.nanmean(pred)), pred=pred.tolist())
            print(f'{nm:30s} {np.abs(e).mean():8.4f} {e.mean():+8.4f} {np.abs(e).max():7.3f} {rg:11.5f}')
        for nm, val in (('always_svd', rate[:, :, i_svd]), ('always_thp', rate[:, :, j])):
            rg = float((np.maximum(rate[:, :, i_svd], rate[:, :, j]) - val).mean(axis=1).mean())
            out['branches'][br]['rules'][nm] = dict(regret_bit=rg)
            print(f'{nm:30s} {"-":>8s} {"-":>8s} {"-":>7s} {rg:11.5f}')
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print('\nWROTE', a.out)


if __name__ == '__main__':
    main()
