"""Theory <-> simulation validation on the same CDL-A pool (read-only).

1. For every channel/SNR, compute the exact per-stream gains lambda_i of each
   structured branch with the repository's own environment code.
2. Evaluate the matched scalar BMD-GMI reference R_pred(rho)=sum_{k,i} I(rho
   lambda_{k,i}) by deterministic Gauss-Hermite quadrature (no MC noise) and
   compare it with the simulated bit-metric rates.
3. Verify the structural identities behind the propositions:
      SVD:  lambda_i = sigma_i^2            (Ky-Fan energy optimum, equal power)
      GMD:  lambda_i = GM(sigma^2) for all i (equal-gain optimum)
      UCD:  lambda -> GM as rho -> infinity
      prod(lambda) <= prod(sigma^2) for any power-feasible precoder
4. Verify the two asymptotic laws of the analytic reference itself:
      low SNR:  R_SVD - R_GMD = a1 * rho * sum_k d (AM - GM)(sigma^2) + o(rho)
      high SNR: log deficit slope -> -delta^2/4 * (GM - sigma_d^2) separation
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from numpy.polynomial.hermite import hermgauss

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'classical'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from multiuser_simulation_environment import MultiUserSimulationEnvironment   # noqa: E402
from bicm_metrics import get_constellation                                    # noqa: E402
import analyze as A                                                           # noqa: E402
from evaluate_extra import svdwf_bb                                           # noqa: E402
from bicm_metrics import enumerate_thp_symbol_replicas                        # noqa: E402
from thp_precoding import centered_modulo_complex                             # noqa: E402


def first_cross_factory(snrs):
    def first_cross(delta):
        return np.where(delta > 0, snrs[None, :], np.inf).min(axis=1)
    return first_cross


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    return o


# ------------------------------------------------- scalar BMD-GMI by quadrature
def bmd_gmi_grid(bits, us, nodes=32, cache=None, chunk=256):
    us = np.asarray(us, float)
    if cache is not None and Path(cache).exists():
        z = np.load(cache)
        if (len(z['us']) == len(us) and np.allclose(z['us'], us)
                and int(z['bits']) == bits and int(z['nodes']) == nodes):
            return z['I']
    symbols, labels = get_constellation(bits, 'gray_standard')
    M = len(symbols)
    t, w = hermgauss(nodes)
    n = (t[:, None] + 1j * t[None, :]).ravel()                     # CN(0,1) nodes
    wn = (w[:, None] * w[None, :]).ravel() / np.pi
    m0 = [np.where(labels[:, b] == 0)[0] for b in range(bits)]
    m1 = [np.where(labels[:, b] == 1)[0] for b in range(bits)]
    tx = labels.astype(float)                                       # (M,bits)
    out = np.zeros(len(us))
    for j, u in enumerate(us):
        g = np.sqrt(u)
        tot = 0.0
        for s in range(0, len(n), chunk):
            nn, ww = n[s:s + chunk], wn[s:s + chunk]
            y = g * symbols[:, None] + nn[None, :]                        # (M,Nc)
            d2 = np.abs(y[:, :, None] - g * symbols[None, None, :]) ** 2   # (M,Nc,M)
            for b in range(bits):
                # llr = log P(bit=1)/P(bit=0), matching the repository's bit_metric
                llr = logsumexp(-d2[:, :, m1[b]], axis=-1) - logsumexp(-d2[:, :, m0[b]], axis=-1)
                loss = np.logaddexp(0.0, -(2 * tx[:, b][:, None] - 1) * llr) / np.log(2)
                tot += float((loss * ww[None, :]).sum())
        out[j] = max(0.0, bits - tot / M)
    if cache is not None:
        np.savez(cache, us=us, I=out, bits=bits, nodes=nodes)
    return out


def bmd_gmi_thp_grid(bits, us, nodes=32, cache=None, chunk=128, radius=1):
    """BMD-GMI of the THP sub-channel: the receiver folds the observation into
    the modulo region and demaps against the replica-expanded constellation,
    i.e. the wrapped-Gaussian (near-optimal) metric.  This is exactly the
    receiver used by the evaluator, so the difference to bmd_gmi_grid is the
    modulo-folding penalty."""
    us = np.asarray(us, float)
    if cache is not None and Path(cache).exists():
        z = np.load(cache)
        if (len(z['us']) == len(us) and np.allclose(z['us'], us)
                and int(z['bits']) == bits and int(z['nodes']) == nodes):
            return z['I']
    symbols, labels = get_constellation(bits, 'gray_standard')
    M = len(symbols)
    period = float(np.sqrt(2 ** bits) * 2.0 / np.sqrt((2.0 / 3.0) * (2 ** bits - 1)))
    cand, clab = enumerate_thp_symbol_replicas(bits, radius, 'gray_standard')
    t, w = hermgauss(nodes)
    n = (t[:, None] + 1j * t[None, :]).ravel()
    wn = (w[:, None] * w[None, :]).ravel() / np.pi
    c0 = [np.where(clab[:, b] == 0)[0] for b in range(bits)]
    c1 = [np.where(clab[:, b] == 1)[0] for b in range(bits)]
    tx = labels.astype(float)
    out = np.zeros(len(us))
    for j, u in enumerate(us):
        r = np.sqrt(u)
        tot = 0.0
        for st in range(0, len(n), chunk):
            nn, ww = n[st:st + chunk], wn[st:st + chunk]
            z = symbols[:, None] + nn[None, :] / r                     # (M,Nc) symbol units
            zf = centered_modulo_complex(z, period)
            d2 = u * np.abs(zf[:, :, None] - cand[None, None, :]) ** 2  # (M,Nc,C)
            for b in range(bits):
                llr = logsumexp(-d2[:, :, c1[b]], axis=-1) - logsumexp(-d2[:, :, c0[b]], axis=-1)
                loss = np.logaddexp(0.0, -(2 * tx[:, b][:, None] - 1) * llr) / np.log(2)
                tot += float((loss * ww[None, :]).sum())
        out[j] = max(0.0, bits - tot / M)
    if cache is not None:
        np.savez(cache, us=us, I=out, bits=bits, nodes=nodes, radius=radius)
    return out


def gmi_interp(us_grid, I_grid):
    lu = np.log(us_grid)

    def f(u):
        u = np.atleast_1d(np.asarray(u, float))
        return np.interp(np.log(np.clip(u, us_grid[0], us_grid[-1])), lu, I_grid,
                         left=0.0, right=float(I_grid[-1]))
    return f


# --------------------------------------------------------------------- lambdas
def branch_lambdas(env, h, rf, rho, strategy, eff=None):
    eff = env.build_effective_channels(h, rf) if eff is None else eff
    if strategy == 'svdwf':
        bb, q, _ = svdwf_bb(env, h, rf, rho)
    else:
        ch = env.build_structured_digital_chain(h, rf, rho, strategy)
        bb, q = ch.f_bb, ch.q_chains
    blocks = env.split_user_blocks(bb)
    cal = []
    for k in range(env.num_users):
        fb = rf @ blocks[k]
        per_p = float(np.trace(fb.conj().T @ fb).real)
        cal.append(np.sqrt(env.digital_power_constraint / env.num_users / max(per_p, 1e-12)))
    blocks = [b * c for b, c in zip(blocks, cal)]
    K, d = env.num_users, env.num_streams_per_user
    lam = np.zeros((K, d))
    sig = np.zeros((K, d))
    for k in range(K):
        w = q[k]
        cov = w.conj().T @ w
        std = np.sqrt(np.maximum(np.real(np.diag(cov)), 1e-12))
        data = w.conj().T @ (h[k] @ rf) @ blocks[k]
        lam[k] = np.abs(np.diag(data) / std) ** 2
        n_k = env.build_bd_digital_basis(eff, k)
        n_k, _wt, g = env.build_power_whitened_bd_channel(eff, rf, k, bd_basis=n_k)
        sig[k] = np.linalg.svd(g, compute_uv=False)[:d] ** 2
    return lam, sig


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pool', default='/tmp/wcl_pool.npz')
    p.add_argument('--data', default='/tmp/wcl_final.npz')
    p.add_argument('--out', default='/tmp/wcl_theory')
    p.add_argument('--channels', type=int, default=40)
    p.add_argument('--split', default='test')
    p.add_argument('--mode', default='perfect')
    p.add_argument('--nodes', type=int, default=32)
    p.add_argument('--grid', type=int, default=260)
    p.add_argument('--d', type=int, default=4)
    p.add_argument('--nrf', type=int, default=32)
    p.add_argument('--low-db', default='-40,-35,-30,-25,-20,-15')
    p.add_argument('--high-db', default='22,25,28,31,34,37')
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.seterr(all='ignore')
    H = np.load(a.pool)['channels']
    d = A.load(a.data)
    snrs = d['snrs']
    idx = np.asarray(d['splits'][a.split])[:a.channels]
    pos = {int(c): i for i, c in enumerate(d['channels'])}
    te = A.sub(d, a.mode, np.array([pos[int(i)] for i in idx]))
    rho = 10 ** (snrs / 10) / A.TOTAL_STREAMS
    us = np.unique(np.concatenate([np.logspace(-8, -2, max(a.grid // 3, 60)),
                                   np.logspace(-2, 8, a.grid)]))
    I_grid = bmd_gmi_grid(6, us, nodes=a.nodes, cache=out / 'gmi_grid.npz')
    I = gmi_interp(us, I_grid)
    I_thp_grid = bmd_gmi_thp_grid(6, us, nodes=a.nodes, cache=out / 'gmi_thp_grid.npz')
    I_thp = gmi_interp(us, I_thp_grid)
    # quadrature self-checks, including the exact BICM low-SNR slope factor
    sym6, lab6 = get_constellation(6, 'gray_standard')
    kappa = float(sum(abs(sym6[lab6[:, b] == 1].mean() - sym6[lab6[:, b] == 0].mean()) ** 2
                      for b in range(6)) / 4 / float(np.mean(abs(sym6) ** 2)))
    a1 = float(np.log2(np.e) * kappa)
    dmin2 = float(min(abs(x - y) ** 2 for i, x in enumerate(sym6) for y in sym6[i + 1:]))
    tiny = np.array([1e-7, 1e-6, 1e-5])
    uu = np.linspace(50, 800, 40)
    deficit_slope = float(np.polyfit(uu, np.log(np.maximum(6.0 - bmd_gmi_grid(6, uu, nodes=a.nodes), 1e-300)), 1)[0])
    quad = {'kappa_bicm_low_snr_factor': kappa, 'a1_bits_per_unit_u': a1,
            'I(u)/u at u=1e-7,1e-6,1e-5 (should -> a1)': (I(tiny) / tiny).tolist(),
            'dmin_squared': dmin2,
            'fitted_deficit_slope': deficit_slope,
            'predicted_deficit_slope_-dmin2/4': -dmin2 / 4,
            'I(1)': float(I(np.array([1.0]))[0])}
    branches = ['svd', 'gmd', 'ucd', 'svdwf']
    THP = {'gmd', 'ucd'}                     # branches whose receiver folds
    n, S = len(idx), len(snrs)
    pred = {st: np.zeros((n, S)) for st in branches}
    pred_ideal = {st: np.zeros((n, S)) for st in branches}
    lam = {st: np.zeros((n, S, A.K_USERS * a.d)) for st in branches}
    sig = {st: np.zeros((n, S, A.K_USERS * a.d)) for st in branches}
    # extra analytic SNR points for the asymptotic laws
    low = np.array([float(x) for x in a.low_db.split(',')])
    high = np.array([float(x) for x in a.high_db.split(',')])
    rho_lo = 10 ** (low / 10) / A.TOTAL_STREAMS
    rho_hi = 10 ** (high / 10) / A.TOTAL_STREAMS
    pred_lo = {st: np.zeros((n, len(low))) for st in ['svd', 'gmd', 'svdwf']}
    pred_hi = {st: np.zeros((n, len(high))) for st in ['svd', 'gmd', 'svdwf']}
    for ci, ch in enumerate(idx):
        h = np.asarray(H[ch], complex)
        env = MultiUserSimulationEnvironment(A.K_USERS, h.shape[2], h.shape[1], a.nrf, a.d, 'rayleigh')
        rf = env.build_analog_precoder(h)
        eff = env.build_effective_channels(h, rf)
        for si, r in enumerate(rho):
            for st in branches:
                lm, sg = branch_lambdas(env, h, rf, r, st, eff=eff)
                lam[st][ci, si] = lm.ravel()
                sig[st][ci, si] = sg.ravel()
                u = r * lm.ravel()
                pred_ideal[st][ci, si] = I(u).sum()
                pred[st][ci, si] = (I_thp if st in THP else I)(u).sum()
        for st in ['svd', 'gmd', 'svdwf']:
            for si, r in enumerate(rho_lo):
                lm, _ = branch_lambdas(env, h, rf, r, st, eff=eff)
                # Prop. 1 assumes the ideal diagonal reference (A1)
                pred_lo[st][ci, si] = I(r * lm.ravel()).sum()
            for si, r in enumerate(rho_hi):
                lm, _ = branch_lambdas(env, h, rf, r, st, eff=eff)
                pred_hi[st][ci, si] = I(r * lm.ravel()).sum()
        if ci % 10 == 0:
            print('channel', ci + 1, '/', n, flush=True)
    meas = {st: te['rate'][..., A.M(st)] for st in branches}
    res = {'config': vars(a), 'channels': idx.tolist(), 'snrs': snrs.tolist(),
           'quadrature_check': quad}
    cmp = {}
    for st in branches:
        cmp[st] = {'pred_mean': pred[st].mean(0), 'meas_mean': meas[st].mean(0),
                   'mean_abs_err_bits': np.abs(pred[st] - meas[st]).mean(),
                   'max_abs_err_bits': np.abs(pred[st] - meas[st]).max(),
                   'err_of_channel_mean_bits': np.abs(pred[st].mean(0) - meas[st].mean(0)).mean(),
                   'rel_err_pct': 100 * np.abs(pred[st] - meas[st]).mean() / np.abs(meas[st]).mean(),
                   'corr': np.corrcoef(pred[st].ravel(), meas[st].ravel())[0, 1]}
    first_cross = first_cross_factory(snrs)
    dp = np.maximum(pred['gmd'], pred['ucd']) - pred['svd']
    dm = np.maximum(meas['gmd'], meas['ucd']) - meas['svd']
    dp_id = np.maximum(pred_ideal['gmd'], pred_ideal['ucd']) - pred_ideal['svd']
    cmp['delta_ideal_reference'] = {'pred_mean': dp_id.mean(0),
                                    'crossing_median_dB': float(np.median(first_cross(dp_id)[np.isfinite(first_cross(dp_id))]))
                                    if np.isfinite(first_cross(dp_id)).any() else None}
    cmp['folding_penalty_bits_per_stream'] = {'u': us[::max(len(us) // 12, 1)].tolist(),
                                              'loss': (I_grid - I_thp_grid)[::max(len(us) // 12, 1)].tolist(),
                                              'peak_loss': float(np.max(I_grid - I_thp_grid)),
                                              'u_where_loss_below_0p01_after_peak': float(us[int(np.argmax(I_grid - I_thp_grid)) + np.argmax((I_grid - I_thp_grid)[int(np.argmax(I_grid - I_thp_grid)):] < 0.01)])}
    cmp['delta_gu_minus_svd'] = {'pred_mean': dp.mean(0), 'meas_mean': dm.mean(0),
                                 'mean_abs_err_bits': np.abs(dp - dm).mean(),
                                 'sign_agreement': np.mean(np.sign(dp) == np.sign(dm)),
                                 'corr': np.corrcoef(dp.ravel(), dm.ravel())[0, 1]}

    tc_pred, tc_meas = first_cross(dp), first_cross(dm)
    ok = np.isfinite(tc_pred) & np.isfinite(tc_meas)
    cmp['crossing'] = {'agreement_frac': np.mean(tc_pred[ok] == tc_meas[ok]) if ok.any() else np.nan,
                       'mae_dB': np.mean(np.abs(tc_pred[ok] - tc_meas[ok])) if ok.any() else np.nan,
                       'n': int(ok.sum()),
                       'pred_median_dB': np.median(tc_pred[np.isfinite(tc_pred)]) if np.isfinite(tc_pred).any() else np.nan,
                       'meas_median_dB': np.median(tc_meas[np.isfinite(tc_meas)]) if np.isfinite(tc_meas).any() else np.nan}
    # ---- structural identities
    K, dd = A.K_USERS, a.d
    L = lam['gmd'].reshape(n, S, K, dd)
    Sg = sig['gmd'].reshape(n, S, K, dd)
    gm = np.exp(np.log(np.maximum(Sg, 1e-300)).mean(-1, keepdims=True))
    gm_lo = np.exp(np.log(np.maximum(Sg[:, 0], 1e-300)).mean(-1))     # (n,K)
    LU = lam['ucd'].reshape(n, S, K, dd)
    lu_hi = lam['ucd'][:, -1].reshape(n, K, dd)
    gm_hi = np.exp(np.log(np.maximum(sig['ucd'][:, -1].reshape(n, K, dd), 1e-300)).mean(-1, keepdims=True))
    pl = np.prod(lam['gmd'].reshape(n, S, K, dd), -1)
    ps = np.prod(sig['svd'].reshape(n, S, K, dd), -1)
    checks = {
        'svd_lambda_equals_sigma2_max_relerr': np.max(np.abs(lam['svd'] - sig['svd']) / np.maximum(sig['svd'], 1e-12)),
        'gmd_lambda_equals_geomean_max_relerr': np.max(np.abs(L - gm) / np.maximum(gm, 1e-300)),
        'gmd_within_user_relative_spread': np.max((L.max(-1) - L.min(-1)) / np.maximum(L.mean(-1), 1e-300)),
        'ucd_lambda_relerr_vs_geomean_at_top_snr': np.max(np.abs(lu_hi - gm_hi) / np.maximum(gm_hi, 1e-300)),
        'ucd_lambda_relerr_vs_geomean_at_lowest_snr': float(np.max(np.abs(
            LU[:, 0] - gm_lo[:, :, None]) / np.maximum(gm_lo, 1e-300)[:, :, None])),
        'gmd_product_le_sigma_product_violations': int(np.sum(pl > ps * (1 + 1e-9))),
        'gmd_product_over_sigma_product_max': np.max(pl / np.maximum(ps, 1e-300)),
        'svdwf_sum_lambda_over_svd_at_low_snr': float((lam['svdwf'][:, 0].sum(-1) / lam['svd'][:, 0].sum(-1)).mean()),
        'svdwf_equals_svd_at_top_snr_relerr': float(np.max(np.abs(lam['svdwf'][:, -1] - lam['svd'][:, -1]) / np.maximum(lam['svd'][:, -1], 1e-12))),
    }
    # ---- asymptotic law 1 (low SNR, analytic reference)
    s2 = sig['svd'].reshape(n, S, K, dd)
    am, gmv = s2.mean(-1), np.exp(np.log(np.maximum(s2, 1e-300)).mean(-1))
    coef = (dd * (am - gmv)).sum(-1).mean(-1)          # per channel, averaged over the SNR grid (lambda is SNR-independent for SVD/GMD)
    gap_lo = pred_lo['svd'] - pred_lo['gmd']
    ratio = gap_lo.mean(0) / (a1 * rho_lo * coef.mean())
    checks['low_snr_amgm_law'] = {
        'low_snr_dB': low.tolist(), 'ratio_measured_over_predicted': ratio.tolist(),
        'note': 'ratio -> 1 validates R_SVD-R_GMD = a1*rho*sum_k d(AM-GM) + o(rho)',
        'a1': float(a1), 'mean_coefficient': float(coef.mean())}
    # ---- asymptotic law 2 (high SNR deficit exponents)
    m_d = float(6 * K * dd)
    def_svd = m_d - pred_hi['svd'].mean(0)
    def_gmd = m_d - pred_hi['gmd'].mean(0)
    with np.errstate(divide='ignore'):
        sl_svd = np.log(np.maximum(def_svd, 1e-300)) / rho_hi
        sl_gmd = np.log(np.maximum(def_gmd, 1e-300)) / rho_hi
    sig_min = float(s2.min(-1).mean())          # mean weakest eigenvalue over channels/users
    dmin2 = 4.0 / 42.0                                  # 64-QAM normalized to unit average power
    # per-channel deficit exponents of the ideal reference (Prop. 3)
    m_d_ch = float(6 * K * dd)
    def_hi_svd = m_d_ch - pred_hi['svd']            # (n, n_high)
    def_hi_gmd = m_d_ch - pred_hi['gmd']
    lam_min = lam['svd'][:, -1].reshape(n, K * dd).min(-1)
    lam_gm = lam['gmd'][:, -1].reshape(n, K * dd).mean(-1)
    slopes = {'svd': [], 'gmd': []}
    for ci in range(n):
        for tag, dv in [('svd', def_hi_svd[ci]), ('gmd', def_hi_gmd[ci])]:
            m = (dv > 1e-4) & (dv < 5.0)
            if m.sum() >= 3:
                slopes[tag].append(np.polyfit(rho_hi[m], np.log(dv[m]), 1)[0])
    checks['per_channel_deficit_exponent'] = {
        'n_fitted_svd': len(slopes['svd']), 'n_fitted_gmd': len(slopes['gmd']),
        'svd_fitted_mean': float(np.mean(slopes['svd'])) if slopes['svd'] else None,
        'svd_predicted_mean_-dmin2/4*lambda_min': float(-dmin2 / 4 * lam_min.mean()),
        'svd_ratio': float(np.mean(slopes['svd']) / (-dmin2 / 4 * lam_min.mean())) if slopes['svd'] else None,
        'gmd_fitted_mean': float(np.mean(slopes['gmd'])) if slopes['gmd'] else None,
        'gmd_predicted_mean_-dmin2/4*GM': float(-dmin2 / 4 * lam_gm.mean()),
        'gmd_ratio': float(np.mean(slopes['gmd']) / (-dmin2 / 4 * lam_gm.mean())) if slopes['gmd'] else None,
        'note': 'ratio -> 1 validates m*d - R = Theta(exp(-rho*dmin^2/4*lambda_weakest)) per channel'}
    checks['high_snr_deficit_law'] = {
        'high_snr_dB': high.tolist(),
        'deficit_svd': def_svd.tolist(), 'deficit_gmd': def_gmd.tolist(),
        'log_deficit_over_rho_svd': sl_svd.tolist(), 'log_deficit_over_rho_gmd': sl_gmd.tolist(),
        'predicted_slope_svd': float(-dmin2 / 4 * sig_min),
        'predicted_slope_gmd': float(-dmin2 / 4 * gmv.mean()),
        'sigma_min2_mean': sig_min, 'geomean_mean': float(gmv.mean()),
        'delta_min_squared': float(dmin2),
        'note': 'log(deficit)/rho -> -delta^2/4 * lambda_weakest; GMD uses GM >= sigma_min^2'}
    res['checks'] = clean(checks)
    res['comparison'] = clean(cmp)
    res['pred_per_channel'] = {st: pred[st].tolist() for st in branches}
    res['pred_ideal_per_channel'] = {st: pred_ideal[st].tolist() for st in branches}
    (out / 'theory_check.json').write_text(json.dumps(res, indent=2, allow_nan=False))
    np.savez_compressed(out / 'lambdas.npz', snrs=snrs, channels=idx, low=low, high=high,
                        pred_lo_svd=pred_lo['svd'], pred_lo_gmd=pred_lo['gmd'],
                        pred_hi_svd=pred_hi['svd'], pred_hi_gmd=pred_hi['gmd'],
                        rho_hi=rho_hi, rho_lo=rho_lo,
                        **{f'lam_{k}': v for k, v in lam.items()},
                        **{f'sig_{k}': v for k, v in sig.items()})
    small = {'quadrature_check': quad,
             'comparison': {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                                for kk, vv in v.items() if not isinstance(vv, (list, np.ndarray))}
                            for k, v in cmp.items()},
             'checks': {k: (round(v, 6) if isinstance(v, float) else v) for k, v in checks.items()}}
    print(json.dumps(clean(small), indent=2))


if __name__ == '__main__':
    main()
