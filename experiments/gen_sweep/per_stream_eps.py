"""Per-stream estimation-error variance for the LMMSE tracking threshold.

For every test channel and every per-SNR tracking pilot, reproduce evaluate.py's
Wiener estimate (same pool prior covariance, same per-channel pilot noise, same
seed) and the RF-BD-whitening front end, then compute the EXACT per-stream error
variance

    Var_{k,i} = u_i^H E[ E_k B_k B_k^H E_k^H ] u_i ,
    B_k = F_RF N_k C_k^{-1/2},   u_i = left singular vector of G_k = H_k B_k,

where E_k ~ CN(0, R_e) is the per-user LMMSE posterior error (deterministic per
SNR, shared across users).  The estimation-aware threshold then uses the exact
per-stream shrink  lam_tilde = lam_hat / (1 + rho*Var_{k,i})  instead of the
scalar  eps_s.  Both are evaluated against the archived 200-channel simulated
crossings (the scalar kappa=1 result is reproduced as a sanity check).

Only numpy/scipy; front-end only (no bit-metric simulation).
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pool', required=True)
    ap.add_argument('--ref', required=True, help='final_results.npz: rate + test_indices + feature slot-34 pnmse')
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--d', type=int, default=4)
    ap.add_argument('--nrf', type=int, default=32)
    ap.add_argument('--bits', type=int, default=6)
    ap.add_argument('--seed', type=int, default=20261008)
    ap.add_argument('--loading', type=float, default=1e-6)
    ap.add_argument('--cal-samples', type=int, default=4096)
    ap.add_argument('--snrs', default='5,7.5,10,12.5,15,17.5,20,22.5,25,27.5,30,32.5,35')
    return ap.parse_args()

_CFG = {}; _H = None; _EIG = None; _V = None; _MEAN = None; _RE_PER_SNR = None

def init_worker(cfg):
    global _CFG, _H, _EIG, _V, _MEAN, _RE_PER_SNR
    _CFG = cfg
    z = np.load(cfg['pool'])
    _H = z['channels']
    prior = z['prior_channels'].reshape(len(z['prior_channels']), -1, order='F')
    _MEAN = prior.mean(axis=0)
    x = prior - _MEAN
    cov = x.T @ x.conj() / len(x); cov = (cov + cov.conj().T) / 2
    cov += cfg['loading'] * np.trace(cov).real / cov.shape[0] * np.eye(cov.shape[0])
    _EIG, _V = np.linalg.eigh(cov); _EIG = np.maximum(_EIG, 0)
    K, nr, nt = _H[0].shape
    _RE_PER_SNR = []
    for snr in cfg['snrs']:
        nv = 10 ** (-snr / 10)
        lam_e = _EIG * nv / (_EIG + nv)
        Re = (_V * lam_e[None, :]) @ _V.conj().T
        Re = (Re + Re.conj().T) / 2
        _RE_PER_SNR.append(Re.reshape(nr, nt, nr, nt).copy())

def per_channel(ch_idx):
    cfg = _CFG
    h = np.asarray(_H[ch_idx], complex); K, nr, nt = h.shape; d = cfg['d']; S = len(cfg['snrs'])
    sys.path.insert(0, str(Path(cfg['classical'])))
    from multiuser_simulation_environment import MultiUserSimulationEnvironment
    env = MultiUserSimulationEnvironment(K, nt, nr, cfg['nrf'], d, 'rayleigh')
    rng = np.random.default_rng(cfg['seed'] + ch_idx + 900000)
    # evaluate.py job() draws the calibration indices from the SAME rng first;
    # skipping this shifts pn and (through BD/whitening) the whole spectrum.
    cal = rng.integers(0, 2 ** cfg['bits'], (K, cfg['cal_samples'], d))
    pn = (rng.standard_normal(h.shape) + 1j * rng.standard_normal(h.shape)) / np.sqrt(2)
    lam_hat = np.zeros((K, d, S)); var = np.zeros((K, d, S))
    for s, snr in enumerate(cfg['snrs']):
        nv = 10 ** (-snr / 10)
        obs = (h + np.sqrt(nv) * pn).reshape(K, -1, order='F')
        shrink = _EIG / (_EIG + nv)
        est = _MEAN[None, :] + (((obs - _MEAN) @ _V.conj()) * shrink[None, :]) @ _V.T
        des = est.reshape(h.shape, order='F')
        rf = env.build_analog_precoder(des)
        eff = env.build_effective_channels(des, rf)
        Re4 = _RE_PER_SNR[s]
        for k in range(K):
            basis = env.build_bd_digital_basis(eff, k)
            whiten = env.build_physical_power_whitening(rf, basis)
            B = rf @ basis @ whiten.inverse_sqrt          # Nt x d
            g = des[k] @ rf @ basis @ whiten.inverse_sqrt # Nr x d
            u, sv, _ = np.linalg.svd(g, full_matrices=False)
            lam_hat[k, :, s] = sv[:d] ** 2
            M = B @ B.conj().T
            W = np.tensordot(Re4, M, axes=([1, 3], [0, 1]))  # Nr x Nr
            for i in range(d):
                ui = u[:, i]
                var[k, i, s] = float(np.real(ui.conj() @ W @ ui))
    return ch_idx, lam_hat, var

def main():
    a = parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'classical'))
    from threshold_predictors import AnalyticThreshold
    from imperfect_csi import crossing, stats
    ref = np.load(a.ref, allow_pickle=True)
    snrs = np.asarray(ref['snrs'], float)
    test_idx = np.asarray(ref['test_indices'], int)
    ch_ids = np.asarray(ref['channels'], int)
    if len(ch_ids) == len(test_idx) and np.array_equal(np.sort(ch_ids), np.sort(test_idx)):
        id2pos = {int(c): p for p, c in enumerate(ch_ids)}
        sel = np.array([id2pos[int(c)] for c in test_idx])
    else:
        sel = test_idx
    K, d, bits = 8, 4, 6
    methods = [str(x) for x in ref['methods']]
    i_svd = methods.index('svd')
    mi = list(ref['modes']).index('tracking')
    rate = ref['rate'][mi][sel]
    pnmse = ref['features'][mi, sel, :, 34].mean(axis=0)
    rho = 10 ** (snrs / 10) / (K * d)
    snr_list = [float(x) for x in a.snrs.split(',')]

    cfg = vars(a); cfg['snrs'] = snr_list
    cfg['classical'] = str(Path(__file__).resolve().parents[1] / 'classical')
    lam_all = np.zeros((len(test_idx), K, d, len(snr_list)))
    var_all = np.zeros((len(test_idx), K, d, len(snr_list)))
    with ProcessPoolExecutor(max_workers=a.workers, initializer=init_worker, initargs=(cfg,)) as ex:
        futs = {ex.submit(per_channel, int(i)): pos for pos, i in enumerate(test_idx)}
        for f in as_completed(futs):
            ci, la, va = f.result(); pos = futs[f]
            lam_all[pos] = la; var_all[pos] = va
    def sortk(a):
        idx = np.argsort(np.log(np.maximum(a, 1e-30)).mean(axis=-1), axis=-1)
        return np.take_along_axis(a, idx[..., None], axis=-2)
    feat_lam = np.exp(2 * ref['features'][mi, sel, :, :32]).reshape(len(test_idx), K, d, len(snr_list))
    lam_diff_db = 10 * np.log10(np.maximum(sortk(lam_all), 1e-30) / np.maximum(sortk(feat_lam), 1e-30))
    print(f"[sanity] max |my lam_hat - ref lam_hat| (sorted users) = {np.abs(lam_diff_db).max():.2e} dB")

    def eval_variant(shrink):
        # shrink(s, lam_kd, var_kd) -> lam_tilde (K,d) at SNR s
        out = {}
        for br in ('gmd', 'ucd'):
            A = AnalyticThreshold(bits, K, d, branch=br)
            jj = methods.index(br)
            ref_cross = np.array([crossing(snrs, rate[i, :, jj] - rate[i, :, i_svd]) for i in range(len(test_idx))])
            pred = np.full(len(test_idx), np.nan)
            for i in range(len(test_idx)):
                ms = np.array([A.rate_svd(rho[s], shrink(s, lam_all[i, :, :, s], var_all[i, :, :, s]))[0]
                               for s in range(len(snr_list))])
                mt = np.array([A.rate_thp(rho[s], shrink(s, lam_all[i, :, :, s], var_all[i, :, :, s]))[0]
                               for s in range(len(snr_list))])
                pred[i] = crossing(np.asarray(snr_list, float), mt - ms)
            out[br] = stats(pred, ref_cross)
        return out

    def sz_scalar(s, lam, var):
        return lam / (1.0 + rho[s] * lam * pnmse[s])
    def sz_perstream(s, lam, var):
        return lam / (1.0 + rho[s] * var)

    report = {'mode': 'tracking', 'n_test': len(test_idx), 'snrs': snr_list,
              'scalar_kappa1': eval_variant(sz_scalar), 'per_stream': eval_variant(sz_perstream)}
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    for key in ('scalar_kappa1', 'per_stream'):
        print(f"== {key}")
        for br in ('gmd', 'ucd'):
            st = report[key][br]
            print(f"   {br}: MAE={st['mae_db']:.4f} bias={st['bias_db']:+.4f} std={st['std_db']:.4f} n={st['n']}")
    print('WROTE', out)

if __name__ == '__main__':
    main()
