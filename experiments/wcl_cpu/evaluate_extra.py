"""Supplementary branches on the SAME pool, seeds, paired symbol batches and
calibration payload as evaluate.py, so results merge channel-by-channel.
Adds 'svdwf': the BD-SVD chain with Gaussian water-filling over the reduced
channel (the low-SNR optimum inside the diagonalizing family); the equal-power
'svd' branch of the main run is the high-SNR limit of the same family.
Only evaluate_chain/features are reused from evaluate.py; nothing there is
modified.
"""
from __future__ import annotations
import os
for key in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '1'
import argparse, hashlib, json, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as E


def waterfill(gains, rho, budget, iters=200):
    """max_p sum_i log(1+rho p_i g_i) s.t. sum_i p_i = budget, p>=0."""
    g = np.maximum(np.asarray(gains, float), 0.0)
    if not np.any(g > 0):
        return np.full(len(g), budget / max(len(g), 1))
    lo, hi = 0.0, budget + 1.0 / (rho * max(g.max(), 1e-12))
    for _ in range(iters):
        mu = 0.5 * (lo + hi)
        p = np.maximum(mu - 1.0 / (rho * np.maximum(g, 1e-300)), 0.0)
        if p.sum() > budget:
            hi = mu
        else:
            lo = mu
    mu = 0.5 * (lo + hi)
    p = np.maximum(mu - 1.0 / (rho * np.maximum(g, 1e-300)), 0.0)
    if p.sum() <= 0:
        p = np.ones_like(g)
    return p * (budget / p.sum())


def svdwf_bb(env, des, rf, rho):
    """Water-filled SVD digital blocks + the matching SVD receiver chains."""
    ch = env.build_structured_digital_chain(des, rf, rho, 'svd')
    eff = env.build_effective_channels(des, rf)
    blocks = env.split_user_blocks(ch.f_bb)
    alloc, out = [], []
    for k in range(env.num_users):
        n_k = env.build_bd_digital_basis(eff, k)
        n_k, _w, g = env.build_power_whitened_bd_channel(eff, rf, k, bd_basis=n_k)
        s = np.linalg.svd(g, compute_uv=False)[:env.num_streams_per_user]
        p = waterfill(s ** 2, rho, env.num_streams_per_user)
        alloc.append(p / env.num_streams_per_user)
        out.append(blocks[k] * np.sqrt(p)[None, :])
    return np.hstack(out), ch.q_chains, np.array(alloc)


def job(i):
    cfg = E._CFG
    h = np.asarray(E._H[i], complex)
    k, nr, nt = h.shape
    d = cfg['d']
    env = E.MultiUserSimulationEnvironment(k, nt, nr, cfg['nrf'], d, 'rayleigh')
    snrs = cfg['snrs']
    batches = E.build_multiuser_sample_average(env, cfg['bits'], cfg['samples'], cfg['repeats'],
                                               cfg['eval_seed'] + 10000 * i, 'gray_standard')
    rng = np.random.default_rng(cfg['seed'] + i + 900000)
    cal = rng.integers(0, 2 ** cfg['bits'], (k, cfg['cal_samples'], d))
    pn = (rng.standard_normal(h.shape) + 1j * rng.standard_normal(h.shape)) / np.sqrt(2)
    # The paired batch/cal/noise draws reuse evaluate.py's exact RNG order.
    bymode = {}
    for mode in cfg['modes']:
        rows = []
        fixed = None
        for snr in snrs:
            rho = 10 ** (snr / 10) / env.total_streams
            psnr = cfg['pilot_snr'] if mode == 'fixed' else snr
            if mode == 'perfect':
                des = h
                pnmse = 0.
            else:
                nv = 10 ** (-psnr / 10)
                obs = (h + np.sqrt(nv) * pn).reshape(k, -1, order='F')
                shrink = E._EIG / (E._EIG + nv)
                est = E._MEAN[None, :] + (((obs - E._MEAN) @ E._V.conj()) * shrink[None, :]) @ E._V.T
                des = est.reshape(h.shape, order='F')
                pnmse = float(np.sum(E._EIG * nv / (E._EIG + nv)) / E._PRIOR_TRACE)
            if mode != 'tracking' and fixed is not None:
                rf = fixed
            else:
                rf = env.build_analog_precoder(des)
                if mode != 'tracking':
                    fixed = rf
            methods = {}
            alloc = None
            for st in cfg['extra'].split(','):
                if st == 'svdwf':
                    bb, q, alloc = svdwf_bb(env, des, rf, rho)
                    methods[st] = E.evaluate_chain(env, h, des, rf, bb, q, rho, cfg['bits'],
                                                   batches, cal, False, cfg['power_correct'], cfg['radius'])
                    methods[st]['wf_alloc'] = alloc.mean(axis=0).tolist()
                else:
                    raise ValueError(st)
            rows.append({'snr_db': snr, 'posterior_nmse_proxy': pnmse,
                         'nmse': float(np.sum(abs(des - h) ** 2) / np.sum(abs(h) ** 2)),
                         'methods': methods})
        bymode[mode] = rows
    E.jsave(Path(cfg['out']) / 'channels' / ('%05d.json' % i), {'channel': i, 'modes': bymode})
    return i


def init_worker(cfg):
    E.init_worker(cfg)


def main():
    p = argparse.ArgumentParser()
    for a_, kw in [('--pool', dict(required=True)), ('--out', dict(required=True)), ('--count', dict(type=int, default=1000)),
                 ('--indices', dict(default='all')), ('--workers', dict(type=int, default=16)),
                 ('--samples', dict(type=int, default=256)), ('--repeats', dict(type=int, default=2)),
                 ('--cal-samples', dict(type=int, default=4096)),
                 ('--snrs', dict(default='5,7.5,10,12.5,15,17.5,20,22.5,25,27.5,30,32.5,35')),
                 ('--modes', dict(default='perfect,fixed,tracking')), ('--pilot-snr', dict(type=float, default=20)),
                 ('--d', dict(type=int, default=4)), ('--nrf', dict(type=int, default=32)),
                 ('--bits', dict(type=int, default=6)), ('--loading', dict(type=float, default=1e-6)),
                 ('--seed', dict(type=int, default=20261008)), ('--eval-seed', dict(type=int, default=721083)),
                 ('--radius', dict(type=int, default=1)), ('--nominal-power', dict(action='store_true')),
                 ('--extra', dict(default='svdwf')), ('--resume', dict(action='store_true'))]:
        p.add_argument(a_, **kw)
    a = p.parse_args()
    cfg = vars(a).copy()
    cfg.update(snrs=[float(x) for x in a.snrs.split(',')], modes=a.modes.split(','),
               power_correct=not a.nominal_power, pool=str(Path(a.pool).resolve()),
               out=str(Path(a.out).resolve()))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'channels').mkdir(exist_ok=True)
    manifest = out / 'manifest.json'
    if manifest.exists() and not a.resume:
        raise FileExistsError('Use a new output directory or --resume')
    if a.indices == 'all':
        idx = list(range(a.count))
    else:
        idx = np.load(a.pool)[a.indices + '_indices'].tolist()[:a.count]
    cfg['indices_run'] = idx
    cfg['pool_hash'] = E.sha(a.pool)
    code = {str(q.relative_to(E.ROOT)): E.sha(q) for q in
            [Path(__file__), Path(E.__file__), *sorted((E.ROOT / 'classical').glob('*.py'))]}
    info = {'config': cfg, 'code_sha256': code, 'status': 'running',
            'semantics': 'Supplementary water-filled SVD branch; identical seeds/batches to the main run.'}
    E.jsave(manifest, info)
    start = time.time()
    todo = [i for i in idx if not (out / 'channels' / ('%05d.json' % i)).exists()]
    with ProcessPoolExecutor(max_workers=a.workers, initializer=init_worker, initargs=(cfg,)) as pool:
        fs = [pool.submit(job, i) for i in todo]
        for no, f in enumerate(as_completed(fs), 1):
            print('done', no, '/', len(todo), 'channel', f.result(), 'seconds', round(time.time() - start, 1), flush=True)
    info.update(status='complete', elapsed_seconds=time.time() - start)
    E.jsave(manifest, info)
    print('COMPLETE', a.out, flush=True)


if __name__ == '__main__':
    main()
