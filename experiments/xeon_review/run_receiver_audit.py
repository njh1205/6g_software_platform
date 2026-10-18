"""CPU-only, checkpointed receiver/power audit; no SVD/GMD/UCD formula changes.

Shared vs dedicated here means dense vs block-supported DIGITAL use of the
same concatenated RF beams. This is not a fully/partially connected hardware
comparison. Non-BD rates use an explicitly Gaussian-interference auxiliary
bit metric, not exact multiuser mutual information. All CSI is perfect.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

# Limit per-worker BLAS oversubscription before importing numpy/scipy.
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
ROOT = Path(os.environ.get('MIX_PRECODE_ROOT', Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(ROOT / 'classical'))
import numpy as np
import scipy
from scipy.special import logsumexp
from multiuser_simulation_environment import MultiUserSimulationEnvironment
from bicm_metrics import get_constellation
from sic_sample_average import build_multiuser_sample_average
from thp_precoding import thp_transmit_from_upper


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def equal_user_power(env, rf, bb):
    blocks = env.split_user_blocks(bb)
    target = env.digital_power_constraint / env.num_users
    return np.hstack([b * np.sqrt(target / np.linalg.norm(rf @ b, 'fro')**2)
                      for b in blocks])


def dedicated_svd(env, h, rf):
    bb = np.zeros((env.num_rf_chains, env.total_streams), dtype=complex)
    for k in range(env.num_users):
        sl = env.user_rf_slice(k)
        a = rf[:, sl]
        metric = a.conj().T @ a
        eig, v = np.linalg.eigh(metric)
        if np.min(eig) <= 1e-12:
            raise ValueError('Rank deficient dedicated RF block')
        invsqrt = (v * (1 / np.sqrt(eig))[None, :]) @ v.conj().T
        _, _, vh = np.linalg.svd(h[k] @ a @ invsqrt, full_matrices=False)
        bb[sl, k*env.num_streams_per_user:(k+1)*env.num_streams_per_user] = (
            invsqrt @ vh.conj().T[:, :env.num_streams_per_user])
    return equal_user_power(env, rf, bb)


def physical_rzf(env, h, rf, rho):
    metric = rf.conj().T @ rf
    eig, v = np.linalg.eigh(metric)
    if np.min(eig) <= 1e-12:
        raise ValueError('Rank deficient shared RF matrix')
    invsqrt = (v * (1 / np.sqrt(eig))[None, :]) @ v.conj().T
    effective = [hk @ rf @ invsqrt for hk in h]
    reduced = []
    for g in effective:
        left, _, _ = np.linalg.svd(g, full_matrices=False)
        reduced.append(left[:, :env.num_streams_per_user].conj().T @ g)
    g = np.vstack(reduced)
    bb = invsqrt @ g.conj().T @ np.linalg.solve(
        g @ g.conj().T + np.eye(env.total_streams) / rho,
        np.eye(env.total_streams))
    return equal_user_power(env, rf, bb)


def linear_lmmse_rate(env, h, rf, bb, rho, bits, batches):
    """Simulate discrete IUI; use LMMSE combiner + Gaussian variance-aware metric.

    Same label/symbol/noise batches as the THP branches. Correlated post-combiner
    noise is retained. Each metric includes all other streams' second moments.
    The resulting fixed-scale bit-metric rate is an achievable-rate diagnostic,
    not a jointly decoded multiuser capacity estimate.
    """
    symbols, labels = get_constellation(bits, labeling='gray_standard')
    blocks = env.split_user_blocks(bb)
    repeat_rates = []
    user_total = np.zeros(env.num_users)
    error = 0
    count = 0
    leakage = np.array([[np.linalg.norm(hk @ rf @ b, 'fro')**2
                         for b in blocks] for hk in h])
    filters = []
    for k in range(env.num_users):
        all_g = h[k] @ rf @ bb
        desired = all_g[:, k*env.num_streams_per_user:(k+1)*env.num_streams_per_user]
        w = np.linalg.solve(np.eye(env.num_rx_antennas) + rho*all_g@all_g.conj().T, desired)
        cov = w.conj().T @ w
        chol = np.linalg.cholesky(cov)
        projected = w.conj().T @ all_g
        indices = k*env.num_streams_per_user + np.arange(env.num_streams_per_user)
        gain = projected[np.arange(env.num_streams_per_user), indices]
        variance = np.real(np.diag(cov)) + rho*np.maximum(
            np.sum(np.abs(projected)**2, axis=1)-np.abs(gain)**2, 0)
        filters.append((chol, projected, gain, variance))
    for group in batches.batches:
        x = np.hstack([symbols[b.symbol_indices] for b in group])
        user_rates = []
        for k, batch in enumerate(group):
            chol, projected, gain, variance = filters[k]
            y = np.sqrt(rho)*x@projected.T + batch.noise@chol.T
            dist = np.abs(y[:, :, None] - np.sqrt(rho)*gain[None, :, None]*symbols)**2
            dist /= variance[None, :, None]
            transmitted = labels[batch.symbol_indices]
            loss = np.zeros((len(x), env.num_streams_per_user))
            for bit in range(bits):
                llr = (logsumexp(-dist[:, :, labels[:, bit] == 1], axis=-1)
                       - logsumexp(-dist[:, :, labels[:, bit] == 0], axis=-1))
                loss += np.logaddexp(0, -(2*transmitted[:, :, bit].astype(float)-1)*llr)/np.log(2)
            # Clip per-user aggregate, matching the current baseline convention.
            rate = max(0.0, bits*env.num_streams_per_user - float(np.mean(np.sum(loss, axis=1))))
            user_rates.append(rate)
            decisions = labels[np.argmin(dist, axis=-1)]
            error += np.count_nonzero(decisions != transmitted)
            count += transmitted.size
        user_total += user_rates
        repeat_rates.append(float(np.sum(user_rates)))
    desired = float(np.trace(leakage))
    return (float(np.mean(repeat_rates)), error/count,
            max(0., float(np.sum(leakage)-desired))/desired,
            user_total/batches.num_repeats)


def waveform_power(env, h, rf, bb, q, mode, bits, indices):
    symbols, _ = get_constellation(bits, labeling='gray_standard')
    blocks = env.split_user_blocks(bb)
    transmitted = []
    user_power = []
    for k, b in enumerate(blocks):
        x = symbols[indices[k]].T
        if mode == 'thp':
            data = q[k].conj().T @ h[k] @ rf @ b
            _, x, _ = thp_transmit_from_upper(x, data, bits)
        tx = rf @ b @ x
        transmitted.append(tx)
        user_power.append(float(np.mean(np.sum(np.abs(tx)**2, axis=0))))
    wave = sum(transmitted)
    total = float(np.mean(np.sum(np.abs(wave)**2, axis=0)))
    nominal_users = [float(np.linalg.norm(rf@b, 'fro')**2) for b in blocks]
    return {'waveform_power':total, 'waveform_power_ratio':total/env.digital_power_constraint,
            'waveform_user_powers':user_power, 'nominal_user_powers':nominal_users}


def one_channel(payload):
    cfg, ci, h = payload
    started = time.time()
    k, nr, nt = h.shape
    env = MultiUserSimulationEnvironment(k, nt, nr, cfg['nrf'], cfg['d'], 'rayleigh')
    rf = env.build_analog_precoder(h)
    batches = build_multiuser_sample_average(env, cfg['bits'], cfg['samples'], cfg['repeats'],
                                            cfg['seed'] + 10000*ci, 'gray_standard')
    wave_rng = np.random.default_rng(cfg['seed'] + 1000000 + ci)
    wave_indices = wave_rng.integers(0, 2**cfg['bits'],
                                    size=(k, cfg['waveform_samples'], cfg['d']))
    geometry = []
    for u in range(k):
        eff = env.build_effective_channels(h, rf)
        n, whitening, g = env.build_power_whitened_bd_channel(eff, rf, u)
        sv = np.linalg.svd(g, compute_uv=False)[:cfg['d']]
        geometry.append({'user':u, 'bd_nullity':n.shape[1], 'c_cond':float(np.linalg.cond(whitening.c_matrix)),
                         'singular_values':sv.tolist(), 'gm_sq':float(np.exp(np.mean(np.log(sv**2)))),
                         'chi':float(np.log(np.mean(sv**2))-np.mean(np.log(sv**2)))})
    rows = []
    for snr in cfg['snrs']:
        rho = 10**(snr/10)/env.total_streams
        for name in cfg['variants']:
            row = {'channel':ci, 'snr_db':snr, 'variant':name, 'rho_per_stream':rho}
            if name in ('svd', 'gmd', 'ucd'):
                chain = env.build_structured_digital_chain(h, rf, rho, name)
                mode = 'parallel' if name == 'svd' else 'thp'
                ev = env.evaluate_precoder_designed_chain_average(
                    h, h, rf, chain.f_bb, chain.q_chains, rho, cfg['bits'], batches, mode, 'gray_standard')
                row.update(sum_rate=ev.sum_rate, ber=ev.bit_error_rate,
                           iui_ratio=max(0., ev.offdiag_to_desired), user_rates=ev.user_rates.tolist(),
                           metric='noise-only-bit-metric/exact-BD',
                           tri_res_mean=float(np.mean(chain.diagnostics.triangular_residual)))
                normalized_min = []
                for u, b in enumerate(env.split_user_blocks(chain.f_bb)):
                    w = chain.q_chains[u]
                    data = w.conj().T@h[u]@rf@b
                    diag_gain = np.abs(np.diag(data))**2/np.real(np.diag(w.conj().T@w))
                    normalized_min.append(float(np.min(diag_gain)))
                row['noise_normalized_min_gains'] = normalized_min
                row.update(waveform_power(env,h,rf,chain.f_bb,chain.q_chains,mode,cfg['bits'],wave_indices))
            else:
                bb = physical_rzf(env,h,rf,rho) if name == 'rzf_lmmse' else dedicated_svd(env,h,rf)
                rate, ber, iui, user = linear_lmmse_rate(env,h,rf,bb,rho,cfg['bits'],batches)
                row.update(sum_rate=rate, ber=ber, iui_ratio=iui, user_rates=user.tolist(),
                           metric='Gaussian-interference-variance-aware-bit-metric', tri_res_mean=None,
                           noise_normalized_min_gains=None)
                row.update(waveform_power(env,h,rf,bb,None,'parallel',cfg['bits'],wave_indices))
            rows.append(row)
    result = {'channel':ci, 'elapsed_s':time.time()-started, 'geometry':geometry, 'rows':rows}
    write_json(Path(cfg['out'])/'channels'/('%05d.json'%ci), result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True)
    p.add_argument('--pool')
    p.add_argument('--channels',type=int,default=20)
    p.add_argument('--k',type=int,default=8)
    p.add_argument('--nt',type=int,default=128)
    p.add_argument('--nr',type=int,default=4)
    p.add_argument('--nrf',type=int,default=32)
    p.add_argument('--d',type=int,default=4)
    p.add_argument('--snrs',default='5,15,20,25,30,40')
    p.add_argument('--bits',type=int,default=6)
    p.add_argument('--samples',type=int,default=256)
    p.add_argument('--repeats',type=int,default=2)
    p.add_argument('--waveform-samples',type=int,default=8192)
    p.add_argument('--seed',type=int,default=20261007)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--variants',default='svd,gmd,ucd,rzf_lmmse,dedicated_lmmse')
    args = p.parse_args()
    cfg = vars(args).copy()
    cfg['out'] = str(Path(args.out).resolve())
    cfg['snrs'] = [float(x) for x in args.snrs.split(',')]
    cfg['variants'] = args.variants.split(',')
    if not set(cfg['variants']) <= {'svd','gmd','ucd','rzf_lmmse','dedicated_lmmse'}:
        raise ValueError('Unknown variant')
    out = Path(cfg['out']); out.mkdir(parents=True,exist_ok=True)
    (out/'channels').mkdir(exist_ok=True)
    if (out/'manifest.json').exists():
        raise FileExistsError('Refusing to overwrite a run; use a fresh output directory')
    if args.pool:
        with np.load(args.pool,allow_pickle=False) as z:
            channels = z['channels'][:args.channels].copy()
            cfg['channel_model'] = 'stored-'+str(z['channel_type'].item())
        if len(channels) != args.channels:
            raise ValueError('Requested more channels than pool contains')
        cfg['pool_sha256'] = sha256(args.pool)
        _, cfg['k'],cfg['nr'],cfg['nt'] = channels.shape
    else:
        cfg['channel_model'] = 'iid-Rayleigh-CN(0,1)'
        rng = np.random.default_rng(args.seed)
        shape = (args.channels,args.k,args.nr,args.nt)
        channels = (rng.standard_normal(shape)+1j*rng.standard_normal(shape))/np.sqrt(2)
    np.savez_compressed(out/'used_channels.npz',channels=channels,channel_type=cfg['channel_model'])
    hashes = {x:sha256(ROOT/'classical'/x) for x in (
        'analog_precoder.py','digital_precoder.py','multiuser_simulation_environment.py',
        'bicm_metrics.py','channel_model.py','thp_precoding.py','sic_sample_average.py')}
    manifest = {'config':cfg,'host':platform.node(),'python':sys.version,
                'numpy':np.__version__,'scipy':scipy.__version__,'code_sha256':hashes,
                'runner_sha256':sha256(__file__),'status':'running',
                'notes':['Perfect CSI only; THP approximation unchanged.',
                         'Nominal per-user power is d; waveform powers are independently measured, not renormalized.',
                         'Dedicated baseline is block-supported digital RF usage, not a hardware optimum.',
                         'Fixed-scale achievable bit-metric rate; no LLR scale optimization.',
                         'Non-BD uses Gaussian IUI auxiliary metric, not exact interference-mixture demapping.']}
    write_json(out/'manifest.json',manifest)
    results = []
    start = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(one_channel,(cfg,i,h)) for i,h in enumerate(channels)]
        for future in as_completed(futures):
            result = future.result(); results.append(result)
            print('completed %d/%d channel=%d elapsed=%.1fs' % (
                len(results),args.channels,result['channel'],time.time()-start),flush=True)
    results.sort(key=lambda x:x['channel'])
    rows = [r for result in results for r in result['rows']]
    with (out/'rows.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    aggregates=[]
    for snr in cfg['snrs']:
        for variant in cfg['variants']:
            r=[x for x in rows if x['snr_db']==snr and x['variant']==variant]
            rates=np.array([x['sum_rate'] for x in r])
            aggregates.append({'snr_db':snr,'variant':variant,'channels':len(r),
                'sum_rate_mean':float(np.mean(rates)),
                'sum_rate_se_channels':float(np.std(rates,ddof=1)/np.sqrt(len(r))) if len(r)>1 else 0.,
                'ber_mean':float(np.mean([x['ber'] for x in r])),
                'iui_ratio_mean':float(np.mean([x['iui_ratio'] for x in r])),
                'waveform_power_ratio_mean':float(np.mean([x['waveform_power_ratio'] for x in r])),
                'tri_res_mean':None if r[0]['tri_res_mean'] is None else float(np.mean([x['tri_res_mean'] for x in r]))})
    with (out/'aggregate.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=aggregates[0]);writer.writeheader();writer.writerows(aggregates)
    manifest.update(status='complete',elapsed_seconds=time.time()-start)
    write_json(out/'manifest.json',manifest)
    print('DONE '+str(out),flush=True)

if __name__ == '__main__':
    main()
