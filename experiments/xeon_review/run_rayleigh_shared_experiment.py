from __future__ import annotations
import csv, json, sys
from pathlib import Path
import numpy as np

ROOT=Path('/data/packages/ati_iter3/ning_mix_review')
CLASSICAL=ROOT/'classical'
sys.path.insert(0,str(CLASSICAL))
from multiuser_simulation_environment import MultiUserSimulationEnvironment
from sic_sample_average import build_multiuser_sample_average

OUT=ROOT/'results_rayleigh'
OUT.mkdir(parents=True,exist_ok=True)
seed=20261007
rng=np.random.default_rng(seed)
np.random.seed(seed)
K,Nt,Nr,Nrf,d=2,16,4,8,4
bits=6
channels_n=20
samples=128
repeats=2
snrs_db=list(range(0,41,5))
env=MultiUserSimulationEnvironment(K,Nt,Nr,Nrf,d,'rayleigh')
true_channels=[env.generate_user_channels() for _ in range(channels_n)]
sample_avgs=[build_multiuser_sample_average(env,bits,samples,repeats,seed+1000*i,'gray_standard') for i in range(channels_n)]
rows=[]
diagnostics=[]
for ci,h in enumerate(true_channels):
    f=env.build_analog_precoder(h)
    eff=env.build_effective_channels(h,f)
    user_diag=[]
    for ui in range(K):
        n=env.build_bd_digital_basis(eff,ui)
        w=env.build_physical_power_whitening(f,n)
        g=eff[ui]@n@w.inverse_sqrt
        sv=np.linalg.svd(g,compute_uv=False)[:d]
        det_geo=float(np.exp(np.mean(np.log(np.maximum(sv**2,1e-15)))))
        user_diag.append({'user':ui,'bd_nullity':int(n.shape[1]),'sv_min_sq':float(sv[-1]**2),'sv_max_sq':float(sv[0]**2),'det_geo':det_geo,'chi':float(np.log(np.mean(sv**2)/np.exp(np.mean(np.log(np.maximum(sv**2,1e-15)))))),'c_cond':float(np.linalg.cond(w.c_matrix))})
    diagnostics.append({'channel':ci, 'users':user_diag})
    for snr_db in snrs_db:
        rho=10**(snr_db/10)/env.total_streams
        chains={s:env.build_structured_digital_chain(h,f,rho,s) for s in ('svd','gmd','ucd')}
        evals={}
        for s,ch in chains.items():
            mode='parallel' if s=='svd' else 'thp'
            ev=env.evaluate_precoder_designed_chain_average(h,h,f,ch.f_bb,ch.q_chains,rho,bits,sample_avgs[ci],mode,'gray_standard')
            di=ch.diagnostics
            evals[s]=ev
            rows.append({'channel':ci,'snr_db':snr_db,'strategy':s,'sum_rate':ev.sum_rate,'ber':ev.bit_error_rate,'iui_ratio':ev.offdiag_to_desired,'physical_power':di.physical_power,'power_rel_error':di.relative_power_error,'tri_res_mean':float(np.mean(di.triangular_residual)),'diag_cv_mean':float(np.mean(di.diagonal_coefficient_of_variation)),'diag_geo_mean':float(np.mean(di.diagonal_geometric_mean))})
    print(f'channel {ci+1}/{channels_n}',flush=True)
with (OUT/'shared_rayleigh_rates.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
with (OUT/'shared_rayleigh_diagnostics.json').open('w') as f: json.dump(diagnostics,f,indent=2)
# aggregate
agg=[]
for snr in snrs_db:
 for s in ('svd','gmd','ucd'):
  x=[r for r in rows if r['snr_db']==snr and r['strategy']==s]
  agg.append({'snr_db':snr,'strategy':s,'sum_rate_mean':float(np.mean([r['sum_rate'] for r in x])),'sum_rate_std_channels':float(np.std([r['sum_rate'] for r in x])),'ber_mean':float(np.mean([r['ber'] for r in x])),'iui_ratio_mean':float(np.mean([r['iui_ratio'] for r in x])),'tri_res_mean':float(np.mean([r['tri_res_mean'] for r in x])),'diag_cv_mean':float(np.mean([r['diag_cv_mean'] for r in x])),'diag_geo_mean':float(np.mean([r['diag_geo_mean'] for r in x]))})
with (OUT/'shared_rayleigh_aggregate.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=agg[0].keys()); w.writeheader(); w.writerows(agg)
print(json.dumps({'out':str(OUT),'channels':channels_n,'snrs':snrs_db,'aggregate':agg},indent=2))
