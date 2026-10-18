from __future__ import annotations
import csv, json, sys
from pathlib import Path
import numpy as np
ROOT=Path('/data/packages/ati_iter3/ning_mix_review'); CLASSICAL=ROOT/'classical'; sys.path.insert(0,str(CLASSICAL))
from multiuser_simulation_environment import MultiUserSimulationEnvironment
from sic_sample_average import build_multiuser_sample_average
from bicm_metrics import get_constellation
OUT=ROOT/'results_rayleigh'; OUT.mkdir(parents=True,exist_ok=True)
seed=20261008; np.random.seed(seed)
K,Nt,Nr,Nrf,d=2,16,4,8,4; bits=6; nchan=20; samples=128; repeats=2; snrs=list(range(0,41,5))
env=MultiUserSimulationEnvironment(K,Nt,Nr,Nrf,d,'rayleigh')
chs=[env.generate_user_channels() for _ in range(nchan)]
batches=[build_multiuser_sample_average(env,bits,samples,repeats,seed+1000*i,'gray_standard') for i in range(nchan)]

def nonshared_local_svd(h,f):
    fbb=np.zeros((Nrf,K*d),dtype=complex); qs=[]
    for u in range(K):
        sl=env.user_rf_slice(u); block=f[:,sl]; he=h[u]@block
        uu,ss,vh=np.linalg.svd(he,full_matrices=False)
        p=vh.conj().T[:,:d]; q=uu[:,:d]
        fbb[sl, u*d:(u+1)*d]=p; qs.append(q)
    fbb=env.normalize_digital_precoder(f,fbb)
    return fbb,qs
rows=[]
for ci,h in enumerate(chs):
    f=env.build_analog_precoder(h)
    shared_svd=env.build_structured_digital_chain(h,f,1.0,'svd')
    ns_fbb,ns_q=nonshared_local_svd(h,f)
    for snr_db in snrs:
        rho=10**(snr_db/10)/env.total_streams
        sh=env.build_structured_digital_chain(h,f,rho,'svd')
        ev=env.evaluate_precoder_designed_chain_average(h,h,f,sh.f_bb,sh.q_chains,rho,bits,batches[ci],'parallel','gray_standard')
        ns=env.evaluate_precoder_designed_chain_average(h,h,f,ns_fbb,ns_q,rho,bits,batches[ci],'parallel','gray_standard')
        rzf_fbb=env.build_rzf_digital_precoder(h,f,rho)
        rz=env.evaluate_precoder_current_receiver_average_parallel(h,f,rzf_fbb,rho,bits,batches[ci],'gray_standard')
        rows += [
          {'channel':ci,'snr_db':snr_db,'architecture':'shared_bd_svd','sum_rate':ev.sum_rate,'ber':ev.bit_error_rate,'iui_ratio':ev.offdiag_to_desired},
          {'channel':ci,'snr_db':snr_db,'architecture':'dedicated_rf_no_bd','sum_rate':ns.sum_rate,'ber':ns.bit_error_rate,'iui_ratio':ns.offdiag_to_desired},
          {'channel':ci,'snr_db':snr_db,'architecture':'shared_rf_rzf','sum_rate':rz.sum_rate,'ber':rz.bit_error_rate,'iui_ratio':rz.offdiag_to_desired},
        ]
    print(f'channel {ci+1}/{nchan}',flush=True)
with (OUT/'architecture_rows.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
agg=[]
for snr in snrs:
 for a in ('shared_bd_svd','dedicated_rf_no_bd','shared_rf_rzf'):
  x=[r for r in rows if r['snr_db']==snr and r['architecture']==a]
  agg.append({'snr_db':snr,'architecture':a,'sum_rate_mean':float(np.mean([r['sum_rate'] for r in x])),'sum_rate_std':float(np.std([r['sum_rate'] for r in x])),'ber_mean':float(np.mean([r['ber'] for r in x])),'iui_ratio_mean':float(np.mean([r['iui_ratio'] for r in x]))})
with (OUT/'architecture_aggregate.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=agg[0].keys()); w.writeheader(); w.writerows(agg)
print(json.dumps(agg,indent=2))
