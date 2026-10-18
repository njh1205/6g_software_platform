from __future__ import annotations
import csv, json, sys
from pathlib import Path
import numpy as np
ROOT=Path('/data/packages/ati_iter3/ning_mix_review'); CLASSICAL=ROOT/'classical'; sys.path.insert(0,str(CLASSICAL))
from multiuser_simulation_environment import MultiUserSimulationEnvironment
OUT=ROOT/'results_rayleigh'/'highsnr_normalized'; OUT.mkdir(parents=True,exist_ok=True)
seed=20261009; np.random.seed(seed)
K,Nt,Nr,Nrf,d=8,128,4,32,4; nchan=200
snrs=[20,30,40,50]
env=MultiUserSimulationEnvironment(K,Nt,Nr,Nrf,d,'rayleigh')
rows=[]
for ci in range(nchan):
 h=env.generate_user_channels(); f=env.build_analog_precoder(h); eff=env.build_effective_channels(h,f)
 random_f=np.exp(1j*np.random.default_rng(seed+ci).uniform(-np.pi,np.pi,(Nt,Nrf)))/np.sqrt(Nt)
 for rf_name,fr in [('heuristic',f),('random',random_f)]:
  effr=env.build_effective_channels(h,fr)
  chidata=[]
  for u in range(K):
   n=env.build_bd_digital_basis(effr,u)
   pw=env.build_physical_power_whitening(fr,n)
   g=effr[u]@n@pw.inverse_sqrt
   uu,sv,vh=np.linalg.svd(g,full_matrices=False); sv=sv[:d]; v=vh.conj().T[:,:d]; uu=uu[:,:d]
   sv2=sv**2; geo=float(np.exp(np.mean(np.log(np.maximum(sv2,1e-15))))); min_svd=float(np.min(sv2)); chi=float(np.log(np.mean(sv2)/geo)); ccond=float(np.linalg.cond(pw.c_matrix))
   gmd=env.digital_precoder.design_gmd_transceiver_from_svd(uu,v,sv)
   b_gmd=gmd.q_gmd.conj().T@g@gmd.p_gmd
   gmd_min=float(np.min(np.abs(np.diag(b_gmd))**2)); gmd_geo=float(np.exp(np.mean(np.log(np.maximum(np.abs(np.diag(b_gmd))**2,1e-15)))))
   for snr_db in snrs:
    rho=10**(snr_db/10)/env.total_streams
    ucd=env.digital_precoder.design_ucd_transceiver_from_svd(uu,v,sv,rho,alpha_override=1.0/max(rho,1e-12))
    b_ucd=ucd.w_ucd.conj().T@g@ucd.p_ucd
    noise_cov=ucd.w_ucd.conj().T@ucd.w_ucd
    norm_diag=np.abs(np.diag(b_ucd))**2/np.maximum(np.real(np.diag(noise_cov)),1e-15)
    diag=np.abs(np.diag(b_ucd))**2
    rows.append({'channel':ci,'rf':rf_name,'user':u,'snr_db':snr_db,'bd_nullity':n.shape[1],'sigma_geo_sq':geo,'svd_min_sq':min_svd,'gmd_min_sq':gmd_min,'gmd_geo_diag_sq':gmd_geo,'ucd_min_data_sq':float(np.min(diag)),'ucd_geo_data_sq':float(np.exp(np.mean(np.log(np.maximum(diag,1e-15))))),'ucd_min_noise_norm_sq':float(np.min(norm_diag)),'ucd_geo_noise_norm_sq':float(np.exp(np.mean(np.log(np.maximum(norm_diag,1e-15))))),'ucd_tri_res':float(np.linalg.norm(np.tril(b_ucd,-1),'fro')/max(np.linalg.norm(b_ucd,'fro'),1e-15)),'chi':chi,'c_cond':ccond})
 print(f'channel {ci+1}/{nchan}',flush=True)
with (OUT/'k8_highsnr_diagnostic_rows.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
agg=[]
for rf in ('heuristic','random'):
 for snr in snrs:
  x=[r for r in rows if r['rf']==rf and r['snr_db']==snr]
  def m(k): return float(np.mean([r[k] for r in x]))
  agg.append({'rf':rf,'snr_db':snr,'nullity_mean':m('bd_nullity'),'sigma_geo_sq_mean':m('sigma_geo_sq'),'svd_min_sq_mean':m('svd_min_sq'),'gmd_min_sq_mean':m('gmd_min_sq'),'ucd_min_data_sq_mean':m('ucd_min_data_sq'),'ucd_min_noise_norm_sq_mean':m('ucd_min_noise_norm_sq'),'ucd_geo_noise_norm_sq_mean':m('ucd_geo_noise_norm_sq'),'ucd_tri_res_mean':m('ucd_tri_res'),'chi_mean':m('chi'),'c_cond_median':float(np.median([r['c_cond'] for r in x]))})
with (OUT/'k8_highsnr_diagnostic_aggregate.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=agg[0].keys());w.writeheader();w.writerows(agg)
print(json.dumps(agg,indent=2))
