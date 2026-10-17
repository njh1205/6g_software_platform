"""Paired CDL-A evaluation. Only demapper loops are vectorized; core RF/BD/
SVD/GMD/UCD construction and data-domain THP approximation remain unchanged.
"""
from __future__ import annotations
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import argparse,csv,hashlib,json,sys,time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy.special import logsumexp
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'classical'));sys.path.insert(0,str(ROOT/'experiments/xeon_review'))
from multiuser_simulation_environment import MultiUserSimulationEnvironment
from bicm_metrics import get_constellation, enumerate_thp_symbol_replicas
from thp_precoding import thp_transmit_from_upper,centered_modulo_complex
from run_receiver_audit import physical_rzf,linear_lmmse_rate
from sic_sample_average import build_multiuser_sample_average

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def jsave(p,v):
 p=Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2,allow_nan=False));t.replace(p)

def bit_metric(indices,obs,gain,rho,bits,thp=False,radius=1):
 symbols,labels=get_constellation(bits,'gray_standard')
 if thp:
  cand,lab=enumerate_thp_symbol_replicas(bits,radius,'gray_standard')
  y=obs*np.sqrt(rho)*gain[None,:]
 else:cand,lab=symbols,labels;y=obs
 loss=np.zeros(indices.shape,dtype=float);errors=0
 for a in range(0,len(indices),128):
  sl=slice(a,min(a+128,len(indices)))
  dist=np.abs(y[sl,:,None]-np.sqrt(rho)*gain[None,:,None]*cand[None,None,:])**2
  txbits=labels[indices[sl]].astype(float)
  for b in range(bits):
   llr=logsumexp(-dist[:,:,lab[:,b]==1],axis=-1)-logsumexp(-dist[:,:,lab[:,b]==0],axis=-1)
   loss[sl]+=np.logaddexp(0,-(2*txbits[:,:,b]-1)*llr)/np.log(2)
  hard=lab[np.argmin(dist,axis=-1)]
  errors+=np.count_nonzero(hard!=txbits)
 return max(0.,indices.shape[1]*bits-float(np.mean(loss.sum(axis=1)))),errors/(indices.size*bits)

def tx_symbols(symbols,indices,data,thp,bits):
 x=symbols[indices].T
 return thp_transmit_from_upper(x,data,bits)[1].T if thp else x.T

def evaluate_chain(env,h,design,rf,bb,q,rho,bits,batches,cal_indices,thp,power_correct=True,radius=1):
 symbols,_=get_constellation(bits,'gray_standard');blocks=env.split_user_blocks(bb)
 # Independent payload calibration. Per-user mean-waveform budget=d.
 per_p=[]
 for k,b in enumerate(blocks):
  data=q[k].conj().T@design[k]@rf@b
  x=tx_symbols(symbols,cal_indices[k],data,thp,bits)
  # Quadratic form avoids allocating Nt-by-large-calibration arrays.
  gram=(rf@b).conj().T@(rf@b)
  per_p.append(float(np.mean(np.sum(np.conj(x)*(x@gram.T),axis=1).real)))
 if power_correct:
  bb=np.hstack([b*np.sqrt(env.digital_power_constraint/env.num_users/per_p[k]) for k,b in enumerate(blocks)])
  blocks=env.split_user_blocks(bb)
 true_eff=[hk@rf for hk in h];des_eff=[hk@rf for hk in design]
 norm_design=[];prop=[];chols=[];diags=[];tri=[];min_gain=[]
 leakage=np.array([[np.linalg.norm(g@b,'fro')**2 for b in blocks] for g in true_eff])
 for k,w in enumerate(q):
  cov=w.conj().T@w;cov=(cov+cov.conj().T)/2
  std=np.sqrt(np.maximum(np.real(np.diag(cov)),1e-12))
  chols.append(np.linalg.cholesky(cov+1e-12*np.eye(env.num_streams_per_user))/std[:,None])
  data=w.conj().T@des_eff[k]@blocks[k]
  norm_design.append(data/std[:,None]);diags.append(np.diag(data)/std)
  prop.append([(w.conj().T@g@b)/std[:,None] for b in blocks for g in [true_eff[k]]])
  tri.append(float(np.linalg.norm(np.tril(data,-1))/max(np.linalg.norm(data),1e-15)))
  min_gain.append(float(np.min(np.abs(np.diag(data)/std)**2)))
 rates=[];bers=[];user_rates=[]
 for group in batches.batches:
  x=[tx_symbols(symbols,group[k].symbol_indices,norm_design[k],thp,bits) for k in range(env.num_users)]
  ur=[];ub=[]
  for k,batch in enumerate(group):
   y=batch.noise@chols[k].T
   for j in range(env.num_users):y+=np.sqrt(rho)*x[j]@prop[k][j].T
   if thp:y=centered_modulo_complex(y/(np.sqrt(rho)*diags[k][None,:]),env.qam_modulo_period(bits))
   r,ber=bit_metric(batch.symbol_indices,y,diags[k],rho,bits,thp,radius)
   ur.append(r);ub.append(ber)
  rates.append(sum(ur));bers.append(np.mean(ub));user_rates.append(ur)
 desired=np.trace(leakage)
 return dict(rate=float(np.mean(rates)),ber=float(np.mean(bers)),repeats=rates,user_rates=np.mean(user_rates,axis=0).tolist(),
             raw_waveform_ratio=float(np.sum(per_p)/env.digital_power_constraint),
             iui_ratio=float(max(0.,leakage.sum()-desired)/max(desired,1e-15)),tri_res=float(np.mean(tri)),min_gain=float(np.min(min_gain)))

def features(env,design,rf,posterior_nmse,mode):
 eff=env.build_effective_channels(design,rf);logs=[];conditions=[]
 for k in range(env.num_users):
  n,w,g=env.build_power_whitened_bd_channel(eff,rf,k)
  logs.append(np.log(np.maximum(np.linalg.svd(g,compute_uv=False)[:env.num_streams_per_user],1e-12)))
  conditions.append(np.linalg.cond(w.c_matrix))
 logs=np.array(logs);logs=logs[np.argsort(np.mean(logs,axis=1))]
 return np.r_[logs.ravel(),np.log1p(conditions).mean(),np.log1p(conditions).std(),posterior_nmse,float(mode!='perfect')]

_CFG=None;_H=None;_EIG=None;_V=None;_MEAN=None;_PRIOR_TRACE=None

def init_worker(cfg):
 global _CFG,_H,_EIG,_V,_MEAN,_PRIOR_TRACE
 _CFG=cfg;z=np.load(cfg['pool']);_H=z['channels']
 prior=z['prior_channels'].reshape(len(z['prior_channels']),-1, order='F')
 _MEAN=prior.mean(axis=0);x=prior-_MEAN
 cov=x.T@x.conj()/len(x);cov=(cov+cov.conj().T)/2
 cov+=cfg['loading']*np.trace(cov).real/cov.shape[0]*np.eye(cov.shape[0])
 _EIG,_V=np.linalg.eigh(cov);_EIG=np.maximum(_EIG,0);_PRIOR_TRACE=float(_EIG.sum())

def job(i):
 cfg=_CFG;h=np.asarray(_H[i],complex);k,nr,nt=h.shape;d=cfg['d']
 env=MultiUserSimulationEnvironment(k,nt,nr,cfg['nrf'],d,'rayleigh');snrs=cfg['snrs']
 batches=build_multiuser_sample_average(env,cfg['bits'],cfg['samples'],cfg['repeats'],cfg['eval_seed']+10000*i,'gray_standard')
 rng=np.random.default_rng(cfg['seed']+i+900000)
 cal=rng.integers(0,2**cfg['bits'],(k,cfg['cal_samples'],d))
 pn=(rng.standard_normal(h.shape)+1j*rng.standard_normal(h.shape))/np.sqrt(2)
 bymode={}
 for mode in cfg['modes']:
  rows=[];fixed=None
  for snr in snrs:
   rho=10**(snr/10)/env.total_streams
   psnr=cfg['pilot_snr'] if mode=='fixed' else snr
   if mode=='perfect':des=h;pnmse=0.
   else:
    nv=10**(-psnr/10)
    obs=(h+np.sqrt(nv)*pn).reshape(k,-1,order='F')
    shrink=_EIG/(_EIG+nv)
    est=_MEAN[None,:]+(((obs-_MEAN)@_V.conj())*shrink[None,:])@_V.T
    des=est.reshape(h.shape,order='F')
    pnmse=float(np.sum(_EIG*nv/(_EIG+nv))/_PRIOR_TRACE)
   if mode!='tracking' and fixed is not None:rf,feat=fixed
   else:
    rf=env.build_analog_precoder(des);feat=features(env,des,rf,pnmse,mode)
    if mode!='tracking':fixed=(rf,feat)
   methods={}
   for st in ['svd','gmd','ucd']:
    ch=env.build_structured_digital_chain(des,rf,rho,st)
    methods[st]=evaluate_chain(env,h,des,rf,ch.f_bb,ch.q_chains,rho,cfg['bits'],batches,cal,st!='svd',cfg['power_correct'],cfg['radius'])
   # A fair estimated-channel RZF receiver for all CSI modes, variance-aware.
   bb=physical_rzf(env,des,rf,rho)
   methods['rzf']=evaluate_linear_mismatch(env,h,des,rf,bb,rho,cfg['bits'],batches)
   nmse=float(np.sum(abs(des-h)**2)/np.sum(abs(h)**2))
   rows.append({'snr_db':snr,'features':feat.tolist(),'nmse':nmse,'posterior_nmse_proxy':pnmse,'methods':methods})
  bymode[mode]=rows
 result={'channel':i,'modes':bymode}
 jsave(Path(cfg['out'])/'channels'/('%05d.json'%i),result)
 return i

def evaluate_linear_mismatch(env,h,des,rf,bb,rho,bits,batches):
 symbols,labels=get_constellation(bits,'gray_standard');blocks=env.split_user_blocks(bb);ops=[]
 for k in range(env.num_users):
  g=des[k]@rf@bb;gd=g[:,k*env.num_streams_per_user:(k+1)*env.num_streams_per_user]
  w=np.linalg.solve(np.eye(env.num_rx_antennas)+rho*g@g.conj().T,gd)
  cov=w.conj().T@w;chol=np.linalg.cholesky(cov+1e-15*np.eye(env.num_streams_per_user))
  b=w.conj().T@g;gain=b[np.arange(env.num_streams_per_user),k*env.num_streams_per_user+np.arange(env.num_streams_per_user)]
  var=np.diag(cov).real+rho*np.maximum(0,(abs(b)**2).sum(axis=1)-abs(gain)**2)
  ops.append((w,chol,gain,var))
 rr=[];bbits=[]
 for group in batches.batches:
  x=np.hstack([symbols[b.symbol_indices] for b in group]);rs=[];bs=[]
  for k,batch in enumerate(group):
   w,ch,gain,var=ops[k];y=np.sqrt(rho)*x@(w.conj().T@h[k]@rf@bb).T+batch.noise@ch.T
   r,ber=bit_metric(batch.symbol_indices,y/np.sqrt(var)[None,:],gain/np.sqrt(var),rho,bits)
   rs.append(r);bs.append(ber)
  rr.append(sum(rs));bbits.append(np.mean(bs))
 return {'rate':float(np.mean(rr)),'ber':float(np.mean(bbits)),'repeats':rr}

def main():
 p=argparse.ArgumentParser();p.add_argument('--pool',required=True);p.add_argument('--out',required=True);p.add_argument('--count',type=int,default=1000);p.add_argument('--indices',default='all');p.add_argument('--workers',type=int,default=16);p.add_argument('--samples',type=int,default=256);p.add_argument('--repeats',type=int,default=2);p.add_argument('--cal-samples',type=int,default=4096);p.add_argument('--snrs',default='5,7.5,10,12.5,15,17.5,20,22.5,25,27.5,30,32.5,35');p.add_argument('--modes',default='perfect,fixed,tracking');p.add_argument('--pilot-snr',type=float,default=20);p.add_argument('--d',type=int,default=4);p.add_argument('--nrf',type=int,default=32);p.add_argument('--bits',type=int,default=6);p.add_argument('--loading',type=float,default=1e-6);p.add_argument('--seed',type=int,default=20261008);p.add_argument('--eval-seed',type=int,default=721083);p.add_argument('--radius',type=int,default=1);p.add_argument('--nominal-power',action='store_true');p.add_argument('--resume',action='store_true')
 a=p.parse_args();cfg=vars(a).copy();cfg.update(snrs=[float(x) for x in a.snrs.split(',')],modes=a.modes.split(','),power_correct=not a.nominal_power,pool=str(Path(a.pool).resolve()),out=str(Path(a.out).resolve()))
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True);(out/'channels').mkdir(exist_ok=True)
 manifest=out/'manifest.json'
 if manifest.exists() and not a.resume:raise FileExistsError('Use a new output directory or --resume')
 if a.indices=='all':idx=list(range(a.count))
 else:idx=np.load(a.pool)[a.indices+'_indices'].tolist()[:a.count]
 cfg['indices_run']=idx;cfg['pool_hash']=sha(a.pool)
 if manifest.exists():
  old=json.loads(manifest.read_text())['config']
  for key in ['pool_hash','samples','repeats','cal_samples','snrs','modes','power_correct','seed','eval_seed','radius','d','nrf','bits','pilot_snr','loading','indices_run']:
   if old[key]!=cfg[key]:raise ValueError('Resume mismatch '+key)
 code={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),*sorted((ROOT/'classical').glob('*.py'))]}
 info={'config':cfg,'code_sha256':code,'status':'running','semantics':'Gaussian moment-matched LMMSE for CDL-A. Identity pilots. Estimated design/receiver, true propagation. All methods paired. Independent waveform calibration.'}
 jsave(manifest,info);start=time.time()
 todo=[i for i in idx if not(out/'channels'/('%05d.json'%i)).exists()]
 with ProcessPoolExecutor(max_workers=a.workers,initializer=init_worker,initargs=(cfg,)) as pool:
  fs=[pool.submit(job,i) for i in todo]
  for no,f in enumerate(as_completed(fs),1):print('done',no,'/',len(todo),'channel',f.result(),'seconds',round(time.time()-start,1),flush=True)
 info.update(status='complete',elapsed_seconds=time.time()-start);jsave(manifest,info);print('COMPLETE',a.out,flush=True)
if __name__=='__main__':main()
