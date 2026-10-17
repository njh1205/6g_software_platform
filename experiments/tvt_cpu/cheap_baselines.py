"""Supplement: consistent proxy tolerance/accuracy and cheap-rule CPU latency.
Does not overwrite the primary benchmark's archived summary or checkpoints."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import argparse,json
from pathlib import Path
import numpy as np
import torch
from benchmark import bisect,proxy_db,timing

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--results',required=True);a=p.parse_args()
 out=Path(a.results);r=json.loads((out/'summary.json').read_text());z=np.load(a.data);te=z['test_indices'];eig=np.exp(2*z['features'][0,te,0,:32].reshape(-1,8,4));sn=z['snrs'];R=z['rate'][0,te];o=np.maximum(R[:,:,0],R[:,:,2]);y=[]
 for rr in R:
  v=rr[:,2]-rr[:,0];j=np.where((v[:-1]<0)&(v[1:]>0))[0][0];y.append(sn[j]-v[j]*(sn[j+1]-sn[j])/(v[j+1]-v[j]))
 torch.set_num_threads(1);torch.set_num_interop_threads(1);os.sched_setaffinity(0,{r['affinity_timed'][0]})
 coeff=np.array(r['ols_coefficients']);fixed=r['fixed_threshold_db']
 ols=lambda e: float(coeff[0]-coeff[1]*10*np.log10(e.mean()))
 res={'fixed_decision':timing(lambda:25.>=fixed,count=1000),'ols_including_scalar_feature':timing(lambda:ols(eig[0]),count=1000),'proxy':{}}
 for tol in [1.,.25,.1,.01]:
  preds=np.array([bisect(lambda s:proxy_db(s,e),tol=tol)['threshold_db'] for e in eig]);rr=np.where(sn[None,:]>=preds[:,None],R[:,:,2],R[:,:,0])
  res['proxy'][str(tol)]=dict(mae_coarse_reference_db=float(abs(preds-y).mean()),rmse_coarse_reference_db=float(np.sqrt(np.mean((preds-y)**2))),mean_rate=float(rr.mean()),mean_regret=float((o-rr).mean()),predictions=preds.tolist())
 (out/'cheap_baselines.json').write_text(json.dumps(res,indent=2));print({t:{k:v for k,v in x.items() if k!='predictions'} for t,x in res['proxy'].items()});print(res['ols_including_scalar_feature'])
if __name__=='__main__':main()
