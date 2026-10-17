"""Read-only audit of the existing transmitter/receiver: fit a scalar LLR
multiplier on 1024 calibration payloads and evaluate on 1024 disjoint payloads.
No true-channel-derived receiver, no change to RF/BD/GMD/UCD construction.
Original unscaled metric is computed on exactly the same held-out symbols.
"""
from __future__ import annotations
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
import argparse, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize_scalar
import evaluate as E
_AUDIT=[]

def bit_metric(indices,obs,gain,rho,bits,thp=False,radius=1):
    sym,labels=E.get_constellation(bits,'gray_standard')
    cand,lab=E.enumerate_thp_symbol_replicas(bits,radius,'gray_standard') if thp else (sym,labels)
    y=obs*np.sqrt(rho)*gain[None,:] if thp else obs
    margins=np.empty((*indices.shape,bits)); errors=0
    for a in range(0,len(indices),128):
        sl=slice(a,min(a+128,len(indices)))
        dist=abs(y[sl,:,None]-np.sqrt(rho)*gain[None,:,None]*cand[None,None,:])**2
        tx=labels[indices[sl]].astype(float)
        for b in range(bits):
            llr=logsumexp(-dist[:,:,lab[:,b]==1],axis=-1)-logsumexp(-dist[:,:,lab[:,b]==0],axis=-1)
            margins[sl,:,b]=(2*tx[:,:,b]-1)*llr
        errors+=np.count_nonzero(lab[np.argmin(dist,axis=-1)]!=tx)
    assert np.isfinite(margins).all()
    n=len(indices)//2; cal=margins[:n]; test=margins[n:]
    def loss(s,m):return float(np.logaddexp(0,-s*m).sum(axis=(1,2)).mean()/np.log(2))
    fit=minimize_scalar(lambda t:loss(np.exp(t),cal),bounds=(-10,np.log(2)),method='bounded')
    options=[0.,1.,float(np.exp(fit.x))]; scale=min(options,key=lambda s:loss(s,cal))
    cap=indices.shape[1]*bits
    raw=cap-loss(1.,test); scaled=cap-loss(scale,test)
    _AUDIT.append(dict(scale=scale,heldout_original=max(0.,raw),heldout_calibrated=max(0.,scaled),
                       heldout_original_unclipped=raw,heldout_calibrated_unclipped=scaled))
    return max(0.,cap-loss(1.,margins)),errors/(indices.size*bits)

def init(cfg):
    E.init_worker(cfg)
    E.bit_metric=bit_metric

def job(i):
    global _AUDIT
    _AUDIT=[]
    E.job(i)
    cfg=E._CFG; k=E._H.shape[1]
    cur=0; out=[]
    for mode in cfg['modes']:
        for snr in cfg['snrs']:
            for meth in ('svd','gmd','ucd','rzf'):
                entries=_AUDIT[cur:cur+k];cur+=k
                out.append(dict(mode=mode,snr_db=snr,method=meth,
                                scale_mean=float(np.mean([x['scale'] for x in entries])),
                                scales=[x['scale'] for x in entries],
                                original=sum(x['heldout_original'] for x in entries),
                                calibrated=sum(x['heldout_calibrated'] for x in entries)))
    assert cur==len(_AUDIT)
    E.jsave(Path(cfg['out'])/'scale_audit'/f'{i:05d}.json',dict(channel=i,rows=out))
    return i

def main():
    p=argparse.ArgumentParser();p.add_argument('--pool',required=True);p.add_argument('--out',required=True)
    p.add_argument('--count',type=int,default=16);p.add_argument('--workers',type=int,default=8)
    a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    (out/'channels').mkdir();(out/'scale_audit').mkdir()
    cfg=dict(pool=str(Path(a.pool).resolve()),out=str(out.resolve()),d=4,nrf=32,bits=6,
             samples=2048,repeats=1,cal_samples=4096,eval_seed=961087,seed=20261008,
             loading=1e-6,pilot_snr=20.,snrs=[20.,25.,30.,35.],modes=['perfect','fixed','tracking'],
             power_correct=True,radius=1)
    idx=np.load(a.pool)['test_indices'][:a.count].tolist()
    E.jsave(out/'manifest.json',dict(config=cfg,indices=idx,status='running',script_sha=E.sha(__file__)))
    start=time.time()
    with ProcessPoolExecutor(max_workers=a.workers,initializer=init,initargs=(cfg,)) as pool:
        for f in as_completed([pool.submit(job,i) for i in idx]):print(f.result(),time.time()-start,flush=True)
    rows=[json.loads(f.read_text()) for f in sorted((out/'scale_audit').glob('*.json'))]
    summary=[]
    for mode in cfg['modes']:
        for snr in cfg['snrs']:
            r={}
            for meth in ('svd','gmd','ucd','rzf'):
                v=[x for d in rows for x in d['rows'] if x['mode']==mode and x['snr_db']==snr and x['method']==meth]
                r[meth]={key:float(np.mean([x[key] for x in v])) for key in ['original','calibrated','scale_mean']}
            summary.append(dict(mode=mode,snr=snr,methods=r))
    E.jsave(out/'summary.json',dict(channels=len(rows),calibration_samples=1024,heldout_samples=1024,rows=summary))
    E.jsave(out/'manifest.json',dict(config=cfg,indices=idx,status='complete',script_sha=E.sha(__file__),elapsed=time.time()-start))
    print('COMPLETE',flush=True)
if __name__=='__main__':main()
