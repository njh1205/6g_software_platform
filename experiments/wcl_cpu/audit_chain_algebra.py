"""Algebra and noiseless recovery checks, no changes to the existing chains."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import argparse,json
from pathlib import Path
import numpy as np
import evaluate as E

def main():
 p=argparse.ArgumentParser();p.add_argument('--pool',required=True);p.add_argument('--out',required=True);a=p.parse_args()
 z=np.load(a.pool);idx=z['test_indices'][:16];sym,_=E.get_constellation(6,'gray_standard');rng=np.random.default_rng(117)
 out=[]
 for i in idx:
  h=z['channels'][i].astype(complex);env=E.MultiUserSimulationEnvironment(8,128,4,32,4,'rayleigh');rf=env.build_analog_precoder(h);eff=env.build_effective_channels(h,rf)
  for mode in ['svd','gmd','ucd']:
   c=env.build_structured_digital_chain(h,rf,10**2.5/32,mode);bs=env.split_user_blocks(c.f_bb)
   row=dict(channel=int(i),method=mode,power=float(np.linalg.norm(rf@c.f_bb)**2),
            worst_iui=0.,worst_tri=0.,worst_noiseless_modulo_error=0.,max_svd_gain_relerr=0.,max_gmd_gain_relerr=0.)
   for k in range(8):
    q=c.q_chains[k];b=q.conj().T@h[k]@rf@bs[k];std=np.sqrt(np.diag(q.conj().T@q).real);b=b/std[:,None]
    for j in range(8):
     if j!=k:row['worst_iui']=max(row['worst_iui'],float(np.linalg.norm(h[j]@rf@bs[k])))
    row['worst_tri']=max(row['worst_tri'],float(np.linalg.norm(np.tril(b,-1))))
    x=sym[rng.integers(0,64,(4,1024))]
    v=E.thp_transmit_from_upper(x,b,6)[1] if mode!='svd' else x
    y=b@v/np.diag(b)[:,None]
    if mode!='svd':y=E.centered_modulo_complex(y,env.qam_modulo_period(6))
    row['worst_noiseless_modulo_error']=max(row['worst_noiseless_modulo_error'],float(np.max(abs(y-x))))
    _,_,g=env.build_power_whitened_bd_channel(eff,rf,k);s2=np.linalg.svd(g,compute_uv=False)**2
    row['max_svd_gain_relerr']=max(row['max_svd_gain_relerr'],float(np.max(abs(abs(np.diag(b))**2-s2)/s2)))
    gm=np.exp(np.log(s2).mean());row['max_gmd_gain_relerr']=max(row['max_gmd_gain_relerr'],float(np.max(abs(abs(np.diag(b))**2-gm)/gm)))
   out.append(row)
 Path(a.out).write_text(json.dumps(out,indent=2))
 for m in ['svd','gmd','ucd']:
  rr=[r for r in out if r['method']==m];print(m,{k:max(r[k] for r in rr) for k in rr[0] if k not in ('method','channel')})
if __name__=='__main__':main()
