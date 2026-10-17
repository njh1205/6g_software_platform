"""Sionna CPU temporal-correlation pilot, NOT rate/BLER/AI validation.
Same array geometry as existing pool; one trajectory per call (not independently
seeded snapshots). Input speed in km/h converted explicitly to Sionna m/s.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1';os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
os.environ['OMP_NUM_THREADS']='2'
import argparse,json,time
from pathlib import Path
import numpy as np
import tensorflow as tf
from sionna.phy import config
from sionna.phy.channel import cir_to_ofdm_channel
from sionna.phy.channel.tr38901 import CDL,AntennaArray

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
 tf.config.set_visible_devices([],'GPU');tf.config.threading.set_intra_op_parallelism_threads(2);tf.config.threading.set_inter_op_parallelism_threads(1)
 fc=3.5e9;fs=10000.;nt=51;lags=np.array([0,1,5,10,34,50]);rows=[]
 def arr(n):
  r=int(np.sqrt(n))
  while n%r:r-=1
  return AntennaArray(num_rows=r,num_cols=n//r,polarization='single',polarization_type='V',antenna_pattern='omni',carrier_frequency=fc,precision='single')
 for seed in range(4):
  for kmh in [0.,30.,120.,300.]:
   config.seed=822731+seed
   m=CDL('A',30e-9,fc,arr(128),arr(4),'uplink',min_speed=kmh/3.6,max_speed=kmh/3.6,precision='single')
   paths,tau=m(batch_size=8,num_time_steps=nt,sampling_frequency=fs)
   h=cir_to_ofdm_channel(tf.zeros([1],tf.float32),paths,tau,normalize=False)[:,0,:,0,:,:,0].numpy()
   # normalized squared inner product of entire spatial channel matrices
   x=h.reshape(8,-1,nt);x0=x[:,:,0];power=(abs(x0)**2).sum(1)
   c=abs(np.einsum('bi,bit->bt',x0.conj(),x[:,:,lags]))**2/(power[:,None]*(abs(x[:,:,lags])**2).sum(1))
   assert np.isfinite(c).all()
   rows.append(dict(seed=seed,speed_kmh=kmh,correlation_squared=c.tolist()))
   print('done',seed,kmh,flush=True)
 summary=[]
 for kmh in [0.,30.,120.,300.]:
  x=np.concatenate([np.array(r['correlation_squared']) for r in rows if r['speed_kmh']==kmh])
  summary.append(dict(speed_kmh=kmh,links=len(x),mean=x.mean(0).tolist(),median=np.median(x,0).tolist()))
 out=dict(status='complete',carrier_hz=fc,sampling_frequency_hz=fs,num_time_steps=nt,lag_ms=(1000*lags/fs).tolist(),
     purpose='Temporal-correlation pilot only; no precoding rate, threshold robustness or coded performance evaluated.',
     arrays='Nt=128 (8x16), Nr=4 (2x2), same uplink adapter convention as existing pool',
     speed_units='km/h divided by 3.6 to m/s',summary=summary,rows=rows)
 Path(a.out).write_text(json.dumps(out,indent=2));print('COMPLETE',flush=True)
if __name__=='__main__':main()
