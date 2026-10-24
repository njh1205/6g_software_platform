"""Generate reproducible Sionna 1.1.0 CPU CDL-A pools without altering the
repository's PyTorch/Sionna-2.x adapter. Match its flat, normalized, zero-Doppler
and uplink-array convention exactly, but do NOT claim bitwise RNG equivalence
across Sionna versions. No reuse of old simulated channels.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ['TF_CPP_MIN_LOG_LEVEL']='2'
os.environ['OMP_NUM_THREADS']='4'
import argparse, json, hashlib, time, platform
from pathlib import Path
import numpy as np
import tensorflow as tf
import sionna
from sionna.phy import config
from sionna.phy.channel import cir_to_ofdm_channel
from sionna.phy.channel.tr38901 import CDL, AntennaArray

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--count',type=int,default=1000);p.add_argument('--prior-links',type=int,default=2048);p.add_argument('--seed',type=int,default=20261008);p.add_argument('--nt',type=int,default=128);p.add_argument('--nr',type=int,default=4);p.add_argument('--k',type=int,default=8);p.add_argument('--model',type=str,default='A')
 a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 if (out/'pool.npz').exists(): raise FileExistsError('Refusing to replace existing pool')
 tf.config.set_visible_devices([], 'GPU');tf.config.threading.set_intra_op_parallelism_threads(4);tf.config.threading.set_inter_op_parallelism_threads(1)
 fc=3.5e9
 def array(n):
  rows=int(np.sqrt(n))
  while n%rows:rows-=1
  return AntennaArray(num_rows=rows,num_cols=n//rows,polarization='single',polarization_type='V',antenna_pattern='omni',carrier_frequency=fc,precision='single')
 # This matches cdl_a_channel.py (large array assigned to UT, uplink).
 model=CDL(a.model.upper(),30e-9,fc,array(a.nt),array(a.nr),'uplink',min_speed=0.,max_speed=0.,precision='single')
 def group(seed,size):
  config.seed=int(seed)
  with tf.device('/CPU:0'):
   paths,delays=model(batch_size=size,num_time_steps=1,sampling_frequency=30.72e6)
   h=cir_to_ofdm_channel(tf.zeros([1],tf.float32),paths,delays,normalize=True)
   result=h[:,0,:,0,:,0,0].numpy()
  assert result.shape==(size,a.nr,a.nt)
  assert np.all(np.isfinite(result))
  np.testing.assert_allclose(np.mean(abs(result)**2,axis=(1,2)),1.,rtol=1e-5,atol=1e-5)
  return result
 start=time.time()
 channels=[]
 for i in range(a.count):
  channels.append(group(a.seed+1000003*i,a.k))
  if i%25==0:print('channel',i+1,'/',a.count,'seconds',round(time.time()-start,1),flush=True)
 h=np.stack(channels)
 priors=[]
 for i in range(0,a.prior_links,8):
  priors.append(group(a.seed+1000000000+i,min(8,a.prior_links-i)))
 prior=np.concatenate(priors)
 # Deterministic, disjoint group-level train/validation/test split.
 perm=np.random.default_rng(a.seed+91).permutation(a.count)
 tr=int(.6*a.count);va=int(.8*a.count)
 np.savez_compressed(out/'pool.npz',channels=h,prior_channels=prior,train_indices=perm[:tr],validation_indices=perm[tr:va],test_indices=perm[va:],channel_type=('cdl-'+a.model.lower()),seed=a.seed)
 info=vars(a)|{'status':'complete','sionna':sionna.__version__,'tensorflow':tf.__version__,'numpy':np.__version__,'host':platform.node(),'elapsed_seconds':time.time()-start,'carrier_hz':fc,'delay_spread_s':30e-9,'sampling_frequency_hz':30.72e6,'direction':'uplink','convention_note':'Repository array convention: UT=Nt, BS=Nr. Flat zero-frequency normalized snapshots; not a calibrated vehicular downlink deployment.','normalization':'cir_to_ofdm_channel normalize=True, one zero-frequency bin','pool_sha256':hashlib.sha256((out/'pool.npz').read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'gpu_devices':str(tf.config.get_visible_devices('GPU'))}
 (out/'generation.json').write_text(json.dumps(info,indent=2));print('DONE',json.dumps(info),flush=True)
if __name__=='__main__':main()
