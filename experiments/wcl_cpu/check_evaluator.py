"""Check optimized metrics against existing reference loops before any batch."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from evaluate import *
from bicm_metrics import estimate_bicm_gmi_parallel_from_received,estimate_bicm_gmi_thp_from_received
np.random.seed(231)
env=MultiUserSimulationEnvironment(2,16,4,8,4,'rayleigh');h=env.generate_user_channels();rf=env.build_analog_precoder(h);rho=3.
b=build_multiuser_sample_average(env,6,128,2,323,'gray_standard');cal=np.random.default_rng(777).integers(0,64,(2,100,4))
checks=[]
for st in ['svd','gmd','ucd']:
 c=env.build_structured_digital_chain(h,rf,rho,st)
 ref=env.evaluate_precoder_designed_chain_average(h,h,rf,c.f_bb,c.q_chains,rho,6,b,'parallel' if st=='svd' else 'thp','gray_standard')
 fast=evaluate_chain(env,h,h,rf,c.f_bb,c.q_chains,rho,6,b,cal,st!='svd',False)
 np.testing.assert_allclose(ref.sum_rate,fast['rate'],atol=1e-9)
 np.testing.assert_allclose(ref.bit_error_rate,fast['ber'],atol=1e-12)
 checks.append(dict(mode=st,reference=ref.sum_rate,optimized=fast['rate'],abs_error=abs(ref.sum_rate-fast['rate'])))
# Consistency of row-major LMMSE with original F-order vectorization.
from channel_estimation_mmse import prepare_full_covariance_mmse_pilot,estimate_user_channels_with_prepared_mmse_pilots
rng=np.random.default_rng(789);prior=(rng.standard_normal((500,2,4))+1j*rng.standard_normal((500,2,4)))/np.sqrt(2)
f=prior.transpose(0,2,1).reshape(500,-1);m=f.mean(0);x=f-m;cf=x.T@x.conj()/len(x)
prep=prepare_full_covariance_mmse_pilot(cf,m,2,4,4,15.)
truth=prior[:3];ref=estimate_user_channels_with_prepared_mmse_pilots(truth,prep,55)
f=prior.reshape(500,-1);m=f.mean(0);x=f-m;c=x.T@x.conj()/len(x);eig,v=np.linalg.eigh(c)
obs=ref.pilot_observations.reshape(3,-1);nv=10**(-15/10)
est=(m+(((obs-m)@v.conj())*(eig/(eig+nv)))@v.T).reshape(3,2,4)
np.testing.assert_allclose(est,ref.estimated_channels,atol=1e-10)
checks.append({'lmmse_max_error':float(np.max(abs(est-ref.estimated_channels)))})
print(json.dumps(checks,indent=2))
