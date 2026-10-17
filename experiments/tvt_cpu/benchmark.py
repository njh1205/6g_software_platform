"""Matched AI-vs-bisection benchmark. Version 2: actual project attention
class, actual Gray-QAM physical SVD/UCD-THP receiver, batch-1 and batched CPU
timings, cached RF/BD/SVD preprocessing for both methods. No fake workloads.

Current experiment is perfect CSI. A tracking-CSI threshold is not constant
along an SNR sweep of channel estimates and is deliberately not benchmarked
as if an entire future CSI trajectory were available online.
"""
from __future__ import annotations
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[k]='1'
import argparse,ast,copy,hashlib,json,math,platform,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scipy.special import ndtr
from scipy.linalg import svd
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/wcl_cpu'))
import evaluate as E

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False))
def original_class(path):
    # Execute ONLY the original model definition; avoid training-tool imports.
    tree=ast.parse(Path(path).read_text());node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='SpectralAttentionThresholdRegressor')
    space={'torch':torch,'nn':nn};exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),space)
    return space[node.name]

def feature_tokens(logs):
    logs=np.asarray(logs).reshape(-1,8,4)
    # evaluate.py features already store log singular values, not singular values.
    sig2=np.exp(2*logs)
    return np.stack([logs,logs-logs.mean(-1,keepdims=True),sig2/sig2.sum(-1,keepdims=True)],-1).reshape(-1,32,3).astype('float32')

def reference_labels(rates,snrs):
    delta=rates[:,:,2]-rates[:,:,0];out=[]
    for y in delta:
        ix=np.where((y[:-1]<0)&(y[1:]>0))[0]
        if len(ix)!=1:raise ValueError('This study requires exactly one upward crossing: '+str(ix))
        j=ix[0];out.append(snrs[j]-y[j]*(snrs[j+1]-snrs[j])/(y[j+1]-y[j]))
    return np.array(out)

class Predictor(nn.Module):
    def __init__(self,model,mu,sd,ym,ys):
        super().__init__();self.model=model
        self.register_buffer('mu',torch.tensor(mu));self.register_buffer('sd',torch.tensor(sd))
        self.register_buffer('ym',torch.tensor(ym,dtype=torch.float32));self.register_buffer('ys',torch.tensor(ys,dtype=torch.float32))
    def forward(self,x):return self.model((x-self.mu)/self.sd)*self.ys+self.ym

def train(X,y,idx,model_class,width,seed,out):
    torch.set_num_threads(4);torch.manual_seed(seed);rng=np.random.default_rng(seed)
    tr,va=idx['train'],idx['validation'];mu=X[tr].mean((0,1),keepdims=True);sd=np.maximum(X[tr].std((0,1),keepdims=True),1e-6)
    ym=float(y[tr].mean());ys=float(y[tr].std());x=torch.from_numpy((X-mu)/sd);target=torch.from_numpy(((y-ym)/ys).astype('float32'))
    model=model_class(8,4,3,width,8,.1)
    opt=torch.optim.Adam(model.parameters(),lr=.001);criterion=nn.SmoothL1Loss(beta=1./ys)
    best=float('inf');best_state=None;hist=[];t=time.perf_counter()
    # Full batch reproduces the original small-dataset setup, fixed 400 epochs.
    for ep in range(1,401):
        model.train();opt.zero_grad();loss=criterion(model(x[tr]),target[tr]);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
        model.eval()
        with torch.inference_mode():vl=float(criterion(model(x[va]),target[va]))
        if vl<best:best=vl;best_state=copy.deepcopy(model.state_dict());best_epoch=ep
        if ep%50==0:print('training width',width,'epoch',ep,'val',vl,flush=True)
        hist.append({'epoch':ep,'train':float(loss),'validation':vl})
    elapsed=time.perf_counter()-t;model.load_state_dict(best_state);model.eval()
    predictor=Predictor(model,mu,sd,ym,ys).eval()
    with torch.inference_mode():pred=predictor(torch.from_numpy(X)).numpy()
    checkpoint=dict(model_state_dict=best_state,width=width,heads=8,num_users=8,d=4,token_dim=3,
                    mu=mu,sd=sd,target_mean=ym,target_std=ys,seed=seed,train_indices=tr,validation_indices=va)
    torch.save(checkpoint,out/f'attention_{width}.pt')
    dump(out/f'train_{width}.json',hist)
    return predictor,pred,dict(width=width,parameters=sum(p.numel() for p in model.parameters()),training_s=elapsed,best_epoch=best_epoch,val_mae_db=float(abs(pred[va]-y[va]).mean()),
                              macs_linear_attention=(5*32+1)*width**2+32*3*width+2*32**2*width+32*width+width)

# Scalar root: deterministic, analytical nearest-neighbour approximation.
def proxy_db(db,eig2):
    rho=10**(db/10)/32;eta=1+3/(4*63)
    gu=np.expm1(np.log1p(rho*eig2).mean(-1))/eta
    return float(ndtr(-np.sqrt((3/63)*rho*eig2)).sum()-4*8/7*ndtr(-np.sqrt((3/63)*gu)).sum())

def bisect(f,lo=10.,hi=30.,tol=.1,cache=None):
    cache={} if cache is None else cache
    calls=0
    def get(x):
        nonlocal calls
        if x not in cache:cache[x]=float(f(x));calls+=1
        return cache[x]
    a,b=get(lo),get(hi)
    if not (a<0 and b>0):return dict(threshold_db=None,bracket_ok=False,new_calls=calls,total_cached=len(cache))
    steps=0
    while hi-lo>tol:
        mid=(lo+hi)/2
        if get(mid)>0:hi=mid
        else:lo=mid
        steps+=1
    return dict(threshold_db=(lo+hi)/2,bracket_ok=True,new_calls=calls,iterations=steps,total_cached=len(cache))

class Frontend:
    def __init__(self,h):
        self.h=np.asarray(h,complex);self.env=E.MultiUserSimulationEnvironment(8,128,4,32,4,'rayleigh')
        self.rf=self.env.build_analog_precoder(self.h);eff=self.env.build_effective_channels(self.h,self.rf)
        self.entries=[];logs=[]
        for k in range(8):
            n,w,g=self.env.build_power_whitened_bd_channel(eff,self.rf,k)
            u,s,vh=svd(g,full_matrices=False);u=u[:,:4];s=s[:4];v=vh.conj().T[:,:4]
            self.entries.append((n@w.inverse_sqrt,u,s,v));logs.append(np.log(s))
        self.logs=np.array(logs);self.eig2=np.exp(2*self.logs);self.tokens=feature_tokens(self.logs)[0]
        self.svd_chain=self.chain(1.,'svd')
    def chain(self,rho,mode):
        blocks=[];qs=[]
        for base,u,s,v in self.entries:
            if mode=='svd':p=v;q=u
            else:
                ch=self.env.digital_precoder.design_ucd_transceiver_from_svd(u_eff=u,v_eff=v,singular_values=s,snr_per_stream=rho,alpha_override=1/rho)
                p=ch.p_ucd;q=ch.w_ucd
            blocks.append(base@p);qs.append(q)
        bb=np.hstack(blocks);bb=self.env.normalize_digital_precoder(self.rf,bb)
        return bb,qs

class ReceiverGap:
    def __init__(self,front,index,samples=256,repeats=2,seed=721083):
        self.f=front;self.samples=samples;self.index=index
        self.batch=E.build_multiuser_sample_average(front.env,6,samples,repeats,seed+10000*index,'gray_standard')
        rng=np.random.default_rng(20261008+index+900000)
        self.cal=rng.integers(0,64,(8,4096,4))
        self.rates={};self.seconds={}
    def __call__(self,db):
        start=time.perf_counter();rho=10**(db/10)/32;rr={}
        for mode in ('svd','ucd'):
            bb,q=self.f.svd_chain if mode=='svd' else self.f.chain(rho,'ucd')
            rr[mode]=E.evaluate_chain(self.f.env,self.f.h,self.f.h,self.f.rf,bb,q,rho,6,self.batch,self.cal,mode=='ucd',True,1)['rate']
        self.rates[float(db)]=rr;self.seconds[float(db)]=time.perf_counter()-start
        return rr['ucd']-rr['svd']

def timing(fn,count=200,warmup=30):
    for _ in range(warmup):fn()
    ts=[]
    for _ in range(count):
        t=time.perf_counter_ns();fn();ts.append((time.perf_counter_ns()-t)/1000)
    return dict(median_us=float(np.median(ts)),mean_us=float(np.mean(ts)),p95_us=float(np.percentile(ts,95)),repeats=count)

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--pool',required=True);p.add_argument('--out',required=True);p.add_argument('--source',default=str(ROOT/'ai/train_threshold_per_config.py'));p.add_argument('--mc-count',type=int,default=24);a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    z=np.load(a.data);mi=list(z['modes']).index('perfect');sn=z['snrs'];rates=z['rate'][mi];channels=z['channels'];positions={int(c):j for j,c in enumerate(channels)}
    idx={s:np.array([positions[int(c)] for c in z[s+'_indices']]) for s in ('train','validation','test')};te=idx['test']
    X=feature_tokens(z['features'][mi,:,0,:32]);y=reference_labels(rates,sn)
    models={};prediction={};training={};cls=original_class(a.source)
    for w in [32,128]:models[w],prediction[w],training[w]=train(X,y,idx,cls,w,19,out)
    # No competing workloads; pin and single-thread all timed methods.
    affinity_before=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else []
    if affinity_before:os.sched_setaffinity(0,{affinity_before[0]})
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    eig2=np.exp(2*z['features'][mi,te,0,:32].reshape(-1,8,4))
    qpred=np.array([bisect(lambda db:proxy_db(db,e),tol=.01)['threshold_db'] for e in eig2])
    xt=torch.from_numpy(X[te]);latency={}
    with torch.inference_mode():
        for w,model in models.items():
            latency[f'attention{w}_batch1']=timing(lambda:model(xt[:1]),count=1000,warmup=100)
            latency[f'attention{w}_batch200']=timing(lambda:model(xt),count=100,warmup=20)
        for tol in [1.,.25,.1,.01]:
            latency[f'proxy_bisection_tol{tol:g}']=timing(lambda:bisect(lambda db:proxy_db(db,eig2[0]),tol=tol),count=500)
    # Fixed threshold fitted only on training rates, no per-test branch oracle.
    tau_candidates=[*sn,float('inf')]
    fixed=min(tau_candidates,key=lambda t:-np.where(sn>=t,rates[idx['train'],:,2],rates[idx['train'],:,0]).mean())
    # Simple analytical log-scale OLS comparator, train only, not called theory.
    am=np.exp(2*z['features'][mi,:,0,:32]).mean(-1)
    ax=np.column_stack([np.ones(len(am)),-10*np.log10(am)])
    coeff=np.linalg.lstsq(ax[idx['train']],y[idx['train']],rcond=None)[0];ols=ax@coeff
    scores={};policies={};picks={'fixed':np.repeat(fixed,len(te)),'ols':ols[te],'q_proxy_bisection':qpred,**{f'attention{w}':v[te] for w,v in prediction.items()}}
    oracle=np.maximum(rates[te,:,0],rates[te,:,2])
    for name,tau in picks.items():
        rr=np.where(sn[None,:]>=tau[:,None],rates[te,:,2],rates[te,:,0]);policies[name]=rr
        scores[name]=dict(mae_coarse_reference_db=float(abs(tau-y[te]).mean()),rmse_coarse_reference_db=float(np.sqrt(np.mean((tau-y[te])**2))),
                          mean_rate=float(rr.mean()),mean_regret=float((oracle-rr).mean()),predictions=tau.tolist())
    scores['always_svd']=dict(mean_rate=float(rates[te,:,0].mean()),mean_regret=float((oracle-rates[te,:,0]).mean()))
    scores['always_ucd']=dict(mean_rate=float(rates[te,:,2].mean()),mean_regret=float((oracle-rates[te,:,2]).mean()))
    H=np.load(a.pool)['channels'];front_times=[];setup_times=[];mc=[]
    for j,c in enumerate(channels[te][:a.mc_count]):
        start=time.perf_counter_ns();front=Frontend(H[int(c)]);ft=(time.perf_counter_ns()-start)/1000;front_times.append(ft)
        # Compare cached-factor construction with unmodified project pipeline.
        full=front.env.build_structured_digital_chain(front.h,front.rf,10**2/32,'ucd');bb,q=front.chain(10**2/32,'ucd')
        np.testing.assert_allclose(bb,full.f_bb,rtol=1e-9,atol=1e-9)
        t=time.perf_counter();gap=ReceiverGap(front,int(c));setup=time.perf_counter()-t;setup_times.append(setup)
        cache={};answers={}
        for tol in [1.,.25,.1,.01]:
            t=time.perf_counter();ans=bisect(gap,tol=tol,cache=cache);increment=time.perf_counter()-t
            # Nested searches reuse measured rates; standalone cost is reconstructed
            # from the ACTUAL measured query costs in the prefix, not fake FLOPs.
            visited={};dummy=bisect(lambda db:cache[db],tol=tol,cache=visited)
            ans.update(increment_s=increment,standalone_rate_calls=len(visited),standalone_s=sum(gap.seconds[x] for x in visited))
            answers[str(tol)]=ans
        # Independent 4096-symbol receiver run on first 8 channels checks whether
        # reducing numerical tolerance below MC noise buys actual accuracy.
        dense=None
        if j<8:
            g2=ReceiverGap(front,int(c),samples=1024,repeats=4,seed=941097)
            start=time.perf_counter();dense=bisect(g2,tol=.05);dense['elapsed_s']=time.perf_counter()-start
        row=dict(channel=int(c),test_position=j,frontend_us=ft,setup_s=setup,answers=answers,independent_mc4096=dense,
                 ai={f'attention{w}':float(prediction[w][te[j]]) for w in models},proxy=float(qpred[j]),
                 coarse_reference=float(y[te[j]]),query_rates={str(k):v for k,v in gap.rates.items()})
        mc.append(row);dump(out/f'mc_{j:03d}.json',row);print('MC',j+1,'/',a.mc_count,'front us',ft,'bisect',answers['0.1']['standalone_s'],flush=True)
    # Front-end timing includes RF, BD, whitening, reduced SVD AND cached SVD chain;
    # therefore it is an explicit common preprocessing cost, not free AI work.
    raw_times=front_times
    summary=dict(config=vars(a),cpu=platform.processor(),torch=torch.__version__,numpy=np.__version__,affinity_before=affinity_before,affinity_timed=sorted(os.sched_getaffinity(0)),torch_threads=1,
      hashes={'pool':sha(a.pool),'data':sha(a.data),'model_source':sha(a.source),'benchmark':sha(__file__)},
      training=training,latency=latency,frontend={'median_us':float(np.median(raw_times)),'p95_us':float(np.percentile(raw_times,95)),'channels':len(raw_times)},
      scores=scores,fixed_threshold_db=fixed,ols_coefficients=coeff.tolist(),mc=mc)
    dump(out/'summary.json',summary)
    print('COMPLETE',out,flush=True)
if __name__=='__main__':main()
