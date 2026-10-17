"""Audit saved WCL rates without altering simulations or legacy analysis.
The deployable binary policy uses UCD (or GMD), not max(test-GMD,test-UCD).
Bootstrap independent test channels, retaining all paired SNR/method values.
"""
import argparse,json
from pathlib import Path
import numpy as np

def stats(x,boot):
    x=np.asarray(x)
    return {'mean':float(x.mean()),'ci95':np.quantile(x[boot].mean(1),[.025,.975]).tolist()}

def run(data,summary,out):
    z=np.load(data);old=json.loads(Path(summary).read_text())
    positions={int(c):j for j,c in enumerate(z['channels'])}
    ids={s:np.array([positions[int(c)] for c in z[s+'_indices']]) for s in ('train','validation','test')}
    for a,b in [('train','test'),('train','validation'),('validation','test')]:
        assert not set(ids[a])&set(ids[b])
    assert np.isfinite(z['rate']).all()
    meth=list(z['methods']); sn=z['snrs'];tau=sn.tolist()+[float('inf')]
    rng=np.random.default_rng(20261008);boot=rng.integers(0,len(ids['test']),(4000,len(ids['test'])))
    result={'splits':{s:len(v) for s,v in ids.items()},'snrs':sn.tolist(),'modes':{}}
    for mi,mode in enumerate(z['modes']):
        tr=z['rate'][mi,ids['train']];te=z['rate'][mi,ids['test']]
        sv=te[:,:,meth.index('svd')];uc=te[:,:,meth.index('ucd')];gm=te[:,:,meth.index('gmd')]
        policies={}; chosen={}
        for branch in ['gmd','ucd']:
            j=meth.index(branch)
            scores=[np.where(sn>=t,tr[:,:,j],tr[:,:,0]).mean() for t in tau]
            cut=tau[int(np.argmax(scores))];chosen[branch]=cut
            policies[branch]=np.where(sn>=cut,te[:,:,j],sv)
        fixed=policies['ucd'];oracle2=np.maximum(sv,uc)
        # Evaluate the old saved learned cuts with a fixed UCD high branch.
        pred=np.array([np.inf if t is None else t for t in old['modes'][mode]['learned_thr']['tau_hat']])
        learned=np.where(sn[None,:]>=pred[:,None],uc,sv)
        p25=int(np.argmin(abs(sn-25)))
        gain=uc-sv
        r={'train_selected_thresholds':chosen,
           'ucd_minus_svd_by_snr':[stats(gain[:,j],boot) for j in range(len(sn))],
           'gmd_minus_svd_by_snr':[stats((gm-sv)[:,j],boot) for j in range(len(sn))],
           'ucd_minus_gmd_by_snr':[stats((uc-gm)[:,j],boot) for j in range(len(sn))],
           'fixed_ucd_minus_svd_mean':stats((fixed-sv).mean(1),boot),
           'learned_ucd_minus_fixed_mean':stats((learned-fixed).mean(1),boot),
           'learned_ucd_minus_fixed_by_snr':[stats((learned-fixed)[:,j],boot) for j in range(len(sn))],
           'perfect_selection_extra_over_fixed_mean':stats((oracle2-fixed).mean(1),boot),
           'fixed_mean':float(fixed.mean()),'svd_mean':float(sv.mean()),'learned_mean':float(learned.mean()),
           'old_high_branch_oracle_extra_mean':float((np.maximum(gm,uc)-uc).mean()),
           'all_rate_range':[float(te.min()),float(te.max())]}
        # Correlated near-constant CSI feature: cannot identify its coefficient within mode.
        f=z['features'][mi,ids['train'],0];x=np.column_stack([np.ones(len(f)), -10*np.log10(np.exp(2*f[:,:32]).mean(1)),10*np.log10(np.clip(f[:,-2],1e-9,1))])
        r['ols_design_rank']=int(np.linalg.matrix_rank(x));r['ols_columns']=x.shape[1]
        r['posterior_nmse_train_range']=[float(f[:,-2].min()),float(f[:,-2].max())]
        result['modes'][str(mode)]=r
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    (out/'saved_results_audit.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),constrained_layout=True)
    for mode,c in [('perfect','C0'),('tracking','C1')]:
        r=result['modes'][mode]
        for ax,key,label in [(axes[0],'ucd_minus_svd_by_snr','UCD - SVD'),(axes[1],'learned_ucd_minus_fixed_by_snr','Learned cut - fixed cut')]:
            v=r[key];ax.plot(sn,[x['mean'] for x in v],label=f'{mode}: {label}',color=c)
            ax.fill_between(sn,[x['ci95'][0] for x in v],[x['ci95'][1] for x in v],color=c,alpha=.2)
    for ax in axes:ax.axhline(0,color='k',lw=.7);ax.set_xlabel('Total SNR (dB)');ax.set_ylabel('Sum-rate difference (bit/channel use)');ax.legend(fontsize=8);ax.grid(alpha=.3)
    fig.savefig(out/'actual_incremental_gains.png',dpi=180)
    for mode,r in result['modes'].items():
        print(mode, 'fixed-svd',r['fixed_ucd_minus_svd_mean'],'learned-fixed',r['learned_ucd_minus_fixed_mean'],'upper bound additional',r['perfect_selection_extra_over_fixed_mean'],'ols rank',r['ols_design_rank'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',default='paper/wcl/data/final_results.npz');p.add_argument('--summary',default='paper/wcl/data/summary.json');p.add_argument('--out',default='experiments/wcl_cpu/audit_results');a=p.parse_args();run(a.data,a.summary,a.out)
