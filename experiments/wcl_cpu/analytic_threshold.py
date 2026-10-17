"""Unfitted nearest-neighbour threshold for square Gray QAM, perfect CSI.

Prediction uses only reduced-channel eigenvalues and constellation parameters.
No GMI curves, crossing labels, train/validation rates or fitted coefficients
are passed to predict_db. Saved rates are consulted AFTER all predictions to
measure interpolation-based error; no constants are selected using those errors.

Approximation: matched high-SNR BICM deficit is proportional to the number of
nearest opposite-bit neighbours times Q(sqrt(delta^2 * gamma / 2)). Modulo
Gray PAM adds an endpoint neighbour: L/(L-1), L=sqrt(M). THP output power is
approximated by a uniform modulo output on d-1 streams and unit-power terminal
stream: eta = 1 + (d-1)/(d*(M-1)). UCD uses ideal MMSE-feedback scalar SINR,
not the exact correlated/nontriangular data-domain receiver.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr


def gap_proxy(total_snr_db, eig2, branch, bits=6):
    k,d=eig2.shape
    rho=10**(total_snr_db/10)/(k*d)
    M=2**bits;L=np.sqrt(M);delta2=6/(M-1)
    eta=1+(d-1)/(d*(M-1))
    if branch=='gmd':
        gamma=rho*np.exp(np.log(eig2).mean(axis=1))/eta
    elif branch=='ucd':
        gamma=np.expm1(np.log1p(rho*eig2).mean(axis=1))/eta
    else:raise ValueError(branch)
    svd_deficit=ndtr(-np.sqrt(delta2*rho*eig2/2)).sum()
    thp_deficit=d*L/(L-1)*ndtr(-np.sqrt(delta2*gamma/2)).sum()
    return float(svd_deficit-thp_deficit) # positive favours THP


def predict_db(eig2,branch,bits=6):
    # Bracket only; this is evaluating the formula, not a payload/SNR simulation.
    grid=np.linspace(-10,45,111)
    v=np.array([gap_proxy(x,eig2,branch,bits) for x in grid])
    changes=np.where((v[:-1]<0)&(v[1:]>0))[0]
    if not len(changes):return None
    j=changes[0]
    return float(brentq(lambda x:gap_proxy(x,eig2,branch,bits),grid[j],grid[j+1]))


def main():
    p=argparse.ArgumentParser();p.add_argument('--data',default='paper/wcl/data/final_results.npz');p.add_argument('--out',default='experiments/wcl_cpu/analytic_threshold_results');a=p.parse_args()
    z=np.load(a.data);mode=list(z['modes']).index('perfect');sn=z['snrs']
    eig2=np.exp(2*z['features'][mode,:,0,:32].reshape(-1,8,4))
    predictions={st:[predict_db(e,st) for e in eig2] for st in ['gmd','ucd']}
    # Evaluation only below this line: rates never enter predictor.
    pos={int(c):i for i,c in enumerate(z['channels'])};test=np.array([pos[int(c)] for c in z['test_indices']])
    report={'parameters':dict(bits=6,K=8,d=4,delta_squared=6/63,eta=1+3/(4*63),modulo_neighbor_ratio=8/7),
            'prediction_inputs':'perfect-CSI RF-BD squared singular values; no rate labels or fitted parameters',
            'reference':'linear interpolation of existing 2.5dB-spaced simulated branch-rate difference; not a dense-grid root',
            'test_count':len(test),'branches':{}}
    for st,pred in predictions.items():
        j=list(z['methods']).index(st);dr=z['rate'][mode,test,:,j]-z['rate'][mode,test,:,0];truth=[]
        for y in dr:
            crossings=np.where((y[:-1]<0)&(y[1:]>0))[0]
            if not len(crossings):truth.append(None);continue
            i=crossings[0];truth.append(float(sn[i]-y[i]*(sn[i+1]-sn[i])/(y[i+1]-y[i])))
        pp=np.array([pred[i] for i in test],float);tt=np.array(truth,float);ok=np.isfinite(pp)&np.isfinite(tt)
        report['branches'][st]=dict(predicted_mean_db=float(pp[ok].mean()),predicted_median_db=float(np.median(pp[ok])),
           reference_mean_db=float(tt[ok].mean()),reference_median_db=float(np.median(tt[ok])),mae_db=float(abs(pp[ok]-tt[ok]).mean()),
           bias_db=float((pp[ok]-tt[ok]).mean()),finite_count=int(ok.sum()),predicted_test_db=pp.tolist(),reference_test_db=truth)
        print(st,{k:v for k,v in report['branches'][st].items() if not isinstance(v,list)})
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    (out/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    (out/'predictions_all.json').write_text(json.dumps(dict(channels=z['channels'].tolist(),predictions=predictions),indent=2))

if __name__=='__main__':main()
