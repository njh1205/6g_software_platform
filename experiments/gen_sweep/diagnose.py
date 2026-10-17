"""Per-SNR model error and threshold-error conditioning for one configuration."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from threshold_predictors import AnalyticThreshold

ap = argparse.ArgumentParser()
ap.add_argument('--report', required=True)
ap.add_argument('--config', default='', help='M:d:K selector, default first run')
ap.add_argument('--branch', default='ucd')
ap.add_argument('--worst', type=int, default=5)
a = ap.parse_args()
rep = json.loads(Path(a.report).read_text())
run = rep['runs'][0] if not a.config else next(
    r for r in rep['runs'] if (r['M'], r['d'], r['K']) == tuple(int(x) for x in a.config.split(':')))
snrs = np.asarray(run['snrs'], float)
lam = np.asarray(run['lam'], float)
br = a.branch
j = {'gmd': 1, 'ucd': 2}[br]
rates = {m: np.asarray(run['rates'][m], float) for m in run['rates']}
A = AnalyticThreshold(run['bits'], run['K'], run['d'], branch=br)
rho = 10 ** (snrs / 10) / (run['K'] * run['d'])
m_svd = np.array([A.rate_svd(rho, e) for e in lam])
m_thp = np.array([A.rate_thp(rho, e) for e in lam])
print(f"M={run['M']} d={run['d']} K={run['K']} branch={br}  ceiling={run['K']*run['d']*run['bits']}")
print('per-SNR mean model error [bit/s/Hz] (model - simulation)')
print('   snr      svd      thp   d(thp-svd)   sim slope c [bit/dB]')
d_mod = m_thp - m_svd
d_sim = rates[['svd', 'gmd', 'ucd'][j]] - rates['svd']
slope = np.gradient(d_sim, snrs, axis=1)
for i, s in enumerate(snrs):
    print('  %5.2f %+8.4f %+8.4f %+10.4f %12.4f' % (
        s, (m_svd[:, i] - rates['svd'][:, i]).mean(), (m_thp[:, i] - rates[br if br in rates else 'ucd'][:, i]).mean(),
        (d_mod[:, i] - d_sim[:, i]).mean(), slope[:, i].mean()))


def cross(y):
    c = np.where((y[:-1] < 0) & (y[1:] > 0))[0]
    if not len(c):
        return np.nan
    k = c[0]
    return float(snrs[k] - y[k] * (snrs[k + 1] - snrs[k]) / (y[k + 1] - y[k]))


ref = np.array([cross(d_sim[i]) for i in range(len(lam))])
pred = np.array([A.local_root(e) for e in lam])
err = pred - ref
ok = np.isfinite(err)
csim = np.array([np.interp(ref[i], snrs, slope[i]) if np.isfinite(ref[i]) else np.nan for i in range(len(lam))])
eres = np.array([np.interp(pred[i], snrs, (m_thp - rates[br if br in rates else 'ucd'])[i]
                           - (m_svd - rates['svd'])[i]) if np.isfinite(pred[i]) else np.nan
                 for i in range(len(lam))])
print(f'\nthreshold error vs local slope (Prop.1: |dtau| <= E_R/c)')
print(f'  MAE={np.abs(err[ok]).mean():.4f} dB  median c={np.nanmedian(csim[ok]):.3f} bit/dB  '
      f'median |E_R|={np.nanmedian(np.abs(eres[ok])):.4f} bit  median |E_R|/c={np.nanmedian(np.abs(eres[ok])/csim[ok]):.4f} dB')
w = np.argsort(-np.abs(np.where(ok, err, 0)))[:a.worst]
print('  worst channels:')
for i in w:
    print('    #%3d pred %7.3f ref %7.3f err %+6.3f  c=%6.3f bit/dB  E_R=%+.4f bit  E_R/c=%+.3f dB  lam_min=%.3f'
          % (i, pred[i], ref[i], err[i], csim[i], eres[i], eres[i] / csim[i] if csim[i] else np.nan, lam[i].min()))
print('\n  simulated and modelled rate difference around the crossing (worst channel #%d):' % w[0])
i = w[0]
print('     snr     sim_d    model_d')
for k, s in enumerate(snrs):
    print('    %6.2f %+9.4f %+9.4f' % (s, d_sim[i, k], d_mod[i, k]))
