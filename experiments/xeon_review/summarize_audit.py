"""Summarize completed receiver audit with paired channel-level differences."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    args=p.parse_args()
    manifest=json.loads((args.run/'manifest.json').read_text())
    if manifest['status'] != 'complete':
        raise ValueError('Only summarize complete runs')
    channel_results=[json.loads(f.read_text()) for f in sorted((args.run/'channels').glob('*.json'))]
    rows=[r for ch in channel_results for r in ch['rows']]
    differences=[]
    for snr in manifest['config']['snrs']:
        for a,b in [('ucd','svd'),('gmd','svd'),('ucd','gmd'),('rzf_lmmse','svd'),('dedicated_lmmse','svd')]:
            r={(x['channel'],x['variant']):x for x in rows if x['snr_db']==snr}
            if any((ci,a) not in r or (ci,b) not in r for ci in range(len(channel_results))):
                continue
            diff=np.array([r[ci,a]['sum_rate']-r[ci,b]['sum_rate'] for ci in range(len(channel_results))])
            se=float(np.std(diff,ddof=1)/np.sqrt(len(diff))) if len(diff)>1 else 0.
            differences.append({'snr_db':snr,'contrast':a+' minus '+b,'mean_delta':float(np.mean(diff)),
                                'paired_se_channels':se,'normal_approx_95_halfwidth':1.96*se,
                                'fraction_channels_positive':float(np.mean(diff>0))})
    with (args.run/'paired_differences.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=differences[0]);w.writeheader();w.writerows(differences)
    geom=[g for ch in channel_results for g in ch['geometry']]
    summary={'channel_model':manifest['config']['channel_model'],
             'channels':len(channel_results),
             'dimensions':{k:manifest['config'][k] for k in ('k','nt','nr','nrf','d')},
             'nullities':sorted(set(g['bd_nullity'] for g in geom)),
             'chi_mean_users':float(np.mean([g['chi'] for g in geom])),
             'c_cond_median_users':float(np.median([g['c_cond'] for g in geom])),
             'nominal_per_user_power_max_error':float(max(abs(p-manifest['config']['d']) for r in rows for p in r['nominal_user_powers'])),
             'paired_differences':differences,
             'uncertainty_note':'SE and normal approximate interval use independent channels, not streams; small-N pilot inference only.'}
    (args.run/'analysis_summary.json').write_text(json.dumps(summary,indent=2))
    # Rendering happens locally; Matplotlib is deliberately optional on Xeon.
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    aggregate=list(csv.DictReader((args.run/'aggregate.csv').open()))
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for v in manifest['config']['variants']:
        r=[x for x in aggregate if x['variant']==v]
        axes[0].errorbar([float(x['snr_db']) for x in r],[float(x['sum_rate_mean']) for x in r],
                         yerr=[1.96*float(x['sum_rate_se_channels']) for x in r],marker='o',label=v,capsize=2)
        axes[1].plot([float(x['snr_db']) for x in r],[float(x['waveform_power_ratio_mean']) for x in r],marker='o',label=v)
    axes[0].set(ylabel='Sum bit-metric rate [bit/channel use]',xlabel='Total nominal SNR [dB]')
    axes[1].set(ylabel='Measured waveform power / nominal target',xlabel='Total nominal SNR [dB]')
    for ax in axes:
        ax.grid(alpha=.3);ax.legend(fontsize=8)
    fig.suptitle('%s; K=%d, Nt=%d, Nr=%d, Nrf=%d, d=%d; %d channels'%(
        summary['channel_model'],*[manifest['config'][k] for k in ('k','nt','nr','nrf','d')],len(channel_results)))
    fig.tight_layout();fig.savefig(args.run/'rates_and_waveform_power.png',dpi=180);plt.close(fig)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
