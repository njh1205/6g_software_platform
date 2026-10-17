"""Paper figures for the WCL letter. Pure matplotlib, Agg backend."""
from __future__ import annotations
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import analyze as A

plt.rcParams.update({'font.size': 8, 'axes.grid': True, 'grid.alpha': .3,
                     'lines.linewidth': 1.3, 'figure.dpi': 300,
                     'savefig.bbox': 'tight', 'font.family': 'serif'})
COL = {'svd': '#1f77b4', 'svdwf': '#17becf', 'gmd': '#d62728', 'ucd': '#ff7f0e',
       'rzf': '#7f7f7f', 'oracle_struct': '#000000', 'oracle_all': '#000000',
       'fixed_cut': '#2ca02c', 'three_regime': '#9467bd', 'learned_cls': '#8c564b',
       'learned_thr': '#e377c2', 'per_channel_best_cut': '#bcbd22', 'gmd_ucd_best': '#d62728'}
LBL = {'svd': 'SVD (equal power)', 'svdwf': 'SVD + water-filling', 'gmd': 'GMD-THP',
       'ucd': 'MMSE-UCD-THP', 'rzf': 'RZF (linear)', 'oracle_struct': 'oracle (structured)',
       'oracle_all': 'oracle (all branches)', 'fixed_cut': r'fixed $\tau^*$',
       'three_regime': r'two-threshold policy', 'learned_cls': 'learned branch MLP',
       'learned_thr': r'learned $\hat\tau$', 'per_channel_best_cut': 'per-channel best cut'}
LS = {'svd': '-', 'svdwf': '-.', 'gmd': '-', 'ucd': ':', 'rzf': '--',
      'fixed_cut': '-', 'three_regime': '-', 'learned_cls': '--', 'learned_thr': '--',
      'oracle_struct': '-', 'oracle_all': '-'}


def _band(ax, snrs, mean, ci, key, band=True):
    ax.plot(snrs, mean, color=COL[key], ls=LS.get(key, '-'), label=LBL[key])
    if band and ci is not None:
        ax.fill_between(snrs, ci['lo'], ci['hi'], color=COL[key], alpha=.13, lw=0)


def make(d, store, allres, out):
    snrs = d['snrs']
    modes = [m for m in ['perfect', 'tracking'] if m in allres['modes']]
    ttl = {'perfect': 'perfect CSI', 'tracking': 'estimated CSI (pilot = data SNR)',
           'fixed': r'estimated CSI (stale pilots, 20\,dB)'}
    # ---------------- Fig. 1: achievable rate vs SNR
    fig, axes = plt.subplots(1, len(modes), figsize=(3.5 * len(modes), 2.7), squeeze=False)
    for ax, m in zip(axes[0], modes):
        r = allres['modes'][m]
        for k in ['svd', 'svdwf', 'gmd', 'ucd', 'rzf']:
            if k in r['policies']:
                _band(ax, snrs, r['policies'][k], r['ci'][k], k, band=(k in ('svd', 'gmd')))
        for k in ['fixed_cut', 'three_regime', 'oracle_all']:
            if k in r['policies']:
                _band(ax, snrs, r['policies'][k], None, k)
        ax.set_xlabel('total transmit SNR (dB)')
        ax.set_ylabel(r'$R$ (bit/s/Hz)')
        ax.set_title(ttl[m], fontsize=8.5)
        ax.set_ylim(0, r['ceiling_bits'] * 1.04)
        ax.legend(fontsize=6.0, loc='lower right', ncol=2, framealpha=.92)
    fig.savefig(out / 'fig1_rate_vs_snr.png')
    plt.close(fig)
    # ---------------- Fig. 2: gain over always-SVD
    fig, axes = plt.subplots(1, len(modes), figsize=(3.5 * len(modes), 2.6), squeeze=False)
    for ax, m in zip(axes[0], modes):
        r = allres['modes'][m]
        for k in ['gmd', 'ucd', 'svdwf', 'fixed_cut', 'three_regime']:
            if k not in r['delta']:
                continue
            v = r['delta'][k]
            ax.plot(snrs, v['mean'], color=COL[k], ls=LS.get(k, '-'), label=LBL[k],
                    lw=1.6 if k in ('gmd', 'fixed_cut', 'three_regime') else 1.0)
            ax.fill_between(snrs, v['lo'], v['hi'], color=COL[k], alpha=.13, lw=0)
        ax.axhline(0, color='k', lw=.8)
        if r['thresholds']['train_tau'] is not None:
            ax.axvline(r['thresholds']['train_tau'], color='#2ca02c', ls=':', lw=1.2)
            ax.text(r['thresholds']['train_tau'], ax.get_ylim()[0], r' $\tau^*$', fontsize=6.5, color='#2ca02c')
        ax.set_xlabel('total transmit SNR (dB)')
        ax.set_ylabel(r'$\Delta R$ vs.\ always-SVD (bit/s/Hz)')
        ax.set_title(ttl[m], fontsize=8.5)
        ax.legend(fontsize=6.0, loc='lower left')
    fig.savefig(out / 'fig2_delta_vs_svd.png')
    plt.close(fig)
    # ---------------- Fig. 3: crossing statistics, predictor, spectral link
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
    width = 0.4
    for j, m in enumerate(modes):
        r = allres['modes'][m]
        h = np.array(r['crossing']['hist'], float)
        h /= max(h.sum(), 1)
        axes[0].bar(np.arange(len(h)) + (j - .5) * width, h, width, color=COL['svd'] if j == 0 else COL['gmd'],
                    alpha=.85, label=f"{ttl[m]} (median {r['crossing']['median_dB']:.1f} dB)")
    axes[0].set_xticks(np.arange(len(snrs)))
    axes[0].set_xticklabels([f'{s:g}' for s in snrs], fontsize=5.8, rotation=60)
    axes[0].set_xlabel(r'crossing SNR $\tau_c$ (dB)')
    axes[0].set_ylabel('fraction of test channels')
    axes[0].legend(fontsize=5.8)
    for j, m in enumerate(modes):
        z = np.load(out / f'learned_{m}.npz')
        th, tt = z['tau_hat'], z['tau_true']
        ok = np.isfinite(th) & np.isfinite(tt)
        axes[1].scatter(tt[ok], th[ok], s=9, alpha=.55, color=COL['gmd'] if j else COL['svd'],
                        label=f"{ttl[m]} (MAE {allres['modes'][m]['learned_thr']['mae_dB']:.2f} dB)")
    lim = [snrs[0] - 1, snrs[-1] + 1]
    axes[1].plot(lim, lim, 'k--', lw=.8)
    axes[1].set_xlabel(r'true $\tau_c$ (dB)')
    axes[1].set_ylabel(r'predicted $\hat\tau$ (dB)')
    axes[1].set_xlim(lim); axes[1].set_ylim(lim)
    axes[1].legend(fontsize=5.8, loc='upper left')
    for j, m in enumerate(modes):
        te = store[m][1]
        sp = A.spectral_metrics(te['features'])
        tc = A.crossing_label(te['rate'], snrs)
        ok = np.isfinite(tc)
        axes[2].scatter(10 * np.log10(sp['am'][ok] / np.maximum(sp['gm'][ok], 1e-12)), tc[ok], s=9,
                        alpha=.55, color=COL['gmd'] if j else COL['svd'], label=ttl[m])
        rr = allres['modes'][m]['spectral_corr']['rel_amgm']['pearson_tau_c']
        axes[2].text(.03, .92 if j else .82, f'Pearson $r$={rr:+.2f}', transform=axes[2].transAxes, fontsize=6)
    axes[2].set_xlabel(r'reduced-channel AM/GM eigenvalue spread (dB)')
    axes[2].set_ylabel(r'$\tau_c$ (dB)')
    axes[2].legend(fontsize=5.8, loc='lower right')
    fig.savefig(out / 'fig3_crossing.png')
    plt.close(fig)
    # ---------------- Fig. 4: regret
    fig, axes = plt.subplots(1, len(modes), figsize=(3.5 * len(modes), 2.4), squeeze=False)
    for ax, m in zip(axes[0], modes):
        r = allres['modes'][m]
        reg = r.get('regret_vs_oracle_all', {})
        for k in ['svd', 'gmd', 'fixed_cut', 'learned_thr', 'three_regime', 'per_channel_best_cut']:
            if k in reg:
                ax.plot(snrs, reg[k], color=COL[k], ls=LS.get(k, '-'), label=LBL[k])
        ax.set_xlabel('total transmit SNR (dB)')
        ax.set_ylabel('regret vs.\\ oracle (bit/s/Hz)')
        ax.set_title(ttl[m], fontsize=8.5)
        ax.legend(fontsize=6.0)
    fig.savefig(out / 'fig4_regret.png')
    plt.close(fig)
    # ---------------- Fig. 5: BER + stale-CSI floor
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4))
    r = allres['modes'][modes[0]]
    for k in ['svd', 'svdwf', 'gmd', 'ucd', 'rzf']:
        if k in r['ber']:
            axes[0].semilogy(snrs, np.maximum(r['ber'][k], 1e-6), color=COL[k], ls=LS.get(k, '-'), label=LBL[k])
    axes[0].set_xlabel('total transmit SNR (dB)')
    axes[0].set_ylabel('uncoded BER')
    axes[0].set_title(ttl[modes[0]], fontsize=8.5)
    axes[0].legend(fontsize=6.0)
    axes[0].set_ylim(1e-5, 1)
    if 'fixed' in allres['modes']:
        rf = allres['modes']['fixed']
        for k in ['svd', 'gmd', 'rzf', 'three_regime']:
            if k in rf['policies']:
                axes[1].plot(snrs, rf['policies'][k], color=COL[k], ls=LS.get(k, '-'), label=LBL[k])
        axes[1].set_xlabel('data SNR (dB)')
        axes[1].set_ylabel(r'$R$ (bit/s/Hz)')
        axes[1].set_title(r'stale pilots (20\,dB): error floor', fontsize=8.5)
        axes[1].legend(fontsize=6.0)
    fig.savefig(out / 'fig5_ber_floor.png')
    plt.close(fig)
    print('FIGURES ->', out)
