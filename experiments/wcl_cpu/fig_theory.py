"""Theory-validation figure: analytic receiver-aware reference vs. simulation,
and the THP modulo-folding penalty that Remark 1 quantifies."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'classical'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

plt.rcParams.update({'font.size': 8, 'axes.grid': True, 'grid.alpha': .3,
                     'figure.dpi': 300, 'savefig.bbox': 'tight', 'font.family': 'serif'})


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--json', default='/tmp/wcl_theory2/theory_check.json')
    p.add_argument('--out', required=True)
    p.add_argument('--nodes', type=int, default=24)
    a = p.parse_args()
    r = json.loads(Path(a.json).read_text())
    snrs = np.array(r['snrs'])
    cmp = r['comparison']
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    ax = axes[0]
    styles = {'svd': ('#1f77b4', 'SVD'), 'gmd': ('#d62728', 'GMD-THP'), 'ucd': ('#ff7f0e', 'MMSE-UCD-THP')}
    for k, (c, lab) in styles.items():
        ax.plot(snrs, cmp[k]['meas_mean'], color=c, lw=1.5, label=f'{lab} simulated')
        ax.plot(snrs, cmp[k]['pred_mean'], color=c, lw=1.0, ls='--', label=f'{lab} analytic')
    idl = np.array(r['pred_ideal_per_channel']['gmd']).mean(0)
    ax.plot(snrs, idl, color='#d62728', lw=1.0, ls=':', label='GMD, no modulo loss')
    ax.set_xlabel('total transmit SNR (dB)')
    ax.set_ylabel(r'$R$ (bit/s/Hz)')
    ax.set_title(f"analytic reference vs. simulation, {len(r['channels'])} channels", fontsize=8.5)
    ax.set_ylim(0, 200)
    ax = axes[1]
    from theory_check import bmd_gmi_grid, bmd_gmi_thp_grid
    us = np.logspace(-1, 3.2, 46)
    I1 = bmd_gmi_grid(6, us, nodes=a.nodes)
    I2 = bmd_gmi_thp_grid(6, us, nodes=a.nodes)
    ax.semilogx(us, I1 - I2, color='#2ca02c', lw=1.6, label=r'$I(u)-I_{\rm thp}(u)$')
    ax.axhline(0, color='k', lw=.6)
    peak = int(np.argmax(I1 - I2))
    ax.plot(us[peak], (I1 - I2)[peak], 'o', color='#2ca02c', ms=4)
    ax.annotate(f'peak {I1[peak]-I2[peak]:.2f} bit\nat $u\\approx{us[peak]:.1f}$',
                (us[peak], I1[peak] - I2[peak]), textcoords='offset points', xytext=(8, -4), fontsize=6)
    for u in [1.3, 13.6, 135.7]:
        ax.axvline(u, color='#7f7f7f', ls=':', lw=.8)
    ax.set_xlabel(r'per-stream SNR $u=\rho\lambda$')
    ax.set_ylabel('folding penalty (bit/stream)')
    ax.set_title('THP modulo-folding penalty (Remark 1)', fontsize=8.5)
    ax.legend(fontsize=6, loc='upper right')
    axes[0].legend(fontsize=5.8, loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=3, framealpha=.95)
    fig.tight_layout()
    fig.savefig(Path(a.out) / 'fig4_theory.png')
    print('WROTE', Path(a.out) / 'fig4_theory.png', 'peak', float((I1 - I2).max()))


if __name__ == '__main__':
    main()
