"""Paper figure: model versus physical receiver, transfer CDF, and modulation scaling."""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from threshold_predictors import AnalyticThreshold, FastAnalyticThreshold

HERE = Path(__file__).resolve().parent


def crossing(snrs, y):
    c = np.where((y[:-1] < 0) & (y[1:] > 0))[0]
    if not len(c):
        return np.nan
    j = c[0]
    return float(snrs[j] - y[j] * (snrs[j + 1] - snrs[j]) / (y[j + 1] - y[j]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--report', default=str(HERE / 'results/main_report.json'))
    ap.add_argument('--highmc', default=str(HERE / 'results/highmc_report.json'))
    ap.add_argument('--out', default=str(HERE.parent.parent / 'paper/tvt_short/figures/analytic_model.pdf'))
    a = ap.parse_args()
    rep = json.loads(Path(a.report).read_text())
    plt.rcParams.update({'font.family': 'serif', 'font.size': 8})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))

    # ---- panel (a): rates of one held-out group, reference configuration ----
    run = next(r for r in rep['runs'] if (r['M'], r['d'], r['K']) == (64, 4, 8))
    snrs = np.asarray(run['snrs'], float)
    lam = np.asarray(run['lam'], float)
    rates = {m: np.asarray(run['rates'][m], float) for m in run['rates']}
    A = AnalyticThreshold(run['bits'], run['K'], run['d'], branch='ucd')
    Ag = AnalyticThreshold(run['bits'], run['K'], run['d'], branch='gmd')
    rho = 10 ** (snrs / 10) / (run['K'] * run['d'])
    ci = int(np.nanargmin(np.abs(np.array([crossing(snrs, rates['ucd'][i] - rates['svd'][i])
                                           for i in range(len(lam))]) - np.nanmedian(
        [crossing(snrs, rates['ucd'][i] - rates['svd'][i]) for i in range(len(lam))]))))
    ax = axes[0]
    ax.plot(snrs, rates['svd'][ci], 'o', ms=3.2, color='C0', label='sim SVD')
    ax.plot(snrs, rates['ucd'][ci], 's', ms=3.2, color='C3', label='sim UCD-THP')
    ax.plot(snrs, rates['gmd'][ci], '^', ms=3.0, mfc='none', color='C2', label='sim GMD-THP')
    ax.plot(snrs, A.rate_svd(rho, lam[ci]), '-', lw=1.0, color='C0', label='model SVD')
    ax.plot(snrs, A.rate_thp(rho, lam[ci]), '--', lw=1.0, color='C3', label='model UCD-THP')
    ax.plot(snrs, Ag.rate_thp(rho, lam[ci]), ':', lw=1.0, color='C2', label='model GMD-THP')
    tau = crossing(snrs, rates['ucd'][ci] - rates['svd'][ci])
    tp = A.local_root(lam[ci])
    ax.axvline(tau, color='k', lw=.6)
    ax.axvline(tp, color='C4', lw=.8, ls='-.')
    ax.set_xlabel('total SNR [dB]'); ax.set_ylabel('payload rate [bit/s/Hz]')
    ax.set_title('(a) one held-out group', fontsize=8)
    ax.legend(fontsize=5.4, ncol=2, loc='lower right', framealpha=.9)
    ax.annotate(f'sim $\\tau$={tau:.2f} dB\npred={tp:.2f} dB', xy=(tau, 40), fontsize=5.6,
                xytext=(snrs[0] + .3, 30), color='k')

    # ---- panel (b): transfer CDF ----
    ax = axes[1]
    styles = {(64, 4, 8): ('C0', '-'), (16, 4, 8): ('C1', '--'), (256, 4, 8): ('C2', '-.'),
              (64, 2, 8): ('C3', ':'), (64, 4, 4): ('C4', '-')}
    for r in rep['runs']:
        key = (r['M'], r['d'], r['K'])
        sn = np.asarray(r['snrs'], float)
        lm = np.asarray(r['lam'], float)
        F = FastAnalyticThreshold(r['bits'], r['K'], r['d'], branch='ucd')
        pred = np.array([F.root_fast(e, iters=5) for e in lm])
        ref = np.asarray(r['reference']['ucd']['tau'], float)
        e = np.abs(pred - ref)[np.isfinite(pred) & np.isfinite(ref)]
        e = np.sort(e)
        col, ls = styles.get(key, ('k', '-'))
        ax.plot(e, np.arange(1, len(e) + 1) / len(e), ls, color=col, lw=1.0,
                label=f"$M$={key[0]},$d$={key[1]},$K$={key[2]} (MAE {e.mean():.3f})")
    ax.set_xscale('log'); ax.set_xlabel('|threshold error| [dB]')
    ax.set_ylabel('CDF'); ax.set_title('(b) no refitting across configurations', fontsize=8)
    ax.legend(fontsize=5.2, loc='lower right'); ax.grid(alpha=.25, which='both', lw=.3)
    ax.set_xlim(0.005, 10)

    # ---- panel (c): modulation scaling ----
    ax = axes[2]
    Ms, taus, cfs = [], [], []
    for r in rep['runs']:
        if (r['d'], r['K']) != (4, 8):
            continue
        Ms.append(r['M'])
        taus.append(r['reference']['ucd']['mean_db'])
        lm = np.asarray(r['lam'], float)
        F = FastAnalyticThreshold(r['bits'], r['K'], r['d'], branch='ucd')
        cfs.append(np.nanmean([F.closed_form(e)[0] for e in lm]))
    o = np.argsort(Ms)
    Ms = np.array(Ms)[o]; taus = np.array(taus)[o]; cfs = np.array(cfs)[o]
    law = taus[1] + 10 * np.log10((Ms - 1) / (Ms[1] - 1))
    ax.semilogx(Ms, taus, 'o-', color='C0', lw=1.2, ms=4, label='measured crossing')
    ax.semilogx(Ms, law, 's--', color='C3', lw=1.0, ms=3.4,
                label=r'leading law $10\log_{10}(M-1)+c$')
    ax.semilogx(Ms, cfs, '^:', color='C2', lw=1.0, ms=3.6, label='closed form \\eqref{eq:closedform}')
    ax.set_xticks(Ms); ax.set_xticklabels([str(m) for m in Ms])
    ax.set_xlabel('constellation size $M$'); ax.set_ylabel('threshold [dB]')
    ax.set_title('(c) scaling with modulation order', fontsize=8)
    ax.legend(fontsize=5.4, loc='upper left'); ax.grid(alpha=.25, which='both', lw=.3)
    fig.tight_layout(pad=.4)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, bbox_inches='tight')
    print('WROTE', a.out)
    print('panel c values:', list(zip(Ms.tolist(), np.round(taus, 3).tolist(), np.round(law, 3).tolist(),
                                      np.round(cfs, 3).tolist())))


if __name__ == '__main__':
    main()
