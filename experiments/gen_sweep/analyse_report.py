"""Recompute every threshold rule from an archived generalisation report.

Reads only report.json (per-channel lambda, simulated rates, receiver diagnostics),
rebuilds the predictors locally with the branch-matched equalised gain, and scores
them against the interpolated simulated crossing.  No Monte-Carlo is repeated.

Rules
  fixed_at_centre   single global cut = median analytical threshold of that config
  ols_log_energy    two-parameter learned fit, frozen at its M=64,d=4,K=8 values
  q_proxy           previous nearest-neighbour Q proxy (bisection)
  closed_form       dominant-term asymptotic closed form
  closed_form_newton4  closed form + 4 safeguarded Newton steps (exact tables)
  closed_form_fast_newton5  deployed rule: dense grids + 5 safeguarded Newton steps
  closed_form_brent    closed form + Brent inside its own bracket (accuracy reference)
Metrics: MAE/bias/max in dB and policy regret in bit/s/Hz on the simulated grid.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from threshold_predictors import AnalyticThreshold, FastAnalyticThreshold

OLS = (33.111039137380736, 1.0284006759435818)   # archived fit at M=64, d=4, K=8


def policy_regret(snrs, r_svd, r_thp, tau):
    snrs = np.asarray(snrs, float)
    tau = np.asarray(tau, float)
    sel = np.where(snrs[None, :] >= tau[:, None], r_thp, r_svd)
    per = (np.maximum(r_svd, r_thp) - sel).mean(axis=1)
    ok = np.isfinite(per)
    return float(per[ok].mean()), float(per[ok].std() / max(np.sqrt(ok.sum()), 1)), int(ok.sum())


def stats(pred, ref, snrs, r_svd, r_thp):
    p = np.asarray(pred, float); r = np.asarray(ref, float)
    ok = np.isfinite(p) & np.isfinite(r)
    out = dict(n=int(ok.sum()), n_nan=int(np.sum(~np.isfinite(p))))
    if ok.sum():
        e = p[ok] - r[ok]
        out.update(mae_db=float(np.abs(e).mean()), bias_db=float(e.mean()),
                   std_db=float(e.std()), max_db=float(np.abs(e).max()),
                   rmse_db=float(np.sqrt(np.mean(e ** 2))), pred_mean_db=float(p[ok].mean()))
    q = np.where(np.isfinite(p), p, 1e9)
    reg, se, nreg = policy_regret(snrs, r_svd, r_thp, q)
    out.update(regret_bit=reg, regret_se_bit=se, n_regret=nreg)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--report', required=True)
    ap.add_argument('--nn', default='')
    ap.add_argument('--out', default='')
    ap.add_argument('--label', default='')
    a = ap.parse_args()
    rep = json.loads(Path(a.report).read_text())
    nn = json.loads(Path(a.nn).read_text()) if a.nn and Path(a.nn).exists() else {}
    cache, fcache, table, lines = {}, {}, [], []
    run_extra = {}
    run_model_err = {}
    for run_id, run in enumerate(rep['runs']):
        key = (run['bits'], run['K'], run['d'])
        snrs = np.asarray(run['snrs'], float)
        lam = np.asarray(run['lam'], float)
        rates = {m: np.asarray(run['rates'][m], float) for m in run['rates']}
        lines.append(f"\n=== M={run['M']} d={run['d']} K={run['K']} Nrf={run['nrf']} "
                     f"channels={len(lam)} grid {snrs[0]:.2f}..{snrs[-1]:.2f} dB step {snrs[1]-snrs[0]:.2f}"
                     f"  [{a.label or Path(a.report).parent.name}]")
        lines.append(f"    eta_derived={run['eta']:.6f} measured raw_waveform_ratio "
                     f"svd/gmd/ucd={run['measured_raw_waveform_ratio']['svd']:.6f}/"
                     f"{run['measured_raw_waveform_ratio']['gmd']:.6f}/"
                     f"{run['measured_raw_waveform_ratio']['ucd']:.6f}; "
                     f"C_fin={run['C_fin']:.4f} C_mod={run['C_mod']:.4f} ratio={run['C_ratio']:.6f} "
                     f"(L/(L-1)={run['L_ratio']:.6f}); tri_res mean gmd/ucd="
                     f"{run['measured_tri_res_mean']['gmd']:.2e}/{run['measured_tri_res_mean']['ucd']:.2e}")
        rme = run['rate_model_error']
        lines.append(f"    rate-model error: svd {rme['svd_mae_bit']:.4f} bit (bias {rme['svd_bias_bit']:+.4f}), "
                     f"THP-vs-GMD {rme['thp_vs_gmd_mae_bit']:.4f} ({rme['thp_vs_gmd_bias_bit']:+.4f}), "
                     f"THP-vs-UCD {rme['thp_vs_ucd_mae_bit']:.4f} ({rme['thp_vs_ucd_bias_bit']:+.4f})")
        # per-SNR mean model error and local slope, needed by the paper's conditioning claim
        rho_c = 10 ** (snrs / 10) / (run['K'] * run['d'])
        model_err = {}
        for br in ('gmd', 'ucd'):
            Ab = cache.setdefault((key, br), AnalyticThreshold(run['bits'], run['K'], run['d'], branch=br))
            m_svd = np.array([Ab.rate_svd(rho_c, e) for e in lam])
            m_thp = np.array([Ab.rate_thp(rho_c, e) for e in lam])
            d_mod = m_thp - m_svd
            d_sim = rates[br] - rates['svd']
            slope = np.gradient(d_sim, snrs, axis=1)
            tau_ref = np.asarray(run['reference'][br]['tau'], float)
            c_at = np.array([np.interp(tau_ref[i], snrs, slope[i]) if np.isfinite(tau_ref[i]) else np.nan
                             for i in range(len(lam))])
            e_at = np.array([np.interp(tau_ref[i], snrs, (d_mod - d_sim)[i]) if np.isfinite(tau_ref[i]) else np.nan
                             for i in range(len(lam))])
            model_err[br] = dict(
                per_snr_svd=(m_svd - rates['svd']).mean(axis=0).tolist(),
                per_snr_thp=(m_thp - rates[br]).mean(axis=0).tolist(),
                per_snr_delta=(d_mod - d_sim).mean(axis=0).tolist(),
                max_abs_per_snr_svd=float(np.abs((m_svd - rates['svd']).mean(axis=0)).max()),
                max_abs_per_snr_thp=float(np.abs((m_thp - rates[br]).mean(axis=0)).max()),
                max_abs_per_snr_delta=float(np.abs((d_mod - d_sim).mean(axis=0)).max()),
                mae_svd=float(np.abs(m_svd - rates['svd']).mean()),
                mae_thp=float(np.abs(m_thp - rates[br]).mean()),
                median_slope_bit_per_db=float(np.nanmedian(c_at)),
                median_abs_rate_error_at_tau_bit=float(np.nanmedian(np.abs(e_at))),
                median_ER_over_c_db=float(np.nanmedian(np.abs(e_at) / np.abs(c_at))),
                p10_slope_bit_per_db=float(np.nanpercentile(c_at, 10)))
            lines.append(f"    [{br}] per-SNR mean model error (delta): "
                         + ' '.join(f'{v:+.3f}' for v in model_err[br]['per_snr_delta']))
            lines.append(f"    [{br}] median slope c={model_err[br]['median_slope_bit_per_db']:.3f} bit/dB, "
                         f"median |E_R|={model_err[br]['median_abs_rate_error_at_tau_bit']:.4f} bit, "
                         f"median |E_R|/c={model_err[br]['median_ER_over_c_db']:.4f} dB, "
                         f"p10 slope={model_err[br]['p10_slope_bit_per_db']:.3f}")
        run_model_err[run_id] = model_err
        for br in ('gmd', 'ucd'):
            A = cache.setdefault((key, br), AnalyticThreshold(run['bits'], run['K'], run['d'], branch=br))
            Af = fcache.setdefault((key, br), FastAnalyticThreshold(run['bits'], run['K'], run['d'], branch=br))
            tau = np.asarray(run['reference'][br]['tau'], float)
            cf = np.array([A.closed_form(e)[0] for e in lam])
            nw = np.array([A.newton(e, 4)[0] for e in lam])
            lr = np.array([A.local_root(e) for e in lam])
            qp = np.array([A.qproxy(e, br) for e in lam])
            fst = np.array([Af.root_fast(e, iters=5) for e in lam])
            # the frozen two-parameter fit is applied wherever its 32-token input exists,
            # even out of its training configuration, to quantify learned-rule transfer
            ols = np.array([OLS[0] - OLS[1] * 10 * np.log10(e.mean()) for e in lam]) \
                if lam.shape[1:] == (8, 4) else np.full(len(lam), np.nan)
            centre = float(np.nanmedian(lr))
            rules = {'fixed_at_centre': np.full(len(lam), centre), 'ols_log_energy': ols,
                     'q_proxy': qp, 'closed_form': cf, 'closed_form_newton4': nw,
                     'closed_form_fast_newton5': fst, 'closed_form_brent': lr}
            nk = f"{run['bits']}:{run['d']}:{run['K']}"
            for nm, rec in nn.get('runs', {}).get(nk, {}).get('predictors', {}).items():
                rules[nm] = np.asarray(rec['pred'], float)
            lines.append(f"  [{br}] reference crossing mean {np.nanmean(tau):.3f} dB std {np.nanstd(tau):.3f}; "
                         f"unique upward crossings {run['reference'][br]['unique_crossings']}/{len(lam)}")
            hdr = f"      {'rule':24s} {'MAE dB':>8s} {'bias':>8s} {'max':>7s} {'regret bit':>11s}"
            lines.append(hdr)
            for name, pred in rules.items():
                if not np.any(np.isfinite(pred)):
                    lines.append(f"      {name:24s} structurally inapplicable")
                    continue
                st = stats(pred, tau, snrs, rates['svd'], rates[br])
                lines.append(f"      {name:24s} {st.get('mae_db', float('nan')):8.4f} "
                             f"{st.get('bias_db', float('nan')):+8.4f} {st.get('max_db', float('nan')):7.3f} "
                             f"{st['regret_bit']:11.5f}")
                table.append(dict(M=run['M'], d=run['d'], K=run['K'], nrf=run['nrf'], branch=br,
                                  predictor=name, ref_mean_db=float(np.nanmean(tau)), **st))
            for base in ('always_svd', 'always_thp'):
                reg, se, n = policy_regret(snrs, rates['svd'], rates[br],
                                           np.full(len(lam), 1e9 if base == 'always_svd' else -1e9))
                lines.append(f"      {base:24s} {'-':>8s} {'-':>8s} {'-':>7s} {reg:11.5f}")
                table.append(dict(M=run['M'], d=run['d'], K=run['K'], nrf=run['nrf'], branch=br,
                                  predictor=base, regret_bit=reg, n=n))
            agree = np.abs(fst - lr)[np.isfinite(fst) & np.isfinite(lr)]
            d_sim_all = rates[br] - rates['svd']
            upper = d_sim_all[:, len(snrs) // 2:]
            flat = float(np.median(np.abs(upper).max(axis=1)))
            run_stats = dict(newton_vs_brent_max_db=float(agree.max()) if agree.size else float('nan'),
                             newton_vs_brent_mean_db=float(agree.mean()) if agree.size else float('nan'),
                             median_abs_rate_gap_upper_grid_bit=flat,
                             branch_gap_peak_bit=float(np.nanmean(rates['ucd'] - rates['gmd'], axis=0).max()),
                             model_err_at_crossing_bit=float(np.nanmedian(np.abs(
                                 [np.interp(tau[i], snrs, (np.array([A.rate_thp(rho_i, lam[i]) for rho_i in rho])
                                                          - np.array([A.rate_svd(rho_i, lam[i]) for rho_i in rho]).T)[i]
                                  - d_sim_all[i]) for i in range(len(lam)) if np.isfinite(tau[i])]))))
            lines.append(f"      newton5-vs-brent agreement: max {run_stats['newton_vs_brent_max_db']:.2e} dB, "
                         f"mean {run_stats['newton_vs_brent_mean_db']:.2e} dB; "
                         f"median |model-sim| rate gap at the reference crossing "
                         f"{run_stats['model_err_at_crossing_bit']:.4f} bit; "
                         f"median max |simulated branch gap| over the upper grid {flat:.4f} bit")
            run_extra.setdefault(f"{run['M']}:{run['d']}:{run['K']}:{br}", run_stats)
            worst = np.argsort(-np.abs(np.where(np.isfinite(lr) & np.isfinite(tau), lr - tau, 0)))[:3]
            lines.append('      worst closed_form_brent channels: ' + ', '.join(
                f'#{int(i)} pred {lr[i]:.2f} ref {tau[i]:.2f} lam_min {lam[i].min():.3f}' for i in worst))
    txt = '\n'.join(lines)
    print(txt)
    if a.out:
        Path(a.out).write_text(json.dumps(dict(table=table, text=txt, run_stats=run_extra,
                                                model_error=run_model_err,
                                                runs=[{k: run[k] for k in
                                                       ('bits', 'M', 'd', 'K', 'nrf', 'snrs', 'eta',
                                                        'C_fin', 'C_mod', 'C_ratio', 'L_ratio',
                                                        'measured_raw_waveform_ratio',
                                                        'measured_tri_res_mean', 'rate_model_error',
                                                        'reference', 'elapsed_s')}
                                                      for run in rep['runs']]), indent=2))
        print('\nWROTE', a.out)


if __name__ == '__main__':
    main()
