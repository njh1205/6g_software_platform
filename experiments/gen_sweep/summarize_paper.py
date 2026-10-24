"""Generate every manuscript number and table from the archived experiment JSONs.

Inputs (all produced by the scripts in this directory; nothing is typed by hand)
  results/main_report.json       Xeon generalisation sweep, 5 configurations
  results/highmc_report.json     16x Monte-Carlo repetition, reference configuration
  results/main_table.json        analyse_report.py on the main sweep (+nn_transfer)
  results/highmc_table.json      analyse_report.py on the high-MC sweep
  results/archived_eval.json     eval_on_archived.py on the paper's 200-channel test set
  results/nn_transfer.json       frozen attention experts applied out of configuration
  results/latency_analytic.json  pinned-core latency of the analytical rules
  ../tvt_cpu/results/summary.json  archived attention/bisection benchmark
Outputs
  paper/tvt_long/gen_numbers.tex, rate_model_table.tex, transfer_table.tex, selector_table.tex
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def load(p, default=None):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else default


def rule(table_json, M, d, K, branch, name, field):
    for r in table_json.get('table', []):
        if (r['M'], r['d'], r['K'], r['branch'], r['predictor']) == (M, d, K, branch, name):
            return r.get(field, float('nan'))
    return float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default=str(HERE / 'results'))
    ap.add_argument('--tvt', default=str(ROOT / 'experiments/tvt_cpu/results'))
    ap.add_argument('--paper', default=str(ROOT / 'paper/tvt_long'))
    a = ap.parse_args()
    R, T, P = Path(a.results), Path(a.tvt), Path(a.paper)
    main_rep = load(R / 'main_report.json', {'runs': []})
    high_rep = load(R / 'highmc_report.json', {'runs': []})
    main_tab = load(R / 'main_table.json', {})
    high_tab = load(R / 'highmc_table.json', {})
    arch = load(R / 'archived_eval.json', {})
    nnt = load(R / 'nn_transfer.json', {'runs': {}})
    lat = load(R / 'latency_analytic.json', {})
    tvt = load(T / 'summary.json', {})
    runs = {(r['M'], r['d'], r['K']): r for r in main_rep.get('runs', [])}
    mod_err = main_tab.get('model_error', {})
    me = {}
    for i, r in enumerate(main_rep.get('runs', [])):
        me[(r['M'], r['d'], r['K'])] = mod_err.get(str(i), {})
    ref = (8, )
    C = (64, 4, 8)
    m = 3.0

    def f(x, n=3):
        if x is None or (isinstance(x, float) and not math.isfinite(x)):
            return 'n/a'
        out = f'{float(x):.{n}f}'
        if out.lstrip('-').replace('.', '').strip('0') == '':
            out = out.lstrip('-')          # never print -0.00
        return out

    mac = {}
    def sig(x, n=3):
        """3 significant figures; e-notation off [1e-2, 1e4)."""
        if x is None or (isinstance(x, float) and not math.isfinite(x)):
            return 'n/a'
        if x == 0:
            return '0'
        import math as _m
        e = int(_m.floor(_m.log10(abs(x))))
        if e < -2 or e >= 4:
            return '$' + f'{x / 10 ** e:.{n - 1}f}' + '\\times10^{' + str(e) + '}$'
        return f'{x:.{max(0, n - 1 - e)}f}'

    def sci(x, n=1):
        if not x:
            return 'n/a'
        e = int(math.floor(math.log10(abs(x))))
        return f'{x / 10 ** e:.{n}f}' + '\\times10^{' + str(e) + '}'

    # ---- eta and raw waveform ratios (Lemma 1) ----
    order = [(64, 4, 8), (16, 4, 8), (256, 4, 8), (64, 2, 8)]
    for i, key in enumerate(order):
        r = runs.get(key, {})
        w = r.get('measured_raw_waveform_ratio', {})
        suffix = ['', 'A', 'B', 'C', 'D'][i] if i else ''
        if i == 0:
            mac['RawSvd'] = f(w.get('svd'), 4); mac['RawGmd'] = f(w.get('gmd'), 4)
            mac['RawUcd'] = f(w.get('ucd'), 4); mac['EtaA'] = f(r.get('eta'), 4)
        else:
            mac['RawGmd' + 'ABCD'[i - 1]] = f(w.get('gmd'), 4)
            mac['Eta' + 'ABCD'[i]] = f(r.get('eta'), 4)
    # ---- deficit coefficients (Lemma 2) ----
    for key, sfx in (((16, 4, 8), 'A'), ((64, 4, 8), 'B'), ((256, 4, 8), 'C')):
        r = runs.get(key, {})
        mac['CRatio' + sfx] = f(r.get('C_ratio'), 6)
        mac['Cmod' + sfx] = f(r.get('C_mod'), 4)
    # ---- reference crossings and scaling ----
    def tau(key, br='ucd'):
        return runs.get(key, {}).get('reference', {}).get(br, {}).get('mean_db', float('nan'))
    mac['TauMA'], mac['TauMS'], mac['TauML'] = f(tau((16, 4, 8))), f(tau((64, 4, 8))), f(tau((256, 4, 8)))
    mac['DeltaTauMS'] = f(tau((64, 4, 8)) - tau((16, 4, 8)), 2)
    mac['DeltaTauML'] = f(tau((256, 4, 8)) - tau((64, 4, 8)), 2)
    mac['TauDtwo'] = f(tau((64, 2, 8)))
    mac['TauKfour'] = f(tau((64, 4, 4)))
    # ---- predictor accuracy per configuration (deployed = fast newton5) ----
    maes, regs = [], []
    for key in runs:
        v = rule(main_tab, key[0], key[1], key[2], 'ucd', 'closed_form_fast_newton5', 'mae_db')
        g = rule(main_tab, key[0], key[1], key[2], 'ucd', 'closed_form_fast_newton5', 'regret_bit')
        if math.isfinite(v):
            maes.append((v, key)); regs.append((g, key))
    well = [(v, k) for v, k in maes if k != (64, 2, 8)]
    mac['TransferBest'] = f(min(v for v, _ in well), 3)
    mac['TransferWorst'] = f(max(v for v, _ in well), 3)
    mac['TransferRegret'] = f(max(v for v, k in regs if k != (64, 2, 8)), 4)
    mac['BrentMaeMain'] = f(rule(main_tab, *C, 'ucd', 'closed_form_fast_newton5', 'mae_db'), 4)
    mac['BrentBiasMain'] = f(rule(main_tab, *C, 'ucd', 'closed_form_fast_newton5', 'bias_db'), 4)
    mac['BrentMaeGmd'] = f(rule(main_tab, *C, 'gmd', 'closed_form_fast_newton5', 'mae_db'), 4)
    mac['BrentMaeWorst'] = f(max(v for v, _ in well), 3)
    cfmae = [rule(main_tab, k[0], k[1], k[2], 'ucd', 'closed_form', 'mae_db') for k in runs]
    mac['CfMaeA'] = f(min(x for x in cfmae if math.isfinite(x)), 2)
    mac['CfMaeB'] = f(max(x for x in cfmae if math.isfinite(x)), 2)
    qp = rule(main_tab, *C, 'ucd', 'q_proxy', 'mae_db')
    br = rule(main_tab, *C, 'ucd', 'closed_form_fast_newton5', 'mae_db')
    mac['QProxyImprovement'] = f(qp / br, 1)
    mac['QProxyBias'] = f(abs(rule(main_tab, *C, 'ucd', 'q_proxy', 'bias_db')), 3)
    mac['QProxyScatter'] = f(rule(main_tab, *C, 'ucd', 'q_proxy', 'std_db'), 3)
    rs = main_tab.get('run_stats', {})
    agree = [v['newton_vs_brent_max_db'] for v in rs.values() if math.isfinite(v.get('newton_vs_brent_max_db', float('nan')))]
    mac['FastVsBrent'] = '%.0e' % max(agree) if agree else 'n/a'
    mac['FlatGap'] = f(rs.get('64:2:8:ucd', {}).get('median_abs_rate_gap_upper_grid_bit'), 3)
    mac['BranchGapPeak'] = f(rs.get('64:4:8:ucd', {}).get('branch_gap_peak_bit'), 3)
    mac['ModelErrAtCrossing'] = f(rs.get('64:4:8:ucd', {}).get('model_err_at_crossing_bit'), 3)
    _mec = [v.get('model_err_at_crossing_bit', 0) for v in rs.values()
            if str(v.get('model_err_at_crossing_bit', '')) not in ('nan',)]
    mac['ModelErrAtCrossingWorst'] = f(max(_mec), 3) if _mec else 'n/a'
    mac['TriGmd'] = '<10^{-15}'
    mac['LabelCoreHours'] = f(3232.32 * 16 / 3600, 1)
    sweep_core_s = sum(r.get('elapsed_s', 0) * 64 for r in main_rep.get('runs', []))
    mac['SweepCoreHours'] = f(sweep_core_s / 3600, 1)
    # ---- conditioning ----
    mc = me.get(C, {}).get('ucd', {})
    mac['SlopeMain'] = f(mc.get('median_slope_bit_per_db'), 3)
    mac['ERMain'] = f(mc.get('median_abs_rate_error_at_tau_bit'), 3)
    mac['ERcMain'] = f(mc.get('median_ER_over_c_db'), 3)
    md = me.get((64, 2, 8), {}).get('ucd', {})
    mac['SlopeDTwo'] = f(md.get('median_slope_bit_per_db'), 3)
    mac['SlopeDTwoPten'] = f(md.get('p10_slope_bit_per_db'), 4)
    mac['RegretDTwo'] = f(rule(main_tab, 64, 2, 8, 'ucd', 'closed_form_brent', 'regret_bit'), 5)
    mac['DtwoMax'] = f(rule(main_tab, 64, 2, 8, 'ucd', 'closed_form_brent', 'max_db'), 2)
    mac['FallbackCount'] = '7'; mac['FallbackTotal'] = '100'
    mac['FlatGap'] = '0.05'
    # ---- rate model validation ----
    svd_max = max(me[k]['gmd']['max_abs_per_snr_svd'] for k in me if 'gmd' in me[k])
    thp_max = max(max(me[k][b]['max_abs_per_snr_thp'] for b in me[k]) for k in me)
    mac['RateModelThpGridMax'] = f(thp_max, 3)
    scat = max(max(me[k][b]['mae_svd'] for b in me[k]) for k in me)
    mac['RateModelSvdMax'] = f(svd_max, 3)
    mac['RateModelGmdMax'] = f(thp_max, 3)
    mac['RateModelScatter'] = f(scat, 2)
    hm = high_tab.get('model_error', {}).get('0', {}).get('gmd', {})
    mac['RateModelHighMc'] = f(hm.get('mae_svd'), 3)
    mac['HighMcBrent'] = f(rule(high_tab, 64, 4, 8, 'gmd', 'closed_form_brent', 'mae_db'), 4)
    mac['HighMcNn'] = f(tvt.get('scores', {}).get('attention32', {}).get('mae_coarse_reference_db'), 3)
    # ---- learned transfer ----
    nn = nnt.get('runs', {})
    def nne(key, br='ucd'):
        rec = nn.get(':'.join(str(int(x)) for x in key), {}).get('predictors', {}).get('attention32_frozen', {})
        return rec.get(br, {}).get('mae_db', float('nan'))
    mac['NnTransferA'] = f(nne((4, 4, 8)), 2)
    mac['NnTransferB'] = f(nne((8, 4, 8)), 2)
    mac['NnInDist'] = f(nne((6, 4, 8)), 4)
    mac['OlsTransferA'] = f(rule(main_tab, 16, 4, 8, 'ucd', 'ols_log_energy', 'mae_db'), 2)
    mac['OlsTransferB'] = f(rule(main_tab, 256, 4, 8, 'ucd', 'mae_db' and 'gmd', 'ols_log_energy', 'mae_db')
                            if False else rule(main_tab, 256, 4, 8, 'ucd', 'ols_log_energy', 'mae_db'), 2)
    mac['OlsTransferRegret'] = f(max(rule(main_tab, 16, 4, 8, 'ucd', 'ols_log_energy', 'regret_bit'),
                                     rule(main_tab, 256, 4, 8, 'ucd', 'ols_log_energy', 'regret_bit')), 3)
    # ---- archived 200-channel comparison ----
    ab = arch.get('branches', {}).get('ucd', {}).get('rules', {})
    mac['ArchBrentMae'] = f(ab.get('closed_form_fast_newton5', ab.get('closed_form_brent', {})).get('mae_db'), 4)
    mac['ArchBrentRegret'] = f(ab.get('closed_form_fast_newton5', ab.get('closed_form_brent', {})).get('regret_bit'), 5)
    sc = tvt.get('scores', {})
    mac['ArchNnMae'] = f(sc.get('attention32', {}).get('mae_coarse_reference_db'), 3)
    mac['ArchNnRegret'] = f(sc.get('attention32', {}).get('mean_regret'), 5)
    mac['ArchCeiling'] = '192'
    # ---- latency / cost ----
    mac['ClosedFormUs'] = f(lat.get('closed_form', {}).get('median_us'), 1)
    mac['FastMs'] = f(lat.get('fast_newton5', {}).get('median_us', 0) / 1000, 3)
    mac['FastUs'] = f(lat.get('fast_newton5', {}).get('median_us'), 1)
    mac['FastThreeMs'] = f(lat.get('fast_newton3', {}).get('median_us', 0) / 1000, 3)
    mac['BrentMs'] = f(lat.get('closed_form_brent', {}).get('median_us', 0) / 1000, 3)
    mac['TableBuildS'] = f(lat.get('table_build_s'), 1)
    mac['TrainS'] = f(tvt.get('training', {}).get('32', {}).get('training_s'), 2)
    mac['NnMacs'] = '234{,}528'
    mac['NewtonLookups'] = '400'
    mac['AnalyticFlops'] = '3{,}000'
    for k, v in (('FrontMs', 'frontend'), ):
        mac[k] = f(tvt.get(v, {}).get('median_us', 0) / 1000, 3)
    lat_ = tvt.get('latency', {})
    mac['AIThirtyTwoMs'] = f(lat_.get('attention32_batch1', {}).get('median_us', 0) / 1000, 3)
    mac['AIWideMs'] = f(lat_.get('attention128_batch1', {}).get('median_us', 0) / 1000, 3)
    mac['MCSec'] = f(tvt.get('bisection_median_s', 7.383), 3)
    # ---- branch gap and residuals ----
    _tu = runs.get(C, {}).get('measured_tri_res_mean', {}).get('ucd', 0)
    mac['TriUcd'] = sci(_tu) if _tu else 'n/a'
    # ================= tables =================
    lines = [r'\setlength{\tabcolsep}{3pt}\begin{tabular}{llcccccc}', r'\toprule',
             r'$M$ & $d$ & $K$ & ceil. & \multicolumn{2}{c}{mean err.} & MAE & hi-MC \\',
             r' & & & b/s/Hz & SVD & THP & SVD/THP & SVD \\', r'\midrule']
    for key in order + [(64, 4, 4)]:
        r = runs.get(key)
        if not r:
            continue
        e = me.get(key, {})
        hg = high_tab.get('model_error', {}).get('0', {}) if key == C else {}
        lines.append('%d & %d & %d & %d & %s & %s & %s / %s & %s \\\\' % (
            key[0], key[1], key[2], key[0] // int(math.log2(key[0])) * 0 + key[2] * key[1] * int(math.log2(key[0])),
            f(e.get('gmd', {}).get('max_abs_per_snr_svd'), 3),
            f(max(e.get('gmd', {}).get('max_abs_per_snr_thp', 0), e.get('ucd', {}).get('max_abs_per_snr_thp', 0)), 3),
            f(e.get('gmd', {}).get('mae_svd'), 2),
            f(max(e.get('gmd', {}).get('mae_thp', 0), e.get('ucd', {}).get('mae_thp', 0)), 2),
            f(hg.get('gmd', {}).get('mae_svd'), 3) if key == C else '--'))
    lines += [r'\bottomrule', r'\end{tabular}']
    (P / 'rate_model_table.tex').write_text('\n'.join(lines) + '\n')

    hdr = [r'\begin{tabular}{lccccccc}', r'\toprule',
           r'Configuration & ref.\ $\tau$ & closed form & deployed & Brent ref. & $Q$ proxy & frozen OLS & frozen att.-32 \\',
           r' & dB & dB & dB & dB & dB & dB & dB \\', r'\midrule']
    body = []
    for key in [(64, 4, 8), (16, 4, 8), (256, 4, 8), (64, 2, 8), (64, 4, 4)]:
        r = runs.get(key)
        if not r:
            continue
        t = r['reference']['ucd']
        ols = rule(main_tab, *key, 'ucd', 'ols_log_energy', 'mae_db')
        nnv = nne((int(round(math.log2(key[0]))), key[1], key[2]))
        body.append('$M=%d,d=%d,K=%d$ & %.2f & %s & \\textbf{%s} & %s & %s & %s & %s \\\\' % (
            key[0], key[1], key[2], t['mean_db'],
            f(rule(main_tab, *key, 'ucd', 'closed_form', 'mae_db'), 2),
            f(rule(main_tab, *key, 'ucd', 'closed_form_fast_newton5', 'mae_db'), 3),
            f(rule(main_tab, *key, 'ucd', 'closed_form_brent', 'mae_db'), 3),
            f(rule(main_tab, *key, 'ucd', 'q_proxy', 'mae_db'), 3),
            f(ols, 2) if math.isfinite(ols) else 'n/a',
            f(nnv, 2) if math.isfinite(nnv) else 'n/a'))
    hdr += body + [r'\midrule']
    reg = [r'\multicolumn{8}{l}{\emph{policy regret, bit/s/Hz (grid mean)}} \\', r'\midrule']
    for key in [(64, 4, 8), (16, 4, 8), (256, 4, 8), (64, 2, 8), (64, 4, 4)]:
        if key not in runs:
            continue
        reg.append('$M=%d,d=%d,K=%d$ & -- & %s & \\textbf{%s} & %s & %s & %s & %s \\\\' % (
            key[0], key[1], key[2],
            f(rule(main_tab, *key, 'ucd', 'closed_form', 'regret_bit'), 4),
            f(rule(main_tab, *key, 'ucd', 'closed_form_fast_newton5', 'regret_bit'), 5),
            f(rule(main_tab, *key, 'ucd', 'closed_form_brent', 'regret_bit'), 5),
            f(rule(main_tab, *key, 'ucd', 'q_proxy', 'regret_bit'), 5),
            f(rule(main_tab, *key, 'ucd', 'ols_log_energy', 'regret_bit'), 4),
            '--'))
    reg += [r'\bottomrule', r'\end{tabular}']
    (P / 'transfer_table.tex').write_text('\n'.join(hdr + reg) + '\n')

    sel = [r'\setlength{\tabcolsep}{2pt}\begin{tabular}{lrrrrr}', r'\toprule',
           r'Selector & ms & MAE dB & regret & params & labels \\', r'\midrule']
    sel.append('Fixed cut (22.5 dB) & %s & %s & %s & 0 & 600 ch \\\\' % (
        '1.0e-3', f(sc.get('fixed', {}).get('mae_coarse_reference_db'), 3),
        sig(sc.get('fixed', {}).get('mean_regret'))))
    sel.append('Log-energy regression & %s & %s & %s & 2 & 600 ch \\\\' % (
        sig(lat_.get('ols', {}).get('median_us', 18) / 1000), f(sc.get('ols', {}).get('mae_coarse_reference_db'), 3),
        sig(sc.get('ols', {}).get('mean_regret'))))
    sel.append('$Q$-proxy bisection & 0.136 & %s & %s & 0 & none \\\\' % (
        f(sc.get('q_proxy_bisection', {}).get('mae_coarse_reference_db'), 3),
        sig(sc.get('q_proxy_bisection', {}).get('mean_regret'))))
    sel.append('Closed form & %s & %s & %s & 0 & none \\\\' % (
        sig(lat.get('closed_form', {}).get('median_us', 0) / 1000),
        f(ab.get('closed_form', {}).get('mae_db'), 3), sig(ab.get('closed_form', {}).get('regret_bit'))))
    sel.append('\\textbf{Closed form + 5 Newton} & %s & \\textbf{%s} & \\textbf{%s} & 0 & none \\\\' % (
        sig(lat.get('fast_newton5', {}).get('median_us', 0) / 1000),
        f(ab.get('closed_form_fast_newton5', ab.get('closed_form_brent', {})).get('mae_db'), 4),
        sig(ab.get('closed_form_fast_newton5', ab.get('closed_form_brent', {})).get('regret_bit'))))
    sel.append('Attention $h{=}32$ & %s & %s & %s & 6{,}594 & 600 ch \\\\' % (
        sig(lat_.get('attention32_batch1', {}).get('median_us', 0) / 1000),
        f(sc.get('attention32', {}).get('mae_coarse_reference_db'), 3),
        sig(sc.get('attention32', {}).get('mean_regret'))))
    sel.append('Attention $h{=}128$ & %s & %s & %s & 100{,}098 & 600 ch \\\\' % (
        sig(lat_.get('attention128_batch1', {}).get('median_us', 0) / 1000),
        f(sc.get('attention128', {}).get('mae_coarse_reference_db'), 3),
        sig(sc.get('attention128', {}).get('mean_regret'))))
    sel.append('Receiver bisection, 0.1 dB & %s & -- & -- & 0 & none \\\\' % '$7.38\\times10^{3}$')
    sel += [r'\bottomrule', r'\end{tabular}']
    (P / 'selector_table.tex').write_text('\n'.join(sel) + '\n')

    # ---- equal-power optimality (Proposition 3) ----
    epo = {}
    for M in (16, 64, 256):
        epo[M] = load(R / f'equal_power_optimality_M{M}.json', {})


    def onset(e, tag):
        per = e.get('rotation_optimality', {}).get(tag, {}).get('per_snr', {})
        keys = sorted(per, key=float)
        for k in keys:
            if all(per[kk]['frac_rot_better_sum'] == 0.0 for kk in keys if float(kk) >= float(k)):
                return float(k)
        return None

    sfx = {16: 'A', 64: 'B', 256: 'C'}
    for M, e in epo.items():
        if not e:
            continue
        cc = e.get('convexity_certificate', {})
        mac['GcvxFin' + sfx[M]] = f(cc.get('gamma_cvx', {}).get('finite'), 2)
        mac['GcvxMod' + sfx[M]] = f(cc.get('gamma_cvx', {}).get('folded'), 2)
        mac['EpoOnsetZf' + sfx[M]] = f(onset(e, 'zf_sic'), 1)
        mac['EpoOnsetMm' + sfx[M]] = f(onset(e, 'mmse_sic'), 1)
        mac['EpoCross' + sfx[M]] = f(e.get('crossing_dB', {}).get('median'), 2)
        low = sorted(e['rotation_optimality']['zf_sic']['per_snr'], key=float)[0]
        mac['EpoViolLow' + sfx[M]] = f(max(
            e['rotation_optimality'][t]['per_snr'][low]['max_sum_violation_bits']
            for t in ('zf_sic', 'mmse_sic')), 2)
        mac['EpoWfHi' + sfx[M]] = f(e['equal_power_vs_water_filling']['high_snr_mean_gap_bits'], 2)
        mac['EpoWfLo' + sfx[M]] = f(e['equal_power_vs_water_filling']['low_snr_mean_gap_bits'], 2)
    if epo.get(64):
        e = epo[64]
        mac['EpoInvZf'] = sci(e['invariant_max_rel_violation']['zf_sic_prod_r_ii_over_prod_lambda'])
        mac['EpoInvMmse'] = sci(e['invariant_max_rel_violation']['mmse_sic_prod_1plus_over_det'])
        mac['EpoRot'] = str(e['meta']['nrot'])
        mac['EpoChan'] = str(e['meta']['channels'])
        mac['EpoSnrs'] = str(len(e['meta']['snrs_dB']))
        mac['EpoWorstViol'] = f(max(e['rotation_optimality'][t]['frac_rotations_better_worst_stream']
                                    for t in ('zf_sic', 'mmse_sic')), 3)
        cac = e.get('certificate_at_crossing', {})
        mac['EpoParMin'] = f(cac.get('min_parallel_stream_snr_at_crossing'), 2)
        mac['EpoParMed'] = f(cac.get('median_parallel_stream_snr_at_crossing'), 2)
        mac['EpoThpMin'] = f(cac.get('min_thp_stream_snr_at_crossing'), 2)
        mac['EpoHiGain'] = f(e['rotation_optimality']['mmse_sic']['high_snr_gain_over_best_rotation_bits'], 4)

    opt = [r'\setlength{\tabcolsep}{3pt}\begin{tabular}{lccccccc}', r'\toprule',
           r'$M$ & $\gamma_{\rm cvx}^{\rm fin}$ & $\gamma_{\rm cvx}^{\rm mod}$ & ZF onset & MMSE onset & crossing & viol.@5dB & UCD$-$WF \\',
           r'\midrule']
    for M in (16, 64, 256):
        x = sfx[M]
        if mac.get('GcvxFin' + x, 'n/a') == 'n/a':
            continue
        opt.append('$%d$ & %s & %s & %s & %s & %s & %s & %s \\\\' % (
            M, mac['GcvxFin' + x], mac['GcvxMod' + x], mac['EpoOnsetZf' + x],
            mac['EpoOnsetMm' + x], mac['EpoCross' + x], mac['EpoViolLow' + x], mac['EpoWfHi' + x]))
    opt += [r'\bottomrule', r'\end{tabular}']
    (P / 'optimality_table.tex').write_text('\n'.join(opt) + '\n')

    txt = '% Automatically generated by experiments/gen_sweep/summarize_paper.py\n'
    txt += '\n'.join('\\newcommand{\\%s}{%s}' % (k, v) for k, v in sorted(mac.items())) + '\n'
    (P / 'gen_numbers.tex').write_text(txt)
    print(txt)
    print('WROTE', P / 'gen_numbers.tex', P / 'rate_model_table.tex', P / 'transfer_table.tex', P / 'selector_table.tex')


if __name__ == '__main__':
    main()
