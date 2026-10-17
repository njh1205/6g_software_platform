"""Aggregate the paired CDL-A evaluation: policies, learned switching,
bootstrap CIs, spectral diagnostics, figures, machine-readable summary.
Runs locally on the compact npz produced by collect.py. Read-only w.r.t. the
raw evaluator output; no results are recomputed or altered here."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

METHODS = ['svd', 'gmd', 'ucd', 'rzf']      # replaced from the npz in load()
K_USERS, D_STREAMS = 8, 4                    # configuration of the CDL-A pool
TOTAL_STREAMS = K_USERS * D_STREAMS
SW = ['svd', 'gmd', 'ucd']                  # branches covered by the theory
LIN = 'rzf'


# ---------------------------------------------------------------- data loading
def load(path):
    global METHODS
    z = np.load(path, allow_pickle=False)
    METHODS = [str(x) for x in z['methods']]
    d = {k: z[k] for k in ['rate', 'ber', 'features', 'nmse', 'diag']}
    d['snrs'] = np.asarray(z['snrs'], float)
    d['channels'] = np.asarray(z['channels'])
    d['modes'] = [str(x) for x in z['modes']]
    d['splits'] = {s: np.asarray(z[s + '_indices']) for s in ['train', 'validation', 'test']}
    d['meta'] = {'pool_sha256': str(z['pool_sha256']), 'config_sha256': str(z['config_sha256'])}
    pos = {int(c): i for i, c in enumerate(d['channels'])}
    d['pos'] = {}
    for s, ix in d['splits'].items():
        keep = [i for i in ix if int(i) in pos]
        d['splits'][s] = np.array(keep, int)
        d['pos'][s] = np.array([pos[int(i)] for i in keep], int)
    return d


def sub(d, mode, positions):
    mi = d['modes'].index(mode)
    return {k: d[k][mi][positions] for k in ['rate', 'ber', 'features', 'nmse', 'diag']}


def M(name):
    return METHODS.index(name)


# ------------------------------------------------------------------- policies
def gu(rate):
    return np.maximum(rate[..., M('gmd')], rate[..., M('ucd')])


def switch_rate(rate, snrs, tau):
    """SVD below tau, best of GMD/UCD at or above tau."""
    return np.where(snrs >= tau, gu(rate), rate[..., M('svd')])


def two_threshold_rate(rate, snrs, tau0, tau1):
    """Linear RZF below tau0, SVD in between, GMD/UCD above tau1."""
    out = np.where(snrs >= tau1, gu(rate), rate[..., M('svd')])
    return np.where(snrs < tau0, rate[..., M(LIN)], out)


def taus_of(snrs):
    return [-np.inf] + list(np.asarray(snrs, float)) + [np.inf]


def policy_set(rate, snrs):
    p = {m: rate[..., M(m)] for m in METHODS if np.isfinite(rate[..., M(m)]).all()}
    have = lambda m: m in p
    if all(have(m) for m in SW):
        p['oracle_struct'] = np.max(np.stack([p[m] for m in SW if have(m)]), axis=0)
    p['oracle_all'] = np.max(np.stack([p[m] for m in METHODS if have(m)]), axis=0)
    p['gmd_ucd_best'] = gu(rate)
    if have('svd'):
        p['fixed_cut'] = switch_rate(rate, snrs, np.nan)   # placeholder, filled by caller
    return p


def fit_cuts(rate, snrs):
    """Best (tau0, tau1) of the three-regime rule and best tau of the SVD/GMD
    rule, both by exhaustive grid search on the given channels."""
    T = taus_of(snrs)
    best1, b1 = None, -np.inf
    best2, b2 = None, -np.inf
    for t1 in T:
        v = switch_rate(rate, snrs, t1).sum()
        if v > b1:
            b1, best1 = v, t1
    for t0 in T:
        for t1 in T:
            if t0 > t1:
                continue
            v = two_threshold_rate(rate, snrs, t0, t1).sum()
            if v > b2:
                b2, best2 = v, (t0, t1)
    return best1, best2


def best_cut_per_channel(rate, snrs):
    """Per-channel best single crossing SNR (upper envelope over the grid)."""
    svd = rate[..., M('svd')]
    g = gu(rate)
    T = taus_of(snrs)
    stack = np.stack([np.where(snrs >= t, g, svd) for t in T], axis=-1)
    tot = stack.sum(axis=1)
    j = np.argmax(tot, axis=1)
    return np.array([T[x] for x in j]), tot.max(axis=1)


def standardizer(x):
    mu = x.mean(0)
    sd = x.std(0)
    sd = np.where(sd < 1e-6, 1.0, sd)   # near-constant tokens are left centred
    return mu, sd


# ------------------------------------------------------- learned switching MLP
class MLP:
    def __init__(self, nin, hid, nout, seed=0):
        rng = np.random.default_rng(seed)
        self.W, self.b = [], []
        dims = [nin] + list(hid) + [nout]
        for a, c in zip(dims[:-1], dims[1:]):
            self.W.append(rng.standard_normal((a, c)) * np.sqrt(2.0 / a))
            self.b.append(np.zeros(c))

    def __call__(self, x):
        h = x
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = h @ W + b
            if i < len(self.W) - 1:
                h = np.maximum(h, 0.0)
        return h

    def fit(self, x, y, w=None, epochs=400, lr=1e-3, bs=512, seed=0, clip=5.0):
        n = len(x)
        nout = self.b[-1].shape[0]
        w = np.ones(n) if w is None else w / max(w.mean(), 1e-12)
        y1 = np.eye(nout)[y]
        mW = [np.zeros_like(W) for W in self.W]
        mb = [np.zeros_like(b) for b in self.b]
        rng = np.random.default_rng(seed)
        for ep in range(1, epochs + 1):
            perm = rng.permutation(n)
            for s in range(0, n, bs):
                sl = perm[s:s + bs]
                xs, ys, ws = x[sl], y1[sl], w[sl]
                acts, zs, h = [], [], xs
                for i, (W, b) in enumerate(zip(self.W, self.b)):
                    z = h @ W + b
                    zs.append(z)
                    h = np.maximum(z, 0.0) if i < len(self.W) - 1 else z
                    acts.append(h)
                p = np.exp(h - h.max(axis=1, keepdims=True))
                p /= p.sum(axis=1, keepdims=True)
                g = (p - ys) * ws[:, None] / len(sl)
                gW, gb = [None] * len(self.W), [None] * len(self.W)
                for i in reversed(range(len(self.W))):
                    ain = xs if i == 0 else acts[i - 1]
                    gW[i] = ain.T @ g
                    gb[i] = g.sum(axis=0)
                    if i > 0:
                        g = (g @ self.W[i].T) * (zs[i - 1] > 0)
                bc = 1 - 0.9 ** ep
                for i in range(len(self.W)):
                    gn = np.linalg.norm(gW[i])
                    if gn > clip:
                        gW[i] *= clip / gn
                        gb[i] *= clip / max(gn, 1e-12)
                    mW[i] = 0.9 * mW[i] + 0.1 * gW[i]
                    mb[i] = 0.9 * mb[i] + 0.1 * gb[i]
                    self.W[i] -= lr * mW[i] / bc
                    self.b[i] -= lr * mb[i] / bc
        return self

    def state(self):
        return {'W': [w.tolist() for w in self.W], 'b': [b.tolist() for b in self.b]}


def _pack_cls(S, snrs):
    n = S['rate'].shape[0]
    f = S['features'].reshape(n * len(snrs), -1)
    g = np.repeat(snrs[None, :] / 40.0, n, axis=0).reshape(-1, 1)
    r3 = S['rate'].reshape(n * len(snrs), len(METHODS))[:, [M(m) for m in SW]]
    return np.hstack([f, g]), r3.argmax(1), r3, n


def learned_switch(d, mode, seed=0, epochs=(100, 200, 400, 800)):
    snrs = d['snrs']
    S = {s: sub(d, mode, d['pos'][s]) for s in ['train', 'validation', 'test']}
    P = {k: _pack_cls(v, snrs) for k, v in S.items()}
    mu, sd = standardizer(P['train'][0])
    for k in P:
        P[k] = (np.clip((P[k][0] - mu) / sd, -8, 8),) + P[k][1:]
    xtr, ytr, rtr, _ = P['train']
    xva, yva, rva, _ = P['validation']
    xte, yte, rte, nte = P['test']
    cost = rtr.max(1) - rtr.min(1)
    w = 1.0 + cost / max(cost.mean(), 1e-12)
    best, bestreg, hist = None, np.inf, []
    for ep in epochs:
        net = MLP(xtr.shape[1], (48, 24), len(SW), seed=seed).fit(xtr, ytr, w, epochs=ep, seed=seed)
        pv = net(xva).argmax(1)
        reg = float(np.mean(rva.max(1) - rva[np.arange(len(pv)), pv]))
        acc = float((pv == yva).mean())
        hist.append({'epochs': ep, 'val_acc': acc, 'val_regret_bits': reg})
        if reg < bestreg:
            bestreg, best = reg, net
    pt = best(xte).argmax(1)
    rate = rte[np.arange(len(pt)), pt].reshape(nte, len(snrs))
    return dict(rate=rate, test_acc=float((pt == yte).mean()),
                test_regret_bits=float(np.mean(rte.max(1) - rte[np.arange(len(pt)), pt])),
                hist=hist, weights=best.state(), feat_mean=mu.tolist(), feat_std=sd.tolist())


def crossing_label(rate, snrs):
    """First grid SNR at which max(GMD,UCD) exceeds SVD; inf if never."""
    c = np.where(gu(rate) > rate[..., M('svd')], snrs[None, :], np.inf)
    return c.min(axis=-1)


def ols_threshold(d, mode):
    """Theory-motivated closed-form threshold predictor.

    Prop. 1-3 imply that the crossing happens at a critical per-stream SNR
    rho*lambda, i.e. tau_c = c0 - 10log10(AM) + (CSI-quality correction),
    where AM is the mean reduced-channel eigenvalue.  Fit that two-feature
    linear model on the train split, select nothing on test."""
    snrs = d['snrs']
    S = {s: sub(d, mode, d['pos'][s]) for s in ['train', 'validation', 'test']}

    def design(X):
        sp = spectral_metrics(X['features'])
        nmse = np.clip(sp['posterior_nmse'], 1e-9, 1)
        return np.column_stack([np.ones(len(nmse)),
                                -10 * np.log10(np.maximum(sp['am'], 1e-12)),
                                10 * np.log10(nmse)])

    Xtr, Xva, Xte = design(S['train']), design(S['validation']), design(S['test'])
    ytr, yva, yte = (crossing_label(S[k]['rate'], snrs) for k in ['train', 'validation', 'test'])
    ok = np.isfinite(ytr)
    beta, *_ = np.linalg.lstsq(Xtr[ok], ytr[ok], rcond=None)
    pred = lambda X: np.clip(X @ beta, snrs[0] - 2.5, snrs[-1] + 2.5)
    pv, pt = pred(Xva), pred(Xte)
    ov = np.isfinite(yva); ot = np.isfinite(yte)
    tau_grid = np.array([min(snrs, key=lambda s: abs(s - t)) for t in pt])
    rate = np.stack([switch_rate(S['test']['rate'][i], snrs, tau_grid[i]) for i in range(len(pt))])
    ss = float(1 - np.sum((yte[ot] - pt[ot]) ** 2) / np.sum((yte[ot] - yte[ot].mean()) ** 2)) if ot.sum() > 2 else float('nan')
    return dict(rate=rate, beta=beta.tolist(), tau_hat=tau_grid, tau_true=yte,
                train_mae_dB=float(np.mean(np.abs(ytr[ok] - pred(Xtr)[ok]))),
                val_mae_dB=float(np.mean(np.abs(yva[ov] - pv[ov]))) if ov.any() else None,
                test_mae_dB=float(np.mean(np.abs(yte[ot] - pt[ot]))) if ot.sum() else None,
                test_r2=ss, n_finite=int(ot.sum()),
                coverage=float(np.mean(np.abs(yte[ot] - pt[ot]) <= 2.5)) if ot.sum() else None)


def learned_threshold(d, mode, seed=0, epochs=(200, 400, 800)):
    snrs = d['snrs']
    S = {s: sub(d, mode, d['pos'][s]) for s in ['train', 'validation', 'test']}

    def pack(X):
        n = X['rate'].shape[0]
        f = X['features']                              # (n, n_snr, F)
        flat = np.hstack([f[:, 0], f.mean(1)])         # reference SNR + SNR-averaged tokens
        tau = crossing_label(X['rate'], snrs)
        lab = np.searchsorted(snrs, np.where(np.isinf(tau), snrs[-1] + 1, tau))
        return flat, np.minimum(lab, len(snrs)), tau, n

    tr = pack(S['train']); va = pack(S['validation']); te = pack(S['test'])
    mu, sd = standardizer(tr[0])
    tr, va, te = [(np.clip((x[0] - mu) / sd, -8, 8),) + x[1:] for x in [tr, va, te]]
    net, bestacc = None, -1
    for ep in epochs:
        m = MLP(tr[0].shape[1], (64, 32), len(snrs) + 1, seed=seed).fit(tr[0], tr[1], epochs=ep, seed=seed)
        acc = float((m(va[0]).argmax(1) == va[1]).mean())
        if acc > bestacc:
            bestacc, net = acc, m
    pred = net(te[0]).argmax(1)
    tau_hat = np.where(pred >= len(snrs), np.inf, snrs[np.minimum(pred, len(snrs) - 1)])
    rate = switch_rate(S['test']['rate'], snrs, np.inf)
    rate = np.stack([switch_rate(S['test']['rate'][i], snrs, t) for i, t in enumerate(tau_hat)])
    ok = np.isfinite(tau_hat) & np.isfinite(te[2])
    return dict(rate=rate, tau_hat=tau_hat, tau_true=te[2], val_acc=bestacc,
                test_acc=float((pred == te[1]).mean()),
                mae_dB=float(np.mean(np.abs(tau_hat[ok] - te[2][ok]))) if ok.any() else None,
                inf_agreement=float(np.mean(np.isfinite(tau_hat) == np.isfinite(te[2]))),
                n_finite=int(ok.sum()))


# -------------------------------------------------------------- spectral stats
def spectral_metrics(features, K=None, dd=4):
    """features: (n, n_snr, F) or (n, F); first K*d entries are log-singular
    values of the power-whitened BD reduced channels, user-major, sorted by
    user mean. Returns per-channel spectral summaries used by the theory."""
    f = np.asarray(features)
    if f.ndim == 3:
        f = f[:, 0]
    F = f.shape[1]
    nlog = F - 4
    K, dd = K_USERS, nlog // K_USERS
    assert K * dd == nlog, (K, dd, nlog)
    logs = f[:, :nlog].reshape(-1, K, dd)              # (n,K,d) log sigma
    s2 = np.exp(2 * logs)
    AM = s2.mean(-1)
    GM = np.exp(np.log(s2).mean(-1))
    mn = s2.min(-1)
    out = {}
    out['am'] = AM.mean(1)
    out['gm'] = GM.mean(1)
    out['amgm_gap'] = dd * (AM - GM).mean(1)           # summed over streams, averaged over users
    out['rel_amgm'] = ((AM - GM) / np.maximum(AM, 1e-12)).mean(1)
    out['exp_gap'] = ((GM - mn) / np.maximum(GM, 1e-12)).mean(1)
    out['spread_db'] = (10 * np.log10(np.maximum(AM, 1e-12) / np.maximum(GM, 1e-12))).mean(1)
    out['log_cond'] = f[:, nlog]
    out['log_cond_std'] = f[:, nlog + 1]
    out['posterior_nmse'] = f[:, nlog + 2]
    out['imperfect'] = f[:, nlog + 3]
    out['sigma_min2'] = mn.mean(1)
    return out


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float('nan'), 0
    return float(np.corrcoef(a, b)[0, 1]), len(a)


def spearman(a, b):
    ra = np.argsort(np.argsort(np.asarray(a, float)))
    rb = np.argsort(np.argsort(np.asarray(b, float)))
    return pearson(ra, rb)[0]


# --------------------------------------------------------------------- bootstrap
def boot_ci(x, stat, B=2000, seed=7):
    rng = np.random.default_rng(seed)
    n = x.shape[0]
    vals = np.array([stat(x[rng.integers(0, n, n)]) for _ in range(B)])
    return np.percentile(vals, [2.5, 97.5], axis=0)


def analyze(d, mode, B=2000, learn=True, seed=0, outdir='.'):
    snrs = d['snrs']
    te = sub(d, mode, d['pos']['test'])
    tr = sub(d, mode, d['pos']['train'])
    va = sub(d, mode, d['pos']['validation'])
    R = te['rate']
    n = R.shape[0]
    res = {'mode': mode, 'n_test': int(n), 'n_train': int(tr['rate'].shape[0]),
           'n_val': int(va['rate'].shape[0]), 'snrs': snrs.tolist(), 'methods': METHODS}
    # ---- thresholds fitted on train only
    tau1_tr, tau2_tr = fit_cuts(tr['rate'], snrs)
    tau1_va, tau2_va = fit_cuts(va['rate'], snrs)
    f = lambda t: None if not np.isfinite(t) else float(t)
    res['thresholds'] = {'train_tau': f(tau1_tr), 'train_tau0_tau1': [f(x) for x in tau2_tr],
                         'val_tau': f(tau1_va), 'val_tau0_tau1': [f(x) for x in tau2_va]}
    pol = {}
    for m in METHODS:
        if np.isfinite(R[..., M(m)]).all():
            pol[m] = R[..., M(m)]
    pol['gmd_ucd_best'] = gu(R)
    pol['oracle_struct'] = np.max(np.stack([pol[m] for m in SW if m in pol]), axis=0)
    pol['oracle_all'] = np.max(np.stack([pol[m] for m in METHODS if m in pol]), axis=0)
    pol['fixed_cut'] = switch_rate(R, snrs, tau1_tr)
    pol['fixed_cut_val'] = switch_rate(R, snrs, tau1_va)
    pol['three_regime'] = two_threshold_rate(R, snrs, *tau2_tr)
    bcut, _bcut_tot = best_cut_per_channel(R, snrs)
    pol['per_channel_best_cut'] = np.stack([np.where(snrs >= bcut[i], gu(R)[i], R[i, :, M('svd')]) for i in range(n)])
    if learn:
        lc = learned_switch(d, mode, seed=seed)
        lt = learned_threshold(d, mode, seed=seed)
        lo = ols_threshold(d, mode)
        pol['learned_cls'] = lc['rate']
        pol['learned_thr'] = lt['rate']
        pol['learned_ols'] = lo['rate']
        res['learned_ols'] = {k: lo[k] for k in ['beta', 'train_mae_dB', 'val_mae_dB',
                                                 'test_mae_dB', 'test_r2', 'n_finite', 'coverage']}
        res['learned_cls'] = {k: lc[k] for k in ['test_acc', 'test_regret_bits', 'hist']}
        res['learned_thr'] = {k: lt[k] for k in ['val_acc', 'test_acc', 'mae_dB', 'inf_agreement', 'n_finite']}
        res['learned_thr']['tau_hat'] = [f(x) for x in lt['tau_hat']]
        res['learned_thr']['tau_true'] = [f(x) for x in lt['tau_true']]
        Path(outdir).mkdir(parents=True, exist_ok=True)
        np.savez(Path(outdir) / f'learned_{mode}.npz',
                 **{f'W{i}': np.array(w) for i, w in enumerate(lc['weights']['W'])},
                 **{f'b{i}': np.array(x) for i, x in enumerate(lc['weights']['b'])},
                 feat_mean=np.array(lc['feat_mean']), feat_std=np.array(lc['feat_std']),
                 tau_hat=lt['tau_hat'], tau_true=lt['tau_true'])
    res['policies'] = {k: v.mean(axis=0).tolist() for k, v in pol.items()}
    res['ci'] = {}
    for k, v in pol.items():
        lo, hi = boot_ci(v, lambda x: x.mean(axis=0), B=B)
        res['ci'][k] = {'lo': np.asarray(lo).tolist(), 'hi': np.asarray(hi).tolist()}
    res['delta'] = {}
    base = pol['svd']
    for k, v in pol.items():
        if k == 'svd':
            continue
        diff = v - base
        lo, hi = boot_ci(diff, lambda x: x.mean(axis=0), B=B)
        res['delta'][k] = {'mean': diff.mean(axis=0).tolist(), 'lo': np.asarray(lo).tolist(),
                           'hi': np.asarray(hi).tolist(), 'win_frac': (diff > 0).mean(axis=0).tolist()}
    for ref in ['oracle_struct', 'oracle_all']:
        res.setdefault('regret_vs_' + ref, {})
        for k, v in pol.items():
            if k.startswith('oracle'):
                continue
            res['regret_vs_' + ref][k] = (pol[ref] - v).mean(axis=0).tolist()
    # ---- crossing statistics and the Lipschitz constant of Delta R
    cross = crossing_label(R, snrs)
    fin = np.isfinite(cross)
    dr = gu(R) - R[..., M('svd')]
    slope = np.abs(np.diff(dr, axis=1) / np.diff(snrs)[None, :])
    near = np.zeros_like(slope, bool)
    for i in range(n):
        if not fin[i]:
            continue
        j = int(np.searchsorted(snrs, cross[i]))
        near[i, max(0, j - 2):min(slope.shape[1], j + 1)] = True
    L = float(slope[near].max()) if near.any() else float('nan')
    Lmed = float(np.median(slope[near])) if near.any() else float('nan')
    res['crossing'] = {'frac': float(fin.mean()), 'median_dB': f(np.median(cross[fin])) if fin.any() else None,
                       'mean_dB': f(np.mean(cross[fin])) if fin.any() else None,
                       'std_dB': f(np.std(cross[fin])) if fin.any() else None,
                       'hist': np.histogram(cross[fin], bins=np.append(snrs, snrs[-1] + 2.5))[0].tolist(),
                       'never_frac': float((~fin).mean()), 'always_frac': float((cross <= snrs[0]).mean()),
                       'L_max_bits_per_dB': L, 'L_median_bits_per_dB': Lmed}
    # quadratic threshold-regret bound vs. measured regret of the learned cut
    if learn:
        err = lt['tau_hat'] - lt['tau_true']
        e2 = np.nanmean(np.where(np.isfinite(err), err ** 2, np.nan))
        meas = (pol['oracle_struct'] - pol['learned_thr']).mean(axis=0)
        res['crossing']['regret_bound_bits'] = float(0.5 * L * e2)
        res['crossing']['regret_bound_bits_Lmed'] = float(0.5 * Lmed * e2)
        res['crossing']['measured_regret_mean_bits'] = float(np.mean(meas))
        res['crossing']['tau_err_rms_dB'] = float(np.sqrt(e2))
    # ---- spectral diagnostics
    sp = spectral_metrics(te['features'])
    res['spectral'] = {k: np.nanmean(v).tolist() for k, v in sp.items()}
    corr = {}
    tgt = np.where(np.isfinite(cross), cross, np.nan)
    for k in ['rel_amgm', 'exp_gap', 'spread_db', 'log_cond', 'sigma_min2', 'am']:
        pr, nn = pearson(sp[k], tgt)
        corr[k] = {'pearson_tau_c': pr, 'spearman_tau_c': spearman(sp[k][np.isfinite(tgt)], tgt[np.isfinite(tgt)]),
                   'n': nn}
    # low-SNR first-order prediction: R_SVD - R_GMD ~ a1 * rho * sum_k d (AM-GM)
    a1 = np.log2(np.e)
    rho = 10 ** (snrs / 10) / TOTAL_STREAMS
    meas_gap = (R[..., M('svd')] - gu(R))          # (n, n_snr)
    pred_coef = sp['amgm_gap'] * K_USERS           # summed over users
    lowsnr = [i for i, s in enumerate(snrs) if s <= 12.5]
    c_meas = (meas_gap[:, lowsnr] / rho[lowsnr][None, :]).mean(1)
    corr['low_snr_amgm'] = {'pearson': pearson(pred_coef, c_meas)[0],
                            'spearman': spearman(pred_coef, c_meas),
                            'slope_fit': float(np.polyfit(pred_coef, c_meas, 1)[0]),
                            'a1_rho_units': 'per-stream rho', 'n': int(len(c_meas))}
    res['spectral_corr'] = corr
    res['ber'] = {m: te['ber'][..., M(m)].mean(axis=0).tolist() for m in METHODS if np.isfinite(te['ber'][..., M(m)]).all()}
    res['nmse'] = te['nmse'].mean(axis=0).tolist()
    res['diag'] = {m: {dn: np.nanmean(te['diag'][..., M(m), j]).tolist() for j, dn in enumerate(['iui_ratio', 'tri_res', 'min_gain', 'raw_waveform_ratio'])}
                   for m in METHODS if m != LIN and np.isfinite(te['diag'][..., M(m), 0]).all()}
    return res, pol, te


def clean(o):
    """Recursively map non-finite floats to None so the summary stays strict JSON."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    return o


def snr_saving(snrs, curve, targets):
    out = {}
    x = np.asarray(curve, float)
    for t in targets:
        if np.nanmax(x) < t:
            out[str(round(t, 1))] = None
            continue
        i = int(np.argmax(x >= t))
        out[str(round(t, 1))] = float(snrs[i]) if i == 0 else float(
            snrs[i - 1] + (t - x[i - 1]) * (snrs[i] - snrs[i - 1]) / (x[i] - x[i - 1]))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--outdir', required=True)
    p.add_argument('--modes', default='perfect,tracking,fixed')
    p.add_argument('--boot', type=int, default=2000)
    p.add_argument('--no-learn', action='store_true')
    p.add_argument('--no-fig', action='store_true')
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    d = load(a.data)
    allres = {'meta': d['meta'], 'n_channels': int(len(d['channels'])), 'methods': METHODS,
              'splits': {k: int(len(v)) for k, v in d['splits'].items()}, 'modes': {}}
    store = {}
    for mode in a.modes.split(','):
        if mode not in d['modes']:
            continue
        r, pol, te = analyze(d, mode, B=a.boot, learn=not a.no_learn, seed=a.seed, outdir=str(out))
        ceil = float(np.nanmax(te['rate']))
        r['ceiling_bits'] = ceil
        r['snr_saving'] = {k: snr_saving(d['snrs'], pol[k].mean(axis=0), [0.8 * ceil, 0.9 * ceil, 0.95 * ceil, 0.98 * ceil])
                           for k in pol}
        r['mean_rate'] = {k: float(np.mean(v)) for k, v in pol.items()}
        allres['modes'][mode] = r
        store[mode] = (pol, te)
        print(mode, 'thresholds', r['thresholds'], 'crossing', {k: r['crossing'][k] for k in
              ['frac', 'median_dB', 'std_dB', 'L_median_bits_per_dB']}, flush=True)
    (out / 'summary.json').write_text(json.dumps(clean(allres), indent=2, allow_nan=False))
    # markdown digest
    lines = [f"# WCL aggregate ({allres['n_channels']} channels, splits {allres['splits']}, methods {METHODS})", '']
    for mode, r in allres['modes'].items():
        lines += [f"## mode {mode}  ceiling={r['ceiling_bits']:.1f} bits  thresholds={r['thresholds']}", '',
                  '| SNR dB | ' + ' | '.join(r['policies']) + ' |', '|' + '---|' * (len(r['policies']) + 1)]
        for i, s in enumerate(r['snrs']):
            lines.append(f"| {s:.1f} | " + ' | '.join(f"{r['policies'][k][i]:.2f}" for k in r['policies']) + ' |')
        lines += ['', 'delta vs SVD (peak over SNR, 95% CI, win fraction):', '']
        for k, v in r['delta'].items():
            i = int(np.argmax(np.abs(v['mean'])))
            lines.append(f"- {k}: peak {v['mean'][i]:+.2f} bits @ {r['snrs'][i]:.1f} dB "
                         f"CI [{v['lo'][i]:+.2f},{v['hi'][i]:+.2f}] win {v['win_frac'][i]:.2f}")
        c = r['crossing']
        lines += ['', f"crossing: frac {c['frac']:.3f} median {c['median_dB']} std {c['std_dB']} "
                      f"L_med {c['L_median_bits_per_dB']:.3f} bits/dB", '']
        if 'regret_bound_bits' in c:
            lines.append(f"threshold regret: rms err {c['tau_err_rms_dB']:.2f} dB, "
                         f"quadratic bound {c['regret_bound_bits']:.3f} bits (L_med {c['regret_bound_bits_Lmed']:.3f}), "
                         f"measured {c['measured_regret_mean_bits']:.3f} bits")
        lines += ['', 'spectral correlations: ' + json.dumps(r['spectral_corr']), '',
                  'SNR saving (dB to reach target bits): ' + json.dumps(r['snr_saving']), '']
    (out / 'digest.md').write_text('\n'.join(lines))
    if not a.no_fig:
        import figures
        figures.make(d, store, allres, out)
    print('WROTE', out / 'summary.json')


if __name__ == '__main__':
    main()
