"""Training-free switching-threshold predictors and their learned baselines.

Notation (perfect CSI, shared RF-BD front end, K users, d streams per user,
square Gray M-QAM, total SNR P so that the per-stream reference SNR is
rho = P/(K d)):

    lam[k,i]  squared singular values of user k's power-whitened BD channel
    g[k]      geometric mean of lam[k,:]              (GMD/UCD equalised gain)
    eta       THP folding power penalty 1+(d-1)/(d(M-1))
    D_F, D_M  exact finite / modulo BICM-GMI deficit of the M-QAM
    u         delta^2 * rho / 4,  delta^2 = 6/(M-1)

Branch rates (validated against the physical receiver in run_generalisation.py):
    r_svd(rho) = K d log2(M) - sum_ki D_F(rho lam_ki)
    r_thp(rho) = K d log2(M) - d sum_k  D_M(rho g_k / eta)
The switching threshold is the unique root of r_thp - r_svd.
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

from deficit_model import DeficitTable, folding_power_penalty


def channel_quantities(lam):
    lam = np.asarray(lam, float)
    g = np.exp(np.log(lam).mean(axis=1))
    lmin = float(lam.min())
    gmin = float(g.min())
    m = float(np.sum(lam == lmin))
    return g, lmin, gmin, m


def equalised_gain(lam, rho, branch):
    """Per-user equalised THP gain at per-stream reference SNR rho.

    branch='gmd': geometric-mean diagonalisation, g_k = (prod_i lam_ki)^(1/d).
    branch='ucd': ideal MMSE-feedback equal SINR (Lemma 2 / product identity),
                  1 + u_k = (prod_i (1 + rho lam_ki))^(1/d).
    Both are then divided by the THP folding penalty eta by the caller.
    """
    lam = np.asarray(lam, float)
    if branch == 'gmd':
        return np.exp(np.log(lam).mean(axis=-1))
    if branch == 'ucd':
        rho = np.asarray(rho, float)
        return np.expm1(np.log1p(rho[..., None, None] * lam).mean(axis=-1))
    raise ValueError(branch)


class AnalyticThreshold:
    """Exact-deficit threshold predictor. No data, no training, no fitted constant."""

    def __init__(self, bits: int, K: int, d: int, ngrid: int = 400, branch: str = 'gmd'):
        self.bits = int(bits)
        self.M = 2 ** int(bits)
        self.L = int(np.sqrt(self.M))
        self.K = int(K)
        self.d = int(d)
        self.delta2 = 6.0 / (self.M - 1)
        self.eta = folding_power_penalty(self.d, self.M)
        self.branch = branch
        from deficit_model import get_deficit_table
        self.TF = get_deficit_table(self.bits, False, ngrid=ngrid)
        self.TM = get_deficit_table(self.bits, True, ngrid=ngrid)

    # ---------- rates ----------
    def rate_svd(self, rho, lam):
        """Modelled SVD-branch rate for one channel; rho scalar or (n_snr,) array."""
        rho = np.atleast_1d(np.asarray(rho, float))
        g = rho[:, None, None] * np.asarray(lam, float)[None]
        return self.bits * self.K * self.d - self.TF(g).sum(axis=(1, 2))

    def rate_thp(self, rho, lam, residual=None):
        """Modelled THP-branch rate for one channel; rho scalar or (n_snr,) array.

        residual: optional per-SNR uncancelled triangular-residual ratio (an algebraic
        by-product of the digital chain); it is treated as extra interference noise.
        """
        rho = np.atleast_1d(np.asarray(rho, float))
        if self.branch == 'gmd':
            g = equalised_gain(lam, rho[0], 'gmd')
            gam = rho[:, None] * g[None, :] / self.eta
        else:
            gam = np.atleast_2d(equalised_gain(lam, rho, 'ucd')) / self.eta
        if residual is not None:
            res = np.atleast_1d(np.asarray(residual, float))[:, None]
            gam = gam / (1.0 + gam * res ** 2)
        return self.bits * self.K * self.d - self.d * self.TM(gam).sum(axis=1)

    # ---------- gap in the u domain ----------
    def _gap(self, u, lam, g, with_deriv=False):
        rho = 4.0 * u / self.delta2
        gf = rho * lam
        gm = (rho * g / self.eta) if self.branch == 'gmd' else (
            np.expm1(np.log1p(rho * lam).mean(axis=1)) / self.eta)
        F = float(self.TF(gf).sum()) - self.d * float(self.TM(gm).sum())
        if not with_deriv:
            return F
        dF_dg_f = self.TF(gf) * self.TF.logderiv(gf) / gf
        dF_dg_m = self.TM(gm) * self.TM.logderiv(gm) / gm
        dF_du = (4.0 / self.delta2) * (float((dF_dg_f * lam).sum())
                                       - self.d * float((dF_dg_m * g / self.eta).sum()))
        return F, dF_du

    # ---------- predictors ----------
    def closed_form(self, lam):
        """Dominant-stream / dominant-user asymptotic balance (Theorem 2).

        u* = [ ln( d C_M / (m C_F) ) - 0.5 ln( g_min/(eta lam_min) ) ] / beta,
        beta = g_min/eta - lam_min,   tau = 10 log10( 4 K d (M-1) u* / 6 ).
        """
        g, lmin, gmin, m = channel_quantities(lam)
        beta = gmin / self.eta - lmin
        if beta <= 0:
            return np.nan, np.nan
        u = (np.log(self.d * self.TM.C / (m * self.TF.C))
             - 0.5 * np.log(gmin / (self.eta * lmin))) / beta
        if u <= 0:
            return np.nan, np.nan
        return self._db(u), u

    def newton(self, lam, iters: int = 4, span: float = 4.0):
        """Closed form + safeguarded Newton steps on the exact-deficit equation.

        The closed form brackets the root to within +-10log10(span^2) dB (measured
        5.2 dB worst case at M=64, d=4), so Newton is safeguarded inside
        [u*/span, u**span] and falls back to a bisection step when it leaves it.
        """
        tau0, u = self.closed_form(lam)
        if not np.isfinite(u):
            return np.nan, 0
        g, _, _, _ = channel_quantities(lam)
        lo, hi = u / span, u * span
        flo = self._gap(lo, lam, g)
        fhi = self._gap(hi, lam, g)
        if not (flo < 0.0 < fhi):
            return np.nan, 0
        used = 0
        for _ in range(iters):
            F, dF = self._gap(u, lam, g, with_deriv=True)
            if F > 0:
                hi = min(hi, u)
            else:
                lo = max(lo, u)
            if not np.isfinite(dF) or dF >= 0:
                un = 0.5 * (lo + hi)
            else:
                un = u - F / dF
                if not (lo < un < hi):
                    un = 0.5 * (lo + hi)
            used += 1
            if abs(un - u) < 1e-7 * u:
                u = un
                break
            u = un
        return self._db(u), used

    def scan_bracket(self, lam, g, n: int = 34, umax: float = 12.0):
        """Fallback bracket when the dominant-term balance is undefined (flat spectrum).

        Scans u on a fixed geometric grid and returns the first interval with a
        strict sign change of the exact-deficit gap.  These are exactly the
        ill-conditioned channels of Proposition 5 (both branches nearly equal),
        where a threshold error costs almost no rate.
        """
        us = np.geomspace(1e-4, umax, n)
        prev_u, prev_v = None, None
        for u in us:
            v = self._gap(u, lam, g)
            if prev_v is not None and prev_v < 0.0 < v:
                return prev_u, u
            prev_u, prev_v = u, v
        return None

    def local_root(self, lam, span: float = 60.0, xtol: float = 1e-10):
        """Closed form supplies a local bracket; Brent refines the exact root."""
        g, _, _, _ = channel_quantities(lam)
        tau0, u = self.closed_form(lam)
        lo = hi = None
        if np.isfinite(u):
            a, b = u / span, u * span
            if self._gap(a, lam, g) < 0.0 < self._gap(b, lam, g):
                lo, hi = a, b
        if lo is None:
            br = self.scan_bracket(lam, g)
            if br is None:
                return np.nan
            lo, hi = br
        return self._db(brentq(lambda x: self._gap(x, lam, g), lo, hi, xtol=xtol, rtol=1e-13))

    def _db(self, u):
        return 10.0 * np.log10(self.K * self.d * 4.0 * u / self.delta2)

    # ---------- baselines ----------
    def qproxy(self, lam, branch: str = 'gmd', grid=None):
        """Previous nearest-neighbour Q proxy (analytic_threshold.py), bisection."""
        def h(s):
            r = 10 ** (s / 10) / (self.K * self.d)
            svd = ndtr(-np.sqrt(self.delta2 * r * np.asarray(lam).ravel() / 2)).sum()
            if branch == 'gmd':
                gm = r * np.exp(np.log(lam).mean(axis=1)) / self.eta
            else:
                gm = np.expm1(np.log1p(r * np.asarray(lam)).mean(axis=1)) / self.eta
            thp = self.d * (self.L / (self.L - 1)) * ndtr(-np.sqrt(self.delta2 * gm / 2)).sum()
            return svd - thp
        grid = np.linspace(-10, 70, 161) if grid is None else grid
        v = np.array([h(x) for x in grid])
        c = np.where((v[:-1] < 0) & (v[1:] > 0))[0]
        if not len(c):
            return np.nan
        return float(brentq(h, grid[c[0]], grid[c[0] + 1]))


def reference_crossing(rates_a, rates_b, snrs):
    """Linear-interpolated upward crossing of rates_b - rates_a (b wins above it)."""
    y = np.asarray(rates_b) - np.asarray(rates_a)
    c = np.where((y[:-1] < 0) & (y[1:] > 0))[0]
    if len(c) == 0:
        return np.nan, 0
    j = c[0]
    tau = snrs[j] - y[j] * (snrs[j + 1] - snrs[j]) / (y[j + 1] - y[j])
    return float(tau), int(len(c))


class FastAnalyticThreshold(AnalyticThreshold):
    """Same mathematics, allocation-light online path.

    Uses the dense FastDeficit grids and a safeguarded Newton iteration with the
    analytic derivative, so a batch-one prediction is a handful of np.interp calls.
    Offline cost: one deterministic constellation quadrature per modulation order
    (no channels, no labels, no fitting).
    """

    def __init__(self, bits: int, K: int, d: int, branch: str = 'ucd', n: int = 1600):
        AnalyticThreshold.__init__(self, bits, K, d, branch=branch)
        from deficit_model import get_fast_deficit
        self.FF = get_fast_deficit(self.bits, False, n=n)
        self.FM = get_fast_deficit(self.bits, True, n=n)

    def prepare(self, lam):
        lam = np.asarray(lam, float)
        g = np.exp(np.log(lam).mean(axis=-1))
        lmin = float(lam.min())
        gmin = float(g.min())
        m = float(np.sum(lam == lmin))
        beta = gmin / self.eta - lmin
        u0 = np.nan
        if beta > 0:
            u0 = (np.log(self.d * self.TM.C / (m * self.TF.C))
                  - 0.5 * np.log(gmin / (self.eta * lmin))) / beta
        return dict(lam=lam.ravel(), g=g, lmin=lmin, gmin=gmin, m=m, beta=beta, u0=u0)

    def _gap_fast(self, u, p, deriv=False):
        rho = 4.0 * u / self.delta2
        gf = rho * p['lam']
        DF = self.FF(gf)
        F = float(DF.sum())
        if self.branch == 'gmd':
            gm = rho * p['g'] / self.eta
            dgm_du = p['g'] * 4.0 / (self.delta2 * self.eta)
        else:
            lam2 = p['lam_2d']
            one_p = 1.0 + rho * lam2
            mean_log = np.log(one_p).mean(axis=-1)
            gm = np.expm1(mean_log) / self.eta
            # d gamma_k / du = (1+u_k) * mean_i(lam/(1+rho lam)) * (4/delta^2) / eta
            dgm_du = np.exp(mean_log) * (lam2 / one_p).mean(axis=-1) * (4.0 / self.delta2) / self.eta
        DM = self.FM(gm)
        F -= self.d * float(DM.sum())
        if not deriv:
            return F
        dDF = DF * self.FF.dlog(gf) / gf
        dDM = DM * self.FM.dlog(gm) / gm
        dF = float((dDF * (4.0 / self.delta2) * p['lam']).sum()) \
            - self.d * float((dDM * dgm_du).sum())
        return F, dF

    def scan_bracket_fast(self, p, n: int = 34, umax: float = 12.0):
        us = np.geomspace(1e-4, umax, n)
        prev_u, prev_v = None, None
        for u in us:
            v = self._gap_fast(u, p)
            if prev_v is not None and prev_v < 0.0 < v:
                return prev_u, u
            prev_u, prev_v = u, v
        return None

    def root_fast(self, lam, iters: int = 5, span: float = 4.0):
        p = self.prepare(lam)
        if self.branch == 'ucd':
            p['lam_2d'] = np.asarray(lam, float)
        u = p['u0']
        lo = hi = None
        if np.isfinite(u) and u > 0:
            a, b = u / span, u * span
            if self._gap_fast(a, p) < 0.0 < self._gap_fast(b, p):
                lo, hi, u = a, b, u
        if lo is None:
            br = self.scan_bracket_fast(p)
            if br is None:
                return np.nan
            lo, hi = br
            u = float(np.sqrt(lo * hi))
        for _ in range(iters):
            F, dF = self._gap_fast(u, p, deriv=True)
            if F > 0:
                hi = u
            else:
                lo = u
            if not np.isfinite(dF) or dF <= 0:
                un = 0.5 * (lo + hi)
            else:
                un = u - F / dF
                if not (lo < un < hi):
                    un = 0.5 * (lo + hi)
            if abs(un - u) < 1e-8 * u:
                u = un
                break
            u = un
        return self._db(u)
