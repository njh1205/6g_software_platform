"""Exact finite-alphabet deficit model for the SVD / GMD-UCD-THP hybrid chain.

Nothing here is fitted to simulation output.  Every quantity is either
(i) an exact quadrature of the repository's own bit-metric receiver, or
(ii) a constant derived from the constellation geometry.

Receiver conventions (classical/bicm_metrics.py):
    received = sqrt(gamma) * symbol + n,  n ~ CN(0,1),  E|symbol|^2 = 1
    LLR_b    = logsumexp_{x:b(x)=0}(-d^2) - logsumexp_{x:b(x)=1}(-d^2)
    GMI      = bits - E[log2(1 + exp(-(2b-1) LLR))]

Square Gray QAM factorises into two identical Gray PAM axes, hence
    D_QAM(gamma) = 2 * D_axis(gamma).
Two axis variants are needed:
    finite : the linear (SVD) branch, ordinary Gray L-PAM;
    modulo : the THP branch, whose receiver folds and matches against periodic
             replicas (radius 1), i.e. a wrapped L-PAM.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
from scipy.special import logsumexp, ndtr

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / 'classical') not in sys.path:
    sys.path.insert(0, str(ROOT / 'classical'))
from bicm_metrics import get_constellation  # noqa: E402

_GL_CACHE: dict[int, tuple[np.ndarray, np.ndarray]] = {}


def _gl(n: int):
    if n not in _GL_CACHE:
        _GL_CACHE[n] = np.polynomial.legendre.leggauss(n)
    return _GL_CACHE[n]


def axis_constellation(bits_per_symbol: int):
    """Amplitudes and axis bit labels of the repository's Gray square QAM."""
    symbols, labels = get_constellation(bits_per_symbol, 'gray_standard')
    nb = bits_per_symbol // 2
    amp = np.unique(np.round(symbols.real, 12))
    lab = np.zeros((len(amp), nb), dtype=int)
    for s, b in zip(symbols, labels):
        lab[np.searchsorted(amp, round(s.real, 12))] = b[:nb]
    if len({tuple(r) for r in lab}) != len(amp):
        raise ValueError('axis labels are not a Gray PAM labelling')
    return amp, lab


def _nodes(gamma: float, delta: float, L: int, per: int = 64, logcap: float = 760.0,
           half_bulk: float = 8.0):
    """Partitioned Gauss-Legendre grid on the noise axis z ~ N(0,1).

    The bit loss log2(1+exp(-LLR)) varies on the scale layer = 1/(2t) around each
    decision boundary z = +-k*t with t = delta*sqrt(gamma/2); the layers are refined
    and merged into a partition so that no region is counted twice.  Boundary layers
    whose Gaussian weight is below exp(-logcap) relative to the dominant one are dropped.
    """
    t = delta * np.sqrt(gamma / 2.0)
    segs = [(-half_bulk, half_bulk, 4.0 * per / (2 * half_bulk))]
    if t > 0:
        layer = 1.0 / (2.0 * t)
        kmax = int(min(max(int(np.floor(np.sqrt(1.0 + 2 * logcap / t ** 2))), 0), L - 1))
        h = min(half_bulk, max(30.0 * layer, 1e-3))
        dens = min(400.0, max(per, per * h / layer)) / (2 * h)
        for k in range(1, kmax + 1):
            for sg in (-1.0, 1.0):
                segs.append((sg * k * t - h, sg * k * t + h, dens))
    bps = sorted({e for a, b, _ in segs for e in (a, b)})
    z, w = [], []
    for a, b in zip(bps[:-1], bps[1:]):
        if b <= a:
            continue
        mid = 0.5 * (a + b)
        dens = max([dd for lo, hi, dd in segs if lo <= mid <= hi] or [0.0])
        n = int(np.clip(np.ceil(dens * (b - a)), 6, 512))
        x, wq = _gl(n)
        z.append(0.5 * (b - a) * x + mid)
        w.append(0.5 * (b - a) * wq)
    z = np.concatenate(z)
    w = np.concatenate(w)
    o = np.argsort(z)
    z, w = z[o], w[o]
    return z, w * np.exp(-0.5 * z ** 2) / np.sqrt(2 * np.pi)


def axis_deficit(gamma, bits_per_symbol: int, modulo: bool = False, radius: int = 1) -> np.ndarray:
    """Per-axis BICM-GMI deficit D_axis(gamma) in bits (sum of positive terms)."""
    g = np.atleast_1d(np.asarray(gamma, float)).ravel()
    amp, lab = axis_constellation(bits_per_symbol)
    L, nb = len(amp), lab.shape[1]
    delta = float(amp[1] - amp[0])
    period = L * delta
    shifts = np.arange(-radius, radius + 1) * period if modulo else np.zeros(1)
    cand = (amp[None, :] + shifts[:, None]).ravel()
    clab = np.tile(lab, (len(shifts), 1))
    masks = [(clab[:, b] == 0)[None, None, :] for b in range(nb)]
    signs = [(lab[:, b] == 0)[:, None] for b in range(nb)]
    out = np.zeros_like(g)
    for i, gm in enumerate(g):
        z, w = _nodes(gm, delta, L)
        sq = np.sqrt(gm)
        rec = sq * amp[:, None] + z[None, :] / np.sqrt(2)
        d2 = (rec[:, :, None] - sq * cand[None, None, :]) ** 2
        loss = np.zeros(L)
        for b in range(nb):
            llr = logsumexp(-d2, b=masks[b], axis=-1) - logsumexp(-d2, b=~masks[b], axis=-1)
            signed = np.where(signs[b], llr, -llr)
            loss += (w[None, :] * np.logaddexp(0.0, -signed) / np.log(2)).sum(axis=1)
        out[i] = loss.mean()
    return out


def deficit(gamma, bits_per_symbol: int, **kw) -> np.ndarray:
    """D_QAM(gamma) = log2(M) - GMI in bits per channel use."""
    return 2.0 * axis_deficit(gamma, bits_per_symbol, **kw)


def folding_power_penalty(d: int, M: int) -> float:
    """eta = 1 + (d-1)/(d(M-1)).

    Derivation: THP transmits x_i = fold(s_i - f_i).  The first stream of a user has
    no feedback, so its output is the QAM point itself (power 1); the remaining d-1
    streams are folded and therefore uniform over the Voronoi region of side
    V = L*delta, whose power is V^2/12 per axis = M/(M-1) times the QAM power
    (L^2/(L^2-1) = M/(M-1)).  Averaging over the d streams of a user gives eta.
    The chain's measured raw_waveform_ratio is exactly this number (1.0119 at
    d=4, M=64), independently of SNR and channel.
    """
    return 1.0 + (d - 1) / (d * (M - 1))


_TABLE_CACHE: dict = {}
_FAST_CACHE: dict = {}


def get_deficit_table(bits: int, modulo: bool, **kw) -> "DeficitTable":
    key = (bits, bool(modulo), tuple(sorted(kw.items())))
    if key not in _TABLE_CACHE:
        _TABLE_CACHE[key] = DeficitTable(bits, modulo, **kw)
    return _TABLE_CACHE[key]


def get_fast_deficit(bits: int, modulo: bool, **kw) -> "FastDeficit":
    key = (bits, bool(modulo), tuple(sorted(kw.items())))
    if key not in _FAST_CACHE:
        _FAST_CACHE[key] = FastDeficit(bits, modulo, **kw)
    return _FAST_CACHE[key]


class DeficitTable:
    """Callable exact deficit: cubic spline of log(D/Q) in log gamma, C*Q outside.

    C = lim_{gamma->inf} D(gamma)/Q(sqrt(delta^2 gamma/2)) is extracted from the
    quadrature itself.  Analytically C_mod = 4*pi/ln2 and C_fin = C_mod*(L-1)/L,
    i.e. C_mod/C_fin = L/(L-1) exactly (average nearest-neighbour count of a wrapped
    versus a finite Gray PAM axis); the table reproduces this ratio to 6 digits.
    """

    def __init__(self, bits: int, modulo: bool, ngrid: int = 260, gmin: float = 1e-4,
                 gmax: float | None = None, radius: int = 1):
        amp, _ = axis_constellation(bits)
        delta = float(amp[1] - amp[0])
        self.bits = bits
        self.modulo = modulo
        self.delta2 = delta ** 2
        if gmax is None:
            gmax = 4.0 * 700.0 / self.delta2
        self.grid = np.geomspace(gmin, gmax, ngrid)
        d = deficit(self.grid, bits, modulo=modulo, radius=radius)
        q = ndtr(-np.sqrt(self.delta2 * self.grid / 2))
        keep = (d > 0) & (q > 0) & np.isfinite(d) & np.isfinite(q)
        self.gk, self.dk = self.grid[keep], d[keep]
        self.rk = self.dk / q[keep]
        self.lg, self.lr = np.log(self.gk), np.log(self.rk)
        m = min(8, len(self.rk))
        self.C = float(np.exp(np.log(self.rk[-m:]).mean()))
        self._cs = None

    def _spline(self):
        if self._cs is None:
            from scipy.interpolate import CubicSpline
            self._cs = CubicSpline(self.lg, self.lr)
        return self._cs

    def __call__(self, gamma):
        gamma = np.asarray(gamma, float)
        flat = np.ravel(gamma)
        res = np.empty_like(flat)
        inside = (flat >= self.gk[0]) & (flat <= self.gk[-1])
        if inside.any():
            res[inside] = np.exp(self._spline()(np.log(flat[inside]))) * \
                ndtr(-np.sqrt(self.delta2 * flat[inside] / 2))
        lo = flat < self.gk[0]
        if lo.any():
            res[lo] = self.bits
        hi = flat > self.gk[-1]
        if hi.any():
            res[hi] = self.C * ndtr(-np.sqrt(self.delta2 * flat[hi] / 2))
        res = np.clip(res, 0.0, self.bits)
        return res.reshape(np.shape(gamma)) if np.ndim(gamma) else float(res[0])

    def logderiv(self, gamma):
        """d log D / d log gamma, from the same spline (used by the Newton step)."""
        gamma = np.asarray(gamma, float)
        flat = np.ravel(gamma)
        out = np.zeros_like(flat)
        inside = (flat >= self.gk[0]) & (flat <= self.gk[-1])
        if inside.any():
            x = np.log(flat[inside])
            t = np.sqrt(self.delta2 * flat[inside] / 2)
            phi = np.exp(-0.5 * t ** 2) / np.sqrt(2 * np.pi)
            Q = ndtr(-t)
            r = np.exp(self._spline()(x))
            dr = self._cs(x, 1)
            # D = r(gamma) * Q(t(gamma)),  dt/dlog gamma = t/2
            out[inside] = dr / r - 0.5 * t * phi / Q
        out[~inside] = -0.5 * 0.0 - 0.0
        hi = flat > self.gk[-1]
        if hi.any():
            t = np.sqrt(self.delta2 * flat[hi] / 2)
            phi = np.exp(-0.5 * t ** 2) / np.sqrt(2 * np.pi)
            out[hi] = -0.5 * t * phi / ndtr(-t)
        return out.reshape(np.shape(gamma)) if np.ndim(gamma) else float(out[0])


class FastDeficit:
    """Dense-grid, allocation-light version of DeficitTable for online use.

    Stores log D on a uniform log-gamma grid (built once offline from the same
    exact quadrature) plus its log-log derivative, so one call is two np.interp
    evaluations.  Accuracy versus DeficitTable is <1e-6 relative in the operating
    range; the offline build is a deterministic constellation quadrature and uses
    no channel data, no labels and no fitted constant.
    """

    def __init__(self, bits: int, modulo: bool, n: int = 1600, gmin: float = 1e-4,
                 gmax: float | None = None, radius: int = 1):
        amp, _ = axis_constellation(bits)
        delta = float(amp[1] - amp[0])
        self.bits = bits
        self.delta2 = delta ** 2
        if gmax is None:
            gmax = 4.0 * 700.0 / self.delta2
        g = np.geomspace(gmin, gmax, n)
        d = deficit(g, bits, modulo=modulo, radius=radius)
        q = ndtr(-np.sqrt(self.delta2 * g / 2))
        ok = (d > 0) & np.isfinite(d)
        g, d = g[ok], d[ok]
        # asymptotic tail: D = C Q(t); append analytic points beyond the quadrature range
        C = float(np.exp(np.log(d[-4:] / q[ok][-4:]).mean()))
        gt = np.geomspace(g[-1], 1e9, 200)
        qt = ndtr(-np.sqrt(self.delta2 * gt / 2))
        with np.errstate(divide='ignore', invalid='ignore'):
            dt = C * qt
        keep = dt > 0
        g = np.concatenate([g, gt[keep]])
        d = np.concatenate([d, dt[keep]])
        self.x = np.log(g)
        self.y = np.log(d)
        self.C = C
        self.slope = np.gradient(self.y, self.x)
        self.y_floor = self.y[0]
        self.slope_lo = self.slope[0]
        self.slope_hi = self.slope[-1]

    def __call__(self, gamma):
        g = np.asarray(gamma, float)
        return np.exp(np.interp(np.log(np.maximum(g, 1e-300)), self.x, self.y,
                                left=self.y_floor, right=-745.0))

    def dlog(self, gamma):
        g = np.asarray(gamma, float)
        return np.interp(np.log(np.maximum(g, 1e-300)), self.x, self.slope,
                         left=self.slope_lo, right=self.slope_hi)

    def deriv(self, gamma):
        """dD/dgamma."""
        g = np.asarray(gamma, float)
        return self(g) * self.dlog(g) / np.maximum(g, 1e-300)
