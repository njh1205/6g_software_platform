"""Equal-power optimality of the uniform (GMD/UCD) diagonalisation.

Supports Proposition 3 (equal-power optimality) of paper/tvt_long.

Input: the archived CDL-A reduced spectra of the WCL study,
paper/wcl/data/theory_lambdas.npz -> lam_svd = lambda_{k,i} of the RF-BD reduced
channel (40 channels x 8 users x 4 streams).  Verified here to be independent of
the SNR grid point and identical to sig_svd.

Nothing is fitted.  Every branch rate is the exact deficit quadrature of
deficit_model.py evaluated at the per-stream output SNR that linear algebra gives:

  parallel SVD, equal power      gamma_i = rho*lambda_i
  rotated ZF-SIC   (unitary Phi) gamma_i = rho*|r_ii|^2/eta,   B = L Phi = QR
  GMD (equal diagonal, ZF-SIC)   gamma_i = rho*g/eta,   g = (prod lambda_i)^(1/d)
  rotated MMSE-SIC (unitary Phi) 1+gamma_i*eta = |r_ii|^2,  Z = [sqrt(rho)B; I] = QR
  UCD (equal diagonal, MMSE-SIC) 1+gamma_i*eta = (prod(1+rho*lambda_i))^(1/d)
  water-filling on SVD           gamma_i = rho*p_i*lambda_i,  sum_i p_i = d

Reported: the two determinant invariants, max-min and sum-payload optimality of the
uniform diagonal over Haar-random rotations, the equal-power vs water-filling gap,
the SVD/THP crossing, and the log-SNR convexity certificate of the exact deficits.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from deficit_model import FastDeficit, folding_power_penalty  # noqa: E402

LAM = ROOT / "paper" / "wcl" / "data" / "theory_lambdas.npz"
K, D = 8, 4


def haar(n, rng, batch):
    """Batch of Haar unitaries, shape (batch, n, n)."""
    z = (rng.standard_normal((batch, n, n)) + 1j * rng.standard_normal((batch, n, n))) / np.sqrt(2)
    q, r = np.linalg.qr(z)
    d = np.diagonal(r, axis1=1, axis2=2)
    return q * (d / np.abs(d))[:, None, :]


def waterfill(l, budget):
    """Classic water-filling powers for gains l under total budget."""
    inv = 1.0 / np.maximum(l, 1e-12)
    order = np.argsort(-l)
    iv = inv[order]
    for n in range(len(l), 0, -1):
        nu = (budget + iv[:n].sum()) / n
        if nu > iv[n - 1]:
            p = np.zeros_like(l)
            p[order[:n]] = nu - iv[:n]
            return p
    return np.zeros_like(l)


def diag_sq(qr_r):
    return np.abs(np.diagonal(qr_r, axis1=-2, axis2=-1)) ** 2


def main(M=64, nrot=200, seed=0, snrs=None, out_file=None):
    t0 = time.time()
    data = np.load(LAM)
    grid = data["snrs"]
    lam_all = data["lam_svd"].reshape(len(data["channels"]), len(grid), K, D)
    sig_all = data["sig_svd"].reshape(lam_all.shape)
    lam_snr_dep = float(np.abs(lam_all - lam_all[:, :1]).max() / lam_all.mean())
    if snrs is None:
        sel = np.arange(len(grid))
    else:
        sel = np.array([int(np.argmin(np.abs(grid - s))) for s in snrs])
    grid = grid[sel]
    lam = lam_all[:, sel]                                     # (C,S,K,D)
    C, S = lam.shape[:2]
    rho = 10 ** (grid / 10) / (K * D)                          # per-stream budget
    bits = int(round(np.log2(M)))
    eta = folding_power_penalty(D, M)
    lam0 = lam[:, 0]                                           # SNR independent

    Dfin = FastDeficit(bits, modulo=False)
    Dmod = FastDeficit(bits, modulo=True)

    g = np.exp(np.log(lam0).mean(-1))                          # (C,K)
    L = np.sqrt(lam0)
    det1p = np.prod(1 + rho[None, :, None, None] * lam, -1)     # (C,S,K)
    ueq = det1p ** (1.0 / D) - 1.0

    rng = np.random.default_rng(seed)
    Phi = haar(D, rng, C * K * nrot).reshape(C, K, nrot, D, D)         # (C,K,R,D,D)
    B = L[:, :, None, :, None] * Phi                            # (C,K,R,D,D)

    # ZF-SIC rotations (SNR independent): gamma_i = rho*|r_ii|^2/eta
    rz = diag_sq(np.linalg.qr(B.reshape(-1, D, D))[1]).reshape(C, K, nrot, D)

    # MMSE-SIC rotations: augmented QR per SNR
    rm = np.empty((C, S, K, nrot, D))
    eye = np.eye(D)
    for si in range(S):
        Z = np.concatenate([np.sqrt(rho[si]) * B.transpose(0, 2, 1, 3, 4).reshape(-1, D, D),
                            np.repeat(eye[None], C * K * nrot, 0)], axis=1)
        rm[:, si] = diag_sq(np.linalg.qr(Z)[1]).reshape(C, nrot, K, D).transpose(0, 2, 1, 3)

    # water-filling powers (per user, per SNR)
    pwf = np.empty((C, S, K, D))
    for si in range(S):
        for c in range(C):
            for k in range(K):
                pwf[c, si, k] = waterfill(lam[c, si, k], D * rho[si])

    gam = {
        "svd": rho[None, :, None, None] * lam,
        "gmd": (rho[None, :, None, None] * (g / eta)[:, None, :, None]) * np.ones((1, 1, 1, D)),
        "ucd": np.repeat((ueq / eta)[..., None], D, -1),
        "wf": rho[None, :, None, None] * pwf * lam,
    }
    payload = {
        "svd": (bits - Dfin(gam["svd"])).sum(-1),
        "gmd": (bits - Dmod(gam["gmd"])).sum(-1),
        "ucd": (bits - Dmod(gam["ucd"])).sum(-1),
        "wf": (bits - Dfin(gam["wf"])).sum(-1),
    }
    # rotations: per-stream SNR (C,S,K,R,D)
    gz = rho[None, :, None, None, None] * rz[:, None] / eta
    gm = np.maximum((rm - 1.0) / eta, 1e-12)
    rot = {}
    for tag, gr, unif_worst, unif_sum, fn in (
        ("zf_sic", gz, gam["gmd"].min(-1), payload["gmd"], Dmod),
        ("mmse_sic", gm, gam["ucd"].min(-1), payload["ucd"], Dmod),
    ):
        worst = gr.min(-1)                                      # (C,S,K,R)
        sump = (bits - fn(gr)).sum(-1)                          # (C,S,K,R)
        per_snr = {}
        for si, sv in enumerate(grid):
            per_snr[float(sv)] = {
                "frac_rot_better_worst": float((worst[:, si] > unif_worst[:, si, :, None] * (1 + 1e-9)).mean()),
                "frac_rot_better_sum": float((sump[:, si] > unif_sum[:, si, :, None] + 1e-12).mean()),
                "max_sum_violation_bits": float(np.max(sump[:, si] - unif_sum[:, si, :, None])),
                "mean_uniform_gain_bits": float(np.mean(unif_sum[:, si] - sump[:, si].mean(-1))),
            }
        best = sump.max(-1)
        rot[tag] = {
            "per_snr": per_snr,
            "high_snr_gain_over_best_rotation_bits": float(np.mean((unif_sum - best)[:, grid >= 20.0])),
            "high_snr_frac_uniform_ge_best_rotation": float(np.mean((unif_sum >= best - 1e-12)[:, grid >= 20.0])),
            "frac_rotations_better_worst_stream": float((worst > unif_worst[..., None] * (1 + 1e-9)).mean()),
            "frac_rotations_better_sum_payload": float((sump > unif_sum[..., None] + 1e-12).mean()),
            "max_sum_payload_violation_bits": float(np.max(sump - unif_sum[..., None])),
            "mean_uniform_minus_mean_rotation_bits": float(np.mean(unif_sum - sump.mean(-1))),
            "high_snr_mean_uniform_gain_bits": float(
                np.mean((unif_sum - sump.mean(-1))[:, grid >= 25.0])),
        }

    hi = grid >= 25.0
    lo = grid <= 10.0
    out = {
        "meta": {"M": M, "bits": bits, "eta": float(eta), "nrot": int(nrot), "channels": int(C),
                 "snrs_dB": [float(x) for x in grid], "seed": int(seed),
                 "runtime_s": round(time.time() - t0, 1),
                 "lam_snr_dependence_rel": lam_snr_dep,
                 "lam_equals_sig": bool(np.allclose(lam_all, sig_all))},
        "invariant_max_rel_violation": {
            "zf_sic_prod_r_ii_over_prod_lambda": float(np.abs(np.prod(rz, -1) / np.prod(lam0, -1)[:, :, None] - 1).max()),
            "mmse_sic_prod_1plus_over_det": float(np.abs(
                np.prod(rm, -1) / det1p[:, :, :, None] - 1).max()),
        },
        "rotation_optimality": rot,
        "equal_power_vs_water_filling": {
            "high_snr_mean_gap_bits": float(np.mean(payload["ucd"][:, hi] - payload["wf"][:, hi])),
            "high_snr_max_abs_gap_bits": float(np.max(np.abs(payload["ucd"][:, hi] - payload["wf"][:, hi]))),
            "frac_high_snr_uniform_ge_wf": float(np.mean(payload["ucd"][:, hi] >= payload["wf"][:, hi] - 1e-12)),
            "low_snr_mean_gap_bits": float(np.mean(payload["ucd"][:, lo] - payload["wf"][:, lo])),
        },
        "branch_payload_bits_per_user": {
            k: {"low_snr_mean": float(np.mean(v[:, lo])), "high_snr_mean": float(np.mean(v[:, hi]))}
            for k, v in payload.items()},
    }

    # SVD/THP crossing on the total (all users) payload
    tot = payload["svd"].sum(-1)
    thp = payload["ucd"].sum(-1)
    dif = thp - tot
    cross = []
    for c in range(C):
        sgn = np.sign(dif[c])
        i = np.where(np.diff(sgn) > 0)[0]
        if len(i):
            i = i[0]
            f = dif[c, i] / (dif[c, i] - dif[c, i + 1])
            cross.append(float(grid[i] + f * (grid[i + 1] - grid[i])))
    out["crossing_dB"] = {"n_found": len(cross), "median": float(np.median(cross)) if cross else None,
                          "min": float(np.min(cross)) if cross else None,
                          "max": float(np.max(cross)) if cross else None}

    # convexity certificate of the exact deficits in s = log gamma
    sgrid = np.geomspace(1e-2, 1e3, 1500)
    s = np.log(sgrid)
    cert = {}
    for name, fn in (("finite", Dfin), ("folded", Dmod)):
        phi = np.asarray(fn(sgrid), float)
        m = np.asarray(fn.dlog(sgrid), float)               # d log D / d log gamma
        dm = np.gradient(m, s)
        rel = (m ** 2 + dm)
        phi_c = np.empty_like(phi[1:-1])
        h = s[1] - s[0]
        phi_c[:] = (phi[2:] - 2 * phi[1:-1] + phi[:-2]) / h ** 2
        cert[name] = {
            "min_relative_second_difference": float(np.min(phi_c / np.maximum(phi[1:-1], 1e-300))),
            "min_m2_plus_dm": float(np.min(rel)),
            "gamma_at_min": float(sgrid[int(np.argmin(rel))]),
            "m_at_low": float(m[0]), "m_at_high": float(m[-1]),
        }
        # convexity of the MMSE-SIC utility in y = log(1+gamma): D(e^y - 1)
    ygrid = np.linspace(np.log(1 + 1e-2), np.log(1 + 1e4), 1500)
    for name, fn in (("finite_mmse_arg", Dfin), ("folded_mmse_arg", Dmod)):
        phi = np.asarray(fn(np.expm1(ygrid)), float)
        h = ygrid[1] - ygrid[0]
        d2 = (phi[2:] - 2 * phi[1:-1] + phi[:-2]) / h ** 2
        cert[name] = {"min_relative_second_difference": float(np.min(d2 / np.maximum(phi[1:-1], 1e-300)))}
    out["convexity_certificate"] = cert

    # largest gamma at which the certificate still fails -> convexity threshold
    def gamma_cvx(fn):
        m = np.asarray(fn.dlog(sgrid), float)
        bad = (m ** 2 + np.gradient(m, s)) < 0
        if not bad.any():
            return float(sgrid[0])
        return float(sgrid[np.max(np.where(bad)) + 1] if np.max(np.where(bad)) + 1 < len(sgrid) else -1)

    gcvx = {"finite": gamma_cvx(Dfin), "folded": gamma_cvx(Dmod)}
    out["convexity_certificate"]["gamma_cvx"] = gcvx

    # is the certificate valid in the regime where the selector picks THP?
    gam_min_par = (rho[None, :, None, None] * lam).min((-1, -2))     # (C,S)
    gam_thp = ueq / eta                                             # (C,S,K)
    ok = []
    for c in range(C):
        sgn = np.sign(dif[c])
        i = np.where(np.diff(sgn) > 0)[0]
        if not len(i):
            continue
        i = int(i[0])
        ok.append((float(gam_min_par[c, i]), float(gam_thp[c, i].min())))
    if ok:
        arr = np.array(ok)
        out["certificate_at_crossing"] = {
            "n": int(len(arr)),
            "min_parallel_stream_snr_at_crossing": float(arr[:, 0].min()),
            "median_parallel_stream_snr_at_crossing": float(np.median(arr[:, 0])),
            "min_thp_stream_snr_at_crossing": float(arr[:, 1].min()),
            "frac_channels_above_gamma_cvx": float(np.mean((arr[:, 0] > gcvx["finite"]) & (arr[:, 1] > gcvx["folded"]))),
        }

    if out_path := (out_file or HERE / "results" / f"equal_power_optimality_M{M}.json"):
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=int, default=64)
    ap.add_argument("--nrot", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--snrs", type=float, nargs="*", default=None)
    ap.add_argument("--out", type=str, default=None)
    a = ap.parse_args()
    print(json.dumps(main(M=a.M, nrot=a.nrot, seed=a.seed, snrs=a.snrs, out_file=a.out), indent=2))
