"""Collect the main-line experiment outputs from the Xeon container into the repo.

Pulls /work/mainline/** out of the mix_sionna_cpu container, parses every
compare_hybrid_svd_gmd_ucd CSV (SVD/GMD/UCD + Gaussian upper bound vs SNR), and
writes

  results_mainline/summary.json    tidy per-(mode,d) curves + derived numbers
  results_mainline/figures/*.pdf   rate and BER panels for the paper

Derived numbers per curve set:
  crossing_db        first SNR where max(gmd,ucd) > svd (linear interpolation)
  best_branch        which branch wins at the top of the grid
  gap_to_ub          gaussian_ub - best finite-alphabet branch, per SNR
  ceiling            K*d*m (unconstrained finite-alphabet ceiling)
  switch_gain_db     SNR saving of the ideal switch policy over always-SVD,
                     measured at the rate where always-SVD reaches the switched rate
Nothing here is fitted; every number comes from the CSVs the runners wrote.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SSH = ["ssh", "-i", str(Path.home() / ".ssh/ati_cluster"), "-p", "30001", "ubuntu@222.95.84.251"]
CONTAINER = "mix_sionna_cpu"
REMOTE_DIR = "/work/mainline"


def pull(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    cmd = SSH + [f"docker exec {CONTAINER} tar czf - -C {REMOTE_DIR} . 2>/dev/null"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        tarball = dest / "_mainline.tgz"
        tarball.write_bytes(proc.stdout.read())
    subprocess.run(["tar", "xzf", str(tarball), "-C", str(dest)], check=True)
    tarball.unlink()
    print(f"pulled {REMOTE_DIR} -> {dest}")


TAG_RE = re.compile(r"K(?P<k>\d+)_Nt(?P<nt>\d+)_Nr(?P<nr>\d+)_Nrf(?P<nrf>\d+)_Ns(?P<d>\d+)_"
                    r"(?P<m>\d+)QAM_SNR(?P<s0>[\d.]+)到(?P<s1>[\d.]+)")


def parse_csv(path: Path) -> dict | None:
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return None
    cols = {k: np.array([float(r[k]) for r in rows]) for k in rows[0] if k != "snr_db" or True}
    meta = {}
    m = TAG_RE.search(path.name)
    if m:
        meta = {k: int(v) if k in ("k", "nt", "nr", "nrf", "d", "m") else float(v)
                for k, v in m.groupdict().items()}
    mode = "perfect" if "理想信道" in path.name else ("mmse" if "mmse" in path.name.lower() else "other")
    return {"file": str(path.relative_to(ROOT)), "mode": mode, "meta": meta,
            "n_snr": len(rows), "columns": list(rows[0].keys()), "data": cols}


def derive(rec: dict) -> dict:
    d = rec["data"]
    snr = d["snr_db"]
    svd, gmd, ucd = d["svd"], d["gmd"], d["ucd"]
    ub = d.get("gaussian_ub")
    best = np.maximum(gmd, ucd)
    out = {"snr_db": snr.tolist(), "svd": svd.tolist(), "gmd": gmd.tolist(), "ucd": ucd.tolist()}
    if ub is not None:
        out["gaussian_ub"] = ub.tolist()
        out["gap_to_ub"] = (ub - np.maximum(best, svd)).tolist()
        out["pct_of_ub_at_max_snr"] = float(100 * best[-1] / ub[-1]) if ub[-1] > 0 else None
    switched = np.maximum(svd, best)
    out["switch_policy"] = switched.tolist()
    cross = np.where(np.diff(np.sign(best - svd)) > 0)[0]
    if len(cross):
        i = int(cross[0])
        f = (best[i] - svd[i]) / ((best[i] - svd[i]) - (best[i + 1] - svd[i + 1]))
        out["crossing_db"] = float(snr[i] + f * (snr[i + 1] - snr[i]))
    else:
        out["crossing_db"] = None
    out["best_branch_at_top"] = ["svd", "gmd", "ucd"][int(np.argmax([svd[-1], gmd[-1], ucd[-1]]))]
    out["max_gain_ucd_vs_svd"] = float(np.max(ucd - svd))
    out["max_gain_gmd_vs_svd"] = float(np.max(gmd - svd))
    if rec["meta"]:
        out["ceiling"] = rec["meta"].get("k", 0) * rec["meta"].get("d", 0) * rec["meta"].get("m", 0)
    # SNR saving of the ideal switch over always-SVD, at the switched rate of the top grid point
    if out["crossing_db"] is not None:
        target = switched[-1]
        below = np.where(svd <= target)[0]
        if len(below):
            j = int(below[-1])
            if j + 1 < len(snr) and svd[j + 1] > svd[j]:
                frac = (target - svd[j]) / (svd[j + 1] - svd[j])
                snr_svd = snr[j] + frac * (snr[j + 1] - snr[j])
                out["snr_saving_db_at_top_rate"] = float(snr_svd - snr[-1])
    for key in ("svd_ber", "gmd_ber", "ucd_ber"):
        if key in d:
            out[key] = d[key].tolist()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=str(ROOT / "results_mainline"))
    ap.add_argument("--no-pull", action="store_true")
    a = ap.parse_args()
    dest = Path(a.dest)
    if not a.no_pull:
        pull(dest)
    csvs = sorted(p for p in dest.rglob("*.csv"))
    if not csvs:
        print("no CSVs found under", dest)
        return 1
    summary = []
    for path in csvs:
        rec = parse_csv(path)
        if rec is None:
            continue
        rec["derived"] = derive(rec)
        rec.pop("data")
        summary.append(rec)
        d = rec["derived"]
        print(f"{path.name[:70]:<72} mode={rec['mode']:<8} d={rec['meta'].get('d')} "
              f"cross={d['crossing_db']} best@top={d['best_branch_at_top']} "
              f"UB%={d.get('pct_of_ub_at_max_snr')}")
    out = dest / "summary.json"
    out.write_text(json.dumps(summary, indent=2))
    print("wrote", out, f"({len(summary)} curve sets)")

    figdir = dest / "figures"
    figdir.mkdir(exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib unavailable; skipped figures")
        return 0
    for rec in summary:
        d = rec["derived"]
        tag = Path(rec["file"]).parent.name or "main"
        fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
        ax = axes[0]
        ax.plot(d["snr_db"], d["svd"], "-d", label="SVD (parallel)")
        ax.plot(d["snr_db"], d["gmd"], "-v", label="GMD-THP")
        ax.plot(d["snr_db"], d["ucd"], "-o", label="UCD-THP")
        ax.plot(d["snr_db"], d["switch_policy"], "-k", linewidth=2.4, alpha=0.75, label="ideal switch")
        if "gaussian_ub" in d:
            ax.plot(d["snr_db"], d["gaussian_ub"], "--x", color="gray", label="Gaussian UB")
        if d.get("crossing_db"):
            ax.axvline(d["crossing_db"], color="red", linestyle=":", linewidth=1.2)
            ax.annotate(f"crossing {d['crossing_db']:.1f} dB", (d["crossing_db"], ax.get_ylim()[0]),
                        rotation=90, fontsize=7, color="red", va="bottom", ha="right")
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel("sum rate (bit/s/Hz)")
        ax.grid(alpha=0.3, linestyle="--")
        ax.legend(fontsize=7)
        ax.set_title(f"{tag} (d={rec['meta'].get('d')}, {rec['mode']})")
        ax2 = axes[1]
        for key, lab in (("svd_ber", "SVD"), ("gmd_ber", "GMD"), ("ucd_ber", "UCD")):
            if key in d:
                ax2.semilogy(d["snr_db"], np.maximum(d[key], 1e-6), "-o", markersize=3, label=lab)
        ax2.set_xlabel("SNR (dB)")
        ax2.set_ylabel("BER")
        ax2.grid(alpha=0.3, which="both", linestyle="--")
        ax2.legend(fontsize=7)
        fig.tight_layout()
        outpdf = figdir / f"mainline_{tag}_d{rec['meta'].get('d')}_{rec['mode']}.pdf"
        fig.savefig(outpdf)
        plt.close(fig)
        print("wrote", outpdf)
    return 0


if __name__ == "__main__":
    sys.exit(main())
