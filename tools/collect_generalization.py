"""Collect the TVT generalization sweep (/work/mainline/generalization) and build the report table.

Pulls only the generalization subtree out of the mix_sionna_cpu container, parses every
compare_hybrid_svd_gmd_ucd CSV, and derives (no fitting, CSV numbers only):

  crossing_db      first SNR where max(gmd,ucd) > svd, linear interpolation
                   (identical definition to tools/collect_mainline.py)
  crossing_gmd_db / crossing_ucd_db   same test applied per branch
  35 dB row        svd / gmd / ucd / gaussian_ub, ucd as % of the Gaussian UB
  argmax gain      SNR of the largest gmd-vs-svd and ucd-vs-svd gain
  ber_floor        True if the last three grid points reduce BER by < 2x while BER > 1e-4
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
SSH = ["ssh", "-i", str(Path.home() / ".ssh/ati_cluster"), "-p", "30001",
       "-o", "StrictHostKeyChecking=no", "ubuntu@222.95.84.251"]
CONTAINER = "mix_sionna_cpu"
REMOTE_DIR = "/work/mainline/generalization"

TAG_RE = re.compile(r"_(?P<chan>[A-Z0-9\-]+)_K(?P<k>\d+)_Nt(?P<nt>\d+)_Nr(?P<nr>\d+)_"
                    r"Nrf(?P<nrf>\d+)_Ns(?P<d>\d+)_(?P<m>\d+)QAM")


def pull(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    cmd = SSH + [f"docker exec {CONTAINER} tar czf - -C {REMOTE_DIR} . 2>/dev/null"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        blob = proc.stdout.read()
    tarball = dest / "_generalization.tgz"
    tarball.write_bytes(blob)
    subprocess.run(["tar", "xzf", str(tarball), "-C", str(dest)], check=True)
    tarball.unlink()
    print(f"pulled {REMOTE_DIR} -> {dest}")


def first_crossing(snr: np.ndarray, a: np.ndarray, b: np.ndarray) -> float | None:
    """First SNR where a > b, linearly interpolated between grid points."""
    diff = a - b
    idx = np.where(np.diff(np.sign(diff)) > 0)[0]
    if not len(idx):
        return None
    i = int(idx[0])
    f = diff[i] / (diff[i] - diff[i + 1])
    return float(snr[i] + f * (snr[i + 1] - snr[i]))


def analyze(path: Path, elapsed: dict[str, tuple[int, float]]) -> dict | None:
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return None
    col = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    snr = col["snr_db"]
    svd, gmd, ucd = col["svd"], col["gmd"], col["ucd"]
    ub = col.get("gaussian_ub")
    best = np.maximum(gmd, ucd)

    m = TAG_RE.search(path.name)
    meta = {}
    if m:
        meta = {k: int(v) for k, v in m.groupdict().items() if k != "chan"}
        meta["channel"] = m.group("chan").lower()
    meta["config_dir"] = path.parent.name

    top = -1  # highest SNR grid point (35 dB in this sweep)
    # finite-alphabet ceiling in bits/s/Hz: K * d * log2(M)   (meta["m"] is the constellation size)
    bits = int(round(np.log2(meta["m"]))) if meta.get("m") else 0
    ceiling = float(meta.get("k", 0) * meta.get("d", 0) * bits) or None
    cross = first_crossing(snr, best, svd)
    rec = {
        "meta": meta,
        "csv_remote": f"{REMOTE_DIR}/{path.parent.name}/{path.name}",
        "csv_local": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
        "n_snr": len(rows),
        "snr_grid": [float(s) for s in snr],
        "crossing_db": first_crossing(snr, best, svd),
        "crossing_gmd_db": first_crossing(snr, gmd, svd),
        "crossing_ucd_db": first_crossing(snr, ucd, svd),
        "at_top_snr_db": float(snr[top]),
        "svd_at_top": float(svd[top]), "gmd_at_top": float(gmd[top]),
        "ucd_at_top": float(ucd[top]),
        "gaussian_ub_at_top": float(ub[top]) if ub is not None else None,
        "ucd_pct_of_ub_at_top": float(100 * ucd[top] / ub[top]) if ub is not None and ub[top] > 0 else None,
        "best_pct_of_ub_at_top": float(100 * best[top] / ub[top]) if ub is not None and ub[top] > 0 else None,
        "max_gain_gmd_db_snr": float(snr[int(np.argmax(gmd - svd))]),
        "max_gain_gmd": float(np.max(gmd - svd)),
        "max_gain_ucd_db_snr": float(snr[int(np.argmax(ucd - svd))]),
        "max_gain_ucd": float(np.max(ucd - svd)),
        "ceiling_bits": ceiling,
        # branch degeneracy: how far UCD sits above GMD over the whole grid
        "max_ucd_minus_gmd": float(np.max(ucd - gmd)),
        "max_ucd_minus_gmd_snr": float(snr[int(np.argmax(ucd - gmd))]),
        "mean_abs_ucd_minus_gmd": float(np.mean(np.abs(ucd - gmd))),
    }
    if cross is not None and meta.get("k") and meta.get("d"):
        rec["crossing_per_stream_db"] = float(cross - 10 * np.log10(meta["k"] * meta["d"]))
    if ceiling and cross is not None:
        svd_at_cross = float(np.interp(cross, snr, svd))
        rec["svd_pct_of_ceiling_at_crossing"] = 100 * svd_at_cross / ceiling
    if ceiling:
        rec["svd_pct_of_ceiling_at_top"] = 100 * float(svd[top]) / ceiling
        rec["ucd_pct_of_ceiling_at_top"] = 100 * float(ucd[top]) / ceiling
    for name in ("svd", "gmd", "ucd"):
        key = f"{name}_ber"
        if key in col:
            ber = col[key]
            rec[f"{key}_at_top"] = float(ber[top])
            tail = ber[-3:]
            reduction = (tail[0] / tail[-1]) if tail[-1] > 0 else float("inf")
            rec[f"{key}_tail_reduction_x3"] = float(reduction)
            # graded: hard floor (<2x over the last 5 dB), quasi-floor (<4x while BER > 1e-3), else none
            if tail[-1] > 1e-4 and reduction < 2.0:
                rec[f"{key}_floor"] = "YES"
            elif tail[-1] > 1e-3 and reduction < 4.0:
                rec[f"{key}_floor"] = "quasi"
            else:
                rec[f"{key}_floor"] = "no"
            rec[f"{key}_min"] = float(np.min(ber))
    if path.parent.name in elapsed:
        rec["rc"], rec["elapsed_s"] = elapsed[path.parent.name]
    return rec


def load_elapsed(dest: Path) -> dict[str, tuple[int, float]]:
    out: dict[str, tuple[int, float]] = {}
    p = dest / "summary.tsv"
    if p.exists():
        for line in p.read_text().splitlines():
            f = line.split("\t")
            if len(f) >= 3 and f[1].startswith("rc="):
                out[f[0]] = (int(f[1].split("=")[1]), float(f[2].split("=")[1]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default=str(ROOT / "results_generalization"))
    ap.add_argument("--no-pull", action="store_true")
    ap.add_argument("--md", default=None, help="also write a Markdown table here")
    a = ap.parse_args()
    dest = Path(a.dest)
    if not a.no_pull:
        pull(dest)
    elapsed = load_elapsed(dest)
    csvs = sorted(p for p in dest.rglob("*.csv"))
    if not csvs:
        print("no CSVs under", dest)
        return 1
    recs = [r for r in (analyze(p, elapsed) for p in csvs) if r]
    (dest / "generalization_summary.json").write_text(json.dumps(recs, indent=2))
    print(f"parsed {len(recs)} curve sets -> {dest/'generalization_summary.json'}\n")

    hdr = ("config (K,Nt,Nrf,d,M,chan)", "cross dB", "gmd/ucd cross",
           "35dB svd", "gmd", "ucd", "UB", "ucd%UB", "argmax gain", "BER floor", "s", "csv")
    lines = ["| " + " | ".join(hdr) + " |",
             "|" + "|".join(["---"] * len(hdr)) + "|"]
    for r in recs:
        mt = r["meta"]
        name = (f"K{mt.get('k')} Nt{mt.get('nt')} Nrf{mt.get('nrf')} d{mt.get('d')} "
                f"{mt.get('m')}QAM {mt.get('channel')}")
        cg = r.get("crossing_gmd_db"); cu = r.get("crossing_ucd_db")
        floor = "/".join(f"{b}:{'Y' if r.get(f'{b}_ber_floor') else 'n'}" for b in ("svd", "gmd", "ucd"))
        lines.append(
            f"| {name} | {r['crossing_db']:.2f} | "
            f"{('%.2f' % cg) if cg else '-'}/{('%.2f' % cu) if cu else '-'} | "
            f"{r['svd_at_top']:.3f} | {r['gmd_at_top']:.3f} | {r['ucd_at_top']:.3f} | "
            f"{r['gaussian_ub_at_top']:.3f} | {r['ucd_pct_of_ub_at_top']:.1f}% | "
            f"gmd@{r['max_gain_gmd_db_snr']:g}dB(+{r['max_gain_gmd']:.3f}) "
            f"ucd@{r['max_gain_ucd_db_snr']:g}dB(+{r['max_gain_ucd']:.3f}) | "
            f"{floor} | {r.get('elapsed_s','-')} | `{r['csv_local']}` |"
            if r["crossing_db"] is not None else
            f"| {name} | none | -/- | {r['svd_at_top']:.3f} | {r['gmd_at_top']:.3f} | "
            f"{r['ucd_at_top']:.3f} | {r['gaussian_ub_at_top']:.3f} | "
            f"{r['ucd_pct_of_ub_at_top']:.1f}% | gmd@{r['max_gain_gmd_db_snr']:g}dB "
            f"ucd@{r['max_gain_ucd_db_snr']:g}dB | {floor} | {r.get('elapsed_s','-')} | "
            f"`{r['csv_local']}` |")
    table = "\n".join(lines)
    print(table)
    if a.md:
        Path(a.md).write_text(table + "\n")
        print("\nwrote", a.md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
