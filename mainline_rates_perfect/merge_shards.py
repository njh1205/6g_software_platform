#!/usr/bin/env python3
"""Merge sharded compare_hybrid_svd_gmd_ucd CSVs and summarise the main line.

All shards carry the same number of channels, so the merged value at each SNR is
the plain arithmetic mean of the shard means (= mean over all channels).
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
from collections import defaultdict

import numpy as np

SCHEMES = ("svd", "gmd", "ucd")


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def find_shard_csvs(root):
    out = []
    for path in sorted(glob.glob(os.path.join(root, "**", "*.csv"), recursive=True)):
        if os.path.basename(path).startswith("merged"):
            continue
        out.append(path)
    return out


def crossing(snr, diff):
    """First SNR where diff goes from <=0 to >0 (linear interpolation)."""
    for i in range(1, len(diff)):
        if diff[i - 1] <= 0.0 < diff[i]:
            w = (0.0 - diff[i - 1]) / (diff[i] - diff[i - 1])
            return float(snr[i - 1] + w * (snr[i] - snr[i - 1]))
    if len(diff) and diff[0] > 0.0:
        return float(snr[0])
    return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="dir containing shard_* subdirs")
    ap.add_argument("--num-users", type=int, default=8)
    ap.add_argument("--num-streams", type=int, required=True)
    ap.add_argument("--bits", type=int, default=6)
    ap.add_argument("--channels-per-shard", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    files = find_shard_csvs(args.root)
    if not files:
        raise SystemExit(f"no shard CSVs under {args.root}")
    per_snr = defaultdict(list)
    for path in files:
        for row in read_csv(path):
            per_snr[float(row["snr_db"])].append(row)
    snrs = np.array(sorted(per_snr))
    n_shards = len(files)
    n_channels_total = n_shards * args.channels_per_shard

    fields = [k for k in per_snr[snrs[0]][0].keys() if k != "snr_db"]
    merged = []
    for snr in snrs:
        block = per_snr[snr]
        assert len(block) == n_shards, f"SNR {snr}: {len(block)} shards != {n_shards}"
        out = {"snr_db": snr}
        for f in fields:
            vals = np.array([float(r[f]) for r in block], dtype=float)
            out[f] = float(vals.mean())
            out[f + "__std_across_shards"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        if "gaussian_ub" in out:
            best = max(out["svd"], out["gmd"], out["ucd"])
            out["gap_to_gaussian_ub_from_means"] = out["gaussian_ub"] - best
            out["best_branch"] = max(SCHEMES, key=lambda s: out[s])
        merged.append(out)

    out_path = args.out or os.path.join(args.root, f"merged_{n_shards}shards_{n_channels_total}ch.csv")
    cols = ["snr_db"]
    for f in fields:
        cols += [f, f + "__std_across_shards"]
    if "gaussian_ub" in fields:
        cols += ["gap_to_gaussian_ub_from_means", "best_branch"]
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(merged)

    cap = args.num_users * args.num_streams * args.bits
    has_ub = "gaussian_ub" in fields
    print(f"# merged {n_shards} shards x {args.channels_per_shard} ch = {n_channels_total} channels; "
          f"d={args.num_streams}; rate cap K*d*bits = {cap} bit/s/Hz")
    print(f"# merged csv: {out_path}")
    print()
    hdr = (f"{'SNR':>6} | {'svd':>8} {'gmd':>8} {'ucd':>8} {'UB':>8} | "
           f"{'%cap svd/gmd/ucd':>22} | {'%UB svd':>7} {'%UB gmd':>7} {'%UB ucd':>7} | "
           f"{'gapUB(mean)':>11} {'gapUB(recomp)':>13} | {'g-svd':>8} {'u-svd':>8} {'u-gmd':>8} | "
           f"{'g_dB':>7} {'u_dB':>7}")
    print(hdr)
    print("-" * len(hdr))
    svd = np.array([r["svd"] for r in merged])
    gmd = np.array([r["gmd"] for r in merged])
    ucd = np.array([r["ucd"] for r in merged])
    ub = np.array([r["gaussian_ub"] for r in merged]) if has_ub else np.full(len(merged), np.nan)
    for i, r in enumerate(merged):
        g_db = 10 * np.log10(max(r["gmd"], 1e-12) / max(r["svd"], 1e-12))
        u_db = 10 * np.log10(max(r["ucd"], 1e-12) / max(r["svd"], 1e-12))
        ubtxt = f"{r['gaussian_ub']:8.3f}" if has_ub else "     n/a"
        pct_ub = (f"{100*r['svd']/r['gaussian_ub']:6.1f}% {100*r['gmd']/r['gaussian_ub']:6.1f}% "
                  f"{100*r['ucd']/r['gaussian_ub']:6.1f}%") if has_ub else " " * 22
        gap_mean = f"{r['gap_to_gaussian_ub']:11.4f}" if has_ub else " " * 11
        gap_rec = f"{r['gap_to_gaussian_ub_from_means']:13.4f}" if has_ub else " " * 13
        print(f"{r['snr_db']:6.1f} | {r['svd']:8.3f} {r['gmd']:8.3f} {r['ucd']:8.3f} {ubtxt} | "
              f"{100*r['svd']/cap:6.1f}% {100*r['gmd']/cap:6.1f}% {100*r['ucd']/cap:6.1f}% | "
              f"{pct_ub} | {gap_mean} {gap_rec} | "
              f"{r['gain_gmd_vs_svd']:8.3f} {r['gain_ucd_vs_svd']:8.3f} {r['gain_ucd_vs_gmd']:8.3f} | "
              f"{g_db:7.3f} {u_db:7.3f}")
    print()

    for name, other in (("gmd", gmd), ("ucd", ucd)):
        c = crossing(snrs, other - svd)
        print(f"[rate crossing] {name} > svd first at SNR = {c:.3f} dB" if np.isfinite(c)
              else f"[rate crossing] {name} never exceeds svd in [{snrs[0]:.1f},{snrs[-1]:.1f}] dB")
    c = crossing(snrs, ucd - gmd)
    print(f"[rate crossing] ucd > gmd first at SNR = {c:.3f} dB" if np.isfinite(c)
          else f"[rate crossing] ucd never exceeds gmd in [{snrs[0]:.1f},{snrs[-1]:.1f}] dB")
    print()
    for name, other in (("gmd", gmd), ("ucd", ucd)):
        d = other[-1] - svd[-1]
        db = 10 * np.log10(other[-1] / svd[-1])
        print(f"[gap @ {snrs[-1]:.1f} dB] {name}-svd = {d:+.4f} bit/s/Hz ({db:+.4f} dB); "
              f"{name}={100*other[-1]/cap:.1f}% of cap, svd={100*svd[-1]/cap:.1f}% of cap"
              + (f", UB={100*ub[-1]/cap:.1f}% of cap" if has_ub else ""))
    print()
    for name, other in (("gmd", gmd), ("ucd", ucd)):
        db_curve = 10 * np.log10(np.maximum(other, 1e-12) / np.maximum(svd, 1e-12))
        bits_curve = other - svd
        i_db, i_bits = int(np.argmax(db_curve)), int(np.argmax(bits_curve))
        j = int(np.argmin(bits_curve))
        print(f"[max gain {name} vs svd] dB: {db_curve[i_db]:+.4f} dB at {snrs[i_db]:.1f} dB "
              f"({bits_curve[i_db]:+.4f} bit/s/Hz); bits: {bits_curve[i_bits]:+.4f} bit/s/Hz at "
              f"{snrs[i_bits]:.1f} dB ({db_curve[i_bits]:+.4f} dB); worst {bits_curve[j]:+.4f} bit/s/Hz "
              f"({db_curve[j]:+.4f} dB) at {snrs[j]:.1f} dB")
    print()
    if has_ub:
        gap = ub - np.maximum.reduce([svd, gmd, ucd])
        i = int(np.argmin(gap))
        print(f"[gap to Gaussian UB] min {gap[i]:.4f} bit/s/Hz at {snrs[i]:.1f} dB; "
              f"max {gap.max():.4f} at {snrs[int(np.argmax(gap))]:.1f} dB; "
              f"mean {gap.mean():.4f} bit/s/Hz; as % of UB: min {100*np.min(gap/ub):.2f}%, "
              f"max {100*np.max(gap/ub):.2f}%")
        print(f"[UB vs cap] UB/cap ranges {100*np.min(ub/cap):.1f}% .. {100*np.max(ub/cap):.1f}%")
        print()

    svd_ber = np.array([r["svd_ber"] for r in merged])
    for name in ("gmd", "ucd"):
        ber = np.array([r[f"{name}_ber"] for r in merged])
        c = crossing(snrs, np.log10(np.maximum(svd_ber, 1e-12)) - np.log10(np.maximum(ber, 1e-12)))
        print(f"[BER crossing] {name} < svd first at SNR = {c:.3f} dB" if np.isfinite(c)
              else f"[BER crossing] {name} never below svd in [{snrs[0]:.1f},{snrs[-1]:.1f}] dB")
        d = ber - svd_ber
        j = int(np.argmin(d))
        print(f"[BER @ {snrs[-1]:.1f} dB] svd={svd_ber[-1]:.3e} {name}={ber[-1]:.3e} diff={d[-1]:+.3e}; "
              f"best {name} advantage {d[j]:+.3e} at {snrs[j]:.1f} dB")
    print()
    print("[diagnostics] over SNR sweep")
    for s in SCHEMES:
        for key in ("leakage", "triangular_residual", "diag_cv"):
            col = f"{s}_{key}"
            if col not in fields:
                continue
            v = np.array([r[col] for r in merged])
            print(f"  {col:26s} mean={v.mean():.6e}  min={v.min():.6e}  max={v.max():.6e}")
    print()
    print("[shard spread] std/sem of shard means")
    for i in (0, len(snrs) - 1):
        block = per_snr[snrs[i]]
        for f in ("svd", "gmd", "ucd") + (("gaussian_ub",) if has_ub else ()) + ("svd_ber", "gmd_ber", "ucd_ber"):
            v = np.array([float(r[f]) for r in block])
            print(f"  SNR={snrs[i]:5.1f} {f:12s} mean={v.mean():10.4f} std={v.std(ddof=1):9.4f} "
                  f"sem={v.std(ddof=1)/np.sqrt(len(v)):8.4f}")


if __name__ == "__main__":
    main()
