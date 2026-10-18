from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

try:
    from ..channel_model import ChannelModel
    from ..bicm_metrics import generate_sample_batch
    from .joint_thp import (
        build_bd_svd_precoder,
        design_joint_mu_thp,
        evaluate_bd_svd,
        evaluate_joint_thp,
    )
except ImportError:
    from channel_model import ChannelModel
    from bicm_metrics import generate_sample_batch
    from joint_thp import (
        build_bd_svd_precoder,
        design_joint_mu_thp,
        evaluate_bd_svd,
        evaluate_joint_thp,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Joint MU-THP-MART experiment.")
    parser.add_argument("--num-users", type=int, default=2)
    parser.add_argument("--num-tx-antennas", type=int, default=16)
    parser.add_argument("--num-rx-antennas", type=int, default=4)
    parser.add_argument("--num-streams-per-user", type=int, default=4)
    parser.add_argument("--bits-per-symbol", type=int, default=6)
    parser.add_argument("--labeling", choices=("gray_standard", "nr_like"), default="nr_like")
    parser.add_argument("--channel-type", type=str, default="rayleigh")
    parser.add_argument("--snr-start-db", type=float, default=0.0)
    parser.add_argument("--snr-stop-db", type=float, default=20.0)
    parser.add_argument("--snr-step-db", type=float, default=5.0)
    parser.add_argument("--num-channels", type=int, default=4)
    parser.add_argument("--selection-num-samples", type=int, default=64)
    parser.add_argument("--report-num-samples", type=int, default=256)
    parser.add_argument("--num-repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260723)
    parser.add_argument("--order-samples", type=int, default=64)
    parser.add_argument("--loading-units", type=int, default=64)
    parser.add_argument("--receiver-refinements", type=int, default=1)
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "results"),
    )
    return parser.parse_args()


def build_sample_average(
    num_users: int,
    num_streams_per_user: int,
    bits_per_symbol: int,
    labeling: str,
    num_samples: int,
    num_repeats: int,
    base_seed: int,
) -> tuple[tuple[object, ...], ...]:
    repeats = []
    for repeat_idx in range(num_repeats):
        batches = []
        for user_idx in range(num_users):
            batches.append(
                generate_sample_batch(
                    bits_per_symbol=bits_per_symbol,
                    num_streams=num_streams_per_user,
                    num_samples=num_samples,
                    seed=base_seed + repeat_idx * num_users + user_idx,
                    labeling=labeling,
                )
            )
        repeats.append(tuple(batches))
    return tuple(repeats)


def build_snr_values(args: argparse.Namespace) -> np.ndarray:
    if args.snr_step_db <= 0.0:
        raise ValueError("snr-step-db must be positive.")
    return np.arange(
        args.snr_start_db,
        args.snr_stop_db + 0.5 * args.snr_step_db,
        args.snr_step_db,
        dtype=float,
    )


def run(args: argparse.Namespace) -> Path:
    if args.num_users * args.num_streams_per_user > args.num_tx_antennas:
        raise ValueError("Joint THP requires total streams <= transmit antennas.")
    np.random.seed(args.seed)
    channel_model = ChannelModel(
        num_tx_antennas=args.num_tx_antennas,
        num_rx_antennas=args.num_rx_antennas,
        channel_type=args.channel_type,
    )
    channels = [
        np.stack(
            [channel_model.generate_channel() for _ in range(args.num_users)],
            axis=0,
        )
        for _ in range(args.num_channels)
    ]
    selection_averages = [
        build_sample_average(
            num_users=args.num_users,
            num_streams_per_user=args.num_streams_per_user,
            bits_per_symbol=args.bits_per_symbol,
            labeling=args.labeling,
            num_samples=args.selection_num_samples,
            num_repeats=args.num_repeats,
            base_seed=args.seed + 10000 + channel_idx * 100,
        )
        for channel_idx in range(args.num_channels)
    ]
    report_averages = [
        build_sample_average(
            num_users=args.num_users,
            num_streams_per_user=args.num_streams_per_user,
            bits_per_symbol=args.bits_per_symbol,
            labeling=args.labeling,
            num_samples=args.report_num_samples,
            num_repeats=args.num_repeats,
            base_seed=args.seed + 20000 + channel_idx * 100,
        )
        for channel_idx in range(args.num_channels)
    ]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / (
        f"joint_mu_thp_mart_{args.channel_type}_K{args.num_users}_"
        f"Nt{args.num_tx_antennas}_Nr{args.num_rx_antennas}_"
        f"Ns{args.num_streams_per_user}.csv"
    )
    out_png = out_csv.with_suffix(".png")

    rows = []
    snr_values_db = build_snr_values(args)
    print(
        f"Config: K={args.num_users}, Nt={args.num_tx_antennas}, "
        f"Nr={args.num_rx_antennas}, d={args.num_streams_per_user}, "
        f"{2 ** args.bits_per_symbol}-QAM, channel={args.channel_type}",
        flush=True,
    )
    print("Method: strict BD-SVD vs greedy ordered regularized joint MU-THP", flush=True)
    print("A disjoint small batch selects BD-SVD or MU-THP before reporting", flush=True)
    print(" SNR(dB) | BD-SVD | MU-THP | Selected | gain | selected THP", flush=True)

    for snr_db in snr_values_db:
        snr_linear = 10.0 ** (float(snr_db) / 10.0)
        total_streams = args.num_users * args.num_streams_per_user
        snr_per_stream = snr_linear / total_streams
        bd_rate_sum = 0.0
        thp_rate_sum = 0.0
        bd_ber_sum = 0.0
        thp_ber_sum = 0.0
        selected_rate_sum = 0.0
        selected_ber_sum = 0.0
        selected_thp_count = 0
        alpha_sum = 0.0

        for channel_idx, user_channels in enumerate(channels):
            selection_average = selection_averages[channel_idx]
            report_average = report_averages[channel_idx]
            bd_precoder, bd_combiners = build_bd_svd_precoder(
                user_channels=user_channels,
                num_streams_per_user=args.num_streams_per_user,
            )
            bd_selection = evaluate_bd_svd(
                user_channels=user_channels,
                precoder=bd_precoder,
                combiners=bd_combiners,
                sample_average=selection_average,
                snr_per_stream=snr_per_stream,
                num_streams_per_user=args.num_streams_per_user,
                bits_per_symbol=args.bits_per_symbol,
                labeling=args.labeling,
            )
            design = design_joint_mu_thp(
                user_channels=user_channels,
                num_streams_per_user=args.num_streams_per_user,
                snr_per_stream=snr_per_stream,
                bits_per_symbol=args.bits_per_symbol,
                labeling=args.labeling,
                order_samples=args.order_samples,
                loading_units=args.loading_units,
                receiver_refinements=args.receiver_refinements,
                seed=args.seed + channel_idx * 1000 + int(round(snr_db * 10)),
            )
            thp_selection = evaluate_joint_thp(
                design=design,
                sample_average=selection_average,
                snr_per_stream=snr_per_stream,
                bits_per_symbol=args.bits_per_symbol,
                labeling=args.labeling,
            )
            use_thp = thp_selection.sum_rate > bd_selection.sum_rate
            bd_eval = evaluate_bd_svd(
                user_channels=user_channels,
                precoder=bd_precoder,
                combiners=bd_combiners,
                sample_average=report_average,
                snr_per_stream=snr_per_stream,
                num_streams_per_user=args.num_streams_per_user,
                bits_per_symbol=args.bits_per_symbol,
                labeling=args.labeling,
            )
            thp_eval = evaluate_joint_thp(
                design=design,
                sample_average=report_average,
                snr_per_stream=snr_per_stream,
                bits_per_symbol=args.bits_per_symbol,
                labeling=args.labeling,
            )
            bd_rate_sum += bd_eval.sum_rate
            thp_rate_sum += thp_eval.sum_rate
            bd_ber_sum += bd_eval.bit_error_rate
            thp_ber_sum += thp_eval.bit_error_rate
            selected_rate_sum += thp_eval.sum_rate if use_thp else bd_eval.sum_rate
            selected_ber_sum += thp_eval.bit_error_rate if use_thp else bd_eval.bit_error_rate
            selected_thp_count += int(use_thp)
            alpha_sum += design.regularization_alpha

        avg_bd = bd_rate_sum / args.num_channels
        avg_thp = thp_rate_sum / args.num_channels
        avg_selected = selected_rate_sum / args.num_channels
        row = {
            "snr_db": float(snr_db),
            "bd_svd": avg_bd,
            "joint_mu_thp": avg_thp,
            "gain_thp_vs_bd": avg_thp - avg_bd,
            "selected": avg_selected,
            "gain_selected_vs_bd": avg_selected - avg_bd,
            "bd_svd_ber": bd_ber_sum / args.num_channels,
            "joint_mu_thp_ber": thp_ber_sum / args.num_channels,
            "selected_ber": selected_ber_sum / args.num_channels,
            "selected_thp_fraction": selected_thp_count / args.num_channels,
            "mean_alpha": alpha_sum / args.num_channels,
        }
        rows.append(row)
        print(
            f"{snr_db:8.1f} | {avg_bd:7.4f} | {avg_thp:7.4f} | "
            f"{avg_selected:8.4f} | {row['gain_selected_vs_bd']:7.4f} | "
            f"{selected_thp_count}/{args.num_channels}",
            flush=True,
        )

    with out_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    plt.figure(figsize=(8.5, 5.2))
    plt.plot(snr_values_db, [row["bd_svd"] for row in rows], marker="o", label="Strict BD-SVD")
    plt.plot(snr_values_db, [row["joint_mu_thp"] for row in rows], marker="s", label="Joint MU-THP")
    plt.plot(snr_values_db, [row["selected"] for row in rows], marker="^", label="Selected transceiver")
    plt.xlabel("SNR (dB)")
    plt.ylabel("Sum BICM-GMI (bits/s/Hz)")
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close()
    print(f"Saved CSV: {out_csv}", flush=True)
    print(f"Saved figure: {out_png}", flush=True)
    return out_csv


if __name__ == "__main__":
    run(parse_args())
