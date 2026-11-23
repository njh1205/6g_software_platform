from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
for extra_path in (ROOT, ROOT / "ai", ROOT / "classical"):
    text = str(extra_path)
    if text not in sys.path:
        sys.path.insert(0, text)

from ai.run_k8_d3_softao_average import (  # noqa: E402
    EVAL_LABELING,
    build_threshold_engine,
    build_threshold_from_design_channels,
)
from classical.multiuser_simulation_environment import MultiUserSimulationEnvironment  # noqa: E402
from classical.sic_sample_average import build_multiuser_sample_average  # noqa: E402
from classical.soft_joint_ao_optimizer import optimize_soft_joint_ao  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Soft-AO initialization ablation for K=8,d=3,64QAM.",
    )
    parser.add_argument("--out-dir", type=str, default="ai/results/letter_k8_d3_softao_ablation")
    parser.add_argument(
        "--model-dir",
        type=str,
        required=True,
        help="Directory holding the trained config_*_model.pt (not versioned); build it with "
        "export_channel_pool -> generate_threshold_dataset_from_channel_pool -> train_threshold_per_config.",
    )
    parser.add_argument(
        "--allow-legacy-checkpoint",
        action="store_true",
        help="Allow an unversioned threshold checkpoint for interface-only smoke tests.",
    )
    parser.add_argument("--snr-db", type=float, nargs="+", default=[10.0, 25.0, 40.0])
    parser.add_argument("--num-channels", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260706)
    parser.add_argument("--train-num-samples", type=int, default=32)
    parser.add_argument("--train-num-repeats", type=int, default=1)
    # Defaults match the paper protocol (outer 15 / digital 3 / analog 1). Measured
    # 2026-11-03, 8 channels x SNR{5,15,25}: mean soft-AO gain +8.15 bit/s/Hz vs +3.69
    # with the former 1/10/5 budget; freeze_projector=True collapsed it to +0.57.
    parser.add_argument("--ao-outer-iterations", type=int, default=15)
    parser.add_argument("--ao-digital-steps", type=int, default=3)
    parser.add_argument("--ao-analog-steps", type=int, default=1)
    parser.add_argument("--ao-digital-lr", type=float, default=0.03)
    parser.add_argument("--ao-analog-lr", type=float, default=0.01)
    parser.add_argument("--ao-initial-temperature", type=float, default=1.0)
    parser.add_argument("--ao-final-temperature", type=float, default=None)
    parser.add_argument("--ao-selection-temperature", type=float, default=1.0)
    parser.add_argument("--ao-grad-clip-norm", type=float, default=10.0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def write_csv(path: Path, rows: list[dict[str, float | str]]) -> None:
    if not rows:
        raise ValueError("No rows to write.")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize(raw_rows: list[dict[str, float | str]]) -> list[dict[str, float]]:
    out = []
    for snr_db in sorted({float(row["snr_db"]) for row in raw_rows}):
        group = [row for row in raw_rows if np.isclose(float(row["snr_db"]), snr_db)]
        item: dict[str, float] = {"snr_db": snr_db}
        for key in ("svd", "ucd", "ai_switch", "oracle_switch", "ao_svd", "ao_ucd", "ao_ai", "ao_oracle"):
            values = np.asarray([float(row[key]) for row in group], dtype=float)
            item[key] = float(np.mean(values))
            item[f"{key}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        item["ai_gain_over_best_fixed_ao"] = item["ao_ai"] - max(item["ao_svd"], item["ao_ucd"])
        item["oracle_gain_over_best_fixed_ao"] = item["ao_oracle"] - max(item["ao_svd"], item["ao_ucd"])
        item["ai_switch_gain_over_best_fixed"] = item["ai_switch"] - max(item["svd"], item["ucd"])
        out.append(item)
    return out


def plot_summary(rows: list[dict[str, float]], out_png: Path, out_pdf: Path) -> None:
    snr_labels = [f"{row['snr_db']:.0f}" for row in rows]
    x = np.arange(len(rows), dtype=float)
    width = 0.18
    series = [
        ("ao_svd", "SVD-init", "#1f77b4"),
        ("ao_ucd", "UCD-init", "#ff7f0e"),
        ("ao_ai", "Pred.-init", "#2ca02c"),
        ("ao_oracle", "Oracle-init", "#111111"),
    ]
    plt.rcParams.update(
        {
            "font.size": 7.5,
            "axes.labelsize": 7.8,
            "legend.fontsize": 6.2,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
        }
    )
    fig, ax = plt.subplots(1, 1, figsize=(3.45, 2.25))
    for idx, (key, label, color) in enumerate(series):
        offset = (idx - 1.5) * width
        values = [row[key] for row in rows]
        ax.bar(x + offset, values, width=width, label=label, color=color, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(snr_labels)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Soft-AO BICM-GMI (bits/s/Hz)")
    ax.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.28)
    ax.legend(loc="upper left", ncol=2, frameon=False)
    fig.tight_layout(pad=0.45)
    fig.savefig(out_png, dpi=600, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = MultiUserSimulationEnvironment(
        num_users=8,
        num_tx_antennas=128,
        num_rx_antennas=4,
        num_rf_chains=32,
        num_streams_per_user=3,
        channel_type="cdl-a",
        digital_power_constraint=None,
    )
    device = torch.device(str(args.device))
    engine = build_threshold_engine(
        Path(args.model_dir),
        device,
        allow_legacy_checkpoint=bool(args.allow_legacy_checkpoint),
    )

    true_channels_list = []
    sample_averages = []
    for channel_idx in range(int(args.num_channels)):
        np.random.seed(int(args.seed) + channel_idx)
        true_channels = env.generate_user_channels()
        true_channels_list.append(true_channels)
        sample_averages.append(
            build_multiuser_sample_average(
                env=env,
                bits_per_symbol=6,
                num_samples=int(args.train_num_samples),
                num_repeats=int(args.train_num_repeats),
                base_seed=int(args.seed) + 1000 * channel_idx,
                labeling=EVAL_LABELING,
            )
        )
        print(f"channel/sample {channel_idx + 1}/{args.num_channels} ready", flush=True)

    raw_rows: list[dict[str, float | str]] = []
    for snr_idx, snr_db in enumerate([float(v) for v in args.snr_db]):
        print(f"[SNR {snr_idx + 1}/{len(args.snr_db)}] {snr_db:.1f} dB", flush=True)
        snr_linear = 10 ** (snr_db / 10.0)
        snr_per_stream = snr_linear / env.total_streams
        for channel_idx, true_channels in enumerate(true_channels_list):
            design_channels = np.asarray(true_channels, dtype=complex)
            eval_channels = design_channels
            f_rf = env.build_analog_precoder(design_channels)
            threshold_db = build_threshold_from_design_channels(
                engine=engine,
                env=env,
                design_user_channels=design_channels,
                f_rf=f_rf,
            )
            chains = {
                "svd": env.build_structured_digital_chain(design_channels, f_rf, snr_per_stream, strategy="svd"),
                "ucd": env.build_structured_digital_chain(design_channels, f_rf, snr_per_stream, strategy="ucd"),
            }
            sample_average = sample_averages[channel_idx]
            svd_eval = env.evaluate_precoder_current_receiver_average_parallel(
                user_channels=eval_channels,
                f_rf=f_rf,
                f_bb=chains["svd"].f_bb,
                snr_per_stream=snr_per_stream,
                bits_per_symbol=6,
                sample_average=sample_average,
                labeling=EVAL_LABELING,
            )
            ucd_eval = env.evaluate_ucd_precoder_current_receiver_average_b_chain(
                user_channels=eval_channels,
                f_rf=f_rf,
                f_bb=chains["ucd"].f_bb,
                q_chains=chains["ucd"].q_chains,
                r_chains=chains["ucd"].r_chains,
                snr_per_stream=snr_per_stream,
                bits_per_symbol=6,
                sample_average=sample_average,
                labeling=EVAL_LABELING,
            )
            ai_strategy = "ucd" if snr_db >= threshold_db else "svd"
            oracle_strategy = "ucd" if ucd_eval.sum_rate >= svd_eval.sum_rate else "svd"
            ao_values = {}
            for strategy in ("svd", "ucd", "ai", "oracle"):
                init_strategy = {"ai": ai_strategy, "oracle": oracle_strategy}.get(strategy, strategy)
                result = optimize_soft_joint_ao(
                    env=env,
                    user_channels=design_channels,
                    receiver_user_channels=eval_channels,
                    snr_per_stream=snr_per_stream,
                    bits_per_symbol=6,
                    train_average=sample_average,
                    eval_average=sample_average,
                    outer_iterations=int(args.ao_outer_iterations),
                    digital_steps=int(args.ao_digital_steps),
                    analog_steps=int(args.ao_analog_steps),
                    digital_lr=float(args.ao_digital_lr),
                    analog_lr=float(args.ao_analog_lr),
                    initial_temperature=float(args.ao_initial_temperature),
                    final_temperature=args.ao_final_temperature,
                    selection_temperature=float(args.ao_selection_temperature),
                    grad_clip_norm=args.ao_grad_clip_norm,
                    device=str(args.device),
                    initial_strategy=init_strategy,
                    initial_f_rf=f_rf,
                    initial_f_bb=chains[init_strategy].f_bb,
                    labeling=EVAL_LABELING,
                )
                ao_values[f"ao_{strategy}"] = float(result.optimized_receiver_eval.sum_rate)
            raw_rows.append(
                {
                    "channel_index": float(channel_idx),
                    "snr_db": float(snr_db),
                    "predicted_threshold_db": float(threshold_db),
                    "ai_strategy": ai_strategy,
                    "oracle_strategy": oracle_strategy,
                    "svd": float(svd_eval.sum_rate),
                    "ucd": float(ucd_eval.sum_rate),
                    "ai_switch": float(ucd_eval.sum_rate if ai_strategy == "ucd" else svd_eval.sum_rate),
                    "oracle_switch": float(max(svd_eval.sum_rate, ucd_eval.sum_rate)),
                    **ao_values,
                }
            )
            print(
                f"  channel {channel_idx + 1}/{args.num_channels}: "
                f"thr={threshold_db:.2f}, ai={ai_strategy}, oracle={oracle_strategy}, "
                f"ao_ai={ao_values['ao_ai']:.2f}, ao_oracle={ao_values['ao_oracle']:.2f}",
                flush=True,
            )

    summary_rows = summarize(raw_rows)
    raw_csv = out_dir / "k8_d3_64qam_softao_ablation_raw.csv"
    summary_csv = out_dir / "k8_d3_64qam_softao_ablation_summary.csv"
    write_csv(raw_csv, raw_rows)
    write_csv(summary_csv, summary_rows)
    plot_summary(
        rows=summary_rows,
        out_png=out_dir / "k8_d3_64qam_softao_ablation.png",
        out_pdf=out_dir / "k8_d3_64qam_softao_ablation.pdf",
    )
    with (out_dir / "k8_d3_64qam_softao_ablation_meta.json").open("w", encoding="utf-8") as handle:
        json.dump(vars(args), handle, indent=2)
    print(f"saved raw csv: {raw_csv}", flush=True)
    print(f"saved summary csv: {summary_csv}", flush=True)


if __name__ == "__main__":
    main()
