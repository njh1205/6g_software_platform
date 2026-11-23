from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
AI_DIR = ROOT / "ai"
CLASSICAL_DIR = ROOT / "classical"
for extra_path in (ROOT, AI_DIR, CLASSICAL_DIR):
    text = str(extra_path)
    if text not in sys.path:
        sys.path.insert(0, text)

from ai.mac_hard_moe_engine import MAC_Assisted_Hard_MoE
from classical.channel_estimation_mmse import (
    PreparedFullCovarianceMmsePilot,
    estimate_channel_covariance_from_model,
    estimate_user_channels_with_prepared_mmse_pilots,
    prepare_full_covariance_mmse_pilot,
    sample_user_channels_from_lmmse_posterior,
)
from classical.multiuser_simulation_environment import MultiUserSimulationEnvironment
from classical.sic_sample_average import build_multiuser_sample_average
from classical.soft_joint_ao_optimizer import optimize_soft_joint_ao


EVAL_LABELING = "gray_standard"
EXPERIMENT_RUNNER_VERSION = "k8_paper_avg_v5_gray"
THRESHOLD_FEATURE_SCHEMAS = ("power_whitened", "legacy_unwhitened")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Average K=8,64QAM SVD/GMD/UCD/AI+Soft-AO/Gaussian-reference curves.",
    )
    parser.add_argument("--out-dir", type=str, default="ai/results/letter_k8_d3_softao_avg")
    parser.add_argument("--model-dir", type=str, default="ai/results/letter_k8_d3_threshold_model")
    parser.add_argument(
        "--allow-legacy-checkpoint",
        action="store_true",
        help="Allow an unversioned threshold checkpoint for interface-only smoke tests.",
    )
    parser.add_argument("--mode", choices=("perfect", "mmse_fullcov"), default="perfect")
    parser.add_argument("--num-streams-per-user", type=int, default=3)
    parser.add_argument("--threshold-margin-db", type=float, default=0.0)
    parser.add_argument(
        "--threshold-feature-schema",
        choices=THRESHOLD_FEATURE_SCHEMAS,
        default="power_whitened",
        help="Spectral-token definition; it must match the threshold checkpoint training data.",
    )
    parser.add_argument(
        "--num-channels",
        type=int,
        default=8,
        help="Number of independent channel realizations reused across all SNR points.",
    )
    parser.add_argument("--seed", type=int, default=20260706)
    parser.add_argument("--snr-start-db", type=float, default=5.0)
    parser.add_argument("--snr-stop-db", type=float, default=45.0)
    parser.add_argument("--snr-step-db", type=float, default=5.0)
    parser.add_argument("--train-num-samples", type=int, default=32)
    parser.add_argument("--train-num-repeats", type=int, default=1)
    parser.add_argument("--eval-num-samples", type=int, default=128)
    parser.add_argument("--eval-num-repeats", type=int, default=2)
    parser.add_argument("--accept-num-samples", type=int, default=32)
    parser.add_argument("--accept-num-repeats", type=int, default=1)
    parser.add_argument("--accept-posterior-samples", type=int, default=4)
    parser.add_argument("--accept-confidence-z", type=float, default=1.959963984540054)
    parser.add_argument("--accept-margin", type=float, default=0.0)
    parser.add_argument("--pilot-length", type=int, default=128)
    parser.add_argument("--pilot-snr-db", type=float, default=None)
    parser.add_argument("--reuse-pilot-noise-across-snr", action="store_true")
    parser.add_argument("--covariance-num-samples", type=int, default=2048)
    parser.add_argument("--covariance-diagonal-loading", type=float, default=1e-6)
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
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from an atomically written per-channel checkpoint.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Discard an existing checkpoint for the same output stem and start again.",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=1,
        help="Checkpoint after this many newly completed channel/SNR evaluations.",
    )
    parser.add_argument(
        "--channel-cache",
        type=str,
        default=None,
        help="Replay pre-generated CDL-A channels from this .npz instead of calling Sionna.",
    )
    parser.add_argument(
        "--save-channel-cache",
        type=str,
        default=None,
        help="Write the channels used here to this .npz so Sionna-free machines can replay them.",
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def build_snr_values(start_db: float, stop_db: float, step_db: float) -> np.ndarray:
    if step_db <= 0.0:
        raise ValueError("snr_step_db must be positive.")
    return np.arange(start_db, stop_db + 0.5 * step_db, step_db, dtype=float)


def build_threshold_engine(
    model_dir: Path,
    device: torch.device,
    allow_legacy_checkpoint: bool = False,
) -> MAC_Assisted_Hard_MoE:
    model_path = model_dir / "config_0_model.pt"
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    return MAC_Assisted_Hard_MoE(
        config_to_model_paths={0: model_path},
        model_kwargs={},
        device=device,
        allow_legacy_pipeline=bool(allow_legacy_checkpoint),
    )


def build_threshold_from_design_channels(
    engine: MAC_Assisted_Hard_MoE,
    env: MultiUserSimulationEnvironment,
    design_user_channels: np.ndarray,
    f_rf: np.ndarray,
    feature_schema: str = "power_whitened",
) -> float:
    if feature_schema not in THRESHOLD_FEATURE_SCHEMAS:
        raise ValueError(f"Unsupported threshold feature schema: {feature_schema}")
    effective_channels = env.build_effective_channels(design_user_channels, f_rf)
    token_rows = []
    eps = 1e-12
    for user_idx in range(env.num_users):
        bd_basis = env.build_bd_digital_basis(effective_channels, user_idx)
        if feature_schema == "power_whitened":
            _, _, reduced_channel = env.build_power_whitened_bd_channel(
                effective_channels=effective_channels,
                f_rf=f_rf,
                user_index=user_idx,
                bd_basis=bd_basis,
            )
        else:
            reduced_channel = effective_channels[user_idx] @ bd_basis
        singular_values = np.linalg.svd(
            reduced_channel, compute_uv=False,
        )[: env.num_streams_per_user]
        singular_values = np.maximum(np.asarray(singular_values, dtype=float), eps)
        log_sigma = np.log(singular_values)
        centered = log_sigma - float(np.mean(log_sigma))
        power_fraction = singular_values**2 / max(float(np.sum(singular_values**2)), eps)
        for stream_idx in range(env.num_streams_per_user):
            token_rows.append(
                [
                    float(log_sigma[stream_idx]),
                    float(centered[stream_idx]),
                    float(power_fraction[stream_idx]),
                ]
            )
    tokens = torch.from_numpy(np.asarray(token_rows, dtype=np.float32)).to(
        device=engine.device, dtype=torch.float32,
    )
    threshold = engine(tokens, config_id=0)
    return float(threshold.detach().cpu().reshape(-1)[0])

def resolve_design_channels(
    env: MultiUserSimulationEnvironment,
    true_channels: np.ndarray,
    mode: str,
    snr_db: float,
    args: argparse.Namespace,
    prepared_mmse_cache: dict[float, PreparedFullCovarianceMmsePilot],
    seed: int,
) -> np.ndarray:
    if mode == "perfect":
        return np.asarray(true_channels, dtype=complex)
    pilot_snr_db = float(args.pilot_snr_db) if args.pilot_snr_db is not None else float(snr_db)
    prepared = prepared_mmse_cache[pilot_snr_db]
    return estimate_user_channels_with_prepared_mmse_pilots(
        true_user_channels=true_channels,
        prepared=prepared,
        seed=int(seed),
    ).estimated_channels


def build_disjoint_sample_averages(
    env: MultiUserSimulationEnvironment,
    num_channels: int,
    train_num_samples: int,
    train_num_repeats: int,
    eval_num_samples: int,
    eval_num_repeats: int,
    seed: int,
):
    """Build reproducible, non-overlapping Monte Carlo batches per channel."""

    for name, value in (
        ("num_channels", num_channels),
        ("train_num_samples", train_num_samples),
        ("train_num_repeats", train_num_repeats),
        ("eval_num_samples", eval_num_samples),
        ("eval_num_repeats", eval_num_repeats),
    ):
        if int(value) <= 0:
            raise ValueError(f"{name} must be positive, got {value}.")

    seed_stride = max(int(train_num_repeats), int(eval_num_repeats)) * env.num_users + 1
    # Fixed namespaces keep channel i bit-identical when num_channels changes.
    train_seed_start = int(seed) + 1_000_000
    eval_seed_start = int(seed) + 2_000_000_000
    train_averages = []
    eval_averages = []
    train_base_seeds = []
    eval_base_seeds = []
    for channel_idx in range(int(num_channels)):
        train_base_seed = train_seed_start + seed_stride * channel_idx
        eval_base_seed = eval_seed_start + seed_stride * channel_idx
        train_base_seeds.append(train_base_seed)
        eval_base_seeds.append(eval_base_seed)
        train_averages.append(
            build_multiuser_sample_average(
                env=env,
                bits_per_symbol=6,
                num_samples=int(train_num_samples),
                num_repeats=int(train_num_repeats),
                base_seed=train_base_seed,
                labeling=EVAL_LABELING,
            )
        )
        eval_averages.append(
            build_multiuser_sample_average(
                env=env,
                bits_per_symbol=6,
                num_samples=int(eval_num_samples),
                num_repeats=int(eval_num_repeats),
                base_seed=eval_base_seed,
                labeling=EVAL_LABELING,
            )
        )
    seed_metadata = {
        "seed_stride": int(seed_stride),
        "train_seed_namespace": int(train_seed_start),
        "eval_seed_namespace": int(eval_seed_start),
        "train_base_seeds": train_base_seeds,
        "eval_base_seeds": eval_base_seeds,
        "batches_disjoint": True,
        "common_evaluation_batches_across_methods_and_snr": True,
    }
    return train_averages, eval_averages, seed_metadata


def build_acceptance_sample_averages(
    env: MultiUserSimulationEnvironment,
    num_channels: int,
    num_samples: int,
    num_repeats: int,
    seed: int,
):
    """Build a third Monte Carlo namespace used only for candidate acceptance."""

    for name, value in (
        ("num_channels", num_channels),
        ("num_samples", num_samples),
        ("num_repeats", num_repeats),
    ):
        if int(value) <= 0:
            raise ValueError(f"{name} must be positive, got {value}.")
    seed_stride = int(num_repeats) * env.num_users + 1
    seed_start = int(seed) + 1_000_000_000
    base_seeds = [seed_start + seed_stride * idx for idx in range(int(num_channels))]
    averages = [
        build_multiuser_sample_average(
            env=env,
            bits_per_symbol=6,
            num_samples=int(num_samples),
            num_repeats=int(num_repeats),
            base_seed=base_seed,
            labeling=EVAL_LABELING,
        )
        for base_seed in base_seeds
    ]
    return averages, {
        "accept_seed_namespace": int(seed_start),
        "accept_base_seeds": base_seeds,
    }


def build_qr_receiver_chains(
    env: MultiUserSimulationEnvironment,
    design_user_channels: np.ndarray,
    f_rf: np.ndarray,
    f_bb: np.ndarray,
) -> list[np.ndarray]:
    """Design per-user QR receive projections from the design channel only."""

    effective_channels = env.build_effective_channels(design_user_channels, f_rf)
    user_blocks = env.split_user_blocks(f_bb)
    q_chains = []
    for user_idx in range(env.num_users):
        desired_block = effective_channels[user_idx] @ user_blocks[user_idx]
        q_factor, _ = env.qr_factors_with_positive_diagonal(desired_block)
        q_chains.append(np.asarray(q_factor, dtype=complex))
    return q_chains


def evaluate_designed_chain(
    env: MultiUserSimulationEnvironment,
    design_user_channels: np.ndarray,
    true_user_channels: np.ndarray,
    f_rf: np.ndarray,
    f_bb: np.ndarray,
    q_chains: list[np.ndarray],
    snr_per_stream: float,
    sample_average,
    receiver_mode: str,
):
    return env.evaluate_precoder_designed_chain_average(
        design_user_channels=design_user_channels,
        propagation_user_channels=true_user_channels,
        f_rf=f_rf,
        f_bb=f_bb,
        q_chains=q_chains,
        snr_per_stream=snr_per_stream,
        bits_per_symbol=6,
        sample_average=sample_average,
        receiver_mode=receiver_mode,
        labeling=EVAL_LABELING,
    )


def summarize_robust_acceptance_gains(
    paired_gains: np.ndarray | list[float],
    confidence_z: float,
    margin: float,
) -> dict[str, float]:
    gains = np.asarray(paired_gains, dtype=float).reshape(-1)
    if gains.size == 0 or not np.all(np.isfinite(gains)):
        raise ValueError("paired_gains must contain at least one finite value.")
    if float(confidence_z) < 0.0:
        raise ValueError("confidence_z must be non-negative.")
    mean_gain = float(np.mean(gains))
    std = float(np.std(gains, ddof=1)) if gains.size > 1 else 0.0
    sem = std / math.sqrt(gains.size) if gains.size > 1 else 0.0
    lower_bound = mean_gain - float(confidence_z) * sem
    return {
        "accepted": float(lower_bound >= float(margin)),
        "num_channel_samples": float(gains.size),
        "mean_gain": mean_gain,
        "std": std,
        "sem": sem,
        "lower_bound": lower_bound,
        "margin": float(margin),
    }


def evaluate_robust_candidate_acceptance(
    env: MultiUserSimulationEnvironment,
    design_user_channels: np.ndarray,
    propagation_channel_samples: np.ndarray,
    baseline_f_rf: np.ndarray,
    baseline_f_bb: np.ndarray,
    baseline_q_chains: list[np.ndarray],
    candidate_f_rf: np.ndarray,
    candidate_f_bb: np.ndarray,
    candidate_q_chains: list[np.ndarray],
    snr_per_stream: float,
    sample_average,
    receiver_mode: str,
    confidence_z: float,
    margin: float,
) -> dict[str, float]:
    propagation_channel_samples = np.asarray(propagation_channel_samples, dtype=complex)
    if propagation_channel_samples.ndim != 4:
        raise ValueError(
            "propagation_channel_samples must have shape "
            "(num_samples, num_users, num_rx, num_tx)."
        )
    paired_gains = []
    for propagation_channels in propagation_channel_samples:
        baseline_eval = evaluate_designed_chain(
            env=env,
            design_user_channels=design_user_channels,
            true_user_channels=propagation_channels,
            f_rf=baseline_f_rf,
            f_bb=baseline_f_bb,
            q_chains=baseline_q_chains,
            snr_per_stream=snr_per_stream,
            sample_average=sample_average,
            receiver_mode=receiver_mode,
        )
        candidate_eval = evaluate_designed_chain(
            env=env,
            design_user_channels=design_user_channels,
            true_user_channels=propagation_channels,
            f_rf=candidate_f_rf,
            f_bb=candidate_f_bb,
            q_chains=candidate_q_chains,
            snr_per_stream=snr_per_stream,
            sample_average=sample_average,
            receiver_mode=receiver_mode,
        )
        paired_gains.append(float(candidate_eval.sum_rate - baseline_eval.sum_rate))
    return summarize_robust_acceptance_gains(
        paired_gains=paired_gains,
        confidence_z=confidence_z,
        margin=margin,
    )


def average_rows(
    raw_rows: list[dict[str, float]],
    snr_values_db: np.ndarray,
    expected_num_channels: int | None = None,
) -> list[dict[str, float]]:
    out = []
    keys = [
        "svd",
        "gmd",
        "ucd",
        "rzf",
        "ai_threshold",
        "soft_ao",
        "soft_ao_gain_over_ai_threshold",
        "gaussian_upper_bound",
        "predicted_threshold_db",
        "soft_ao_accepted",
        "acceptance_validation_gain",
        "acceptance_validation_lower_bound",
    ]
    for snr_db in snr_values_db:
        group = [row for row in raw_rows if np.isclose(row["snr_db"], snr_db)]
        if not group:
            raise ValueError(f"Missing rows for SNR {snr_db}")
        if expected_num_channels is not None and len(group) != int(expected_num_channels):
            raise ValueError(
                f"SNR {snr_db} has {len(group)} rows; expected {expected_num_channels}. "
                "Resume the run before computing final averages."
            )
        item = {"snr_db": float(snr_db), "num_channels": float(len(group))}
        for key in keys:
            values = np.asarray([row[key] for row in group], dtype=float)
            item[key] = float(np.mean(values))
            std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            sem = std / math.sqrt(len(values)) if len(values) > 1 else 0.0
            item[f"{key}_std"] = std
            item[f"{key}_sem"] = sem
            item[f"{key}_ci95"] = 1.959963984540054 * sem
        out.append(item)
    return out


def summarize_channel_means(
    raw_rows: list[dict[str, float]],
    key: str,
    expected_snr_points: int,
) -> dict[str, float]:
    channel_indices = sorted({int(row["channel_index"]) for row in raw_rows})
    values = []
    for channel_index in channel_indices:
        channel_rows = [
            row for row in raw_rows if int(row["channel_index"]) == channel_index
        ]
        if len(channel_rows) != int(expected_snr_points):
            raise ValueError(
                f"Channel {channel_index} has {len(channel_rows)} rows; "
                f"expected {expected_snr_points}."
            )
        values.append(float(np.mean([row[key] for row in channel_rows])))
    value_array = np.asarray(values, dtype=float)
    std = float(np.std(value_array, ddof=1)) if len(value_array) > 1 else 0.0
    sem = std / math.sqrt(len(value_array)) if len(value_array) > 1 else 0.0
    return {
        "num_channels": float(len(value_array)),
        "mean": float(np.mean(value_array)),
        "std": std,
        "sem": sem,
        "ci95": 1.959963984540054 * sem,
    }


def write_csv(path: Path, rows: list[dict[str, float]]) -> None:
    if not rows:
        raise ValueError("No rows to write.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    with temporary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    temporary_path.replace(path)


def read_csv(path: Path) -> list[dict[str, float]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return [
            {key: float(value) for key, value in row.items()}
            for row in csv.DictReader(handle)
        ]


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(f".{path.name}.tmp")
    with temporary_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    temporary_path.replace(path)


def build_run_signature(args: argparse.Namespace, snr_values_db: np.ndarray) -> dict:
    excluded = {"resume", "overwrite", "checkpoint_every", "out_dir"}
    signature = {
        key: value
        for key, value in vars(args).items()
        if key not in excluded
    }
    signature["snr_values_db"] = [float(value) for value in snr_values_db]
    signature["evaluation_labeling"] = EVAL_LABELING
    signature["runner_version"] = EXPERIMENT_RUNNER_VERSION
    return signature


def load_checkpoint(
    raw_csv: Path,
    progress_json: Path,
    signature: dict,
    resume: bool,
    overwrite: bool,
) -> list[dict[str, float]]:
    if resume and overwrite:
        raise ValueError("--resume and --overwrite are mutually exclusive.")

    existing_paths = [path for path in (raw_csv, progress_json) if path.exists()]
    if overwrite:
        for path in existing_paths:
            path.unlink()
        existing_paths = []

    if not resume:
        if existing_paths:
            names = ", ".join(str(path) for path in existing_paths)
            raise FileExistsError(
                f"Existing checkpoint found: {names}. Use --resume to continue or "
                "--overwrite to start again."
            )
        return []

    if not existing_paths:
        return []
    if not raw_csv.exists() or not progress_json.exists():
        raise RuntimeError(
            "Incomplete checkpoint pair. Both the raw CSV and progress JSON are required to resume."
        )
    with progress_json.open("r", encoding="utf-8") as handle:
        progress = json.load(handle)
    if progress.get("signature") != signature:
        raise ValueError(
            "The checkpoint configuration does not match this command. "
            "Use the original arguments or choose a new output directory."
        )
    return read_csv(raw_csv)


def completed_row_keys(
    raw_rows: list[dict[str, float]],
    snr_values_db: np.ndarray,
    num_channels: int,
) -> set[tuple[int, float]]:
    valid_snr = {round(float(value), 9) for value in snr_values_db}
    completed: set[tuple[int, float]] = set()
    for row in raw_rows:
        channel_index = int(row["channel_index"])
        snr_db = round(float(row["snr_db"]), 9)
        if not 0 <= channel_index < int(num_channels):
            raise ValueError(f"Checkpoint channel index is out of range: {channel_index}")
        if snr_db not in valid_snr:
            raise ValueError(f"Checkpoint contains an unexpected SNR value: {snr_db}")
        key = (channel_index, snr_db)
        if key in completed:
            raise ValueError(f"Checkpoint contains a duplicate row for channel/SNR {key}")
        completed.add(key)
    return completed


def checkpoint_rows(
    raw_rows: list[dict[str, float]],
    raw_csv: Path,
    progress_json: Path,
    signature: dict,
    expected_rows: int,
    status: str = "running",
) -> None:
    ordered_rows = sorted(
        raw_rows,
        key=lambda row: (float(row["snr_db"]), int(row["channel_index"])),
    )
    write_csv(raw_csv, ordered_rows)
    write_json(
        progress_json,
        {
            "status": status,
            "completed_rows": len(ordered_rows),
            "expected_rows": int(expected_rows),
            "signature": signature,
        },
    )


def plot_average(avg_rows: list[dict[str, float]], out_png: Path, out_pdf: Path, title: str) -> None:
    snr = np.asarray([row["snr_db"] for row in avg_rows], dtype=float)
    curves = [
        ("svd", "SVD", "#1f77b4", "o", "-"),
        ("ucd", "UCD", "#d95f02", "s", "-"),
        ("gmd", "GMD", "#7f7f7f", "v", "--"),
        ("rzf", "RF-RZF", "#8c564b", "x", "--"),
        ("ai_threshold", "AI-threshold", "#9467bd", "^", ":"),
        ("soft_ao", "AI+Soft-AO", "#2ca02c", "D", "-"),
        ("gaussian_upper_bound", "Log-det bound", "#111111", None, "-."),
    ]
    plt.rcParams.update(
        {
            "font.size": 7.4,
            "axes.titlesize": 8.0,
            "axes.labelsize": 7.6,
            "legend.fontsize": 6.0,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
        }
    )
    fig, ax = plt.subplots(1, 1, figsize=(3.45, 2.55))
    for key, label, color, marker, linestyle in curves:
        ax.plot(
            snr,
            [row[key] for row in avg_rows],
            label=label,
            color=color,
            marker=marker,
            linestyle=linestyle,
            linewidth=1.55 if key != "gaussian_upper_bound" else 1.25,
            markersize=3.1 if marker else 0.0,
            alpha=0.96 if key != "gmd" else 0.78,
        )
    for key, color in (("ai_threshold", "#9467bd"), ("soft_ao", "#2ca02c")):
        mean = np.asarray([row[key] for row in avg_rows], dtype=float)
        ci95 = np.asarray([row[f"{key}_ci95"] for row in avg_rows], dtype=float)
        ax.fill_between(
            snr,
            np.maximum(mean - ci95, 0.0),
            np.minimum(mean + ci95, 192.0),
            color=color,
            alpha=0.10,
            linewidth=0.0,
        )
    ax.set_title(title, loc="left", pad=1.5)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Rate / bound (bits/s/Hz)")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.25)
    ax.set_xlim(float(snr[0]), float(snr[-1]))
    ax.legend(loc="upper left", ncol=2, frameon=False)
    fig.tight_layout(pad=0.45)
    fig.savefig(out_png, dpi=600, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if int(args.num_channels) <= 0:
        raise ValueError("--num-channels must be positive.")
    if int(args.checkpoint_every) <= 0:
        raise ValueError("--checkpoint-every must be positive.")
    for name in ("accept_num_samples", "accept_num_repeats", "accept_posterior_samples"):
        if int(getattr(args, name)) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive.")
    if float(args.accept_confidence_z) < 0.0:
        raise ValueError("--accept-confidence-z must be non-negative.")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    env = MultiUserSimulationEnvironment(
        num_users=8,
        num_tx_antennas=128,
        num_rx_antennas=4,
        num_rf_chains=32,
        num_streams_per_user=int(args.num_streams_per_user),
        channel_type="cdl-a",
        digital_power_constraint=None,
    )
    device = torch.device(str(args.device))
    engine = build_threshold_engine(
        Path(args.model_dir),
        device,
        allow_legacy_checkpoint=bool(args.allow_legacy_checkpoint),
    )
    snr_values_db = build_snr_values(args.snr_start_db, args.snr_stop_db, args.snr_step_db)
    stem = f"k8_d{int(args.num_streams_per_user)}_64qam_{args.mode}_avg{int(args.num_channels)}"
    raw_csv = out_dir / f"{stem}_raw.csv"
    avg_csv = out_dir / f"{stem}.csv"
    fig_png = out_dir / f"{stem}.png"
    fig_pdf = out_dir / f"{stem}.pdf"
    meta_json = out_dir / f"{stem}_meta.json"
    progress_json = out_dir / f"{stem}_progress.json"
    signature = build_run_signature(args, snr_values_db)
    raw_rows = load_checkpoint(
        raw_csv=raw_csv,
        progress_json=progress_json,
        signature=signature,
        resume=bool(args.resume),
        overwrite=bool(args.overwrite),
    )
    if bool(args.overwrite):
        for final_artifact in (avg_csv, fig_png, fig_pdf, meta_json):
            final_artifact.unlink(missing_ok=True)
    completed = completed_row_keys(
        raw_rows=raw_rows,
        snr_values_db=snr_values_db,
        num_channels=int(args.num_channels),
    )
    expected_rows = len(snr_values_db) * int(args.num_channels)
    if completed:
        print(f"resuming with {len(completed)}/{expected_rows} rows complete", flush=True)

    covariance_cache = None
    prepared_mmse_cache: dict[float, PreparedFullCovarianceMmsePilot] = {}
    if args.mode == "mmse_fullcov":
        covariance_cache = estimate_channel_covariance_from_model(
            channel_model=env.channel_model,
            num_samples=int(args.covariance_num_samples),
            seed=int(args.seed) + 400000,
            diagonal_loading=float(args.covariance_diagonal_loading),
        )
        pilot_snr_values = {
            float(args.pilot_snr_db) if args.pilot_snr_db is not None else float(snr_db)
            for snr_db in snr_values_db
        }
        for pilot_snr_db in sorted(pilot_snr_values):
            prepared_mmse_cache[pilot_snr_db] = prepare_full_covariance_mmse_pilot(
                channel_covariance=covariance_cache.covariance,
                channel_mean=covariance_cache.mean,
                num_rx_antennas=env.num_rx_antennas,
                num_tx_antennas=env.num_tx_antennas,
                pilot_length=int(args.pilot_length),
                pilot_snr_db=pilot_snr_db,
            )
        print(
            f"prepared {len(prepared_mmse_cache)} full-covariance LMMSE pilot operators",
            flush=True,
        )

    channel_cache_path = Path(args.channel_cache) if args.channel_cache else None
    if channel_cache_path is not None:
        with np.load(channel_cache_path, allow_pickle=False) as blob:
            for key, expected in (
                ("num_users", env.num_users),
                ("num_tx_antennas", env.num_tx_antennas),
                ("num_rx_antennas", env.num_rx_antennas),
                ("num_streams_per_user", int(args.num_streams_per_user)),
                ("seed", int(args.seed)),
            ):
                if int(blob[key]) != int(expected):
                    raise ValueError(
                        f"channel cache {channel_cache_path.name}: {key}={int(blob[key])}, expected {int(expected)}"
                    )
            cached = np.asarray(blob["channels"])
        if cached.shape[0] < int(args.num_channels):
            raise ValueError(
                f"channel cache holds {cached.shape[0]} channels, --num-channels asks {int(args.num_channels)}"
            )
        true_channels_list = [cached[i] for i in range(int(args.num_channels))]
        print(f"replayed {len(true_channels_list)} channels from {channel_cache_path}", flush=True)
    else:
        true_channels_list = []
        for channel_idx in range(int(args.num_channels)):
            np.random.seed(int(args.seed) + channel_idx)
            true_channels_list.append(env.generate_user_channels())
            print(f"true channel {channel_idx + 1}/{args.num_channels} ready", flush=True)
    if args.save_channel_cache:
        cache_out = Path(args.save_channel_cache)
        cache_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_out,
            channels=np.stack([np.asarray(c, dtype=complex) for c in true_channels_list]),
            num_users=env.num_users,
            num_tx_antennas=env.num_tx_antennas,
            num_rx_antennas=env.num_rx_antennas,
            num_streams_per_user=int(args.num_streams_per_user),
            seed=int(args.seed),
            channel_type="cdl-a",
        )
        print(f"saved channel cache: {cache_out}", flush=True)
    channel_source = "sionna-cdl-a-live"
    if channel_cache_path is not None:
        digest = hashlib.sha256(channel_cache_path.read_bytes()).hexdigest()
        channel_source = f"cache:{channel_cache_path.name}:sha256={digest[:16]}"

    train_averages, eval_averages, sample_seed_metadata = build_disjoint_sample_averages(
        env=env,
        num_channels=int(args.num_channels),
        train_num_samples=int(args.train_num_samples),
        train_num_repeats=int(args.train_num_repeats),
        eval_num_samples=int(args.eval_num_samples),
        eval_num_repeats=int(args.eval_num_repeats),
        seed=int(args.seed),
    )
    acceptance_averages, acceptance_seed_metadata = build_acceptance_sample_averages(
        env=env,
        num_channels=int(args.num_channels),
        num_samples=int(args.accept_num_samples),
        num_repeats=int(args.accept_num_repeats),
        seed=int(args.seed),
    )
    sample_seed_metadata.update(acceptance_seed_metadata)
    sample_seed_metadata["three_way_batches_disjoint"] = True
    print(
        f"disjoint training/acceptance/evaluation batches ready for {args.num_channels} channels",
        flush=True,
    )

    rows_since_checkpoint = 0
    for snr_idx, snr_db in enumerate(snr_values_db):
        print(f"[SNR {snr_idx + 1}/{len(snr_values_db)}] {snr_db:.1f} dB", flush=True)
        snr_linear = 10 ** (float(snr_db) / 10.0)
        snr_per_stream = snr_linear / env.total_streams
        for channel_idx, true_channels in enumerate(true_channels_list):
            row_key = (channel_idx, round(float(snr_db), 9))
            if row_key in completed:
                continue
            design_seed = int(args.seed) + 100000 * channel_idx + int(round(float(snr_db) * 100))
            if bool(args.reuse_pilot_noise_across_snr):
                design_seed = int(args.seed) + 100000 * channel_idx
            design_channels = resolve_design_channels(
                env=env,
                true_channels=true_channels,
                mode=str(args.mode),
                snr_db=float(snr_db),
                args=args,
                prepared_mmse_cache=prepared_mmse_cache,
                seed=design_seed,
            )
            propagation_channels = np.asarray(true_channels, dtype=complex)
            f_rf = env.build_analog_precoder(design_channels)
            threshold_db = build_threshold_from_design_channels(
                engine=engine,
                env=env,
                design_user_channels=design_channels,
                f_rf=f_rf,
                feature_schema=str(args.threshold_feature_schema),
            )
            svd_chain = env.build_structured_digital_chain(
                user_channels=design_channels,
                f_rf=f_rf,
                snr_per_stream=snr_per_stream,
                strategy="svd",
            )
            gmd_chain = env.build_structured_digital_chain(
                user_channels=design_channels,
                f_rf=f_rf,
                snr_per_stream=snr_per_stream,
                strategy="gmd",
            )
            ucd_chain = env.build_structured_digital_chain(
                user_channels=design_channels,
                f_rf=f_rf,
                snr_per_stream=snr_per_stream,
                strategy="ucd",
            )
            train_average = train_averages[channel_idx]
            eval_average = eval_averages[channel_idx]
            svd_eval = evaluate_designed_chain(
                env=env,
                design_user_channels=design_channels,
                true_user_channels=propagation_channels,
                f_rf=f_rf,
                f_bb=svd_chain.f_bb,
                q_chains=svd_chain.q_chains,
                snr_per_stream=snr_per_stream,
                sample_average=eval_average,
                receiver_mode="parallel",
            )
            gmd_eval = evaluate_designed_chain(
                env=env,
                design_user_channels=design_channels,
                true_user_channels=propagation_channels,
                f_rf=f_rf,
                f_bb=gmd_chain.f_bb,
                q_chains=gmd_chain.q_chains,
                snr_per_stream=snr_per_stream,
                sample_average=eval_average,
                receiver_mode="thp",
            )
            ucd_eval = evaluate_designed_chain(
                env=env,
                design_user_channels=design_channels,
                true_user_channels=propagation_channels,
                f_rf=f_rf,
                f_bb=ucd_chain.f_bb,
                q_chains=ucd_chain.q_chains,
                snr_per_stream=snr_per_stream,
                sample_average=eval_average,
                receiver_mode="thp",
            )
            rzf_f_bb = env.build_rzf_digital_precoder(
                user_channels=design_channels,
                f_rf=f_rf,
                snr_per_stream=snr_per_stream,
            )
            rzf_q_chains = build_qr_receiver_chains(
                env=env,
                design_user_channels=design_channels,
                f_rf=f_rf,
                f_bb=rzf_f_bb,
            )
            rzf_eval = evaluate_designed_chain(
                env=env,
                design_user_channels=design_channels,
                true_user_channels=propagation_channels,
                f_rf=f_rf,
                f_bb=rzf_f_bb,
                q_chains=rzf_q_chains,
                snr_per_stream=snr_per_stream,
                sample_average=eval_average,
                receiver_mode="sic",
            )

            effective_threshold_db = threshold_db + float(args.threshold_margin_db)
            ai_init_strategy = "ucd" if float(snr_db) >= effective_threshold_db else "svd"
            ai_eval = ucd_eval if ai_init_strategy == "ucd" else svd_eval
            ai_init_chain = ucd_chain if ai_init_strategy == "ucd" else svd_chain
            ao_result = optimize_soft_joint_ao(
                env=env,
                user_channels=design_channels,
                receiver_user_channels=design_channels,
                snr_per_stream=snr_per_stream,
                bits_per_symbol=6,
                train_average=train_average,
                eval_average=eval_average,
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
                initial_strategy=ai_init_strategy,
                initial_f_rf=f_rf,
                initial_f_bb=ai_init_chain.f_bb,
                labeling=EVAL_LABELING,
            )
            ao_receiver_mode = "parallel" if ai_init_strategy == "svd" else "thp"
            candidate_q_chains = build_qr_receiver_chains(
                env=env,
                design_user_channels=design_channels,
                f_rf=ao_result.optimized_f_rf,
                f_bb=ao_result.optimized_f_bb,
            )
            if str(args.mode) == "perfect":
                acceptance_channel_samples = propagation_channels[None, ...]
            else:
                pilot_snr_db = (
                    float(args.pilot_snr_db)
                    if args.pilot_snr_db is not None
                    else float(snr_db)
                )
                posterior_seed = (
                    int(args.seed)
                    + 3_000_000_000
                    + 100_000 * channel_idx
                    + int(round(float(snr_db) * 100.0))
                )
                acceptance_channel_samples = sample_user_channels_from_lmmse_posterior(
                    estimated_channels=design_channels,
                    prepared=prepared_mmse_cache[pilot_snr_db],
                    num_samples=int(args.accept_posterior_samples),
                    seed=posterior_seed,
                )
            acceptance = evaluate_robust_candidate_acceptance(
                env=env,
                design_user_channels=design_channels,
                propagation_channel_samples=acceptance_channel_samples,
                baseline_f_rf=f_rf,
                baseline_f_bb=ai_init_chain.f_bb,
                baseline_q_chains=ai_init_chain.q_chains,
                candidate_f_rf=ao_result.optimized_f_rf,
                candidate_f_bb=ao_result.optimized_f_bb,
                candidate_q_chains=candidate_q_chains,
                snr_per_stream=snr_per_stream,
                sample_average=acceptance_averages[channel_idx],
                receiver_mode=ao_receiver_mode,
                confidence_z=float(args.accept_confidence_z),
                margin=float(args.accept_margin),
            )
            if bool(acceptance["accepted"]):
                selected_f_rf = ao_result.optimized_f_rf
                selected_f_bb = ao_result.optimized_f_bb
                selected_q_chains = candidate_q_chains
                ao_eval = evaluate_designed_chain(
                    env=env,
                    design_user_channels=design_channels,
                    true_user_channels=propagation_channels,
                    f_rf=selected_f_rf,
                    f_bb=selected_f_bb,
                    q_chains=selected_q_chains,
                    snr_per_stream=snr_per_stream,
                    sample_average=eval_average,
                    receiver_mode=ao_receiver_mode,
                )
            else:
                selected_f_rf = f_rf
                selected_f_bb = ai_init_chain.f_bb
                selected_q_chains = ai_init_chain.q_chains
                ao_eval = ai_eval
            logdet_bound = env.evaluate_precoder_gaussian_logdet_sum_rate(
                user_channels=propagation_channels,
                f_rf=selected_f_rf,
                f_bb=selected_f_bb,
                snr_per_stream=snr_per_stream,
            )
            raw_rows.append(
                {
                    "channel_index": float(channel_idx),
                    "snr_db": float(snr_db),
                    "svd": float(svd_eval.sum_rate),
                    "gmd": float(gmd_eval.sum_rate),
                    "ucd": float(ucd_eval.sum_rate),
                    "rzf": float(rzf_eval.sum_rate),
                    "ai_threshold": float(ai_eval.sum_rate),
                    "soft_ao": float(ao_eval.sum_rate),
                    "soft_ao_gain_over_ai_threshold": float(
                        ao_eval.sum_rate - ai_eval.sum_rate
                    ),
                    "gaussian_upper_bound": float(logdet_bound),
                    "predicted_threshold_db": float(threshold_db),
                    "effective_threshold_db": float(effective_threshold_db),
                    "soft_ao_accepted": float(acceptance["accepted"]),
                    "acceptance_num_channel_samples": float(
                        acceptance["num_channel_samples"]
                    ),
                    "acceptance_validation_gain": float(acceptance["mean_gain"]),
                    "acceptance_validation_gain_sem": float(acceptance["sem"]),
                    "acceptance_validation_lower_bound": float(acceptance["lower_bound"]),
                }
            )
            print(
                f"  channel {channel_idx + 1}/{args.num_channels}: "
                f"thr={threshold_db:.2f}, ai={ai_init_strategy}, "
                f"svd={svd_eval.sum_rate:.2f}, ucd={ucd_eval.sum_rate:.2f}, "
                f"rzf={rzf_eval.sum_rate:.2f}, ao={ao_eval.sum_rate:.2f}, "
                f"accepted={int(acceptance['accepted'])}",
                flush=True,
            )
            completed.add(row_key)
            rows_since_checkpoint += 1
            if rows_since_checkpoint >= int(args.checkpoint_every):
                checkpoint_rows(
                    raw_rows=raw_rows,
                    raw_csv=raw_csv,
                    progress_json=progress_json,
                    signature=signature,
                    expected_rows=expected_rows,
                )
                rows_since_checkpoint = 0

    checkpoint_rows(
        raw_rows=raw_rows,
        raw_csv=raw_csv,
        progress_json=progress_json,
        signature=signature,
        expected_rows=expected_rows,
        status="complete",
    )
    avg_rows = average_rows(
        raw_rows,
        snr_values_db,
        expected_num_channels=int(args.num_channels),
    )
    overall_metric_summary = {
        key: summarize_channel_means(
            raw_rows,
            key=key,
            expected_snr_points=len(snr_values_db),
        )
        for key in (
            "svd",
            "gmd",
            "ucd",
            "rzf",
            "ai_threshold",
            "soft_ao",
            "soft_ao_gain_over_ai_threshold",
        )
    }
    write_csv(avg_csv, avg_rows)
    plot_average(
        avg_rows=avg_rows,
        out_png=fig_png,
        out_pdf=fig_pdf,
        title=f"K=8, d={int(args.num_streams_per_user)}, 64QAM, {args.mode.replace('_', '-')}, avg {int(args.num_channels)}",
    )
    with (out_dir / f"{stem}_meta.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "num_users": 8,
                "num_tx_antennas": 128,
                "num_rx_antennas": 4,
                "num_rf_chains": 32,
                "num_streams_per_user": int(args.num_streams_per_user),
                "bits_per_symbol": 6,
                "runner_version": EXPERIMENT_RUNNER_VERSION,
                "num_channels": int(args.num_channels),
                "seed": int(args.seed),
                "mode": str(args.mode),
                "channel_source": channel_source,
                "snr_values_db": snr_values_db.tolist(),
                "labeling": EVAL_LABELING,
                "train_num_samples": int(args.train_num_samples),
                "train_num_repeats": int(args.train_num_repeats),
                "eval_num_samples": int(args.eval_num_samples),
                "eval_num_repeats": int(args.eval_num_repeats),
                "accept_num_samples": int(args.accept_num_samples),
                "accept_num_repeats": int(args.accept_num_repeats),
                "accept_posterior_samples": int(args.accept_posterior_samples),
                "accept_confidence_z": float(args.accept_confidence_z),
                "accept_margin": float(args.accept_margin),
                "monte_carlo_seed_plan": sample_seed_metadata,
                "ao_outer_iterations": int(args.ao_outer_iterations),
                "ao_digital_steps": int(args.ao_digital_steps),
                "ao_analog_steps": int(args.ao_analog_steps),
                "ao_digital_lr": float(args.ao_digital_lr),
                "ao_analog_lr": float(args.ao_analog_lr),
                "ao_initial_temperature": float(args.ao_initial_temperature),
                "ao_final_temperature": args.ao_final_temperature,
                "ao_selection_temperature": float(args.ao_selection_temperature),
                "device": str(args.device),
                "threshold_model_dir": str(args.model_dir),
                "allow_legacy_checkpoint": bool(args.allow_legacy_checkpoint),
                "gaussian_upper_bound_definition": "Gaussian-input upper reference computed from the current Soft-AO precoder",
                "rzf_definition": "Reduced-digital RZF-BF on the shared-RF effective channel with regularization 1/snr_per_stream, dominant-left-subspace reduction when d < N_r, and the same global hybrid transmit-power normalization.",
                "precoder_design_channel_source": (
                    "true_channels" if str(args.mode) == "perfect" else "mmse_estimated_channels"
                ),
                "structured_transmitter_channel_source": (
                    "true_channels" if str(args.mode) == "perfect" else "mmse_estimated_channels"
                ),
                "structured_receiver_channel_source": (
                    "true_channels" if str(args.mode) == "perfect" else "mmse_estimated_channels"
                ),
                "propagation_channel_source": "true_channels",
                "receiver_noise_handling": "Post-combining noise covariance Q^H Q is simulated and normalized per stream; no full Q^H Q covariance whitening is applied.",
                "channel_estimation_residual_handling": (
                    "Not applicable because Hhat equals Htrue in perfect mode."
                    if str(args.mode) == "perfect"
                    else "The design chain is frozen from Hhat and all reported observations are propagated through Htrue, retaining desired-channel mismatch, inter-stream leakage, and inter-user leakage."
                ),
                "soft_ao_acceptance_rule": (
                    "Accept the optimized candidate only when the lower confidence bound of its "
                    "paired hard-GMI gain on an independent acceptance batch is at least the "
                    "configured margin; otherwise return the selected SVD/UCD initialization."
                ),
                "soft_ao_acceptance_channel_model": (
                    "The realized true channel (equal to the design channel)."
                    if str(args.mode) == "perfect"
                    else "Independent samples from the Gaussian LMMSE posterior p(H|Hhat); the realized true test channel is not used for acceptance."
                ),
                "pilot_length": int(args.pilot_length) if str(args.mode) == "mmse_fullcov" else None,
                "pilot_snr_db": args.pilot_snr_db if str(args.mode) == "mmse_fullcov" else None,
                "pilot_snr_definition": (
                    "Uses the data-SNR grid point when pilot_snr_db is null; otherwise uses the fixed pilot_snr_db value."
                    if str(args.mode) == "mmse_fullcov"
                    else None
                ),
                "reuse_pilot_noise_across_snr": bool(args.reuse_pilot_noise_across_snr),
                "covariance_num_samples": (
                    int(args.covariance_num_samples) if str(args.mode) == "mmse_fullcov" else None
                ),
                "covariance_diagonal_loading": (
                    float(args.covariance_diagonal_loading)
                    if str(args.mode) == "mmse_fullcov"
                    else None
                ),
                "threshold_margin_db": float(args.threshold_margin_db),
                "threshold_feature_schema": str(args.threshold_feature_schema),
                "uncertainty_summary": (
                    "Across-channel sample standard deviation, standard error, and two-sided "
                    "normal-approximation 95% confidence half-width (1.959964 * SEM)."
                ),
                "channel_pairing": (
                    "The same independently generated true channels are reused at every SNR and, "
                    "when commands use the same seed, across perfect and LMMSE modes."
                ),
                "channel_averaged_metrics_over_snr_grid": overall_metric_summary,
            },
            handle,
            indent=2,
        )
    print(f"saved raw csv: {raw_csv}", flush=True)
    print(f"saved avg csv: {avg_csv}", flush=True)
    print(f"saved figure: {fig_png}", flush=True)


if __name__ == "__main__":
    main()
