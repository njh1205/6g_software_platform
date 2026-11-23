from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset

ROOT = Path(__file__).resolve().parent.parent
AI_DIR = ROOT / "ai"
CLASSICAL_DIR = ROOT / "classical"
for extra_path in (ROOT, AI_DIR, CLASSICAL_DIR):
    text = str(extra_path)
    if text not in sys.path:
        sys.path.insert(0, text)

from ai.learn_svd_ucd_threshold import load_threshold_samples
from ai.mac_hard_moe_engine import MAC_Assisted_Hard_MoE
from classical.channel_estimation import estimate_user_channels_with_gaussian_error
from classical.channel_estimation_mmse import (
    estimate_channel_covariance_from_model,
    estimate_user_channels_with_mmse_pilots_full_covariance,
)
from classical.multiuser_simulation_environment import MultiUserSimulationEnvironment
from classical.sic_sample_average import build_multiuser_sample_average
from classical.soft_joint_ao_optimizer import optimize_soft_joint_ao


EVAL_LABELING = "gray_standard"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot one combined single-config figure with SVD/GMD/UCD/AI-threshold/soft-AO "
            "and the Gaussian Upper Bound."
        )
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Legacy K=2 plotting entry: archived threshold dataset .npz (no default remains).",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        required=True,
        help="Legacy K=2 plotting entry: archived per-config model dir matching --dataset.",
    )
    parser.add_argument(
        "--allow-legacy-checkpoint",
        action="store_true",
        help="Allow unversioned threshold checkpoints for interface-only smoke tests.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="ai/results/k2_ai_softao_combined_5to45_step2p5.png",
    )
    parser.add_argument("--config-id", type=int, default=0)
    parser.add_argument("--num-users", type=int, default=None)
    parser.add_argument("--num-tx-antennas", type=int, default=None)
    parser.add_argument("--num-rx-antennas", type=int, default=None)
    parser.add_argument("--num-rf-chains", type=int, default=None)
    parser.add_argument("--num-streams-per-user", type=int, default=None)
    parser.add_argument("--channel-type", type=str, default="cdl-a")
    parser.add_argument("--mode", choices=("perfect", "gaussian", "mmse_fullcov"), default="perfect")
    parser.add_argument("--csi-nmse-db", type=float, default=-20.0)
    parser.add_argument("--pilot-length", type=int, default=16)
    parser.add_argument("--pilot-snr-db", type=float, default=None)
    parser.add_argument("--reuse-pilot-noise-across-snr", action="store_true")
    parser.add_argument("--covariance-num-samples", type=int, default=256)
    parser.add_argument("--covariance-diagonal-loading", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=20260327)
    parser.add_argument("--bits-per-symbol", type=int, default=6)
    parser.add_argument("--snr-start-db", type=float, default=5.0)
    parser.add_argument("--snr-stop-db", type=float, default=45.0)
    parser.add_argument("--snr-step-db", type=float, default=2.5)
    parser.add_argument("--train-num-samples", type=int, default=128)
    parser.add_argument("--train-num-repeats", type=int, default=2)
    parser.add_argument("--ao-outer-iterations", type=int, default=5)
    parser.add_argument("--ao-digital-steps", type=int, default=80)
    parser.add_argument("--ao-analog-steps", type=int, default=40)
    parser.add_argument("--ao-digital-lr", type=float, default=0.03)
    parser.add_argument("--ao-analog-lr", type=float, default=0.01)
    parser.add_argument("--ao-initial-temperature", type=float, default=1.0)
    parser.add_argument("--ao-final-temperature", type=float, default=None)
    parser.add_argument("--ao-selection-temperature", type=float, default=1.0)
    parser.add_argument("--ao-grad-clip-norm", type=float, default=10.0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--reuse-csv", type=str, default=None)
    parser.add_argument("--reuse-meta", type=str, default=None)
    return parser.parse_args()


def build_snr_values(start_db: float, stop_db: float, step_db: float) -> np.ndarray:
    if step_db <= 0.0:
        raise ValueError(f"snr_step_db must be positive, got {step_db}.")
    return np.arange(start_db, stop_db + 0.5 * step_db, step_db, dtype=float)


def pick_representative_sample(dataset_path: Path, config_id: int):
    samples = load_threshold_samples(dataset_path)
    config_samples = [sample for sample in samples if int(sample.config_id) == int(config_id)]
    if not config_samples:
        raise ValueError(f"No samples found for config_id={config_id}")
    single_cross = [sample for sample in config_samples if str(sample.crossing_type) == "single_cross"]
    candidates = single_cross if single_cross else config_samples
    median_threshold = float(np.median([float(sample.threshold_db) for sample in candidates]))
    ranked = sorted(
        candidates,
        key=lambda sample: (
            abs(float(sample.threshold_db) - median_threshold),
            int(sample.channel_index),
        ),
    )
    return ranked[0], config_samples


def local_index_within_config(sample, config_samples) -> int:
    ordered = sorted(config_samples, key=lambda item: item.channel_index)
    for idx, item in enumerate(ordered):
        if int(item.channel_index) == int(sample.channel_index):
            return idx
    raise ValueError(f"Cannot find local index for channel_index={sample.channel_index}")


def build_threshold_engine(
    model_dir: Path,
    device: torch.device,
    allow_legacy_checkpoint: bool = False,
) -> MAC_Assisted_Hard_MoE:
    model_map = {}
    for path in sorted(model_dir.glob("config_*_model.pt")):
        stem = path.stem
        config_id = int(stem.split("_")[1])
        model_map[config_id] = path
    if 0 not in model_map:
        raise ValueError(f"No config_0 checkpoint found in {model_dir}")
    return MAC_Assisted_Hard_MoE(
        config_to_model_paths=model_map,
        model_kwargs={},
        device=device,
        allow_legacy_pipeline=bool(allow_legacy_checkpoint),
    )


def predict_threshold_db(engine: MAC_Assisted_Hard_MoE, sample) -> float:
    valid_count = int(np.sum(sample.token_mask > 0.5))
    tokens = torch.from_numpy(np.asarray(sample.tokens[:valid_count, :3], dtype=np.float32)).to(
        device=engine.device,
        dtype=torch.float32,
    )
    threshold = engine(tokens, config_id=int(sample.config_id))
    return float(threshold.detach().cpu().reshape(-1)[0])


def build_threshold_from_design_channels(
    engine: MAC_Assisted_Hard_MoE,
    env: MultiUserSimulationEnvironment,
    design_user_channels: np.ndarray,
    f_rf: np.ndarray,
    config_id: int,
) -> float:
    effective_channels = env.build_effective_channels(design_user_channels, f_rf)
    token_rows = []
    eps = 1e-12
    for user_idx in range(env.num_users):
        bd_basis = env.build_bd_digital_basis(effective_channels, user_idx)
        _, _, whitened_channel = env.build_power_whitened_bd_channel(
            effective_channels=effective_channels,
            f_rf=f_rf,
            user_index=user_idx,
            bd_basis=bd_basis,
        )
        singular_values = np.linalg.svd(
            whitened_channel,
            compute_uv=False,
        )[: env.num_streams_per_user]
        singular_values = np.maximum(np.asarray(singular_values, dtype=float), eps)
        log_sigma = np.log(singular_values)
        centered_log_sigma = log_sigma - float(np.mean(log_sigma))
        power_fraction = singular_values**2 / max(float(np.sum(singular_values**2)), eps)
        for stream_idx in range(env.num_streams_per_user):
            token_rows.append(
                [
                    float(log_sigma[stream_idx]),
                    float(centered_log_sigma[stream_idx]),
                    float(power_fraction[stream_idx]),
                ]
            )
    tokens = torch.from_numpy(np.asarray(token_rows, dtype=np.float32)).to(
        device=engine.device,
        dtype=torch.float32,
    )
    threshold = engine(tokens, config_id=int(config_id))
    return float(threshold.detach().cpu().reshape(-1)[0])


def resolve_design_channels(
    env: MultiUserSimulationEnvironment,
    true_channels: np.ndarray,
    mode: str,
    snr_db: float,
    args: argparse.Namespace,
    covariance_cache,
    sample_seed: int,
) -> np.ndarray:
    if mode == "perfect":
        return np.asarray(true_channels, dtype=complex)
    if mode == "gaussian":
        return estimate_user_channels_with_gaussian_error(
            true_user_channels=true_channels,
            nmse_db=float(args.csi_nmse_db),
            seed=sample_seed,
        ).estimated_channels
    if mode == "mmse_fullcov":
        pilot_snr_db = float(args.pilot_snr_db) if args.pilot_snr_db is not None else float(snr_db)
        pilot_length = int(args.pilot_length)
        if pilot_length < int(env.num_tx_antennas):
            pilot_length = int(env.num_tx_antennas)
        remainder = pilot_length % int(env.num_tx_antennas)
        if remainder != 0:
            pilot_length += int(env.num_tx_antennas) - remainder
        return estimate_user_channels_with_mmse_pilots_full_covariance(
            true_user_channels=true_channels,
            channel_covariance=covariance_cache.covariance,
            channel_mean=covariance_cache.mean,
            pilot_length=pilot_length,
            pilot_snr_db=pilot_snr_db,
            seed=sample_seed,
        ).estimated_channels
    raise ValueError(f"Unsupported mode: {mode}")


def plot_series(
    ax,
    x_values: np.ndarray,
    y_values,
    *,
    label: str,
    color: str,
    marker: str,
    linewidth: float = 1.25,
    markersize: float = 4.8,
    linestyle: str = "-",
    markerfacecolor: str = "white",
    zorder: float = 3.0,
):
    ax.plot(
        x_values,
        y_values,
        label=label,
        color=color,
        linestyle=linestyle,
        linewidth=linewidth,
        marker=marker,
        markersize=markersize,
        markerfacecolor=markerfacecolor,
        markeredgecolor=color,
        markeredgewidth=0.95,
        zorder=zorder,
    )


def choose_zoom_window(
    snr_values_db: np.ndarray,
    threshold_predictions_db: list[float],
    focus_curves: list[np.ndarray],
) -> tuple[float, float, float, float]:
    focus_snr_db = float(np.median(np.asarray(threshold_predictions_db, dtype=float)))
    switch_idx = int(np.argmin(np.abs(np.asarray(snr_values_db, dtype=float) - focus_snr_db)))
    left_idx = max(0, switch_idx - 1)
    right_idx = min(len(snr_values_db) - 1, switch_idx + 2)
    if right_idx - left_idx < 2:
        left_idx = max(0, min(left_idx, len(snr_values_db) - 3))
        right_idx = min(len(snr_values_db) - 1, left_idx + 2)

    step_db = float(np.median(np.diff(snr_values_db))) if len(snr_values_db) > 1 else 1.0
    x_min = float(snr_values_db[left_idx] - 0.4 * step_db)
    x_max = float(snr_values_db[right_idx] + 0.4 * step_db)
    mask = (snr_values_db >= x_min - 1e-9) & (snr_values_db <= x_max + 1e-9)

    visible_values = [np.asarray(curve, dtype=float)[mask] for curve in focus_curves]
    y_min = min(float(np.min(values)) for values in visible_values if values.size > 0)
    y_max = max(float(np.max(values)) for values in visible_values if values.size > 0)
    y_pad = max(0.45, 0.12 * max(y_max - y_min, 1.0))
    return x_min, x_max, y_min - y_pad, y_max + y_pad


def load_cached_plot_inputs(csv_path: Path, meta_path: Path) -> dict:
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No curve rows found in {csv_path}")
    with meta_path.open("r", encoding="utf-8") as handle:
        meta = json.load(handle)
    snr_values_db = np.asarray([float(row["snr_db"]) for row in rows], dtype=float)
    threshold_predictions_db = [
        float(row.get("predicted_threshold_db", meta["predicted_threshold_db"])) for row in rows
    ]
    return {
        "snr_values_db": snr_values_db,
        "svd_curve": np.asarray([float(row["svd"]) for row in rows], dtype=float),
        "gmd_curve": np.asarray([float(row["gmd"]) for row in rows], dtype=float),
        "ucd_curve": np.asarray([float(row["ucd"]) for row in rows], dtype=float),
        "ai_curve": np.asarray([float(row["ai_threshold"]) for row in rows], dtype=float),
        "soft_ao_curve": np.asarray([float(row["soft_ao"]) for row in rows], dtype=float),
        "gaussian_upper_curve": np.asarray([float(row["gaussian_upper_bound"]) for row in rows], dtype=float),
        "threshold_predictions_db": threshold_predictions_db,
        "num_users": int(meta["num_users"]),
        "num_streams_per_user": int(meta["num_streams_per_user"]),
        "bits_per_symbol": int(meta["bits_per_symbol"]),
    }


def render_combined_figure(
    *,
    out_path: Path,
    snr_values_db: np.ndarray,
    svd_curve: np.ndarray,
    gmd_curve: np.ndarray,
    ucd_curve: np.ndarray,
    ai_curve: np.ndarray,
    soft_ao_curve: np.ndarray,
    gaussian_upper_curve: np.ndarray,
    threshold_predictions_db: list[float],
    num_users: int,
    num_streams_per_user: int,
    bits_per_symbol: int,
    snr_step_db: float,
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.9))
    style_map = {
        "svd": {"label": "SVD", "color": "#2c7bb6", "marker": "d", "zorder": 3.2},
        "gmd": {"label": "GMD", "color": "#ff7f0e", "marker": "v", "zorder": 3.3},
        "ucd": {"label": "UCD", "color": "#2ca02c", "marker": "o", "zorder": 3.4},
        "ai": {"label": "AI threshold", "color": "#d62728", "marker": "s", "zorder": 3.5},
        "soft_ao": {"label": "soft-AO", "color": "#9467bd", "marker": "^", "zorder": 3.6},
    }

    plot_series(ax, snr_values_db, svd_curve, **style_map["svd"])
    plot_series(ax, snr_values_db, gmd_curve, **style_map["gmd"])
    plot_series(ax, snr_values_db, ucd_curve, **style_map["ucd"])
    plot_series(ax, snr_values_db, ai_curve, **style_map["ai"])
    plot_series(ax, snr_values_db, soft_ao_curve, **style_map["soft_ao"])
    ax.plot(
        snr_values_db,
        gaussian_upper_curve,
        linestyle="--",
        linewidth=1.1,
        color="black",
        label="Gaussian Upper Bound",
        zorder=2.5,
    )

    x_margin = 0.55 * float(snr_step_db)
    ax.set_xlim(float(snr_values_db[0]) - x_margin, float(snr_values_db[-1]) + x_margin)
    ax.set_ylim(0.0, float(num_users * num_streams_per_user * bits_per_symbol) + 0.2)
    ax.set_xlabel("SNR [dB]")
    ax.set_ylabel("Average BICM Rate")
    ax.grid(True, alpha=0.18, linewidth=0.6)
    ax.legend(
        loc="upper left",
        frameon=True,
        framealpha=0.96,
        facecolor="white",
        edgecolor="0.75",
        fontsize=9.5,
    )

    zoom_xlim_left, zoom_xlim_right, zoom_ylim_bottom, zoom_ylim_top = choose_zoom_window(
        snr_values_db=snr_values_db,
        threshold_predictions_db=threshold_predictions_db,
        focus_curves=[svd_curve, ucd_curve, ai_curve, soft_ao_curve],
    )
    inset_ax = inset_axes(ax, width="34%", height="34%", loc="lower right", borderpad=1.0)
    plot_series(inset_ax, snr_values_db, svd_curve, linewidth=1.0, markersize=3.8, **style_map["svd"])
    plot_series(inset_ax, snr_values_db, ucd_curve, linewidth=1.0, markersize=3.8, **style_map["ucd"])
    plot_series(inset_ax, snr_values_db, ai_curve, linewidth=1.0, markersize=3.8, **style_map["ai"])
    plot_series(
        inset_ax,
        snr_values_db,
        soft_ao_curve,
        linewidth=1.0,
        markersize=3.9,
        markerfacecolor="#f4effb",
        **style_map["soft_ao"],
    )
    inset_ax.set_xlim(zoom_xlim_left, zoom_xlim_right)
    inset_ax.set_ylim(zoom_ylim_bottom, zoom_ylim_top)
    inset_ax.grid(True, alpha=0.14, linewidth=0.5)
    inset_ax.tick_params(labelsize=7.0, pad=1.0, length=2.2)
    for spine in inset_ax.spines.values():
        spine.set_linewidth(0.8)
    mark_inset(ax, inset_ax, loc1=2, loc2=4, fc="none", ec="0.25", lw=0.7)

    fig.subplots_adjust(left=0.10, right=0.99, bottom=0.12, top=0.98)
    fig.savefig(out_path, dpi=260, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.reuse_csv is not None:
        cached_csv_path = Path(args.reuse_csv)
        cached_meta_path = (
            Path(args.reuse_meta)
            if args.reuse_meta is not None
            else cached_csv_path.with_name(cached_csv_path.stem + "_meta.json")
        )
        cached = load_cached_plot_inputs(cached_csv_path, cached_meta_path)
        snr_values_db = np.asarray(cached["snr_values_db"], dtype=float)
        render_combined_figure(
            out_path=out_path,
            snr_values_db=snr_values_db,
            svd_curve=np.asarray(cached["svd_curve"], dtype=float),
            gmd_curve=np.asarray(cached["gmd_curve"], dtype=float),
            ucd_curve=np.asarray(cached["ucd_curve"], dtype=float),
            ai_curve=np.asarray(cached["ai_curve"], dtype=float),
            soft_ao_curve=np.asarray(cached["soft_ao_curve"], dtype=float),
            gaussian_upper_curve=np.asarray(cached["gaussian_upper_curve"], dtype=float),
            threshold_predictions_db=list(cached["threshold_predictions_db"]),
            num_users=int(cached["num_users"]),
            num_streams_per_user=int(cached["num_streams_per_user"]),
            bits_per_symbol=int(cached["bits_per_symbol"]),
            snr_step_db=float(np.median(np.diff(snr_values_db))) if len(snr_values_db) > 1 else 1.0,
        )
        print(f"reused cached curves: {cached_csv_path}", flush=True)
        print(f"reused cached meta: {cached_meta_path}", flush=True)
        print(f"saved plot: {out_path}", flush=True)
        return

    dataset_path = Path(args.dataset)
    sample, config_samples = pick_representative_sample(dataset_path, int(args.config_id))

    model_cfg = torch.load(
        Path(args.model_dir) / f"config_{int(args.config_id)}_model.pt",
        map_location="cpu",
        weights_only=False,
    ).get("config", {})
    num_users = int(args.num_users if args.num_users is not None else model_cfg["num_users"])
    num_tx_antennas = int(args.num_tx_antennas if args.num_tx_antennas is not None else model_cfg["num_tx_antennas"])
    num_rx_antennas = int(args.num_rx_antennas if args.num_rx_antennas is not None else model_cfg["num_rx_antennas"])
    num_rf_chains = int(args.num_rf_chains if args.num_rf_chains is not None else model_cfg["num_rf_chains"])
    num_streams_per_user = int(
        args.num_streams_per_user if args.num_streams_per_user is not None else model_cfg["num_streams_per_user"]
    )

    env = MultiUserSimulationEnvironment(
        num_users=num_users,
        num_tx_antennas=num_tx_antennas,
        num_rx_antennas=num_rx_antennas,
        num_rf_chains=num_rf_chains,
        num_streams_per_user=num_streams_per_user,
        channel_type=str(args.channel_type),
        digital_power_constraint=None,
    )
    local_idx = local_index_within_config(sample, config_samples)
    np.random.seed(int(args.seed) + 1_000_003 * int(args.config_id) + int(local_idx))
    true_channels = env.generate_user_channels()

    device = torch.device(str(args.device))
    engine = build_threshold_engine(
        Path(args.model_dir),
        device,
        allow_legacy_checkpoint=bool(args.allow_legacy_checkpoint),
    )
    threshold_db = predict_threshold_db(engine, sample)
    covariance_cache = None
    if str(args.mode) == "mmse_fullcov":
        covariance_cache = estimate_channel_covariance_from_model(
            channel_model=env.channel_model,
            num_samples=int(args.covariance_num_samples),
            seed=int(args.seed) + 400000,
            diagonal_loading=float(args.covariance_diagonal_loading),
        )

    snr_values_db = build_snr_values(args.snr_start_db, args.snr_stop_db, args.snr_step_db)
    sample_average = build_multiuser_sample_average(
        env=env,
        bits_per_symbol=int(args.bits_per_symbol),
        num_samples=int(args.train_num_samples),
        num_repeats=int(args.train_num_repeats),
        base_seed=int(args.seed) + 1000 * int(sample.channel_index),
        labeling=EVAL_LABELING,
    )

    svd_curve = []
    gmd_curve = []
    ucd_curve = []
    ai_curve = []
    soft_ao_curve = []
    gaussian_upper_curve = []
    threshold_predictions_db = []
    curve_rows = []

    for snr_db in snr_values_db:
        snr_linear = 10 ** (float(snr_db) / 10.0)
        snr_per_stream = snr_linear / env.total_streams
        design_seed = int(args.seed) + 100000 * int(sample.channel_index) + int(round(float(snr_db) * 100))
        if bool(args.reuse_pilot_noise_across_snr):
            design_seed = int(args.seed) + 100000 * int(sample.channel_index)
        design_channels = resolve_design_channels(
            env=env,
            true_channels=true_channels,
            mode=str(args.mode),
            snr_db=float(snr_db),
            args=args,
            covariance_cache=covariance_cache,
            sample_seed=design_seed,
        )
        eval_channels = np.asarray(true_channels if str(args.mode) == "perfect" else design_channels, dtype=complex)
        f_rf = env.build_analog_precoder(design_channels)
        threshold_db_runtime = build_threshold_from_design_channels(
            engine=engine,
            env=env,
            design_user_channels=design_channels,
            f_rf=f_rf,
            config_id=int(args.config_id),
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

        if str(args.mode) == "perfect":
            svd_eval = env.evaluate_precoder_current_receiver_average_parallel(
                user_channels=eval_channels,
                f_rf=f_rf,
                f_bb=svd_chain.f_bb,
                snr_per_stream=snr_per_stream,
                bits_per_symbol=int(args.bits_per_symbol),
                sample_average=sample_average,
                labeling=EVAL_LABELING,
            )
        else:
            svd_eval = env.evaluate_precoder_current_receiver_average(
                user_channels=eval_channels,
                f_rf=f_rf,
                f_bb=svd_chain.f_bb,
                snr_per_stream=snr_per_stream,
                bits_per_symbol=int(args.bits_per_symbol),
                sample_average=sample_average,
                labeling=EVAL_LABELING,
            )
        gmd_eval = env.evaluate_precoder_current_receiver_average_thp(
            user_channels=eval_channels,
            f_rf=f_rf,
            f_bb=gmd_chain.f_bb,
            snr_per_stream=snr_per_stream,
            bits_per_symbol=int(args.bits_per_symbol),
            sample_average=sample_average,
            labeling=EVAL_LABELING,
        )
        ucd_eval = env.evaluate_ucd_precoder_current_receiver_average_b_chain(
            user_channels=eval_channels,
            f_rf=f_rf,
            f_bb=ucd_chain.f_bb,
            q_chains=ucd_chain.q_chains,
            r_chains=ucd_chain.r_chains,
            snr_per_stream=snr_per_stream,
            bits_per_symbol=int(args.bits_per_symbol),
            sample_average=sample_average,
            labeling=EVAL_LABELING,
        )

        ai_init_strategy = "ucd" if float(snr_db) >= threshold_db_runtime else "svd"
        ai_eval = ucd_eval if ai_init_strategy == "ucd" else svd_eval
        ai_init_chain = ucd_chain if ai_init_strategy == "ucd" else svd_chain
        ao_result = optimize_soft_joint_ao(
            env=env,
            user_channels=design_channels,
            receiver_user_channels=eval_channels,
            snr_per_stream=snr_per_stream,
            bits_per_symbol=int(args.bits_per_symbol),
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
            initial_strategy=ai_init_strategy,
            initial_f_rf=f_rf,
            initial_f_bb=ai_init_chain.f_bb,
            labeling=EVAL_LABELING,
        )
        ao_eval = ao_result.optimized_receiver_eval
        ao_logdet = env.evaluate_precoder_gaussian_logdet_sum_rate(
            user_channels=eval_channels,
            f_rf=ao_result.optimized_f_rf,
            f_bb=ao_result.optimized_f_bb,
            snr_per_stream=snr_per_stream,
        )

        svd_curve.append(float(svd_eval.sum_rate))
        gmd_curve.append(float(gmd_eval.sum_rate))
        ucd_curve.append(float(ucd_eval.sum_rate))
        ai_curve.append(float(ai_eval.sum_rate))
        soft_ao_curve.append(float(ao_eval.sum_rate))
        gaussian_upper_curve.append(float(ao_logdet))
        threshold_predictions_db.append(float(threshold_db_runtime))
        curve_rows.append(
            {
                "snr_db": float(snr_db),
                "svd": float(svd_eval.sum_rate),
                "gmd": float(gmd_eval.sum_rate),
                "ucd": float(ucd_eval.sum_rate),
                "ai_threshold": float(ai_eval.sum_rate),
                "soft_ao": float(ao_eval.sum_rate),
                "gaussian_upper_bound": float(ao_logdet),
                "predicted_threshold_db": float(threshold_db_runtime),
            }
        )

    csv_path = out_path.with_suffix(".csv")
    metrics_path = out_path.with_name(out_path.stem + "_meta.json")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "snr_db",
                "svd",
                "gmd",
                "ucd",
                "ai_threshold",
                "soft_ao",
                "gaussian_upper_bound",
                "predicted_threshold_db",
            ],
        )
        writer.writeheader()
        writer.writerows(curve_rows)
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "config_id": int(args.config_id),
                "channel_index": int(sample.channel_index),
                "true_threshold_db": float(sample.threshold_db),
                "predicted_threshold_db": float(threshold_db),
                "mode": str(args.mode),
                "num_users": int(num_users),
                "num_tx_antennas": int(num_tx_antennas),
                "num_rx_antennas": int(num_rx_antennas),
                "num_rf_chains": int(num_rf_chains),
                "num_streams_per_user": int(num_streams_per_user),
                "bits_per_symbol": int(args.bits_per_symbol),
                "snr_start_db": float(args.snr_start_db),
                "snr_stop_db": float(args.snr_stop_db),
                "snr_step_db": float(args.snr_step_db),
                "train_num_samples": int(args.train_num_samples),
                "train_num_repeats": int(args.train_num_repeats),
                "ao_outer_iterations": int(args.ao_outer_iterations),
                "ao_digital_steps": int(args.ao_digital_steps),
                "ao_analog_steps": int(args.ao_analog_steps),
                "ao_digital_lr": float(args.ao_digital_lr),
                "ao_analog_lr": float(args.ao_analog_lr),
                "ao_initial_temperature": float(args.ao_initial_temperature),
                "ao_final_temperature": None if args.ao_final_temperature is None else float(args.ao_final_temperature),
                "ao_selection_temperature": float(args.ao_selection_temperature),
                "ao_grad_clip_norm": None if args.ao_grad_clip_norm is None else float(args.ao_grad_clip_norm),
                "gaussian_upper_bound_definition": "log-det computed from the current soft-AO precoder",
                "evaluation_channel_source": "true_channels" if str(args.mode) == "perfect" else "estimated_channels",
                "pilot_length": int(args.pilot_length) if str(args.mode) == "mmse_fullcov" else None,
                "pilot_snr_db": None if args.pilot_snr_db is None else float(args.pilot_snr_db),
                "reuse_pilot_noise_across_snr": bool(args.reuse_pilot_noise_across_snr),
                "covariance_num_samples": int(args.covariance_num_samples) if str(args.mode) == "mmse_fullcov" else None,
                "covariance_diagonal_loading": float(args.covariance_diagonal_loading) if str(args.mode) == "mmse_fullcov" else None,
                "csi_nmse_db": float(args.csi_nmse_db) if str(args.mode) == "gaussian" else None,
            },
            handle,
            indent=2,
            sort_keys=True,
        )

    snr_values_db = np.asarray(snr_values_db, dtype=float)
    svd_curve = np.asarray(svd_curve, dtype=float)
    gmd_curve = np.asarray(gmd_curve, dtype=float)
    ucd_curve = np.asarray(ucd_curve, dtype=float)
    ai_curve = np.asarray(ai_curve, dtype=float)
    soft_ao_curve = np.asarray(soft_ao_curve, dtype=float)
    gaussian_upper_curve = np.asarray(gaussian_upper_curve, dtype=float)

    render_combined_figure(
        out_path=out_path,
        snr_values_db=snr_values_db,
        svd_curve=svd_curve,
        gmd_curve=gmd_curve,
        ucd_curve=ucd_curve,
        ai_curve=ai_curve,
        soft_ao_curve=soft_ao_curve,
        gaussian_upper_curve=gaussian_upper_curve,
        threshold_predictions_db=threshold_predictions_db,
        num_users=int(num_users),
        num_streams_per_user=int(num_streams_per_user),
        bits_per_symbol=int(args.bits_per_symbol),
        snr_step_db=float(args.snr_step_db),
    )

    print(
        f"config_id={int(args.config_id)}, selected channel_index={sample.channel_index}, "
        f"true_threshold={float(sample.threshold_db):.6f} dB",
        flush=True,
    )
    print(f"dataset threshold={threshold_db:.6f} dB", flush=True)
    print(f"saved plot: {out_path}", flush=True)
    print(f"saved curves: {csv_path}", flush=True)
    print(f"saved meta: {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
