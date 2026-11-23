from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CLASSICAL_DIR = ROOT / "classical"
for extra_path in (ROOT, CLASSICAL_DIR):
    text = str(extra_path)
    if text not in sys.path:
        sys.path.insert(0, text)

from ai.learn_svd_ucd_threshold import (
    ThresholdSample,
    SystemConfig,
    build_coarse_snr_values,
    build_config_features,
    build_default_sign_point_indices,
    build_env_from_config,
    build_snr_values,
    evaluate_svd_ucd_rates_on_grid,
    extract_bd_spectral_tokens,
    interpolate_threshold,
    locate_refinement_interval,
    load_threshold_samples,
    write_dataset_files,
)
from sic_sample_average import build_multiuser_sample_average


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate SVD/UCD threshold labels from a fixed saved channel pool.",
    )
    parser.add_argument("--channel-pool-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--output-prefix", type=str, default="channel_pool_threshold")
    parser.add_argument("--bits-per-symbol", type=int, default=6)
    parser.add_argument("--channel-type", type=str, default="cdl-a")
    parser.add_argument("--digital-power-constraint", type=float, default=None)
    parser.add_argument("--snr-start-db", type=float, default=0.0)
    parser.add_argument("--snr-stop-db", type=float, default=30.0)
    parser.add_argument("--snr-step-db", type=float, default=1.0)
    parser.add_argument("--coarse-snr-step-db", type=float, default=4.0)
    parser.add_argument("--train-num-samples", type=int, default=32)
    parser.add_argument("--train-num-repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260327)
    parser.add_argument("--labeling", choices=("gray_standard", "nr_like"), default="nr_like")
    parser.add_argument("--skip-rate-curves", action="store_true")
    parser.add_argument("--max-channels-per-config", type=int, default=None)
    parser.add_argument("--generator-workers", type=int, default=0)
    parser.add_argument("--checkpoint-every", type=int, default=50)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def _load_pool_files(channel_pool_dir: Path) -> list[Path]:
    files = sorted(
        path
        for path in channel_pool_dir.glob("*.npz")
        if "_user" not in path.stem
    )
    if not files:
        raise ValueError(f"No .npz channel-pool files found in {channel_pool_dir}")
    return files


def _config_from_json(config_json: str) -> SystemConfig:
    payload = json.loads(config_json)
    return SystemConfig(
        num_users=int(payload["num_users"]),
        num_tx_antennas=int(payload["num_tx_antennas"]),
        num_rx_antennas=int(payload["num_rx_antennas"]),
        num_rf_chains=int(payload["num_rf_chains"]),
        num_streams_per_user=int(payload["num_streams_per_user"]),
    )


def _generate_sample_from_fixed_channels(
    true_channels: np.ndarray,
    env,
    snr_values_db: np.ndarray,
    args: argparse.Namespace,
    channel_idx: int,
    config_id: int,
) -> ThresholdSample:
    f_rf = env.build_analog_precoder(true_channels)
    tokens = extract_bd_spectral_tokens(env=env, user_channels=true_channels, f_rf=f_rf)
    token_mask = np.ones(tokens.shape[0], dtype=np.float32)
    config_features = build_config_features(env=env, args=args)
    sample_average = build_multiuser_sample_average(
        env=env,
        bits_per_symbol=int(args.bits_per_symbol),
        num_samples=int(args.train_num_samples),
        num_repeats=int(args.train_num_repeats),
        base_seed=int(args.seed) + 1000 * int(channel_idx),
        labeling=str(args.labeling),
    )

    fine_step_db = float(args.snr_step_db)
    coarse_snr_values_db = build_coarse_snr_values(
        float(snr_values_db[0]),
        float(snr_values_db[-1]),
        float(args.coarse_snr_step_db),
        fine_step_db,
    )
    if coarse_snr_values_db.shape == snr_values_db.shape and np.allclose(coarse_snr_values_db, snr_values_db):
        eval_snr_values_db = snr_values_db
    else:
        coarse_svd_array, coarse_ucd_array = evaluate_svd_ucd_rates_on_grid(
            env=env,
            true_channels=true_channels,
            f_rf=f_rf,
            snr_values_db=coarse_snr_values_db,
            sample_average=sample_average,
            bits_per_symbol=int(args.bits_per_symbol),
            labeling=str(args.labeling),
        )
        eval_snr_values_db = locate_refinement_interval(
            coarse_snr_values_db=coarse_snr_values_db,
            coarse_delta_rates=coarse_ucd_array - coarse_svd_array,
            fine_start_db=float(snr_values_db[0]),
            fine_stop_db=float(snr_values_db[-1]),
            fine_step_db=fine_step_db,
        )

    refined_svd_array, refined_ucd_array = evaluate_svd_ucd_rates_on_grid(
        env=env,
        true_channels=true_channels,
        f_rf=f_rf,
        snr_values_db=eval_snr_values_db,
        sample_average=sample_average,
        bits_per_symbol=int(args.bits_per_symbol),
        labeling=str(args.labeling),
    )
    refined_delta_array = refined_ucd_array - refined_svd_array
    threshold_db, crossing_type = interpolate_threshold(eval_snr_values_db, refined_delta_array)

    if bool(args.skip_rate_curves):
        sign_point_indices = build_default_sign_point_indices(snr_values_db)
        sign_snr_values_db = np.asarray(snr_values_db[sign_point_indices], dtype=float)
        needed_snr_values_db = np.asarray(
            np.unique(np.concatenate([eval_snr_values_db, sign_snr_values_db])),
            dtype=float,
        )
        if len(needed_snr_values_db) == len(eval_snr_values_db) and np.allclose(needed_snr_values_db, eval_snr_values_db):
            needed_svd_array = refined_svd_array
            needed_ucd_array = refined_ucd_array
        else:
            needed_svd_array, needed_ucd_array = evaluate_svd_ucd_rates_on_grid(
                env=env,
                true_channels=true_channels,
                f_rf=f_rf,
                snr_values_db=needed_snr_values_db,
                sample_average=sample_average,
                bits_per_symbol=int(args.bits_per_symbol),
                labeling=str(args.labeling),
            )
        svd_array = np.full(len(snr_values_db), np.nan, dtype=float)
        ucd_array = np.full(len(snr_values_db), np.nan, dtype=float)
        for snr_db, svd_rate, ucd_rate in zip(needed_snr_values_db, needed_svd_array, needed_ucd_array):
            match_idx = np.where(np.isclose(snr_values_db, float(snr_db)))[0]
            if len(match_idx) > 0:
                target_idx = int(match_idx[0])
                svd_array[target_idx] = float(svd_rate)
                ucd_array[target_idx] = float(ucd_rate)
    else:
        if len(eval_snr_values_db) == len(snr_values_db) and np.allclose(eval_snr_values_db, snr_values_db):
            svd_array = refined_svd_array
            ucd_array = refined_ucd_array
        else:
            svd_array, ucd_array = evaluate_svd_ucd_rates_on_grid(
                env=env,
                true_channels=true_channels,
                f_rf=f_rf,
                snr_values_db=snr_values_db,
                sample_average=sample_average,
                bits_per_symbol=int(args.bits_per_symbol),
                labeling=str(args.labeling),
            )

    delta_array = ucd_array - svd_array
    return ThresholdSample(
        channel_index=int(channel_idx),
        config_id=int(config_id),
        tokens=tokens,
        token_mask=token_mask,
        config_features=config_features,
        threshold_db=threshold_db,
        crossing_type=crossing_type,
        svd_rates=svd_array,
        ucd_rates=ucd_array,
        delta_rates=delta_array,
    )


def _generate_sample_worker(
    payload: tuple[int, int, str, np.ndarray, np.ndarray, dict[str, object]],
) -> ThresholdSample:
    channel_idx, config_id, config_json_text, true_channels, snr_values_db, args_dict = payload
    args = argparse.Namespace(**args_dict)
    config = _config_from_json(config_json_text)
    env = build_env_from_config(config, args)
    return _generate_sample_from_fixed_channels(
        true_channels=np.asarray(true_channels, dtype=np.complex64),
        env=env,
        snr_values_db=np.asarray(snr_values_db, dtype=float),
        args=args,
        channel_idx=int(channel_idx),
        config_id=int(config_id),
    )


def main() -> None:
    args = parse_args()
    snr_values_db = build_snr_values(args.snr_start_db, args.snr_stop_db, args.snr_step_db)
    pool_dir = Path(args.channel_pool_dir)
    pool_files = _load_pool_files(pool_dir)
    dataset_path = Path(args.out_dir) / f"{args.output_prefix}_dataset.npz"
    samples: list[ThresholdSample] = load_threshold_samples(dataset_path) if args.resume else []
    existing_indices = {sample.channel_index for sample in samples}
    if existing_indices:
        print(f"resuming from {len(existing_indices)} saved samples: {dataset_path}", flush=True)

    global_channel_idx = 0
    payloads = []
    for config_id, pool_path in enumerate(pool_files):
        data = np.load(pool_path, allow_pickle=True)
        channels = np.asarray(data["channels"])
        config_json_text = str(data["config_json"].item())
        print(
            f"processing config={config_id} pool={pool_path.name} "
            f"shape={channels.shape}",
            flush=True,
        )
        limit = channels.shape[0]
        if args.max_channels_per_config is not None:
            limit = min(limit, max(int(args.max_channels_per_config), 0))
        for local_idx in range(limit):
            if global_channel_idx not in existing_indices:
                payloads.append(
                    (
                        int(global_channel_idx),
                        int(config_id),
                        config_json_text,
                        np.asarray(channels[local_idx], dtype=np.complex64),
                        np.asarray(snr_values_db, dtype=float),
                        vars(args).copy(),
                    )
                )
            global_channel_idx += 1

    if not payloads:
        write_dataset_files(samples, snr_values_db, args)
        print(f"saved dataset: {dataset_path}", flush=True)
        return

    new_count = 0
    checkpoint_every = max(int(args.checkpoint_every), 0)
    total_count = len(existing_indices) + len(payloads)
    if int(args.generator_workers) > 0:
        with ProcessPoolExecutor(max_workers=int(args.generator_workers)) as executor:
            future_map = {
                executor.submit(_generate_sample_worker, payload): payload[0]
                for payload in payloads
            }
            for future in as_completed(future_map):
                sample = future.result()
                samples.append(sample)
                samples = sorted(samples, key=lambda item: item.channel_index)
                new_count += 1
                print(
                    f"sample {sample.channel_index + 1}/{total_count}: "
                    f"threshold={sample.threshold_db:.3f} dB, type={sample.crossing_type}",
                    flush=True,
                )
                if checkpoint_every > 0 and (new_count % checkpoint_every == 0 or len(samples) == total_count):
                    write_dataset_files(samples, snr_values_db, args)
                    print(f"checkpoint saved after {len(samples)}/{total_count} samples", flush=True)
    else:
        for payload in payloads:
            sample = _generate_sample_worker(payload)
            samples.append(sample)
            samples = sorted(samples, key=lambda item: item.channel_index)
            new_count += 1
            print(
                f"sample {sample.channel_index + 1}/{total_count}: "
                f"threshold={sample.threshold_db:.3f} dB, type={sample.crossing_type}",
                flush=True,
            )
            if checkpoint_every > 0 and (new_count % checkpoint_every == 0 or len(samples) == total_count):
                write_dataset_files(samples, snr_values_db, args)
                print(f"checkpoint saved after {len(samples)}/{total_count} samples", flush=True)

    dataset_path, summary_path, curve_path = write_dataset_files(samples, snr_values_db, args)
    print(f"saved dataset: {dataset_path}", flush=True)
    print(f"saved thresholds: {summary_path}", flush=True)
    print(f"saved curves: {curve_path}", flush=True)


if __name__ == "__main__":
    main()
