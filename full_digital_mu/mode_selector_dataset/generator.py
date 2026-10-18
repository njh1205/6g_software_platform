from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.linalg import null_space, svd

try:
    from ..channel_model import ChannelModel
    from ..digital_precoder import DigitalStructuredPrecoder
    from .labels import TorchBicmLabelEngine, build_cbd_pair_block
except ImportError:
    from channel_model import ChannelModel
    from digital_precoder import DigitalStructuredPrecoder
    from labels import TorchBicmLabelEngine, build_cbd_pair_block


MODE_NAMES = ("SVD", "CBD", "UCD")


@dataclass(frozen=True)
class DatasetConfig:
    num_users: int = 8
    num_tx_antennas: int = 128
    num_rx_antennas: int = 4
    num_streams_per_user: int = 4
    bits_per_symbol: int = 6
    labeling: str = "gray_standard"
    channel_type: str = "cdl-a"
    snr_values_db: tuple[float, ...] = (
        5.0,
        10.0,
        15.0,
        17.5,
        20.0,
        22.5,
        25.0,
        27.5,
        30.0,
    )
    train_channels: int = 1000
    validation_channels: int = 200
    test_channels: int = 300
    label_num_samples: int = 128
    label_repeats: int = 2
    label_batch_channels: int = 8
    replica_radius: int = 1
    seed: int = 20260729
    device: str = "auto"
    output_dir: str = ""

    def validate(self) -> None:
        if self.num_streams_per_user > self.num_rx_antennas:
            raise ValueError("num_streams_per_user must not exceed num_rx_antennas.")
        if self.num_users * self.num_streams_per_user > self.num_tx_antennas:
            raise ValueError("Strict full-digital BD requires K*d <= Nt.")
        generic_bd_nullity = self.num_tx_antennas - (
            self.num_users - 1
        ) * self.num_rx_antennas
        if generic_bd_nullity < self.num_streams_per_user:
            raise ValueError(
                "The generic strict-BD nullity is below d: "
                f"Nt-(K-1)Nr={generic_bd_nullity} < {self.num_streams_per_user}."
            )
        if (
            self.label_num_samples <= 0
            or self.label_repeats <= 0
            or self.label_batch_channels <= 0
        ):
            raise ValueError("Label sample and repeat counts must be positive.")
        if not self.snr_values_db:
            raise ValueError("At least one SNR value is required.")
        if min(self.train_channels, self.validation_channels, self.test_channels) < 0:
            raise ValueError("Split channel counts must be non-negative.")


@dataclass(frozen=True)
class ReducedUserChannel:
    reduced_channel: np.ndarray
    left_vectors: np.ndarray
    right_vectors: np.ndarray
    singular_values: np.ndarray


def _build_reduced_users(
    user_channels: np.ndarray,
    num_streams_per_user: int,
) -> list[ReducedUserChannel]:
    num_users, _, num_tx_antennas = user_channels.shape
    reduced_users = []
    for user_idx in range(num_users):
        if num_users == 1:
            basis = np.eye(num_tx_antennas, dtype=complex)
        else:
            interference = np.vstack(
                [user_channels[idx] for idx in range(num_users) if idx != user_idx]
            )
            basis = null_space(interference)
        if basis.shape[1] < num_streams_per_user:
            raise ValueError(
                f"BD nullity {basis.shape[1]} is below d={num_streams_per_user}."
            )
        reduced = user_channels[user_idx] @ basis
        left, singular_values, vh = svd(reduced, full_matrices=False)
        reduced_users.append(
            ReducedUserChannel(
                reduced_channel=reduced,
                left_vectors=left[:, :num_streams_per_user],
                right_vectors=vh.conj().T[:, :num_streams_per_user],
                singular_values=singular_values[:num_streams_per_user],
            )
        )
    return reduced_users


def _sort_users(reduced_users: list[ReducedUserChannel]) -> list[ReducedUserChannel]:
    energies = np.asarray(
        [np.sum(reduced.singular_values**2) for reduced in reduced_users],
        dtype=float,
    )
    order = np.argsort(-energies, kind="stable")
    return [reduced_users[int(idx)] for idx in order]


def _ucd_output_snr(
    reduced: ReducedUserChannel,
    designer: DigitalStructuredPrecoder,
    snr_per_stream: float,
    num_users: int,
) -> np.ndarray:
    block = designer.design_ucd_transceiver_from_svd(
        u_eff=reduced.left_vectors,
        v_eff=reduced.right_vectors,
        singular_values=reduced.singular_values,
        snr_per_stream=snr_per_stream,
        alpha_override=1.0 / max(float(snr_per_stream), 1e-12),
    )
    effective = block.w_ucd.conj().T @ reduced.reduced_channel @ block.p_ucd
    noise_variance = np.maximum(
        np.real(np.diag(block.w_ucd.conj().T @ block.w_ucd)),
        1e-12,
    )
    return (
        float(snr_per_stream)
        * np.abs(np.diag(effective)) ** 2
        / noise_variance
    )


def _pair_blocks(singular_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    svd_blocks = []
    cbd_blocks = []
    num_streams = singular_values.shape[1]
    for user_values in singular_values:
        for pair_idx in range(num_streams // 2):
            strong = float(user_values[pair_idx])
            weak = float(user_values[num_streams - pair_idx - 1])
            svd_blocks.append(np.diag([strong, weak]).astype(complex))
            cbd_blocks.append(build_cbd_pair_block(strong, weak))
    if not svd_blocks:
        empty = np.empty((0, 2, 2), dtype=complex)
        return empty, empty.copy()
    return np.asarray(svd_blocks), np.asarray(cbd_blocks)


def _evaluate_modes_batch(
    reduced_channels: list[list[ReducedUserChannel]],
    snr_per_stream: float,
    engines: list[TorchBicmLabelEngine],
    designer: DigitalStructuredPrecoder,
) -> tuple[np.ndarray, np.ndarray]:
    singular_values = np.stack(
        [
            np.stack(
                [reduced.singular_values for reduced in reduced_users],
                axis=0,
            )
            for reduced_users in reduced_channels
        ],
        axis=0,
    )
    batch_size = len(reduced_channels)
    svd_rho = snr_per_stream * singular_values.reshape(batch_size, -1) ** 2
    ucd_rho = np.stack(
        [
            np.concatenate(
                [
                    _ucd_output_snr(
                        reduced=reduced,
                        designer=designer,
                        snr_per_stream=snr_per_stream,
                        num_users=len(reduced_users),
                    )
                    for reduced in reduced_users
                ]
            )
            for reduced_users in reduced_channels
        ],
        axis=0,
    )
    block_pairs = [_pair_blocks(values) for values in singular_values]
    svd_blocks = np.stack([blocks[0] for blocks in block_pairs], axis=0)
    cbd_blocks = np.stack([blocks[1] for blocks in block_pairs], axis=0)

    repeat_rates = []
    for engine in engines:
        svd_stream_rates, ucd_stream_rates = engine.scalar_gmi_comparison(
            reference_rho=svd_rho.reshape(-1),
            candidate_rho=ucd_rho.reshape(-1),
            reference_periodic=False,
            candidate_periodic=True,
        )
        svd_rate = np.sum(
            svd_stream_rates.reshape(
                batch_size,
                -1,
            ),
            axis=1,
        )
        ucd_rate = np.sum(
            ucd_stream_rates.reshape(
                batch_size,
                -1,
            ),
            axis=1,
        )
        if svd_blocks.shape[1]:
            flattened_svd = svd_blocks.reshape(-1, 2, 2)
            flattened_cbd = cbd_blocks.reshape(-1, 2, 2)
            svd_pair_rates, cbd_pair_rates = engine.paired_gmi(
                reference_blocks=flattened_svd,
                candidate_blocks=flattened_cbd,
                snr_per_stream=snr_per_stream,
            )
            cbd_gain = np.sum(
                (cbd_pair_rates - svd_pair_rates).reshape(
                    batch_size,
                    -1,
                ),
                axis=1,
            )
        else:
            cbd_gain = np.zeros(batch_size, dtype=float)
        cbd_rate = svd_rate + cbd_gain
        repeat_rates.append(np.stack([svd_rate, cbd_rate, ucd_rate], axis=1))

    repeat_rates_array = np.asarray(repeat_rates, dtype=float)
    maximum_rate = (
        singular_values.shape[1]
        * singular_values.shape[2]
        * engines[0].bits_per_symbol
    )
    repeat_rates_array = np.clip(repeat_rates_array, 0.0, maximum_rate)
    mean_rates = np.mean(repeat_rates_array, axis=0)
    if len(repeat_rates_array) > 1:
        sem_rates = np.std(repeat_rates_array, axis=0, ddof=1) / np.sqrt(
            len(repeat_rates_array)
        )
    else:
        sem_rates = np.zeros((batch_size, len(MODE_NAMES)), dtype=float)
    return mean_rates, sem_rates


def _empty_split_arrays(config: DatasetConfig) -> dict[str, np.ndarray]:
    return {
        "x_log10_post_bd_snr": np.empty(
            (0, config.num_users, config.num_streams_per_user),
            dtype=np.float32,
        ),
        "mode_rates": np.empty((0, len(MODE_NAMES)), dtype=np.float32),
        "mode_rate_sem": np.empty((0, len(MODE_NAMES)), dtype=np.float32),
        "optimal_mode": np.empty(0, dtype=np.int64),
        "snr_db": np.empty(0, dtype=np.float32),
        "channel_index": np.empty(0, dtype=np.int64),
        "channel_seed": np.empty(0, dtype=np.int64),
    }


def _write_split(
    config: DatasetConfig,
    split_name: str,
    num_channels: int,
    channel_index_offset: int,
    seed_offset: int,
    output_dir: Path,
) -> dict[str, object]:
    channel_model = ChannelModel(
        num_tx_antennas=config.num_tx_antennas,
        num_rx_antennas=config.num_rx_antennas,
        channel_type=config.channel_type,
    )
    engines = [
        TorchBicmLabelEngine(
            bits_per_symbol=config.bits_per_symbol,
            labeling=config.labeling,
            num_samples=config.label_num_samples,
            seed=config.seed + seed_offset + repeat_idx * 100003,
            device=config.device,
            replica_radius=config.replica_radius,
        )
        for repeat_idx in range(config.label_repeats)
    ]
    designer = DigitalStructuredPrecoder(
        num_rf_chains=config.num_tx_antennas,
        num_streams=config.num_streams_per_user,
        ucd_waterfill=False,
    )

    features = []
    mode_rates = []
    mode_rate_sem = []
    optimal_modes = []
    snr_values = []
    channel_indices = []
    channel_seeds = []
    reduced_channels = []
    split_channel_indices = []
    split_channel_seeds = []

    for local_channel_idx in range(num_channels):
        channel_index = channel_index_offset + local_channel_idx
        channel_seed = config.seed + 1000000 + channel_index * 7919
        np.random.seed(channel_seed)
        user_channels = np.stack(
            [channel_model.generate_channel() for _ in range(config.num_users)],
            axis=0,
        )
        reduced_channels.append(
            _sort_users(
                _build_reduced_users(
                    user_channels=user_channels,
                    num_streams_per_user=config.num_streams_per_user,
                )
            )
        )
        split_channel_indices.append(channel_index)
        split_channel_seeds.append(channel_seed)
        if (local_channel_idx + 1) % 50 == 0 or local_channel_idx + 1 == num_channels:
            print(
                f"[{split_name}] built channel {local_channel_idx + 1}/{num_channels} "
                f"seed={channel_seed}",
                flush=True,
            )

    for snr_idx, snr_db in enumerate(config.snr_values_db):
        snr_linear = 10.0 ** (float(snr_db) / 10.0)
        snr_per_stream = snr_linear / (
            config.num_users * config.num_streams_per_user
        )
        for start_idx in range(0, num_channels, config.label_batch_channels):
            stop_idx = min(start_idx + config.label_batch_channels, num_channels)
            channel_batch = reduced_channels[start_idx:stop_idx]
            rates, rate_sem = _evaluate_modes_batch(
                reduced_channels=channel_batch,
                snr_per_stream=snr_per_stream,
                engines=engines,
                designer=designer,
            )
            singular_values = np.stack(
                [
                    np.stack(
                        [reduced.singular_values for reduced in reduced_users],
                        axis=0,
                    )
                    for reduced_users in channel_batch
                ],
                axis=0,
            )
            post_bd_snr = snr_per_stream * singular_values**2
            features.extend(np.log10(np.maximum(post_bd_snr, 1e-12)))
            mode_rates.extend(rates)
            mode_rate_sem.extend(rate_sem)
            optimal_modes.extend(np.argmax(rates, axis=1).astype(int))
            batch_size = stop_idx - start_idx
            snr_values.extend([float(snr_db)] * batch_size)
            channel_indices.extend(split_channel_indices[start_idx:stop_idx])
            channel_seeds.extend(split_channel_seeds[start_idx:stop_idx])

        print(
            f"[{split_name}] labeled SNR {snr_idx + 1}/{len(config.snr_values_db)} "
            f"({float(snr_db):g} dB, {num_channels} channels)",
            flush=True,
        )

    if features:
        arrays = {
            "x_log10_post_bd_snr": np.asarray(features, dtype=np.float32),
            "mode_rates": np.asarray(mode_rates, dtype=np.float32),
            "mode_rate_sem": np.asarray(mode_rate_sem, dtype=np.float32),
            "optimal_mode": np.asarray(optimal_modes, dtype=np.int64),
            "snr_db": np.asarray(snr_values, dtype=np.float32),
            "channel_index": np.asarray(channel_indices, dtype=np.int64),
            "channel_seed": np.asarray(channel_seeds, dtype=np.int64),
        }
    else:
        arrays = _empty_split_arrays(config)
    np.savez(output_dir / f"{split_name}.npz", **arrays)

    labels = arrays["optimal_mode"]
    counts_by_mode = {
        mode_name: int(np.count_nonzero(labels == mode_idx))
        for mode_idx, mode_name in enumerate(MODE_NAMES)
    }
    counts_by_snr = {
        f"{float(snr_db):g}": int(
            np.count_nonzero(np.isclose(arrays["snr_db"], float(snr_db)))
        )
        for snr_db in config.snr_values_db
    }
    return {
        "samples": int(len(labels)),
        "samples_by_snr_db": counts_by_snr,
        "optimal_mode_counts": counts_by_mode,
    }


def _complexity_proxy(config: DatasetConfig) -> dict[str, int]:
    constellation_size = 2 ** config.bits_per_symbol
    return {
        "SVD": (
            config.num_users
            * config.num_streams_per_user
            * constellation_size
        ),
        "CBD": config.num_users
        * (
            (config.num_streams_per_user // 2) * constellation_size**2
            + (config.num_streams_per_user % 2) * constellation_size
        ),
        "UCD": (
            config.num_users
            * config.num_streams_per_user
            * constellation_size
            * (2 * config.replica_radius + 1) ** 2
        ),
    }


def generate_dataset(config: DatasetConfig) -> Path:
    config.validate()
    output_dir = (
        Path(config.output_dir)
        if config.output_dir
        else Path(__file__).resolve().parent / "datasets" / "formal"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    split_specs: Sequence[tuple[str, int, int]] = (
        ("train", config.train_channels, 0),
        ("validation", config.validation_channels, config.train_channels),
        (
            "test",
            config.test_channels,
            config.train_channels + config.validation_channels,
        ),
    )
    counts = {}
    for split_idx, (split_name, num_channels, channel_offset) in enumerate(split_specs):
        counts[split_name] = _write_split(
            config=config,
            split_name=split_name,
            num_channels=num_channels,
            channel_index_offset=channel_offset,
            seed_offset=(split_idx + 1) * 100000,
            output_dir=output_dir,
        )

    metadata = {
        "config": asdict(config),
        "mode_order": list(MODE_NAMES),
        "counts": counts,
        "arrays": {
            "x_log10_post_bd_snr": (
                "float32 [N,K,d], log10((10^(snr_db/10)/(K*d))*sigma_BD^2)"
            ),
            "mode_rates": "float32 [N,3], sum BICM-GMI in mode_order",
            "mode_rate_sem": "float32 [N,3], Monte Carlo standard error",
            "optimal_mode": "int64 [N], argmax(mode_rates)",
            "snr_db": "float32 [N]",
            "channel_index": "int64 [N]",
            "channel_seed": "int64 [N]",
        },
        "axis_order": {
            "users": "descending total strict-BD effective singular-value power",
            "streams": "descending singular value within each user",
        },
        "split_rule": (
            "Every SNR point from one physical channel realization stays in one split."
        ),
        "label_sampling": (
            "Independent symbols/noise per scalar stream and 2x2 pair; common random "
            "numbers are used only between the corresponding reference and candidate."
        ),
        "mode_definition": {
            "SVD": "All strict-BD user streams use scalar SVD transmission.",
            "CBD": (
                "Every user uses fixed strongest-weakest 2x2 GP-CBD pairs; "
                "an odd center stream remains scalar SVD."
            ),
            "UCD": "Every strict-BD user block uses UCD with periodic modulo detection.",
        },
        "complexity_proxy_candidate_distances": _complexity_proxy(config),
    }
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=True)
    return output_dir
