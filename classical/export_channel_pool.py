from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from multiuser_simulation_environment import MultiUserSimulationEnvironment


@dataclass(frozen=True)
class ChannelPoolConfig:
    num_users: int
    num_tx_antennas: int
    num_rx_antennas: int
    num_rf_chains: int
    num_streams_per_user: int
    num_channels: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export raw multi-user channel pools for downstream AI datasets.",
    )
    parser.add_argument(
        "--config-pool-file",
        type=str,
        required=True,
        help="JSON file containing a list of channel-pool configs.",
    )
    parser.add_argument("--channel-type", type=str, default="cdl-a")
    parser.add_argument("--seed", type=int, default=20260327)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--output-prefix", type=str, default="channel_pool")
    parser.add_argument(
        "--split-per-user",
        action="store_true",
        help="Also save one NPZ file per user with shape (num_channels, Nr, Nt).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append new channels to existing files until each config reaches num_channels.",
    )
    return parser.parse_args()


def load_config_pool(config_pool_file: str) -> list[ChannelPoolConfig]:
    config_path = Path(config_pool_file)
    with config_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list) or not payload:
        raise ValueError("config_pool_file must contain a non-empty JSON list.")

    configs = []
    for item in payload:
        configs.append(
            ChannelPoolConfig(
                num_users=int(item["num_users"]),
                num_tx_antennas=int(item["num_tx_antennas"]),
                num_rx_antennas=int(item["num_rx_antennas"]),
                num_rf_chains=int(item["num_rf_chains"]),
                num_streams_per_user=int(item["num_streams_per_user"]),
                num_channels=int(item["num_channels"]),
            )
        )
    return configs


def export_one_config(
    config_id: int,
    config: ChannelPoolConfig,
    args: argparse.Namespace,
) -> Path:
    env = MultiUserSimulationEnvironment(
        num_users=int(config.num_users),
        num_tx_antennas=int(config.num_tx_antennas),
        num_rx_antennas=int(config.num_rx_antennas),
        num_rf_chains=int(config.num_rf_chains),
        num_streams_per_user=int(config.num_streams_per_user),
        channel_type=str(args.channel_type),
        ucd_waterfill=False,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.output_prefix}_config{config_id}_k{config.num_users}.npz"
    target_channels = int(config.num_channels)

    existing_channels = None
    start_idx = 0
    if bool(args.resume) and out_path.exists():
        existing = np.load(out_path, allow_pickle=True)
        existing_channels = np.asarray(existing["channels"], dtype=np.complex64)
        start_idx = int(existing_channels.shape[0])
        if existing_channels.shape[1:] != (
            int(config.num_users),
            int(config.num_rx_antennas),
            int(config.num_tx_antennas),
        ):
            raise ValueError(
                f"Existing file shape {existing_channels.shape} is incompatible with config {config}."
            )
        if start_idx > target_channels:
            raise ValueError(
                f"Existing file already has {start_idx} channels, which exceeds requested {target_channels}."
            )

    channels = np.zeros(
        (
            target_channels,
            int(config.num_users),
            int(config.num_rx_antennas),
            int(config.num_tx_antennas),
        ),
        dtype=np.complex64,
    )
    if existing_channels is not None:
        channels[:start_idx] = existing_channels

    for channel_idx in range(start_idx, target_channels):
        np.random.seed(int(args.seed) + 1_000_003 * int(config_id) + int(channel_idx))
        channels[channel_idx] = env.generate_user_channels().astype(np.complex64, copy=False)

    np.savez(
        out_path,
        channels=channels,
        config_json=json.dumps(asdict(config), indent=2, sort_keys=True),
        channel_type=str(args.channel_type),
        seed=int(args.seed),
    )

    if bool(args.split_per_user):
        for user_idx in range(int(config.num_users)):
            user_path = out_dir / f"{args.output_prefix}_config{config_id}_k{config.num_users}_user{user_idx}.npz"
            np.savez(
                user_path,
                channels=channels[:, user_idx],
                user_index=int(user_idx),
                config_json=json.dumps(asdict(config), indent=2, sort_keys=True),
                channel_type=str(args.channel_type),
                seed=int(args.seed),
            )
    return out_path


def main() -> None:
    args = parse_args()
    configs = load_config_pool(args.config_pool_file)
    print(
        f"exporting {len(configs)} channel-pool configs from {args.config_pool_file} "
        f"to {args.out_dir}",
        flush=True,
    )
    for config_id, config in enumerate(configs):
        out_path = export_one_config(config_id=config_id, config=config, args=args)
        print(
            "saved "
            f"config={config_id} K={config.num_users} Nt={config.num_tx_antennas} "
            f"Nr={config.num_rx_antennas} Nrf={config.num_rf_chains} Ns={config.num_streams_per_user} "
            f"num_channels={config.num_channels}: {out_path}",
            flush=True,
        )


if __name__ == "__main__":
    main()
