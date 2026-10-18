from __future__ import annotations

import argparse

from .generator import DatasetConfig, generate_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate grouped SVD/CBD/UCD BICM-GMI selector labels."
    )
    parser.add_argument("--num-users", type=int, default=8)
    parser.add_argument("--num-tx-antennas", type=int, default=128)
    parser.add_argument("--num-rx-antennas", type=int, default=4)
    parser.add_argument("--num-streams-per-user", type=int, default=4)
    parser.add_argument("--bits-per-symbol", type=int, default=6)
    parser.add_argument("--labeling", choices=("gray_standard", "nr_like"), default="gray_standard")
    parser.add_argument("--channel-type", type=str, default="cdl-a")
    parser.add_argument(
        "--snr-values-db",
        type=float,
        nargs="+",
        default=[5, 10, 15, 17.5, 20, 22.5, 25, 27.5, 30],
    )
    parser.add_argument("--train-channels", type=int, default=1000)
    parser.add_argument("--validation-channels", type=int, default=200)
    parser.add_argument("--test-channels", type=int, default=300)
    parser.add_argument("--label-num-samples", type=int, default=128)
    parser.add_argument("--label-repeats", type=int, default=2)
    parser.add_argument("--label-batch-channels", type=int, default=8)
    parser.add_argument("--replica-radius", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260729)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-dir", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = DatasetConfig(
        num_users=args.num_users,
        num_tx_antennas=args.num_tx_antennas,
        num_rx_antennas=args.num_rx_antennas,
        num_streams_per_user=args.num_streams_per_user,
        bits_per_symbol=args.bits_per_symbol,
        labeling=args.labeling,
        channel_type=args.channel_type,
        snr_values_db=tuple(args.snr_values_db),
        train_channels=args.train_channels,
        validation_channels=args.validation_channels,
        test_channels=args.test_channels,
        label_num_samples=args.label_num_samples,
        label_repeats=args.label_repeats,
        label_batch_channels=args.label_batch_channels,
        replica_radius=args.replica_radius,
        seed=args.seed,
        device=args.device,
        output_dir=args.output_dir,
    )
    output_dir = generate_dataset(config)
    print(f"Dataset saved to: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
