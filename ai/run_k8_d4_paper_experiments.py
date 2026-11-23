from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent.parent
AVERAGE_RUNNER = ROOT / "ai" / "run_k8_d3_softao_average.py"
PERFECT_FIGURE = ROOT / "letter" / "scripts" / "generate_k8_d4_standard_fig.py"
LMMSE_FIGURE = ROOT / "letter" / "scripts" / "generate_k8_d4_lmmse_fig.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the paired 100-channel perfect-CSI and LMMSE paper experiments.",
    )
    parser.add_argument(
        "--mode",
        choices=("both", "perfect", "mmse_fullcov"),
        default="both",
    )
    parser.add_argument("--num-channels", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260706)
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Directory holding the trained config_*_model.pt forwarded to the average runner "
        "(not versioned); build it with export_channel_pool -> "
        "generate_threshold_dataset_from_channel_pool -> train_threshold_per_config.",
    )
    parser.add_argument(
        "--perfect-out-dir",
        type=Path,
        default=Path("ai/results/letter_k8_d4_softao_avg100_model1000_gray_ao15_d3_a1"),
    )
    parser.add_argument(
        "--mmse-out-dir",
        type=Path,
        default=Path(
            "ai/results/letter_k8_d4_softao_avg100_model1000_gray_ao15_d3_a1_mmse_fullcov"
        ),
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Restart both selected experiments instead of resuming their checkpoints.",
    )
    parser.add_argument(
        "--skip-paper-figures",
        action="store_true",
        help="Do not regenerate the two figure files consumed by letter/main.tex.",
    )
    return parser.parse_args()


def run(command: list[str]) -> None:
    print("running:", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def build_average_command(
    args: argparse.Namespace,
    mode: str,
    out_dir: Path,
) -> list[str]:
    command = [
        sys.executable,
        str(AVERAGE_RUNNER),
        "--mode",
        mode,
        "--out-dir",
        str(out_dir),
        "--model-dir",
        str(args.model_dir),
        "--allow-legacy-checkpoint",
        "--threshold-feature-schema",
        "legacy_unwhitened",
        "--num-streams-per-user",
        "4",
        "--num-channels",
        str(args.num_channels),
        "--seed",
        str(args.seed),
        "--snr-start-db",
        "5",
        "--snr-stop-db",
        "40",
        "--snr-step-db",
        "5",
        "--train-num-samples",
        "32",
        "--train-num-repeats",
        "1",
        "--eval-num-samples",
        "128",
        "--eval-num-repeats",
        "2",
        "--accept-num-samples",
        "32",
        "--accept-num-repeats",
        "1",
        "--accept-posterior-samples",
        "4",
        "--accept-confidence-z",
        "1.959963984540054",
        "--accept-margin",
        "0",
        "--pilot-length",
        "128",
        "--covariance-num-samples",
        "2048",
        "--ao-outer-iterations",
        "15",
        "--ao-digital-steps",
        "3",
        "--ao-analog-steps",
        "1",
        "--ao-initial-temperature",
        "1",
        "--checkpoint-every",
        str(args.checkpoint_every),
        "--overwrite" if args.overwrite else "--resume",
    ]
    if args.device:
        command.extend(("--device", args.device))
    return command


def result_csv(out_dir: Path, mode: str, num_channels: int) -> Path:
    return out_dir / f"k8_d4_64qam_{mode}_avg{num_channels}.csv"


def main() -> None:
    args = parse_args()
    # Preflight: the two figure scripts live in letter/scripts/, which is absent from this repo.
    if not args.skip_paper_figures:
        missing = [str(p.relative_to(ROOT)) for p in (PERFECT_FIGURE, LMMSE_FIGURE) if not p.exists()]
        if missing:
            sys.exit(
                "missing paper figure scripts:\n  "
                + "\n  ".join(missing)
                + "\nRestore them under letter/scripts/, or rerun with --skip-paper-figures"
                " to run only the experiments."
            )
    if args.num_channels <= 0:
        raise ValueError("--num-channels must be positive.")
    if args.checkpoint_every <= 0:
        raise ValueError("--checkpoint-every must be positive.")

    if args.mode == "both":
        jobs = [
            ("perfect", args.perfect_out_dir, PERFECT_FIGURE),
            ("mmse_fullcov", args.mmse_out_dir, LMMSE_FIGURE),
        ]
    elif args.mode == "perfect":
        jobs = [("perfect", args.perfect_out_dir, PERFECT_FIGURE)]
    else:
        jobs = [("mmse_fullcov", args.mmse_out_dir, LMMSE_FIGURE)]

    for mode, out_dir, figure_script in jobs:
        run(build_average_command(args=args, mode=mode, out_dir=out_dir))
    if not args.skip_paper_figures:
        for mode, out_dir, figure_script in jobs:
            run(
                [
                    sys.executable,
                    str(figure_script),
                    "--csv-path",
                    str(result_csv(out_dir, mode, args.num_channels)),
                ]
            )


if __name__ == "__main__":
    main()
