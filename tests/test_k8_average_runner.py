from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ai.run_k8_d3_softao_average import (
    EVAL_LABELING,
    average_rows,
    build_acceptance_sample_averages,
    build_disjoint_sample_averages,
    build_run_signature,
    checkpoint_rows,
    completed_row_keys,
    load_checkpoint,
    summarize_robust_acceptance_gains,
    summarize_channel_means,
)
from ai.run_k8_d4_paper_experiments import build_average_command


RATE_KEYS = (
    "svd",
    "gmd",
    "ucd",
    "rzf",
    "ai_threshold",
    "soft_ao",
    "soft_ao_gain_over_ai_threshold",
    "gaussian_upper_bound",
    "predicted_threshold_db",
    "effective_threshold_db",
    "soft_ao_accepted",
    "acceptance_validation_gain",
    "acceptance_validation_lower_bound",
)


def make_row(channel_index: int, snr_db: float) -> dict[str, float]:
    row = {
        "channel_index": float(channel_index),
        "snr_db": float(snr_db),
    }
    row.update({key: float(channel_index + offset) for offset, key in enumerate(RATE_KEYS)})
    return row


def test_average_rows_reports_channel_level_ci_and_paired_gain() -> None:
    rows = [make_row(channel_index, 5.0) for channel_index in range(4)]
    summary = average_rows(rows, np.asarray([5.0]), expected_num_channels=4)[0]

    expected_std = float(np.std([0.0, 1.0, 2.0, 3.0], ddof=1))
    assert summary["num_channels"] == 4.0
    assert summary["svd"] == 1.5
    assert summary["svd_std"] == pytest.approx(expected_std)
    assert summary["svd_sem"] == pytest.approx(expected_std / 2.0)
    assert summary["svd_ci95"] == pytest.approx(1.959963984540054 * expected_std / 2.0)
    assert "soft_ao_gain_over_ai_threshold_ci95" in summary


def test_overall_gain_ci_uses_channels_as_independent_units() -> None:
    rows = []
    for channel_index in range(4):
        for snr_db in (5.0, 10.0):
            row = make_row(channel_index, snr_db)
            row["soft_ao_gain_over_ai_threshold"] = float(channel_index)
            rows.append(row)

    summary = summarize_channel_means(
        rows,
        key="soft_ao_gain_over_ai_threshold",
        expected_snr_points=2,
    )
    assert summary["num_channels"] == 4.0
    assert summary["mean"] == 1.5
    assert summary["sem"] == pytest.approx(np.std([0.0, 1.0, 2.0, 3.0], ddof=1) / 2.0)


def test_sample_average_seed_prefix_is_stable_when_channel_count_grows() -> None:
    env = SimpleNamespace(num_users=2, num_streams_per_user=1)
    train_two, eval_two, metadata_two = build_disjoint_sample_averages(
        env=env,
        num_channels=2,
        train_num_samples=3,
        train_num_repeats=1,
        eval_num_samples=4,
        eval_num_repeats=1,
        seed=29,
    )
    train_five, eval_five, metadata_five = build_disjoint_sample_averages(
        env=env,
        num_channels=5,
        train_num_samples=3,
        train_num_repeats=1,
        eval_num_samples=4,
        eval_num_repeats=1,
        seed=29,
    )

    assert metadata_two["train_base_seeds"] == metadata_five["train_base_seeds"][:2]
    assert metadata_two["eval_base_seeds"] == metadata_five["eval_base_seeds"][:2]
    for channel_index in range(2):
        np.testing.assert_array_equal(
            train_two[channel_index].batches[0][0].symbol_indices,
            train_five[channel_index].batches[0][0].symbol_indices,
        )
        np.testing.assert_array_equal(
            eval_two[channel_index].batches[0][0].noise,
            eval_five[channel_index].batches[0][0].noise,
        )


def test_acceptance_sample_namespace_is_prefix_stable_and_disjoint() -> None:
    env = SimpleNamespace(num_users=2, num_streams_per_user=1)
    accept_two, metadata_two = build_acceptance_sample_averages(
        env=env,
        num_channels=2,
        num_samples=4,
        num_repeats=1,
        seed=29,
    )
    accept_five, metadata_five = build_acceptance_sample_averages(
        env=env,
        num_channels=5,
        num_samples=4,
        num_repeats=1,
        seed=29,
    )
    assert metadata_two["accept_base_seeds"] == metadata_five["accept_base_seeds"][:2]
    assert metadata_two["accept_seed_namespace"] == 1_000_000_029
    np.testing.assert_array_equal(
        accept_two[0].batches[0][0].symbol_indices,
        accept_five[0].batches[0][0].symbol_indices,
    )


def test_robust_acceptance_uses_lower_confidence_bound() -> None:
    stable = summarize_robust_acceptance_gains([2.0, 2.1, 1.9, 2.0], 1.959964, 0.0)
    unstable = summarize_robust_acceptance_gains([4.0, -4.0, 4.0, -4.0], 1.959964, 0.0)
    assert stable["accepted"] == 1.0
    assert stable["lower_bound"] > 0.0
    assert unstable["accepted"] == 0.0
    assert unstable["lower_bound"] < 0.0


def test_checkpoint_resume_validates_signature_and_deduplicates(tmp_path) -> None:
    raw_csv = tmp_path / "run_raw.csv"
    progress_json = tmp_path / "run_progress.json"
    args = argparse.Namespace(
        resume=True,
        overwrite=False,
        checkpoint_every=1,
        out_dir=str(tmp_path),
        mode="perfect",
        num_channels=2,
    )
    snr = np.asarray([5.0])
    signature = build_run_signature(args, snr)
    rows = [make_row(0, 5.0)]
    checkpoint_rows(rows, raw_csv, progress_json, signature, expected_rows=2)

    loaded = load_checkpoint(raw_csv, progress_json, signature, resume=True, overwrite=False)
    assert completed_row_keys(loaded, snr, num_channels=2) == {(0, 5.0)}

    with pytest.raises(ValueError, match="configuration does not match"):
        load_checkpoint(
            raw_csv,
            progress_json,
            {**signature, "mode": "mmse_fullcov"},
            resume=True,
            overwrite=False,
        )


def test_evaluation_labeling_remains_gray_standard() -> None:
    assert EVAL_LABELING == "gray_standard"


def test_paper_preset_pins_d4_100_channels_and_5_to_40_db() -> None:
    args = argparse.Namespace(
        model_dir=Path("model1000"),
        num_channels=100,
        seed=20260706,
        checkpoint_every=1,
        overwrite=False,
        device="cuda",
    )
    command = build_average_command(args, mode="perfect", out_dir=Path("out"))
    command_text = " ".join(command)

    assert "--num-streams-per-user 4" in command_text
    assert "--num-channels 100" in command_text
    assert "--snr-start-db 5 --snr-stop-db 40 --snr-step-db 5" in command_text
    assert "--allow-legacy-checkpoint" in command
    assert "--threshold-feature-schema legacy_unwhitened" in command_text
    assert "--accept-posterior-samples 4" in command_text
    assert "--accept-confidence-z 1.959963984540054" in command_text
    assert "--covariance-num-samples 2048" in command_text
    assert "--ao-outer-iterations 15" in command_text
    assert "--ao-digital-steps 3" in command_text
    assert "--ao-analog-steps 1" in command_text
    assert "--resume" in command
