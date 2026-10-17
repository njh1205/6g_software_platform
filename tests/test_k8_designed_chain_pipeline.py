from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
for extra_path in (ROOT, ROOT / "ai", ROOT / "classical"):
    text = str(extra_path)
    if text not in sys.path:
        sys.path.insert(0, text)

from ai.run_k8_d3_softao_average import (  # noqa: E402
    EVAL_LABELING,
    build_disjoint_sample_averages,
)
from ai.learn_svd_ucd_threshold import (  # noqa: E402
    evaluate_svd_ucd_rates_on_grid,
)
from classical.multiuser_simulation_environment import (  # noqa: E402
    MultiUserSimulationEnvironment,
)
from classical.sic_sample_average import build_multiuser_sample_average  # noqa: E402
from classical.soft_joint_ao_optimizer import optimize_soft_joint_ao  # noqa: E402
import classical.multiuser_simulation_environment as environment_module  # noqa: E402


class _LabelEvaluationSpyEnvironment:
    total_streams = 4

    def __init__(self) -> None:
        self.svd_calls = []
        self.ucd_calls = []

    def build_structured_digital_chain(self, **kwargs):
        strategy = kwargs["strategy"]
        return SimpleNamespace(
            f_bb=object(),
            q_chains=[object()],
            r_chains=[object()] if strategy == "ucd" else [],
        )

    def evaluate_precoder_current_receiver_average_fixed_chain(self, **kwargs):
        raise AssertionError("SVD labels must not use the THP/modulo evaluator")

    def evaluate_precoder_designed_chain_average(self, **kwargs):
        self.svd_calls.append(kwargs)
        return SimpleNamespace(sum_rate=10.0 + kwargs["snr_per_stream"])

    def evaluate_ucd_precoder_current_receiver_average_b_chain(self, **kwargs):
        self.ucd_calls.append(kwargs)
        return SimpleNamespace(sum_rate=20.0 + kwargs["snr_per_stream"])


def test_svd_threshold_labels_use_parallel_designed_chain_and_shared_samples() -> None:
    env = _LabelEvaluationSpyEnvironment()
    true_channels = np.ones((1, 2, 4), dtype=complex)
    f_rf = np.eye(4, dtype=complex)
    snr_values_db = np.asarray([-3.0, 2.0])
    sample_average = object()

    svd_rates, ucd_rates = evaluate_svd_ucd_rates_on_grid(
        env=env,
        true_channels=true_channels,
        f_rf=f_rf,
        snr_values_db=snr_values_db,
        sample_average=sample_average,
        bits_per_symbol=6,
        labeling="nr_like",
    )

    expected_snr_per_stream = 10.0 ** (snr_values_db / 10.0) / env.total_streams
    np.testing.assert_allclose(svd_rates, 10.0 + expected_snr_per_stream)
    np.testing.assert_allclose(ucd_rates, 20.0 + expected_snr_per_stream)
    assert len(env.svd_calls) == len(snr_values_db)
    assert len(env.ucd_calls) == len(snr_values_db)

    for expected_snr, svd_call, ucd_call in zip(
        expected_snr_per_stream,
        env.svd_calls,
        env.ucd_calls,
    ):
        assert svd_call["design_user_channels"] is true_channels
        assert svd_call["propagation_user_channels"] is true_channels
        assert svd_call["receiver_mode"] == "parallel"
        assert svd_call["sample_average"] is sample_average
        assert ucd_call["sample_average"] is sample_average
        assert svd_call["sample_average"] is ucd_call["sample_average"]
        assert svd_call["f_rf"] is f_rf
        assert ucd_call["f_rf"] is f_rf
        np.testing.assert_allclose(svd_call["snr_per_stream"], expected_snr)
        np.testing.assert_allclose(ucd_call["snr_per_stream"], expected_snr)


def _small_ucd_case():
    env = MultiUserSimulationEnvironment(
        num_users=1,
        num_tx_antennas=4,
        num_rx_antennas=2,
        num_rf_chains=2,
        num_streams_per_user=2,
        channel_type="cdl-a",
    )
    rng = np.random.default_rng(4)
    design_channels = (
        rng.standard_normal((1, 2, 4)) + 1j * rng.standard_normal((1, 2, 4))
    ) / np.sqrt(2.0)
    f_rf = np.exp(1j * np.arange(8).reshape(4, 2)) / 2.0
    snr_per_stream = 2.0
    chain = env.build_structured_digital_chain(
        user_channels=design_channels,
        f_rf=f_rf,
        snr_per_stream=snr_per_stream,
        strategy="ucd",
    )
    sample_average = build_multiuser_sample_average(
        env=env,
        bits_per_symbol=6,
        num_samples=4,
        num_repeats=1,
        base_seed=100,
        labeling="nr_like",
    )
    return env, design_channels, f_rf, snr_per_stream, chain, sample_average


def test_designed_chain_reduces_to_legacy_ucd_under_perfect_csi() -> None:
    env, channels, f_rf, snr_per_stream, chain, sample_average = _small_ucd_case()

    legacy = env.evaluate_ucd_precoder_current_receiver_average_b_chain(
        user_channels=channels,
        f_rf=f_rf,
        f_bb=chain.f_bb,
        q_chains=chain.q_chains,
        r_chains=chain.r_chains,
        snr_per_stream=snr_per_stream,
        bits_per_symbol=6,
        sample_average=sample_average,
        labeling="nr_like",
    )
    designed = env.evaluate_precoder_designed_chain_average(
        design_user_channels=channels,
        propagation_user_channels=channels,
        f_rf=f_rf,
        f_bb=chain.f_bb,
        q_chains=chain.q_chains,
        snr_per_stream=snr_per_stream,
        bits_per_symbol=6,
        sample_average=sample_average,
        receiver_mode="thp",
        labeling="nr_like",
    )

    np.testing.assert_allclose(designed.user_rates, legacy.user_rates, atol=1e-6)
    np.testing.assert_allclose(
        designed.user_bit_error_rates,
        legacy.user_bit_error_rates,
        atol=1e-12,
    )


def test_true_channel_only_affects_propagation_not_designed_thp_feedback() -> None:
    env, design_channels, f_rf, snr_per_stream, chain, sample_average = _small_ucd_case()
    perturbed_channels = design_channels.copy()
    perturbed_channels[0, 0, 0] += 0.8 - 0.35j
    feedback_matrices = []
    original_thp = environment_module.thp_transmit_from_upper

    def record_feedback(*args, **kwargs):
        upper_b = kwargs.get("upper_b", args[1] if len(args) > 1 else None)
        feedback_matrices.append(np.asarray(upper_b, dtype=complex).copy())
        return original_thp(*args, **kwargs)

    with patch.object(environment_module, "thp_transmit_from_upper", side_effect=record_feedback):
        perfect = env.evaluate_precoder_designed_chain_average(
            design_user_channels=design_channels,
            propagation_user_channels=design_channels,
            f_rf=f_rf,
            f_bb=chain.f_bb,
            q_chains=chain.q_chains,
            snr_per_stream=snr_per_stream,
            bits_per_symbol=6,
            sample_average=sample_average,
            receiver_mode="thp",
            labeling="nr_like",
        )
        mismatched = env.evaluate_precoder_designed_chain_average(
            design_user_channels=design_channels,
            propagation_user_channels=perturbed_channels,
            f_rf=f_rf,
            f_bb=chain.f_bb,
            q_chains=chain.q_chains,
            snr_per_stream=snr_per_stream,
            bits_per_symbol=6,
            sample_average=sample_average,
            receiver_mode="thp",
            labeling="nr_like",
        )

    assert len(feedback_matrices) == 2
    np.testing.assert_allclose(feedback_matrices[0], feedback_matrices[1], atol=1e-12)
    assert not np.isclose(perfect.sum_rate, mismatched.sum_rate)
    assert not np.allclose(perfect.leakage_matrix, mismatched.leakage_matrix)


def test_training_and_reported_evaluation_batches_are_disjoint_gray_standard() -> None:
    env = MultiUserSimulationEnvironment(
        num_users=1,
        num_tx_antennas=2,
        num_rx_antennas=1,
        num_rf_chains=1,
        num_streams_per_user=1,
        channel_type="cdl-a",
    )
    train, evaluation, metadata = build_disjoint_sample_averages(
        env=env,
        num_channels=2,
        train_num_samples=5,
        train_num_repeats=2,
        eval_num_samples=7,
        eval_num_repeats=3,
        seed=23,
    )

    assert EVAL_LABELING == "gray_standard"
    assert metadata["batches_disjoint"] is True
    train_seeds = {
        base + repeat_idx * env.num_users + user_idx
        for base in metadata["train_base_seeds"]
        for repeat_idx in range(2)
        for user_idx in range(env.num_users)
    }
    eval_seeds = {
        base + repeat_idx * env.num_users + user_idx
        for base in metadata["eval_base_seeds"]
        for repeat_idx in range(3)
        for user_idx in range(env.num_users)
    }
    assert train_seeds.isdisjoint(eval_seeds)
    assert train[0].batches[0][0].symbol_indices.shape == (5, 1)
    assert evaluation[0].batches[0][0].symbol_indices.shape == (7, 1)
    assert not np.array_equal(
        train[0].batches[0][0].noise,
        evaluation[0].batches[0][0].noise[:5],
    )


def test_designed_chain_supports_letter_d4_dimensions() -> None:
    env = MultiUserSimulationEnvironment(
        num_users=2,
        num_tx_antennas=8,
        num_rx_antennas=4,
        num_rf_chains=8,
        num_streams_per_user=4,
        channel_type="cdl-a",
    )
    rng = np.random.default_rng(41)
    design_channels = (
        rng.standard_normal((2, 4, 8)) + 1j * rng.standard_normal((2, 4, 8))
    ) / np.sqrt(2.0)
    perturbation = (
        rng.standard_normal((2, 4, 8)) + 1j * rng.standard_normal((2, 4, 8))
    ) / np.sqrt(2.0)
    true_channels = design_channels + 0.05 * perturbation
    row = np.arange(8).reshape(-1, 1)
    column = np.arange(8).reshape(1, -1)
    f_rf = np.exp(-2j * np.pi * row * column / 8.0) / np.sqrt(8.0)
    snr_per_stream = 1.5
    chain = env.build_structured_digital_chain(
        user_channels=design_channels,
        f_rf=f_rf,
        snr_per_stream=snr_per_stream,
        strategy="svd",
    )
    sample_average = build_multiuser_sample_average(
        env=env,
        bits_per_symbol=6,
        num_samples=2,
        num_repeats=1,
        base_seed=8100,
        labeling="nr_like",
    )

    evaluation = env.evaluate_precoder_designed_chain_average(
        design_user_channels=design_channels,
        propagation_user_channels=true_channels,
        f_rf=f_rf,
        f_bb=chain.f_bb,
        q_chains=chain.q_chains,
        snr_per_stream=snr_per_stream,
        bits_per_symbol=6,
        sample_average=sample_average,
        receiver_mode="parallel",
        labeling="nr_like",
    )

    assert chain.f_bb.shape == (8, 8)
    assert all(q_chain.shape == (4, 4) for q_chain in chain.q_chains)
    assert evaluation.leakage_matrix.shape == (2, 2)
    assert evaluation.offdiag_to_desired > 0.0
    assert np.isfinite(evaluation.sum_rate)


def test_ucd_analog_step_preserves_digital_adam_update() -> None:
    env = MultiUserSimulationEnvironment(
        num_users=1,
        num_tx_antennas=4,
        num_rx_antennas=2,
        num_rf_chains=2,
        num_streams_per_user=2,
        channel_type="cdl-a",
    )
    rng = np.random.default_rng(73)
    channels = (
        rng.standard_normal((1, 2, 4)) + 1j * rng.standard_normal((1, 2, 4))
    ) / np.sqrt(2.0)
    f_rf = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(4, 2))) / 2.0
    snr_per_stream = 1.75
    initial_chain = env.build_structured_digital_chain(
        user_channels=channels,
        f_rf=f_rf,
        snr_per_stream=snr_per_stream,
        strategy="ucd",
    )
    sample_average = build_multiuser_sample_average(
        env=env,
        bits_per_symbol=6,
        num_samples=8,
        num_repeats=1,
        base_seed=7300,
        labeling="nr_like",
    )

    result = optimize_soft_joint_ao(
        env=env,
        user_channels=channels,
        receiver_user_channels=channels,
        snr_per_stream=snr_per_stream,
        bits_per_symbol=6,
        train_average=sample_average,
        eval_average=sample_average,
        outer_iterations=1,
        digital_steps=1,
        analog_steps=1,
        digital_lr=0.03,
        analog_lr=0.0,
        initial_temperature=1.0,
        selection_temperature=1.0,
        device="cpu",
        initial_strategy="ucd",
        initial_f_rf=f_rf,
        initial_f_bb=initial_chain.f_bb,
        debug=True,
        labeling="nr_like",
    )

    digital_rows = [row for row in result.debug_rows if row["phase"] == 0.0]
    assert len(digital_rows) == 1
    assert digital_rows[0]["step_delta_norm"] > 1e-8
    assert np.linalg.norm(result.optimized_f_bb - initial_chain.f_bb) > 1e-6

    matched_eval = env.evaluate_precoder_current_receiver_average_thp(
        user_channels=channels,
        f_rf=result.optimized_f_rf,
        f_bb=result.optimized_f_bb,
        snr_per_stream=snr_per_stream,
        bits_per_symbol=6,
        sample_average=sample_average,
        labeling="nr_like",
    )
    np.testing.assert_allclose(
        result.optimized_receiver_eval.sum_rate,
        matched_eval.sum_rate,
        rtol=1e-10,
        atol=1e-10,
    )
