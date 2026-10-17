from __future__ import annotations

import numpy as np

from classical.channel_estimation_mmse import (
    build_repeated_identity_pilot,
    estimate_user_channels_with_mmse_pilots_full_covariance,
    estimate_user_channels_with_prepared_mmse_pilots,
    prepare_full_covariance_mmse_pilot,
    sample_user_channels_from_lmmse_posterior,
)


def reference_estimate(
    true_channels: np.ndarray,
    covariance: np.ndarray,
    mean: np.ndarray,
    pilot_length: int,
    pilot_snr_db: float,
    seed: int,
):
    num_users, num_rx, num_tx = true_channels.shape
    pilot = build_repeated_identity_pilot(num_tx, pilot_length)
    noise_variance = 1.0 / max(10 ** (pilot_snr_db / 10.0), 1e-12)
    rng = np.random.default_rng(seed)
    noise = (
        rng.standard_normal((num_users, num_rx, pilot_length))
        + 1j * rng.standard_normal((num_users, num_rx, pilot_length))
    ) / np.sqrt(2.0)
    noise = np.sqrt(noise_variance) * noise
    observations = true_channels @ pilot + noise
    observation_matrix = np.kron(pilot.T, np.eye(num_rx, dtype=complex))
    innovation = (
        observation_matrix @ covariance @ observation_matrix.conj().T
        + noise_variance * np.eye(num_rx * pilot_length, dtype=complex)
    )
    gain = covariance @ observation_matrix.conj().T @ np.linalg.inv(innovation)
    prior_observation = observation_matrix @ mean
    estimated = np.zeros_like(true_channels)
    for user_index in range(num_users):
        observation = observations[user_index].reshape(-1, order="F")
        channel = mean + gain @ (observation - prior_observation)
        estimated[user_index] = channel.reshape(num_rx, num_tx, order="F")
    return estimated, observations, noise, pilot


def make_case():
    rng = np.random.default_rng(17)
    true_channels = (
        rng.standard_normal((3, 2, 3)) + 1j * rng.standard_normal((3, 2, 3))
    ) / np.sqrt(2.0)
    factor = rng.standard_normal((6, 6)) + 1j * rng.standard_normal((6, 6))
    covariance = factor @ factor.conj().T / 6.0 + 0.1 * np.eye(6)
    mean = rng.standard_normal(6) + 1j * rng.standard_normal(6)
    return true_channels, covariance, mean


def test_prepared_estimator_matches_original_formula() -> None:
    true_channels, covariance, mean = make_case()
    expected = reference_estimate(
        true_channels,
        covariance,
        mean,
        pilot_length=6,
        pilot_snr_db=7.5,
        seed=101,
    )
    prepared = prepare_full_covariance_mmse_pilot(
        channel_covariance=covariance,
        channel_mean=mean,
        num_rx_antennas=2,
        num_tx_antennas=3,
        pilot_length=6,
        pilot_snr_db=7.5,
    )
    actual = estimate_user_channels_with_prepared_mmse_pilots(
        true_user_channels=true_channels,
        prepared=prepared,
        seed=101,
    )

    np.testing.assert_allclose(actual.estimated_channels, expected[0], rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(actual.pilot_observations, expected[1])
    np.testing.assert_array_equal(actual.pilot_noise, expected[2])
    np.testing.assert_array_equal(actual.pilot_matrix, expected[3])


def test_prepared_operator_reuses_one_matrix_inverse(monkeypatch) -> None:
    true_channels, covariance, mean = make_case()
    original_inverse = np.linalg.inv
    inverse_calls = 0

    def counting_inverse(matrix):
        nonlocal inverse_calls
        inverse_calls += 1
        return original_inverse(matrix)

    monkeypatch.setattr(np.linalg, "inv", counting_inverse)
    prepared = prepare_full_covariance_mmse_pilot(
        channel_covariance=covariance,
        channel_mean=mean,
        num_rx_antennas=2,
        num_tx_antennas=3,
        pilot_length=6,
        pilot_snr_db=5.0,
    )
    for seed in (1, 2, 3):
        estimate_user_channels_with_prepared_mmse_pilots(true_channels, prepared, seed=seed)
    assert inverse_calls == 1


def test_backward_compatible_entry_point_matches_prepared_path() -> None:
    true_channels, covariance, mean = make_case()
    prepared = prepare_full_covariance_mmse_pilot(
        covariance,
        mean,
        num_rx_antennas=2,
        num_tx_antennas=3,
        pilot_length=6,
        pilot_snr_db=4.0,
    )
    prepared_result = estimate_user_channels_with_prepared_mmse_pilots(
        true_channels,
        prepared,
        seed=33,
    )
    compatibility_result = estimate_user_channels_with_mmse_pilots_full_covariance(
        true_channels,
        covariance,
        mean,
        pilot_length=6,
        pilot_snr_db=4.0,
        seed=33,
    )
    np.testing.assert_allclose(
        prepared_result.estimated_channels,
        compatibility_result.estimated_channels,
        rtol=1e-13,
        atol=1e-13,
    )


def test_lmmse_posterior_samples_match_conditional_moments() -> None:
    true_channels, covariance, mean = make_case()
    prepared = prepare_full_covariance_mmse_pilot(
        covariance,
        mean,
        num_rx_antennas=2,
        num_tx_antennas=3,
        pilot_length=6,
        pilot_snr_db=4.0,
    )
    estimate = estimate_user_channels_with_prepared_mmse_pilots(
        true_channels[:1],
        prepared,
        seed=41,
    ).estimated_channels
    samples = sample_user_channels_from_lmmse_posterior(
        estimated_channels=estimate,
        prepared=prepared,
        num_samples=30000,
        seed=42,
    )
    vectors = np.stack(
        [sample[0].reshape(-1, order="F") for sample in samples],
        axis=0,
    )
    expected_mean = estimate[0].reshape(-1, order="F")
    empirical_covariance = np.cov(vectors, rowvar=False)

    np.testing.assert_allclose(np.mean(vectors, axis=0), expected_mean, atol=2e-2)
    np.testing.assert_allclose(
        empirical_covariance,
        prepared.posterior_covariance,
        rtol=5e-2,
        atol=2e-2,
    )


def test_lmmse_posterior_sampling_is_reproducible() -> None:
    true_channels, covariance, mean = make_case()
    prepared = prepare_full_covariance_mmse_pilot(
        covariance,
        mean,
        num_rx_antennas=2,
        num_tx_antennas=3,
        pilot_length=6,
        pilot_snr_db=4.0,
    )
    estimate = estimate_user_channels_with_prepared_mmse_pilots(
        true_channels,
        prepared,
        seed=50,
    ).estimated_channels
    first = sample_user_channels_from_lmmse_posterior(estimate, prepared, 3, seed=51)
    second = sample_user_channels_from_lmmse_posterior(estimate, prepared, 3, seed=51)
    np.testing.assert_array_equal(first, second)
