import numpy as np

from full_digital_mu.mu_thp_mart.joint_thp import (
    ScalarGmiEstimator,
    build_triangular_precoder,
    design_joint_mu_thp,
    normalize_thp_average_power,
)
from full_digital_mu.thp_precoding import (
    centered_modulo_complex,
    qam_axis_order_and_spacing,
    thp_precoder_from_b1,
)
from full_digital_mu.bicm_metrics import get_constellation


def test_regularized_precoder_is_upper_triangular_and_power_normalized():
    rng = np.random.default_rng(4)
    effective = rng.standard_normal((4, 10)) + 1j * rng.standard_normal((4, 10))
    precoder, triangular = build_triangular_precoder(
        effective_channel=effective,
        regularization_alpha=0.7,
        total_power=4.0,
    )
    assert precoder.shape == (10, 4)
    assert np.isclose(np.linalg.norm(precoder, "fro") ** 2, 4.0)
    assert np.linalg.norm(np.tril(triangular, -1)) < 1e-8


def test_joint_thp_recovers_qam_without_noise():
    rng = np.random.default_rng(9)
    effective = rng.standard_normal((4, 10)) + 1j * rng.standard_normal((4, 10))
    precoder, triangular = build_triangular_precoder(
        effective_channel=effective,
        regularization_alpha=0.4,
        total_power=4.0,
    )
    del precoder
    symbols, _ = get_constellation(4, labeling="gray_standard")
    cod_data = symbols[rng.integers(0, len(symbols), size=(4, 48))]
    dp = thp_precoder_from_b1(
        cod_data=cod_data,
        b1=triangular / np.diag(triangular)[:, None],
        modem_bits=4,
    )
    received = triangular @ dp
    normalized = received / np.diag(triangular)[:, None]
    m_axis, spacing = qam_axis_order_and_spacing(4)
    recovered = centered_modulo_complex(normalized, m_axis * spacing)
    assert np.allclose(recovered, cod_data, atol=1e-9)


def test_design_returns_a_permutation_and_finite_proxy():
    rng = np.random.default_rng(12)
    channels = rng.standard_normal((2, 4, 10)) + 1j * rng.standard_normal((2, 4, 10))
    design = design_joint_mu_thp(
        user_channels=channels,
        num_streams_per_user=2,
        snr_per_stream=0.8,
        bits_per_symbol=4,
        labeling="gray_standard",
        order_samples=24,
        loading_units=16,
        receiver_refinements=1,
        seed=3,
    )
    assert sorted(design.user_order) == [0, 1]
    assert design.precoder.shape == (10, 4)
    assert np.isfinite(design.proxy_gmi)
    assert np.linalg.norm(design.precoder, "fro") > 0.0


def test_scalar_gmi_is_bounded():
    estimator = ScalarGmiEstimator(
        bits_per_symbol=4,
        num_samples=64,
        seed=8,
    )
    values = estimator.estimate([0.0, 1.0, 100.0])
    assert np.all(values >= 0.0)
    assert np.all(values <= 4.0)
    assert values[-1] >= values[0]


def test_thp_shaping_normalization_controls_average_transmit_power():
    rng = np.random.default_rng(17)
    effective = rng.standard_normal((4, 10)) + 1j * rng.standard_normal((4, 10))
    precoder, triangular = build_triangular_precoder(
        effective_channel=effective,
        regularization_alpha=0.2,
        total_power=4.0,
    )
    precoder, triangular, _ = normalize_thp_average_power(
        precoder=precoder,
        triangular_channel=triangular,
        bits_per_symbol=4,
        labeling="gray_standard",
        total_power=4.0,
        num_samples=4096,
        seed=33,
    )
    symbols, _ = get_constellation(4, labeling="gray_standard")
    data = symbols[rng.integers(0, len(symbols), size=(4, 8192))]
    dp = thp_precoder_from_b1(
        cod_data=data,
        b1=triangular / np.diag(triangular)[:, None],
        modem_bits=4,
    )
    transmit = precoder @ dp
    average_power = np.mean(np.sum(np.abs(transmit) ** 2, axis=0))
    assert np.isclose(average_power, 4.0, rtol=0.04)
