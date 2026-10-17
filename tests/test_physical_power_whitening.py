from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
for extra_path in (ROOT, ROOT / "ai", ROOT / "classical"):
    text = str(extra_path)
    if text not in sys.path:
        sys.path.insert(0, text)

from ai.learn_svd_ucd_threshold import extract_bd_spectral_tokens  # noqa: E402
from ai.run_k8_d3_softao_average import (  # noqa: E402
    build_threshold_from_design_channels,
)
from classical.multiuser_simulation_environment import (  # noqa: E402
    MultiUserSimulationEnvironment,
)


def _environment(*, num_users: int, num_streams: int) -> MultiUserSimulationEnvironment:
    num_rx = num_streams
    num_rf = num_users * num_streams
    return MultiUserSimulationEnvironment(
        num_users=num_users,
        num_tx_antennas=num_rf,
        num_rx_antennas=num_rx,
        num_rf_chains=num_rf,
        num_streams_per_user=num_streams,
        channel_type="cdl-a",
    )


def _random_complex(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    return (
        rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    ) / np.sqrt(2.0)


def test_physical_power_metric_is_hermitian_and_regularizes_rank_deficiency() -> None:
    env = _environment(num_users=1, num_streams=1)
    f_rf = np.asarray([[1.0 + 0.0j]])
    rank_deficient_basis = np.asarray([[1.0, 0.0]], dtype=complex)

    factors = env.build_physical_power_whitening(
        f_rf=f_rf,
        bd_basis=rank_deficient_basis,
    )

    np.testing.assert_allclose(factors.c_matrix, factors.c_matrix.conj().T, atol=1e-14)
    assert factors.eigenvalues[0] == 0.0
    assert np.min(factors.regularized_eigenvalues) >= factors.eigenvalue_floor
    assert np.min(np.linalg.eigvalsh(factors.regularized_c_matrix)) > 0.0
    np.testing.assert_allclose(
        factors.sqrt @ factors.sqrt,
        factors.regularized_c_matrix,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        factors.inverse_sqrt
        @ factors.regularized_c_matrix
        @ factors.inverse_sqrt,
        np.eye(2),
        atol=1e-10,
    )


def test_whitened_block_mapping_preserves_coordinates_and_physical_power() -> None:
    env = MultiUserSimulationEnvironment(
        num_users=1,
        num_tx_antennas=6,
        num_rx_antennas=2,
        num_rf_chains=4,
        num_streams_per_user=2,
        channel_type="cdl-a",
    )
    rng = np.random.default_rng(18)
    f_rf = _random_complex(rng, (6, 4))
    bd_basis = np.linalg.qr(_random_complex(rng, (4, 3)))[0][:, :3]
    p_bar = np.linalg.qr(_random_complex(rng, (3, 2)))[0][:, :2]

    factors = env.build_physical_power_whitening(f_rf=f_rf, bd_basis=bd_basis)
    p_physical = factors.inverse_sqrt @ p_bar

    np.testing.assert_allclose(factors.sqrt @ p_physical, p_bar, atol=1e-11)
    physical_power = np.linalg.norm(f_rf @ bd_basis @ p_physical, "fro") ** 2
    np.testing.assert_allclose(physical_power, 2.0, atol=1e-10)


class _CapturingThresholdEngine:
    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.tokens: torch.Tensor | None = None

    def __call__(self, tokens: torch.Tensor, config_id: int) -> torch.Tensor:
        assert config_id == 0
        self.tokens = tokens.detach().clone()
        return torch.zeros(1, dtype=tokens.dtype, device=tokens.device)


def test_offline_and_runtime_tokens_use_singular_values_of_gbar() -> None:
    env = _environment(num_users=2, num_streams=2)
    rng = np.random.default_rng(29)
    channels = _random_complex(rng, (2, 2, 4))
    phases = rng.uniform(-np.pi, np.pi, size=(4, 4))
    f_rf = np.exp(1j * phases) / np.sqrt(4.0)

    expected_singular_values = []
    effective_channels = env.build_effective_channels(channels, f_rf)
    for user_idx in range(env.num_users):
        bd_basis = env.build_bd_digital_basis(effective_channels, user_idx)
        factors = env.build_physical_power_whitening(
            f_rf=f_rf,
            bd_basis=bd_basis,
        )
        g_tilde = effective_channels[user_idx] @ bd_basis
        g_bar = g_tilde @ factors.inverse_sqrt
        expected_singular_values.extend(
            np.linalg.svd(g_bar, compute_uv=False)[: env.num_streams_per_user]
        )
    expected_singular_values = np.asarray(expected_singular_values, dtype=float)

    offline_tokens = extract_bd_spectral_tokens(env, channels, f_rf)
    engine = _CapturingThresholdEngine()
    threshold = build_threshold_from_design_channels(engine, env, channels, f_rf)

    assert threshold == 0.0
    assert engine.tokens is not None
    runtime_tokens = engine.tokens.cpu().numpy()
    np.testing.assert_allclose(
        np.exp(offline_tokens[:, 0]),
        expected_singular_values,
        rtol=2e-6,
        atol=1e-7,
    )
    np.testing.assert_allclose(runtime_tokens, offline_tokens[:, :3], atol=1e-7)


def test_legacy_runtime_tokens_use_unwhitened_reduced_channel() -> None:
    env = _environment(num_users=2, num_streams=2)
    rng = np.random.default_rng(31)
    channels = _random_complex(rng, (2, 2, 4))
    phases = rng.uniform(-np.pi, np.pi, size=(4, 4))
    f_rf = np.exp(1j * phases) / np.sqrt(4.0)

    expected_singular_values = []
    effective_channels = env.build_effective_channels(channels, f_rf)
    for user_idx in range(env.num_users):
        bd_basis = env.build_bd_digital_basis(effective_channels, user_idx)
        reduced_channel = effective_channels[user_idx] @ bd_basis
        expected_singular_values.extend(
            np.linalg.svd(reduced_channel, compute_uv=False)[: env.num_streams_per_user]
        )

    engine = _CapturingThresholdEngine()
    build_threshold_from_design_channels(
        engine,
        env,
        channels,
        f_rf,
        feature_schema="legacy_unwhitened",
    )

    assert engine.tokens is not None
    np.testing.assert_allclose(
        np.exp(engine.tokens.cpu().numpy()[:, 0]),
        np.asarray(expected_singular_values),
        rtol=2e-6,
        atol=1e-7,
    )


def test_structured_chains_map_from_gbar_and_have_global_kd_power_d4() -> None:
    env = MultiUserSimulationEnvironment(
        num_users=8,
        num_tx_antennas=128,
        num_rx_antennas=4,
        num_rf_chains=32,
        num_streams_per_user=4,
        channel_type="cdl-a",
    )
    rng = np.random.default_rng(47)
    channels = _random_complex(rng, (8, 4, 128))
    phases = rng.uniform(-np.pi, np.pi, size=(128, 32))
    f_rf = np.exp(1j * phases) / np.sqrt(128.0)

    for strategy in ("svd", "gmd", "ucd"):
        chain = env.build_structured_digital_chain(
            user_channels=channels,
            f_rf=f_rf,
            snr_per_stream=1.25,
            strategy=strategy,
        )

        assert chain.f_bb.shape == (32, 32)
        assert len(chain.power_whitenings) == env.num_users
        for user_idx in range(env.num_users):
            factors = chain.power_whitenings[user_idx]
            p_physical = chain.f_blocks[user_idx]
            p_bar = chain.whitened_f_blocks[user_idx]
            np.testing.assert_allclose(
                factors.sqrt @ p_physical,
                p_bar,
                rtol=1e-8,
                atol=1e-9,
            )
            g_tilde = (
                chain.effective_channels[user_idx]
                @ chain.bd_digital_bases[user_idx]
            )
            np.testing.assert_allclose(
                g_tilde @ p_physical,
                (g_tilde @ factors.inverse_sqrt) @ p_bar,
                rtol=1e-8,
                atol=1e-9,
            )
            user_power = np.linalg.norm(
                f_rf @ chain.bd_digital_bases[user_idx] @ p_physical,
                "fro",
            ) ** 2
            np.testing.assert_allclose(user_power, 4.0, rtol=1e-8, atol=1e-9)

        global_power = np.linalg.norm(f_rf @ chain.f_bb, "fro") ** 2
        np.testing.assert_allclose(global_power, 32.0, rtol=1e-10, atol=1e-10)
