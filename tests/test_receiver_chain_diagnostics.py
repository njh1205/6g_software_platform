from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for extra_path in (ROOT, ROOT / "classical"):
    text = str(extra_path)
    if text not in sys.path:
        sys.path.insert(0, text)

from classical.multiuser_simulation_environment import MultiUserSimulationEnvironment


def test_structured_chain_reports_power_and_geometry_diagnostics() -> None:
    rng = np.random.default_rng(123)
    env = MultiUserSimulationEnvironment(
        num_users=2,
        num_tx_antennas=8,
        num_rx_antennas=2,
        num_rf_chains=4,
        num_streams_per_user=2,
        channel_type="rayleigh",
    )
    channels = (
        rng.standard_normal((2, 2, 8)) + 1j * rng.standard_normal((2, 2, 8))
    ) / np.sqrt(2.0)
    f_rf = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(8, 4))) / np.sqrt(8.0)

    for strategy in ("svd", "gmd", "ucd"):
        chain = env.build_structured_digital_chain(
            user_channels=channels,
            f_rf=f_rf,
            snr_per_stream=1.0,
            strategy=strategy,
        )
        assert chain.diagnostics is not None
        diagnostics = chain.diagnostics
        np.testing.assert_allclose(
            diagnostics.physical_power,
            diagnostics.target_power,
            rtol=1e-10,
            atol=1e-10,
        )
        assert diagnostics.relative_power_error < 1e-10
        assert diagnostics.triangular_residual.shape == (2,)
        assert diagnostics.diagonal_coefficient_of_variation.shape == (2,)
        assert np.all(np.isfinite(diagnostics.diagonal_geometric_mean))
