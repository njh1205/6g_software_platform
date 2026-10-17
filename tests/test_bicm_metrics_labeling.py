from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for extra_path in (ROOT, ROOT / "classical"):
    text = str(extra_path)
    if text not in sys.path:
        sys.path.insert(0, text)

from classical.bicm_metrics import estimate_bicm_gmi, get_constellation


def test_constellation_labeling_is_explicit_and_unit_power() -> None:
    for labeling in ("gray_standard", "nr_like"):
        symbols, bits = get_constellation(6, labeling=labeling)
        assert symbols.shape == (64,)
        assert bits.shape == (64, 6)
        np.testing.assert_allclose(np.mean(np.abs(symbols) ** 2), 1.0, atol=1e-12)


def test_joint_gmi_supports_exact_and_max_log_metrics() -> None:
    channel = np.asarray([[1.0 + 0.0j]], dtype=complex)
    exact = estimate_bicm_gmi(
        channel,
        snr_per_stream=1.0,
        bits_per_symbol=2,
        num_samples=64,
        seed=7,
        max_log=False,
    )
    max_log = estimate_bicm_gmi(
        channel,
        snr_per_stream=1.0,
        bits_per_symbol=2,
        num_samples=64,
        seed=7,
        max_log=True,
    )
    assert 0.0 <= exact <= 2.0
    assert 0.0 <= max_log <= 2.0
    assert abs(exact - max_log) < 1.0
