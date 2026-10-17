from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
for extra_path in (ROOT, ROOT / "ai", ROOT / "classical"):
    text = str(extra_path)
    if text not in sys.path:
        sys.path.insert(0, text)

from ai.learn_svd_ucd_threshold import (  # noqa: E402
    ThresholdSample,
    evaluate_threshold_predictions,
    write_dataset_files,
)
from ai.mac_hard_moe_engine import MAC_Assisted_Hard_MoE  # noqa: E402
from ai.threshold_pipeline_schema import THRESHOLD_PIPELINE_SCHEMA  # noqa: E402
from ai.train_threshold_per_config import (  # noqa: E402
    SpectralAttentionThresholdRegressor,
)


def _write_checkpoint(path: Path, pipeline_schema: str | None) -> None:
    model = SpectralAttentionThresholdRegressor(
        num_users=1,
        num_streams_per_user=1,
        token_dim=3,
        d_model=4,
        num_heads=1,
        dropout=0.0,
    )
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "artifacts": {
            "feature_mean": np.zeros(3, dtype=np.float32),
            "feature_std": np.ones(3, dtype=np.float32),
            "target_mean": 12.0,
            "target_std": 2.0,
            "config_id": 0,
        },
        "config": {"num_users": 1, "num_streams_per_user": 1},
        "args": {"d_model": 4, "num_heads": 1, "dropout": 0.0},
    }
    if pipeline_schema is not None:
        checkpoint["pipeline_schema"] = pipeline_schema
    torch.save(checkpoint, path)


def test_dataset_records_threshold_pipeline_schema(tmp_path: Path) -> None:
    sample = ThresholdSample(
        channel_index=0,
        config_id=0,
        tokens=np.zeros((1, 3), dtype=np.float32),
        token_mask=np.ones(1, dtype=np.float32),
        config_features=np.ones(5, dtype=np.float32),
        threshold_db=10.0,
        crossing_type="single_cross",
        svd_rates=np.asarray([1.0, 2.0]),
        ucd_rates=np.asarray([0.5, 2.5]),
        delta_rates=np.asarray([-0.5, 0.5]),
    )
    args = argparse.Namespace(out_dir=str(tmp_path), output_prefix="schema")

    dataset_path, _, _ = write_dataset_files(
        samples=[sample],
        snr_values_db=np.asarray([0.0, 5.0]),
        args=args,
    )

    with np.load(dataset_path, allow_pickle=True) as dataset:
        assert dataset["pipeline_schema"].reshape(()).item() == THRESHOLD_PIPELINE_SCHEMA


def test_matching_schema_checkpoint_loads_and_runs(tmp_path: Path) -> None:
    model_path = tmp_path / "current.pt"
    _write_checkpoint(model_path, THRESHOLD_PIPELINE_SCHEMA)

    engine = MAC_Assisted_Hard_MoE(
        config_to_model_paths={0: model_path},
        model_kwargs={},
        device=torch.device("cpu"),
    )
    prediction = engine(torch.zeros((1, 3), dtype=torch.float32), config_id=0)

    assert engine.metadata[0].pipeline_schema == THRESHOLD_PIPELINE_SCHEMA
    assert prediction.shape == (1,)
    assert torch.isfinite(prediction).all()


def test_legacy_checkpoint_requires_explicit_opt_in(tmp_path: Path) -> None:
    model_path = tmp_path / "legacy.pt"
    _write_checkpoint(model_path, None)

    with pytest.raises(ValueError, match="pipeline schema mismatch"):
        MAC_Assisted_Hard_MoE(
            config_to_model_paths={0: model_path},
            model_kwargs={},
            device=torch.device("cpu"),
        )

    with pytest.warns(RuntimeWarning, match="allow_legacy_pipeline=True"):
        engine = MAC_Assisted_Hard_MoE(
            config_to_model_paths={0: model_path},
            model_kwargs={},
            device=torch.device("cpu"),
            allow_legacy_pipeline=True,
        )
    assert engine.metadata[0].pipeline_schema is None


def test_threshold_metrics_report_tail_errors_and_switching_regret() -> None:
    metrics = evaluate_threshold_predictions(
        thresholds_true=np.asarray([10.0, 10.0]),
        thresholds_pred=np.asarray([10.0, 20.0]),
        svd_rates=np.asarray([[3.0, 1.0], [3.0, 1.0]]),
        ucd_rates=np.asarray([[1.0, 3.0], [1.0, 1.5]]),
        snr_values_db=np.asarray([5.0, 15.0]),
    )

    assert metrics["threshold_mae_db"] == pytest.approx(5.0)
    assert metrics["threshold_error_p90_db"] == pytest.approx(9.0)
    assert metrics["threshold_error_max_db"] == pytest.approx(10.0)
    assert metrics["grid_decision_accuracy"] == pytest.approx(0.75)
    assert metrics["grid_decision_error_rate"] == pytest.approx(0.25)
    assert metrics["regret_p90"] >= metrics["regret_to_oracle"]
    assert metrics["regret_max"] >= metrics["regret_p90"]


def test_threshold_metrics_ignore_nonfinite_rows() -> None:
    metrics = evaluate_threshold_predictions(
        thresholds_true=np.asarray([10.0, np.nan]),
        thresholds_pred=np.asarray([10.5, 1.0]),
        svd_rates=np.asarray([[2.0, 2.0], [np.nan, np.nan]]),
        ucd_rates=np.asarray([[1.0, 3.0], [np.nan, np.nan]]),
        snr_values_db=np.asarray([5.0, 15.0]),
    )

    assert metrics["threshold_mae_db"] == pytest.approx(0.5)
    assert metrics["selected_rate"] == pytest.approx(2.5)
    assert metrics["regret_to_oracle"] == pytest.approx(0.0)


def test_threshold_metrics_validate_rate_grid_shape() -> None:
    with pytest.raises(ValueError, match="same two-dimensional shape"):
        evaluate_threshold_predictions(
            thresholds_true=np.asarray([10.0]),
            thresholds_pred=np.asarray([10.0]),
            svd_rates=np.asarray([1.0, 2.0]),
            ucd_rates=np.asarray([[1.0, 2.0]]),
            snr_values_db=np.asarray([5.0, 15.0]),
        )


def test_mixed_config_token_standardization_ignores_padding() -> None:
    import numpy as np
    from ai.learn_svd_ucd_threshold import standardize_tokens

    tokens = np.zeros((2, 4, 2), dtype=np.float32)
    masks = np.zeros((2, 4), dtype=np.float32)
    tokens[0, :2] = [[1.0, 10.0], [3.0, 30.0]]
    tokens[1, :4] = [[5.0, 50.0], [7.0, 70.0], [9.0, 90.0], [11.0, 110.0]]
    masks[0, :2] = 1.0
    masks[1, :4] = 1.0

    normalized, mean, std = standardize_tokens(tokens, masks, np.array([0, 1]))
    np.testing.assert_allclose(mean, [6.0, 60.0])
    np.testing.assert_allclose(std, np.std([[1., 10.], [3., 30.], [5., 50.], [7., 70.], [9., 90.], [11., 110.]], axis=0))
    np.testing.assert_allclose(normalized[0, 2:], 0.0)
