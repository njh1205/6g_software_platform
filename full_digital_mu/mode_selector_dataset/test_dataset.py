import json

import numpy as np

from full_digital_mu.mode_selector_dataset.generator import DatasetConfig, generate_dataset
from full_digital_mu.mode_selector_dataset.labels import (
    TorchBicmLabelEngine,
    build_cbd_pair_block,
)
from full_digital_mu.mode_selector_dataset.model import (
    HierarchicalAttentionSelector,
    ModeSelector,
)
from full_digital_mu.mode_selector_dataset.power_refinement import (
    DifferentiableBicmGmi,
    MODE_TO_INDEX,
    gaussian_q_reference_numpy,
    gaussian_waterfill_upper_bound_numpy,
    optimize_power,
    optimize_power_adam,
    simplex_mirror_update,
)


def test_cbd_pair_has_geometric_mean_diagonal():
    block = build_cbd_pair_block(4.0, 1.0)
    assert np.allclose(np.diag(block), [2.0, 2.0], atol=1e-9)
    assert abs(block[1, 0]) < 1e-9


def test_torch_label_engine_returns_bounded_pair_rates():
    engine = TorchBicmLabelEngine(
        bits_per_symbol=2,
        labeling="gray_standard",
        num_samples=16,
        seed=4,
        device="cpu",
    )
    blocks = np.stack([np.eye(2), build_cbd_pair_block(2.0, 0.5)])
    rates = engine.pair_gmi(blocks, snr_per_stream=1.0)
    assert rates.shape == (2,)
    assert np.all(rates >= 0.0)
    assert np.all(rates <= 4.0)

    reference, candidate = engine.paired_gmi(
        reference_blocks=blocks,
        candidate_blocks=blocks.copy(),
        snr_per_stream=1.0,
    )
    assert np.array_equal(reference, candidate)

    scalar_reference, scalar_candidate = engine.scalar_gmi_comparison(
        reference_rho=np.array([0.5, 2.0]),
        candidate_rho=np.array([0.5, 2.0]),
        reference_periodic=False,
        candidate_periodic=False,
    )
    assert np.array_equal(scalar_reference, scalar_candidate)


def test_mode_selector_is_user_permutation_invariant():
    torch = __import__("torch")
    model = ModeSelector(num_streams=4, hidden_dim=16, dropout=0.0).eval()
    features = torch.randn(3, 8, 4)
    permutation = torch.tensor([7, 2, 4, 0, 6, 1, 5, 3])
    assert torch.allclose(
        model(features),
        model(features[:, permutation]),
        atol=1e-6,
    )

    attention_model = HierarchicalAttentionSelector(
        num_streams=4,
        hidden_dim=16,
        num_heads=4,
        dropout=0.0,
    ).eval()
    assert torch.allclose(
        attention_model(features),
        attention_model(features[:, permutation]),
        atol=1e-6,
    )


def test_power_simplex_update_preserves_user_power():
    torch = __import__("torch")
    q = torch.ones(3, 2, 4)
    gradient = torch.randn_like(q)
    updated = simplex_mirror_update(q, gradient, step_size=0.25)
    assert torch.all(updated >= 0.0)
    assert torch.allclose(
        torch.sum(updated, dim=-1),
        torch.full((3, 2), 4.0),
        atol=1e-6,
    )


def test_power_refinement_fixed_sample_is_nondecreasing():
    torch = __import__("torch")
    evaluator = DifferentiableBicmGmi(
        bits_per_symbol=2,
        labeling="gray_standard",
        num_samples=12,
        device=torch.device("cpu"),
        replica_radius=1,
        max_scalar_items=16,
        max_pair_items=8,
    )
    post_bd_snr = torch.tensor(
        [
            [[0.4, 2.0], [1.5, 0.3]],
            [[3.0, 0.2], [0.7, 0.6]],
            [[0.8, 0.4], [2.5, 0.2]],
        ],
        dtype=torch.float32,
    )
    modes = torch.tensor(
        [MODE_TO_INDEX["SVD"], MODE_TO_INDEX["CBD"], MODE_TO_INDEX["UCD"]],
        dtype=torch.long,
    )
    result = optimize_power(
        post_bd_snr=post_bd_snr,
        modes=modes,
        evaluator=evaluator,
        iterations=3,
        step_size=0.3,
        seed=11,
        backtracking_steps=3,
    )
    assert torch.allclose(
        torch.sum(result.q, dim=-1),
        torch.full((3, 2), 2.0),
        atol=1e-5,
    )
    assert torch.all(result.refined_fixed_rate >= result.baseline_fixed_rate - 1e-5)


def test_power_refinement_adam_and_upper_bound_sanity():
    torch = __import__("torch")
    evaluator = DifferentiableBicmGmi(
        bits_per_symbol=2,
        labeling="gray_standard",
        num_samples=10,
        device=torch.device("cpu"),
        replica_radius=1,
        max_scalar_items=8,
        max_pair_items=4,
    )
    post_bd_snr = torch.tensor(
        [[[0.7, 0.2], [1.8, 0.4]]],
        dtype=torch.float32,
    )
    modes = torch.tensor([MODE_TO_INDEX["SVD"]], dtype=torch.long)
    result = optimize_power_adam(
        post_bd_snr=post_bd_snr,
        modes=modes,
        evaluator=evaluator,
        iterations=2,
        learning_rate=0.05,
        seed=7,
        min_accept_gain=1e-6,
    )
    assert torch.allclose(
        torch.sum(result.q, dim=-1),
        torch.full((1, 2), 2.0),
        atol=1e-5,
    )
    assert torch.all(result.refined_fixed_rate >= result.baseline_fixed_rate - 1e-5)

    upper = gaussian_waterfill_upper_bound_numpy(post_bd_snr.numpy(), bits_per_symbol=2)
    equal_power_ref = gaussian_q_reference_numpy(
        post_bd_snr.numpy(),
        np.ones_like(post_bd_snr.numpy()),
        bits_per_symbol=2,
    )
    assert upper.shape == (1,)
    assert upper[0] >= equal_power_ref[0] - 1e-6


def test_tiny_dataset_is_directly_trainable_and_channel_grouped(tmp_path):
    output_dir = tmp_path / "dataset"
    config = DatasetConfig(
        num_users=2,
        num_tx_antennas=8,
        num_rx_antennas=2,
        num_streams_per_user=2,
        bits_per_symbol=2,
        labeling="gray_standard",
        channel_type="rayleigh",
        snr_values_db=(5.0, 10.0),
        train_channels=1,
        validation_channels=1,
        test_channels=1,
        label_num_samples=8,
        label_repeats=1,
        seed=10,
        device="cpu",
        output_dir=str(output_dir),
    )
    generate_dataset(config)

    channel_sets = {}
    for split in ("train", "validation", "test"):
        with np.load(output_dir / f"{split}.npz") as data:
            assert data["x_log10_post_bd_snr"].shape == (2, 2, 2)
            assert data["mode_rates"].shape == (2, 3)
            assert data["mode_rate_sem"].shape == (2, 3)
            assert np.array_equal(
                data["optimal_mode"],
                np.argmax(data["mode_rates"], axis=1),
            )
            assert np.all(np.isfinite(data["x_log10_post_bd_snr"]))
            assert set(data["snr_db"].tolist()) == {5.0, 10.0}
            channel_sets[split] = set(data["channel_seed"].tolist())

    assert channel_sets["train"].isdisjoint(channel_sets["validation"])
    assert channel_sets["train"].isdisjoint(channel_sets["test"])
    assert channel_sets["validation"].isdisjoint(channel_sets["test"])
    assert not list(output_dir.glob("*.csv"))

    with (output_dir / "metadata.json").open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    assert metadata["mode_order"] == ["SVD", "CBD", "UCD"]
    assert metadata["counts"]["train"]["samples_by_snr_db"] == {
        "5": 1,
        "10": 1,
    }
