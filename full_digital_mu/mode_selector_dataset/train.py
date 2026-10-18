from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
from torch.utils.data import DataLoader, TensorDataset

from .generator import MODE_NAMES
from .labels import resolve_torch_device
from .model import HierarchicalAttentionSelector, ModeSelector


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the strict-BD SVD/CBD/UCD gain selector."
    )
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument(
        "--model-type",
        choices=("deepset", "attention"),
        default="attention",
    )
    parser.add_argument("--attention-heads", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--classification-weight", type=float, default=0.2)
    parser.add_argument("--patience", type=int, default=35)
    parser.add_argument("--seed", type=int, default=20260729)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_split(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"Missing dataset split: {path}")
    with np.load(path) as data:
        arrays = {name: data[name].copy() for name in data.files}
    if len(arrays["x_log10_post_bd_snr"]) == 0:
        raise ValueError(f"Dataset split is empty: {path}")
    return arrays


def _make_loader(
    arrays: dict[str, np.ndarray],
    x_mean: np.ndarray,
    x_std: np.ndarray,
    gain_mean: np.ndarray,
    gain_std: np.ndarray,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    features = (arrays["x_log10_post_bd_snr"] - x_mean) / x_std
    gains = arrays["mode_rates"][:, 1:] - arrays["mode_rates"][:, :1]
    normalized_gains = (gains - gain_mean) / gain_std
    dataset = TensorDataset(
        torch.as_tensor(features, dtype=torch.float32),
        torch.as_tensor(normalized_gains, dtype=torch.float32),
        torch.as_tensor(arrays["mode_rates"], dtype=torch.float32),
        torch.as_tensor(arrays["optimal_mode"], dtype=torch.long),
        torch.as_tensor(arrays["snr_db"], dtype=torch.float32),
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def _baseline_metrics(
    validation_arrays: dict[str, np.ndarray],
    test_arrays: dict[str, np.ndarray],
) -> dict[str, object]:
    test_rates = test_arrays["mode_rates"]
    test_oracle = np.max(test_rates, axis=1)
    fixed_modes = {}
    for mode_idx, mode_name in enumerate(MODE_NAMES):
        achieved = test_rates[:, mode_idx]
        fixed_modes[mode_name] = {
            "mean_achieved_gmi": float(np.mean(achieved)),
            "mean_regret": float(np.mean(test_oracle - achieved)),
        }

    validation_rates = validation_arrays["mode_rates"]
    validation_snr = validation_arrays["snr_db"]
    snr_policy = {
        float(snr_db): int(
            np.argmax(
                np.mean(
                    validation_rates[np.isclose(validation_snr, snr_db)],
                    axis=0,
                )
            )
        )
        for snr_db in np.unique(validation_snr)
    }
    policy_predictions = np.asarray(
        [snr_policy[float(snr_db)] for snr_db in test_arrays["snr_db"]],
        dtype=int,
    )
    policy_achieved = test_rates[np.arange(len(test_rates)), policy_predictions]
    return {
        "fixed_modes": fixed_modes,
        "validation_selected_snr_policy": {
            f"{snr_db:g}": MODE_NAMES[mode_idx]
            for snr_db, mode_idx in sorted(snr_policy.items())
        },
        "snr_policy_test": {
            "mean_achieved_gmi": float(np.mean(policy_achieved)),
            "mean_regret": float(np.mean(test_oracle - policy_achieved)),
        },
    }


@torch.no_grad()
def _evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    gain_mean: torch.Tensor,
    gain_std: torch.Tensor,
    device: torch.device,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    model.eval()
    total_samples = 0
    total_correct = 0
    total_regret = 0.0
    total_achieved = 0.0
    total_oracle = 0.0
    snr_records: dict[float, list[float]] = {}
    predicted_counts = np.zeros(len(MODE_NAMES), dtype=int)

    for features, _, true_rates, labels, snr_db in loader:
        features = features.to(device, non_blocking=True)
        true_rates = true_rates.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        predicted_normalized_gains = model(features)
        predicted_gains = predicted_normalized_gains * gain_std + gain_mean
        relative_rates = torch.cat(
            [
                torch.zeros(
                    (len(features), 1),
                    dtype=predicted_gains.dtype,
                    device=device,
                ),
                predicted_gains,
            ],
            dim=1,
        )
        predictions = torch.argmax(relative_rates, dim=1)
        achieved = true_rates.gather(1, predictions[:, None]).squeeze(1)
        oracle = torch.amax(true_rates, dim=1)
        regret = oracle - achieved

        batch_size = len(features)
        total_samples += batch_size
        total_correct += int(torch.count_nonzero(predictions == labels).item())
        total_regret += float(torch.sum(regret).item())
        total_achieved += float(torch.sum(achieved).item())
        total_oracle += float(torch.sum(oracle).item())
        predicted_counts += np.bincount(
            predictions.cpu().numpy(),
            minlength=len(MODE_NAMES),
        )
        for snr_value, sample_regret in zip(
            snr_db.numpy().tolist(),
            regret.cpu().numpy().tolist(),
        ):
            snr_records.setdefault(float(snr_value), []).append(float(sample_regret))

    metrics = {
        "accuracy": total_correct / total_samples,
        "mean_regret": total_regret / total_samples,
        "mean_achieved_gmi": total_achieved / total_samples,
        "mean_oracle_gmi": total_oracle / total_samples,
    }
    for mode_idx, mode_name in enumerate(MODE_NAMES):
        metrics[f"predicted_{mode_name.lower()}_fraction"] = (
            predicted_counts[mode_idx] / total_samples
        )
    by_snr = [
        {
            "snr_db": snr_value,
            "samples": len(regrets),
            "mean_regret": float(np.mean(regrets)),
        }
        for snr_value, regrets in sorted(snr_records.items())
    ]
    return metrics, by_snr


def main() -> None:
    args = parse_args()
    _set_seed(args.seed)
    device = resolve_torch_device(args.device)
    output_dir = args.output_dir or args.dataset_dir / "selector_model"
    output_dir.mkdir(parents=True, exist_ok=True)

    train_arrays = _load_split(args.dataset_dir / "train.npz")
    validation_arrays = _load_split(args.dataset_dir / "validation.npz")
    test_arrays = _load_split(args.dataset_dir / "test.npz")
    train_x = train_arrays["x_log10_post_bd_snr"]
    x_mean = np.mean(train_x, axis=(0, 1), keepdims=True).astype(np.float32)
    x_std = np.maximum(
        np.std(train_x, axis=(0, 1), keepdims=True),
        1e-5,
    ).astype(np.float32)
    train_gains = train_arrays["mode_rates"][:, 1:] - train_arrays["mode_rates"][:, :1]
    gain_mean = np.mean(train_gains, axis=0, keepdims=True).astype(np.float32)
    gain_std = np.maximum(
        np.std(train_gains, axis=0, keepdims=True),
        1e-5,
    ).astype(np.float32)

    train_loader = _make_loader(
        train_arrays,
        x_mean,
        x_std,
        gain_mean,
        gain_std,
        args.batch_size,
        True,
    )
    validation_loader = _make_loader(
        validation_arrays,
        x_mean,
        x_std,
        gain_mean,
        gain_std,
        args.batch_size,
        False,
    )
    test_loader = _make_loader(
        test_arrays,
        x_mean,
        x_std,
        gain_mean,
        gain_std,
        args.batch_size,
        False,
    )

    if args.model_type == "attention":
        model = HierarchicalAttentionSelector(
            num_streams=train_x.shape[2],
            hidden_dim=args.hidden_dim,
            num_heads=args.attention_heads,
            dropout=args.dropout,
        ).to(device)
    else:
        model = ModeSelector(
            num_streams=train_x.shape[2],
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
        ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    gain_mean_device = torch.as_tensor(gain_mean, device=device)
    gain_std_device = torch.as_tensor(gain_std, device=device)

    best_regret = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history = []
    checkpoint_path = output_dir / "best_selector.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_samples = 0
        for features, target_gains, _, labels, _ in train_loader:
            features = features.to(device, non_blocking=True)
            target_gains = target_gains.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            predicted_normalized_gains = model(features)
            regression_loss = functional.smooth_l1_loss(
                predicted_normalized_gains,
                target_gains,
            )
            predicted_gains = (
                predicted_normalized_gains * gain_std_device + gain_mean_device
            )
            relative_rates = torch.cat(
                [
                    torch.zeros(
                        (len(features), 1),
                        dtype=predicted_gains.dtype,
                        device=device,
                    ),
                    predicted_gains,
                ],
                dim=1,
            )
            classification_loss = functional.cross_entropy(relative_rates, labels)
            loss = regression_loss + args.classification_weight * classification_loss
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(features)
            total_samples += len(features)

        validation_metrics, _ = _evaluate(
            model,
            validation_loader,
            gain_mean_device,
            gain_std_device,
            device,
        )
        epoch_record = {
            "epoch": epoch,
            "train_loss": total_loss / total_samples,
            **{f"validation_{key}": value for key, value in validation_metrics.items()},
        }
        history.append(epoch_record)
        validation_regret = validation_metrics["mean_regret"]
        if validation_regret < best_regret - 1e-7:
            best_regret = validation_regret
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": {
                        "model_type": args.model_type,
                        "num_streams": train_x.shape[2],
                        "hidden_dim": args.hidden_dim,
                        "num_heads": args.attention_heads,
                        "dropout": args.dropout,
                    },
                    "x_mean": x_mean,
                    "x_std": x_std,
                    "gain_mean": gain_mean,
                    "gain_std": gain_std,
                    "mode_order": MODE_NAMES,
                    "best_epoch": best_epoch,
                    "validation_metrics": validation_metrics,
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1

        if epoch == 1 or epoch % 10 == 0:
            print(
                f"epoch={epoch} train_loss={epoch_record['train_loss']:.6f} "
                f"val_accuracy={validation_metrics['accuracy']:.4f} "
                f"val_regret={validation_regret:.6f}",
                flush=True,
            )
        if epochs_without_improvement >= args.patience:
            break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    validation_metrics, validation_by_snr = _evaluate(
        model,
        validation_loader,
        gain_mean_device,
        gain_std_device,
        device,
    )
    test_metrics, test_by_snr = _evaluate(
        model,
        test_loader,
        gain_mean_device,
        gain_std_device,
        device,
    )
    report = {
        "best_epoch": best_epoch,
        "device": str(device),
        "baselines": _baseline_metrics(validation_arrays, test_arrays),
        "validation": validation_metrics,
        "validation_by_snr": validation_by_snr,
        "test": test_metrics,
        "test_by_snr": test_by_snr,
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=True)
    with (output_dir / "history.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
