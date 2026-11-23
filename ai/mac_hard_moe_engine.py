from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import sys
import warnings

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
CLASSICAL_DIR = ROOT / "classical"
for extra_path in (ROOT, CLASSICAL_DIR):
    text = str(extra_path)
    if text not in sys.path:
        sys.path.insert(0, text)

from ai.train_threshold_per_config import SpectralAttentionThresholdRegressor
from ai.threshold_pipeline_schema import THRESHOLD_PIPELINE_SCHEMA

__all__ = [
    "ExpertRuntimeMetadata",
    "MAC_Assisted_Hard_MoE",
]


@dataclass(frozen=True)
class ExpertRuntimeMetadata:
    """Runtime metadata for one cached lightweight expert."""

    config_id: int
    model_path: Path
    num_users: int
    num_streams_per_user: int
    token_dim: int
    token_count: int
    d_model: int
    num_heads: int
    dropout: float
    pipeline_schema: str | None


class _CachedThresholdExpert(nn.Module):
    """Runtime wrapper around one fixed-config expert checkpoint.

    This wrapper keeps the neural expert, the normalization statistics, and the
    denormalization constants in one object so the base station can execute a
    direct cached lookup followed by a single expert forward pass.
    """

    def __init__(
        self,
        model: SpectralAttentionThresholdRegressor,
        feature_mean: np.ndarray,
        feature_std: np.ndarray,
        target_mean: float,
        target_std: float,
        token_dim: int,
    ) -> None:
        super().__init__()
        self.model = model
        self.expected_token_dim = int(token_dim)
        self.expected_token_count = int(model.token_count)
        self.register_buffer(
            "feature_mean",
            torch.as_tensor(feature_mean, dtype=torch.float32).reshape(1, 1, -1),
            persistent=False,
        )
        self.register_buffer(
            "feature_std",
            torch.as_tensor(np.maximum(feature_std, 1e-6), dtype=torch.float32).reshape(1, 1, -1),
            persistent=False,
        )
        self.register_buffer(
            "target_mean",
            torch.as_tensor([float(target_mean)], dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "target_std",
            torch.as_tensor([max(float(target_std), 1e-6)], dtype=torch.float32),
            persistent=False,
        )

    def _prepare_tokens(self, channel_tokens: torch.Tensor) -> torch.Tensor:
        """Validate and align PHY-layer tokens with the cached expert format."""

        if not torch.is_tensor(channel_tokens):
            raise TypeError("channel_tokens must be a torch.Tensor.")

        if channel_tokens.ndim == 2:
            channel_tokens = channel_tokens.unsqueeze(0)
        elif channel_tokens.ndim != 3:
            raise ValueError(
                "channel_tokens must have shape (token_count, token_dim) or "
                "(batch, token_count, token_dim)."
            )

        if int(channel_tokens.shape[1]) != self.expected_token_count:
            raise ValueError(
                "Token-count mismatch for the selected expert: "
                f"expected {self.expected_token_count}, got {int(channel_tokens.shape[1])}."
            )

        if int(channel_tokens.shape[-1]) < self.expected_token_dim:
            raise ValueError(
                "Token-dimension mismatch for the selected expert: "
                f"expected at least {self.expected_token_dim}, got {int(channel_tokens.shape[-1])}."
            )

        # Per-config experts are trained on the trimmed spectral tokens
        # [log_sigma, centered_log_sigma, power_fraction]. If the upstream PHY
        # still produces a wider token vector, we keep the leading expert-compatible
        # spectral dimensions and omit any extra features.
        channel_tokens = channel_tokens[..., : self.expected_token_dim]
        return channel_tokens.to(device=self.feature_mean.device, dtype=self.feature_mean.dtype)

    def forward(self, channel_tokens: torch.Tensor) -> torch.Tensor:
        """Return the denormalized threshold prediction for one cached expert."""

        tokens = self._prepare_tokens(channel_tokens)
        tokens_norm = (tokens - self.feature_mean) / self.feature_std
        threshold_norm = self.model(tokens_norm)
        return threshold_norm * self.target_std + self.target_mean


class MAC_Assisted_Hard_MoE(nn.Module):
    """Base-station online inference engine for MAC-assisted hard-MoE.

    The key design principle is that the MAC layer already knows the active
    system configuration and therefore can directly provide the corresponding
    ``config_id``. This enables:

    1. Zero-Latency Hard Routing
    2. O(1) lookup in a base-station-side expert cache
    3. Omission of the soft-router matrix multiplication overhead typical of
       conventional mixture-of-experts pipelines

    The implementation expects expert checkpoints produced by
    ``ai.train_threshold_per_config.py``.
    """

    def __init__(
        self,
        config_to_model_paths: Mapping[int, str | Path],
        model_kwargs: Mapping[str, object] | None,
        device: torch.device,
        allow_legacy_pipeline: bool = False,
    ) -> None:
        super().__init__()
        self.device = torch.device(device)
        self.model_kwargs = dict(model_kwargs or {})
        self.allow_legacy_pipeline = bool(allow_legacy_pipeline)
        self._expert_modules = nn.ModuleDict()
        self.experts: dict[int, _CachedThresholdExpert] = {}
        self.metadata: dict[int, ExpertRuntimeMetadata] = {}

        for config_id, model_path in sorted(config_to_model_paths.items()):
            self.register_new_expert(config_id=int(config_id), model_path=model_path)

    @property
    def loaded_config_ids(self) -> tuple[int, ...]:
        """Return the currently cached configuration identifiers."""

        return tuple(sorted(self.experts))

    def _resolve_required_value(
        self,
        name: str,
        checkpoint_config: Mapping[str, object],
        checkpoint_args: Mapping[str, object],
    ) -> object:
        if name in checkpoint_config:
            return checkpoint_config[name]
        if name in self.model_kwargs:
            return self.model_kwargs[name]
        if name in checkpoint_args:
            return checkpoint_args[name]
        raise KeyError(
            f"Cannot resolve required model argument '{name}' from checkpoint config, "
            "checkpoint args, or model_kwargs."
        )

    def _resolve_optional_value(
        self,
        name: str,
        checkpoint_config: Mapping[str, object],
        checkpoint_args: Mapping[str, object],
        default: object,
    ) -> object:
        if name in self.model_kwargs:
            return self.model_kwargs[name]
        if name in checkpoint_args:
            return checkpoint_args[name]
        if name in checkpoint_config:
            return checkpoint_config[name]
        return default

    def _build_cached_expert(
        self,
        config_id: int,
        model_path: Path,
    ) -> tuple[_CachedThresholdExpert, ExpertRuntimeMetadata]:
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        raw_pipeline_schema = checkpoint.get("pipeline_schema")
        pipeline_schema = None if raw_pipeline_schema is None else str(raw_pipeline_schema)
        if pipeline_schema != THRESHOLD_PIPELINE_SCHEMA:
            mismatch = (
                "Expert checkpoint pipeline schema mismatch: "
                f"expected {THRESHOLD_PIPELINE_SCHEMA!r}, got {pipeline_schema!r}: {model_path}"
            )
            if not self.allow_legacy_pipeline:
                raise ValueError(
                    mismatch
                    + ". Set allow_legacy_pipeline=True only to load an explicitly accepted legacy expert."
                )
            warnings.warn(
                mismatch + "; continuing because allow_legacy_pipeline=True.",
                RuntimeWarning,
                stacklevel=2,
            )
        if "model_state_dict" not in checkpoint:
            raise KeyError(f"Checkpoint missing 'model_state_dict': {model_path}")
        if "artifacts" not in checkpoint:
            raise KeyError(f"Checkpoint missing 'artifacts': {model_path}")

        checkpoint_config = dict(checkpoint.get("config", {}))
        checkpoint_args = dict(checkpoint.get("args", {}))
        artifacts = dict(checkpoint["artifacts"])

        feature_mean = np.asarray(artifacts["feature_mean"], dtype=np.float32).reshape(-1)
        feature_std = np.asarray(artifacts["feature_std"], dtype=np.float32).reshape(-1)
        token_dim = int(feature_mean.shape[0])

        if "token_dim" in self.model_kwargs and int(self.model_kwargs["token_dim"]) != token_dim:
            raise ValueError(
                "model_kwargs['token_dim'] is inconsistent with the cached expert statistics: "
                f"{int(self.model_kwargs['token_dim'])} vs {token_dim}."
            )

        num_users = int(self._resolve_required_value("num_users", checkpoint_config, checkpoint_args))
        num_streams_per_user = int(
            self._resolve_required_value("num_streams_per_user", checkpoint_config, checkpoint_args)
        )
        d_model = int(self._resolve_optional_value("d_model", checkpoint_config, checkpoint_args, 128))
        num_heads = int(self._resolve_optional_value("num_heads", checkpoint_config, checkpoint_args, 8))
        dropout = float(self._resolve_optional_value("dropout", checkpoint_config, checkpoint_args, 0.1))

        model = SpectralAttentionThresholdRegressor(
            num_users=num_users,
            num_streams_per_user=num_streams_per_user,
            token_dim=token_dim,
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
        )
        try:
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        except RuntimeError as exc:
            raise RuntimeError(
                "Failed to load expert weights. Please verify that model_kwargs "
                "match the checkpoint architecture."
            ) from exc
        model.eval()

        expert = _CachedThresholdExpert(
            model=model,
            feature_mean=feature_mean,
            feature_std=feature_std,
            target_mean=float(artifacts["target_mean"]),
            target_std=float(artifacts["target_std"]),
            token_dim=token_dim,
        ).to(self.device)
        expert.eval()

        metadata = ExpertRuntimeMetadata(
            config_id=int(config_id),
            model_path=model_path,
            num_users=num_users,
            num_streams_per_user=num_streams_per_user,
            token_dim=token_dim,
            token_count=num_users * num_streams_per_user,
            d_model=d_model,
            num_heads=num_heads,
            dropout=dropout,
            pipeline_schema=pipeline_schema,
        )
        return expert, metadata

    def register_new_expert(self, config_id: int, model_path: str | Path) -> None:
        """Hot-plug a new lightweight expert into the base-station cache.

        The new expert is fully loaded and validated before it replaces any
        existing entry. This realizes plug-and-play deployment and zero-interference
        incremental expansion for new modulation orders or antenna configurations.
        """

        config_id = int(config_id)
        resolved_path = Path(model_path).expanduser().resolve()
        if not resolved_path.exists():
            raise FileNotFoundError(f"Expert checkpoint not found: {resolved_path}")

        loaded_expert, metadata = self._build_cached_expert(config_id=config_id, model_path=resolved_path)
        self._expert_modules[str(config_id)] = loaded_expert
        self.experts[config_id] = loaded_expert
        self.metadata[config_id] = metadata

    def forward(self, channel_tokens: torch.Tensor, config_id: int) -> torch.Tensor:
        """Run MAC-assisted O(1) hard routing and return the threshold estimate.

        Parameters
        ----------
        channel_tokens:
            PHY-layer spectral tokens with shape ``(token_count, token_dim)`` or
            ``(batch, token_count, token_dim)``. The expert automatically trims
            wider token vectors to the expert-compatible spectral dimensions.
        config_id:
            MAC-layer configuration identifier used for Zero-Latency Hard Routing.

        Returns
        -------
        torch.Tensor
            Predicted switching threshold in dB with shape ``(batch,)``.
        """

        config_id = int(config_id)
        if config_id not in self.experts:
            raise KeyError(f"基站未加载该配置对应的专家模型: config_id={config_id}")

        # Zero-Latency Hard Routing:
        # The MAC layer directly indexes the preloaded expert cache in O(1),
        # thereby omitting the soft-router matrix multiplication overhead.
        expert = self.experts[config_id]
        with torch.inference_mode():
            return expert(channel_tokens)


def _default_demo_model_paths() -> dict[int, Path]:
    """Return the demo expert paths, failing fast because ai/results/ is not versioned."""
    model_dir = ROOT / "ai" / "results" / "per_config_poolv2_3x1000"
    paths = {
        1: model_dir / "config_1_model.pt",
        2: model_dir / "config_2_model.pt",
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Demo expert checkpoints are not in this repo (ai/results/ is gitignored):\n  "
            + "\n  ".join(missing)
            + "\nTrain them yourself, then rerun:\n"
            "  python classical/export_channel_pool.py --config-pool-file classical/config_pools/<cfg>.json"
            " --out-dir <pool_dir>\n"
            "  python ai/generate_threshold_dataset_from_channel_pool.py --channel-pool-dir <pool_dir>"
            " --out-dir <dataset_dir>\n"
            f"  python ai/train_threshold_per_config.py --dataset <dataset_dir>/*.npz --out-dir {model_dir}"
        )
    return paths


def _build_demo_tokens(engine: MAC_Assisted_Hard_MoE, config_id: int) -> torch.Tensor:
    metadata = engine.metadata[int(config_id)]
    return torch.randn(
        1,
        metadata.token_count,
        metadata.token_dim,
        dtype=torch.float32,
    )


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config_to_model_paths = _default_demo_model_paths()

    engine = MAC_Assisted_Hard_MoE(
        config_to_model_paths=config_to_model_paths,
        model_kwargs={},
        device=device,
    )
    print(f"Base station cache initialized on {device}.", flush=True)
    print(f"Loaded expert config_ids: {engine.loaded_config_ids}", flush=True)

    print("[T1] MAC schedules config_id=1 -> Zero-Latency Hard Routing.", flush=True)
    tokens_t1 = _build_demo_tokens(engine, config_id=1)
    threshold_t1 = engine(tokens_t1, config_id=1)
    print(
        f"[T1] O(1) lookup finished, threshold={threshold_t1.detach().cpu().tolist()} dB",
        flush=True,
    )

    print("[T2] MAC schedules config_id=2 -> instant expert switch without soft router.", flush=True)
    tokens_t2 = _build_demo_tokens(engine, config_id=2)
    threshold_t2 = engine(tokens_t2, config_id=2)
    print(
        f"[T2] O(1) lookup finished, threshold={threshold_t2.detach().cpu().tolist()} dB",
        flush=True,
    )


if __name__ == "__main__":
    main()
