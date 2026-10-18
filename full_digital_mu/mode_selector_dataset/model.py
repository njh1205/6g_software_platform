from __future__ import annotations

import torch
from torch import nn


class ModeSelector(nn.Module):
    """Permutation-invariant per-user encoder for global mode selection."""

    def __init__(
        self,
        num_streams: int,
        hidden_dim: int = 96,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_streams = int(num_streams)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.user_encoder = nn.Sequential(
            nn.Linear(self.num_streams, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
        )
        self.gain_head = nn.Sequential(
            nn.Linear(2 * self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, 2),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3 or features.shape[-1] != self.num_streams:
            raise ValueError(
                "features must have shape [batch, users, num_streams], got "
                f"{tuple(features.shape)}"
            )
        encoded = self.user_encoder(features)
        pooled_mean = torch.mean(encoded, dim=1)
        pooled_max = torch.amax(encoded, dim=1)
        return self.gain_head(torch.cat([pooled_mean, pooled_max], dim=1))


class HierarchicalAttentionSelector(nn.Module):
    """Stream-level then user-level attention with user permutation invariance."""

    def __init__(
        self,
        num_streams: int,
        hidden_dim: int = 96,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads.")
        self.num_streams = int(num_streams)
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.dropout = float(dropout)
        self.stream_embedding = nn.Linear(1, self.hidden_dim)
        self.stream_position = nn.Parameter(
            torch.zeros(1, self.num_streams, self.hidden_dim)
        )
        nn.init.normal_(self.stream_position, mean=0.0, std=0.02)
        self.stream_attention = nn.MultiheadAttention(
            embed_dim=self.hidden_dim,
            num_heads=self.num_heads,
            dropout=self.dropout,
            batch_first=True,
        )
        self.stream_norm = nn.LayerNorm(self.hidden_dim)
        self.stream_feedforward = nn.Sequential(
            nn.Linear(self.hidden_dim, 2 * self.hidden_dim),
            nn.SiLU(),
            nn.Dropout(self.dropout),
            nn.Linear(2 * self.hidden_dim, self.hidden_dim),
        )
        self.user_attention = nn.MultiheadAttention(
            embed_dim=self.hidden_dim,
            num_heads=self.num_heads,
            dropout=self.dropout,
            batch_first=True,
        )
        self.user_norm = nn.LayerNorm(self.hidden_dim)
        self.user_feedforward = nn.Sequential(
            nn.Linear(self.hidden_dim, 2 * self.hidden_dim),
            nn.SiLU(),
            nn.Dropout(self.dropout),
            nn.Linear(2 * self.hidden_dim, self.hidden_dim),
        )
        self.gain_head = nn.Sequential(
            nn.Linear(2 * self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, 2),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 3 or features.shape[-1] != self.num_streams:
            raise ValueError(
                "features must have shape [batch, users, num_streams], got "
                f"{tuple(features.shape)}"
            )
        batch_size, num_users, _ = features.shape
        stream_tokens = self.stream_embedding(features.unsqueeze(-1))
        stream_tokens = stream_tokens.reshape(
            batch_size * num_users,
            self.num_streams,
            self.hidden_dim,
        )
        stream_tokens = stream_tokens + self.stream_position
        attended_streams, _ = self.stream_attention(
            stream_tokens,
            stream_tokens,
            stream_tokens,
            need_weights=False,
        )
        stream_tokens = self.stream_norm(stream_tokens + attended_streams)
        stream_tokens = self.stream_norm(
            stream_tokens + self.stream_feedforward(stream_tokens)
        )
        user_tokens = torch.mean(stream_tokens, dim=1).reshape(
            batch_size,
            num_users,
            self.hidden_dim,
        )
        attended_users, _ = self.user_attention(
            user_tokens,
            user_tokens,
            user_tokens,
            need_weights=False,
        )
        user_tokens = self.user_norm(user_tokens + attended_users)
        user_tokens = self.user_norm(
            user_tokens + self.user_feedforward(user_tokens)
        )
        pooled_mean = torch.mean(user_tokens, dim=1)
        pooled_max = torch.amax(user_tokens, dim=1)
        return self.gain_head(torch.cat([pooled_mean, pooled_max], dim=1))
