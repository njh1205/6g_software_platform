"""
Compare multiple AI threshold-selection approaches on the existing dataset.

One-off 2026-06 selection bake-off: approach 2 (unified threshold regression) won and became the
mainline; kept only so that verdict stays reproducible.

Approaches tested:
  1. Per-config Threshold Regression (current baseline — train_threshold_per_config.py)
  2. Unified Threshold Regression (single model, config-conditioned — current mainline)
  3. Rate Regression (predict SVD/UCD rates directly, select by argmax)
  4. SNR-Conditioned Binary Classifier (per-SNR-point classification)

All train on the same 70/15/15 split from pool248_mainline_v2_thr_dataset.npz.
Results are compared on: threshold MAE, grid accuracy, selected rate, regret to oracle.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
CLASSICAL_DIR = ROOT / "classical"
for extra_path in (ROOT, CLASSICAL_DIR):
    text = str(extra_path)
    if text not in sys.path:
        sys.path.insert(0, text)

from ai.learn_svd_ucd_threshold import (
    ThresholdSample,
    SystemConfig,
    config_from_features,
    evaluate_threshold_predictions,
    load_threshold_samples,
)


# ── Shared utilities ─────────────────────────────────────────────────────────

def split_indices(num_samples: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    indices = rng.permutation(num_samples)
    train_end = max(1, int(round(0.7 * num_samples)))
    val_end = max(train_end + 1, int(round(0.85 * num_samples)))
    val_end = min(val_end, num_samples - 1)
    return indices[:train_end], indices[train_end:val_end], indices[val_end:]


def standardize(a: np.ndarray, train_idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Standardize with global mean/std across train set."""
    train = a[train_idx]
    mean = np.mean(train, axis=0, keepdims=True)
    std = np.std(train, axis=0, keepdims=True)
    std = np.maximum(std, 1e-6)
    return (a - mean) / std, mean.squeeze(), std.squeeze()


@dataclass
class DataArrays:
    tokens: np.ndarray
    token_masks: np.ndarray
    config_features: np.ndarray
    thresholds_db: np.ndarray
    # Per-SNR rate curves
    svd_rates: np.ndarray
    ucd_rates: np.ndarray
    delta_rate_signs: np.ndarray  # shape (N, S) — sign of delta_rate, per SNR
    snr_values_db: np.ndarray

    @classmethod
    def from_samples(cls, samples: list[ThresholdSample], snr_values_db: np.ndarray) -> "DataArrays":
        max_tk = max(s.tokens.shape[0] for s in samples)
        tk_dim = samples[0].tokens.shape[1]
        N = len(samples)
        tokens = np.zeros((N, max_tk, tk_dim), dtype=np.float32)
        token_masks = np.zeros((N, max_tk), dtype=np.float32)
        config_features = np.stack([s.config_features for s in samples], axis=0).astype(np.float32)
        thresholds_db = np.array([s.threshold_db for s in samples], dtype=np.float32)
        svd_rates = np.stack([s.svd_rates for s in samples], axis=0).astype(np.float32)
        ucd_rates = np.stack([s.ucd_rates for s in samples], axis=0).astype(np.float32)
        for i, s in enumerate(samples):
            n = s.tokens.shape[0]
            tokens[i, :n] = s.tokens
            token_masks[i, :n] = 1.0
        delta = ucd_rates - svd_rates
        delta_signs = (delta > 0.0).astype(np.float32)
        return cls(tokens, token_masks, config_features, thresholds_db, svd_rates, ucd_rates, delta_signs, snr_values_db)

    def split(self, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return split_indices(len(self.tokens), seed)


# ── Model definitions ────────────────────────────────────────────────────────

class SharedEncoder(nn.Module):
    """Token + config → pooled global representation. Shared by all approaches."""

    def __init__(self, token_dim: int, config_dim: int, d_model: int = 64, num_heads: int = 4, num_layers: int = 2, dropout: float = 0.01):
        super().__init__()
        self.token_proj = nn.Sequential(nn.Linear(token_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.config_proj = nn.Sequential(nn.Linear(config_dim, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.blocks = nn.ModuleList()
        for _ in range(num_layers):
            self.blocks.append(
                nn.Sequential(
                    nn.MultiheadAttention(d_model, num_heads, dropout=0.0, batch_first=True),
                )
            )
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(num_layers)])
        self.pool_score = nn.Linear(d_model, 1)

    def forward(self, tokens, token_mask, config_features):
        valid = token_mask.to(dtype=torch.bool)
        kpm = ~valid
        cfg = self.config_proj(config_features).unsqueeze(1)
        h = self.token_proj(tokens) + cfg
        h = h * valid.unsqueeze(-1).to(h.dtype)
        for attn_block, norm in zip(self.blocks, self.norms):
            attended, _ = attn_block[0](h, h, h, key_padding_mask=kpm, need_weights=False)
            h = norm(h + attended)
            h = h * valid.unsqueeze(-1).to(h.dtype)
        scores = self.pool_score(h).squeeze(-1)
        scores = scores.masked_fill(~valid, float("-inf"))
        w = torch.softmax(scores, dim=-1)
        return torch.sum(h * w.unsqueeze(-1), dim=1)


# Approach 2: Unified Threshold Regression (SpectralSetTransformer-train_threshold)
class ThresholdRegressor(nn.Module):
    def __init__(self, encoder: SharedEncoder, d_model: int = 64, dropout: float = 0.01):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, 1),
        )

    def forward(self, tokens, token_mask, config_features):
        g = self.encoder(tokens, token_mask, config_features)
        return self.head(g).squeeze(-1)


# Approach 3: Rate Regression (improved — per-SNR conditioning, delta-aware)
class RateRegressor(nn.Module):
    def __init__(self, encoder: SharedEncoder, num_snr_points: int, d_model: int = 64, dropout: float = 0.01):
        super().__init__()
        self.encoder = encoder
        self.num_snr = num_snr_points
        # Per-SNR learnable module for interaction, not just broadcast add
        self.snr_proj = nn.Sequential(nn.Linear(3, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.cross = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.0, batch_first=True)
        self.shared_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout),
        )
        self.svd_head = nn.Linear(d_model, 1)
        self.ucd_head = nn.Linear(d_model, 1)
        # Also predict delta directly (helps with mode selection)
        self.delta_head = nn.Linear(d_model, 1)

    def forward(self, tokens, token_mask, config_features, snr_feat):
        # snr_feat: (B, S, 3) — normalized SNR features
        g = self.encoder(tokens, token_mask, config_features)  # (B, d_model)
        snr_emb = self.snr_proj(snr_feat)  # (B, S, d_model)
        # Cross-attention: SNR queries attend to channel representation
        # Use g as key/value, snr_emb as query
        cross_out, _ = self.cross(snr_emb, g.unsqueeze(1).repeat(1, self.num_snr, 1), g.unsqueeze(1).repeat(1, self.num_snr, 1))
        # Residual: add SNR embedding back
        h = snr_emb + cross_out
        shared = self.shared_head(h)  # (B, S, d_model)
        pred_svd = self.svd_head(shared).squeeze(-1)  # (B, S)
        pred_ucd = self.ucd_head(shared).squeeze(-1)  # (B, S)
        pred_delta = self.delta_head(shared).squeeze(-1)  # (B, S)
        return pred_svd, pred_ucd, pred_delta

    def infer_threshold(self, pred_svd, pred_ucd, snr_values_db):
        """Convert rate predictions to threshold via argmax at each SNR."""
        pred_delta = pred_ucd - pred_svd  # (B, S)
        # Find first SNR where predicted UCD > SVD
        pred_sign = (pred_delta > 0).cpu().numpy()
        thresholds = np.full(len(pred_sign), snr_values_db[-1] + 5.0, dtype=np.float32)
        for i in range(len(pred_sign)):
            for j in range(len(snr_values_db)):
                if pred_sign[i, j]:
                    if j == 0:
                        thresholds[i] = snr_values_db[0] - 5.0
                    else:
                        # Linear interpolation
                        d0 = pred_delta[i, j - 1].item()
                        d1 = pred_delta[i, j].item()
                        if abs(d1 - d0) < 1e-10:
                            thresholds[i] = 0.5 * (snr_values_db[j - 1] + snr_values_db[j])
                        else:
                            alpha = (0.0 - d0) / (d1 - d0)
                            t = snr_values_db[j - 1] + alpha * (snr_values_db[j] - snr_values_db[j - 1])
                            thresholds[i] = np.clip(t, snr_values_db[0], snr_values_db[-1])
                    break
        return thresholds


# Approach 4: SNR-Conditioned Binary Classifier
class SnrBinaryClassifier(nn.Module):
    def __init__(self, encoder: SharedEncoder, num_snr_points: int, d_model: int = 64, dropout: float = 0.01):
        super().__init__()
        self.encoder = encoder
        self.snr_embed = nn.Linear(3, d_model)  # snr_norm, snr_norm^2, 1
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, 1),
        )

    def forward(self, tokens, token_mask, config_features, snr_values):
        # snr_values: (B, S, 3) — normalized snr features
        g = self.encoder(tokens, token_mask, config_features)  # (B, d_model)
        snr_feat = self.snr_embed(snr_values)  # (B, S, d_model)
        h = g.unsqueeze(1) + snr_feat  # (B, S, d_model)
        logits = self.head(h).squeeze(-1)  # (B, S)
        return logits

    def infer_threshold(self, logits, snr_values_db):
        """Convert per-SNR logits to threshold — first SNR with p>0.5."""
        probs = torch.sigmoid(logits).cpu().numpy()  # (B, S)
        snr = np.asarray(snr_values_db, dtype=float)
        thresholds = np.full(len(probs), snr[-1] + 5.0, dtype=np.float32)
        for i in range(len(probs)):
            for j in range(len(snr)):
                if probs[i, j] >= 0.5:
                    if j == 0:
                        thresholds[i] = snr[0] - 5.0
                    else:
                        p0, p1 = probs[i, j - 1], probs[i, j]
                        if abs(p1 - p0) < 1e-8:
                            thresholds[i] = 0.5 * (snr[j - 1] + snr[j])
                        else:
                            alpha = (0.5 - p0) / (p1 - p0)
                            thresholds[i] = np.clip(snr[j - 1] + alpha * (snr[j] - snr[j - 1]), snr[0], snr[-1])
                    break
        return thresholds


# ── Training ─────────────────────────────────────────────────────────────────
def _to_torch(*arrays, device="cpu"):
    return tuple(torch.from_numpy(a.astype(np.float32)).to(device) for a in arrays)


def _build_loaders(data: DataArrays, train_idx, val_idx, test_idx, batch_size: int):
    """Build train/val/test loaders. Returns the raw indices for eval."""
    # For approaches that need different inputs, we build per-approach
    pass


def train_threshold_regressor(
    data: DataArrays, train_idx, val_idx, device, args,
) -> tuple[nn.Module, np.ndarray]:
    """Train unified threshold regressor (Approach 2)."""
    # Standardize
    tokens_n, tm, ts = standardize(data.tokens.reshape(len(data.tokens), -1), train_idx)
    tokens_n = tokens_n.reshape(data.tokens.shape)
    config_n, _, _ = standardize(data.config_features, train_idx)
    tgt_mean = float(data.thresholds_db[train_idx].mean())
    tgt_std = max(float(data.thresholds_db[train_idx].std()), 1e-6)
    tgt_n = (data.thresholds_db - tgt_mean) / tgt_std

    encoder = SharedEncoder(data.tokens.shape[-1], data.config_features.shape[-1],
                            d_model=args.d_model, num_heads=args.num_heads, num_layers=args.num_layers, dropout=args.dropout)
    model = ThresholdRegressor(encoder, d_model=args.d_model, dropout=args.dropout).to(device)

    tr_loader = DataLoader(TensorDataset(*_to_torch(tokens_n[train_idx], data.token_masks[train_idx], config_n[train_idx], tgt_n[train_idx], device=device)), batch_size=args.batch_size, shuffle=True)
    vl_loader = DataLoader(TensorDataset(*_to_torch(tokens_n[val_idx], data.token_masks[val_idx], config_n[val_idx], tgt_n[val_idx], device=device)), batch_size=args.batch_size, shuffle=False)

    opt = optim.Adam(model.parameters(), lr=args.lr)
    best_loss = float("inf")
    best_sd = {k: v.clone() for k, v in model.state_dict().items()}
    patience = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        for bt, bm, bc, by in tr_loader:
            opt.zero_grad()
            pred = model(bt, bm, bc)
            loss = F.smooth_l1_loss(pred, by)
            loss.backward()
            opt.step()

        model.eval()
        vl = 0.0
        with torch.no_grad():
            for bt, bm, bc, by in vl_loader:
                vl += F.smooth_l1_loss(model(bt, bm, bc), by).item() * len(bt)
        vl /= len(val_idx)

        if vl < best_loss - 1e-8:
            best_loss = vl
            best_sd = {k: v.clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
        if epoch % 20 == 0 or epoch == 1:
            print(f"  Threshold epoch {epoch}: val_loss={vl:.6f}")
        if patience >= args.patience:
            break

    model.load_state_dict(best_sd)
    model.eval()
    with torch.no_grad():
        all_pred_n = model(torch.from_numpy(tokens_n).to(device), torch.from_numpy(data.token_masks).to(device), torch.from_numpy(config_n).to(device)).cpu().numpy()
    all_pred_db = all_pred_n * tgt_std + tgt_mean
    return model, all_pred_db


def train_rate_regressor(data: DataArrays, train_idx, val_idx, device, args):
    """Train rate regressor (Approach 3) — improved with per-SNR standardization and delta head."""
    S = data.svd_rates.shape[1]
    tokens_n, _, _ = standardize(data.tokens.reshape(len(data.tokens), -1), train_idx)
    tokens_n = tokens_n.reshape(data.tokens.shape)
    config_n, _, _ = standardize(data.config_features, train_idx)

    # Per-SNR standardization: each SNR point has its own rate scale
    svd_rates = data.svd_rates.astype(np.float32)
    ucd_rates = data.ucd_rates.astype(np.float32)
    delta_rates = ucd_rates - svd_rates

    # Normalize rates per-SNR-point (across samples) so the model sees comparable scales
    r_mean_per_snr = svd_rates[train_idx].mean(axis=0, keepdims=True)  # (1, S)
    r_std_per_snr = svd_rates[train_idx].std(axis=0, keepdims=True)
    r_std_per_snr = np.maximum(r_std_per_snr, 1e-6)
    svd_n = (svd_rates - r_mean_per_snr) / r_std_per_snr
    ucd_n = (ucd_rates - r_mean_per_snr) / r_std_per_snr

    # Build SNR features: [snr_norm, snr_norm^2, 1]
    snr = np.asarray(data.snr_values_db, dtype=np.float32)
    scale = max(abs(snr).max(), 1.0)
    snr_feat = np.stack([snr / scale, (snr / scale) ** 2, np.ones_like(snr)], axis=-1).astype(np.float32)
    snr_feat_batch = np.tile(snr_feat[None], (len(data.tokens), 1, 1))  # (N, S, 3)

    delta_signs = (delta_rates > 0).astype(np.float32)

    encoder = SharedEncoder(data.tokens.shape[-1], data.config_features.shape[-1],
                            d_model=args.d_model, num_heads=args.num_heads, num_layers=args.num_layers, dropout=args.dropout)
    model = RateRegressor(encoder, S, d_model=args.d_model, dropout=args.dropout).to(device)

    tr_loader = DataLoader(
        TensorDataset(*_to_torch(
            tokens_n[train_idx], data.token_masks[train_idx], config_n[train_idx],
            snr_feat_batch[train_idx], svd_n[train_idx], ucd_n[train_idx], delta_signs[train_idx],
            device=device)),
        batch_size=args.batch_size, shuffle=True,
    )
    vl_loader = DataLoader(
        TensorDataset(*_to_torch(
            tokens_n[val_idx], data.token_masks[val_idx], config_n[val_idx],
            snr_feat_batch[val_idx], svd_n[val_idx], ucd_n[val_idx], delta_signs[val_idx],
            device=device)),
        batch_size=args.batch_size, shuffle=False,
    )

    opt = optim.Adam(model.parameters(), lr=args.lr)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best_loss = float("inf")
    best_sd = {k: v.clone() for k, v in model.state_dict().items()}
    patience = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        for bt, bm, bc, bsf, svd_t, ucd_t, ds_t in tr_loader:
            opt.zero_grad()
            p_svd, p_ucd, p_delta = model(bt, bm, bc, bsf)
            loss_svd = F.smooth_l1_loss(p_svd, svd_t)
            loss_ucd = F.smooth_l1_loss(p_ucd, ucd_t)
            loss_delta = F.binary_cross_entropy_with_logits(p_delta, ds_t)
            # Also enforce delta consistency: should equal ucd - svd
            p_delta_raw = p_ucd - p_svd
            loss_consistency = F.mse_loss(p_delta_raw, svd_t.new_zeros(svd_t.shape))
            # delta_head should agree with p_ucd - p_svd
            loss_delta_align = F.mse_loss(p_delta, p_delta_raw.detach())
            loss = loss_svd + loss_ucd + 0.5 * loss_delta + 0.1 * loss_consistency + 0.1 * loss_delta_align
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        vl = 0.0
        with torch.no_grad():
            for bt, bm, bc, bsf, svd_t, ucd_t, _ in vl_loader:
                p_svd, p_ucd, _ = model(bt, bm, bc, bsf)
                vl += (F.smooth_l1_loss(p_svd, svd_t).item() + F.smooth_l1_loss(p_ucd, ucd_t).item()) * len(bt)
        vl /= len(val_idx)

        if epoch % 20 == 0 or epoch == 1:
            print(f"  RateReg epoch {epoch}: val_loss={vl:.6f}")
        if vl < best_loss - 1e-8:
            best_loss = vl
            best_sd = {k: v.clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
        if patience >= args.patience:
            break

    model.load_state_dict(best_sd)
    model.eval()
    with torch.no_grad():
        all_snr_feat = torch.from_numpy(snr_feat_batch).to(device)
        all_tokens = torch.from_numpy(tokens_n).to(device)
        all_masks = torch.from_numpy(data.token_masks).to(device)
        all_cfg = torch.from_numpy(config_n).to(device)
        # Process in batches to save memory
        p_svd_all, p_ucd_all = [], []
        bs = args.batch_size * 2
        for i in range(0, len(data.tokens), bs):
            p_s, p_u, _ = model(all_tokens[i:i+bs], all_masks[i:i+bs], all_cfg[i:i+bs], all_snr_feat[i:i+bs])
            p_svd_all.append(p_s.cpu())
            p_ucd_all.append(p_u.cpu())
        p_svd = torch.cat(p_svd_all, dim=0).numpy() * r_std_per_snr + r_mean_per_snr
        p_ucd = torch.cat(p_ucd_all, dim=0).numpy() * r_std_per_snr + r_mean_per_snr
    thresholds = model.infer_threshold(
        torch.from_numpy((p_svd - r_mean_per_snr) / r_std_per_snr),
        torch.from_numpy((p_ucd - r_mean_per_snr) / r_std_per_snr),
        data.snr_values_db,
    )
    return model, thresholds


def train_snr_binary_classifier(data: DataArrays, train_idx, val_idx, device, args):
    """Train SNR-conditioned binary classifier (Approach 4)."""
    S = data.svd_rates.shape[1]
    tokens_n, _, _ = standardize(data.tokens.reshape(len(data.tokens), -1), train_idx)
    tokens_n = tokens_n.reshape(data.tokens.shape)
    config_n, _, _ = standardize(data.config_features, train_idx)

    # Build SNR features
    snr = np.asarray(data.snr_values_db, dtype=np.float32)
    scale = max(abs(snr).max(), 1.0)
    snr_norm = snr / scale
    snr_feat = np.stack([snr_norm, snr_norm ** 2, np.ones_like(snr_norm)], axis=-1)  # (S, 3)
    snr_feat_batch = np.tile(snr_feat[None], (len(data.tokens), 1, 1))  # (N, S, 3)

    y = (data.ucd_rates > data.svd_rates).astype(np.float32)  # (N, S)

    encoder = SharedEncoder(data.tokens.shape[-1], data.config_features.shape[-1],
                            d_model=args.d_model, num_heads=args.num_heads, num_layers=args.num_layers, dropout=args.dropout)
    model = SnrBinaryClassifier(encoder, S, d_model=args.d_model, dropout=args.dropout).to(device)

    tr_loader = DataLoader(
        TensorDataset(*_to_torch(tokens_n[train_idx], data.token_masks[train_idx], config_n[train_idx],
                                 snr_feat_batch[train_idx], y[train_idx], device=device)),
        batch_size=args.batch_size, shuffle=True,
    )
    vl_loader = DataLoader(
        TensorDataset(*_to_torch(tokens_n[val_idx], data.token_masks[val_idx], config_n[val_idx],
                                 snr_feat_batch[val_idx], y[val_idx], device=device)),
        batch_size=args.batch_size, shuffle=False,
    )

    opt = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    best_loss = float("inf")
    best_sd = {k: v.clone() for k, v in model.state_dict().items()}
    patience = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        for bt, bm, bc, bsf, by in tr_loader:
            opt.zero_grad()
            logits = model(bt, bm, bc, bsf)
            loss = F.binary_cross_entropy_with_logits(logits, by)
            loss.backward()
            opt.step()

        model.eval()
        vl = 0.0
        with torch.no_grad():
            for bt, bm, bc, bsf, by in vl_loader:
                vl += F.binary_cross_entropy_with_logits(model(bt, bm, bc, bsf), by).item() * len(bt)
        vl /= len(val_idx)

        if vl < best_loss - 1e-8:
            best_loss = vl
            best_sd = {k: v.clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
        if epoch % 20 == 0 or epoch == 1:
            print(f"  SNR-Bin epoch {epoch}: val_loss={vl:.6f}")
        if patience >= args.patience:
            break

    model.load_state_dict(best_sd)
    model.eval()
    with torch.no_grad():
        all_logits = model(torch.from_numpy(tokens_n).to(device), torch.from_numpy(data.token_masks).to(device), torch.from_numpy(config_n).to(device), torch.from_numpy(snr_feat_batch).to(device)).cpu()
    thresholds = model.infer_threshold(all_logits, data.snr_values_db)
    return model, thresholds


# ── Eval & Compare ───────────────────────────────────────────────────────────

def run_comparison(args):
    print("=" * 70)
    print("Loading dataset...")
    dataset_path = Path(args.dataset)
    samples = load_threshold_samples(dataset_path)
    d = np.load(dataset_path)
    snr_values_db = np.asarray(d["snr_values_db"], dtype=float)
    data = DataArrays.from_samples(samples, snr_values_db)
    print(f"Loaded {len(samples)} samples, {snr_values_db.shape[0]} SNR points "
          f"[{snr_values_db[0]:.1f}..{snr_values_db[-1]:.1f}] dB")

    # Group by config for per-config baseline
    config_ids = np.array([s.config_id for s in samples])
    unique_configs = sorted(set(config_ids))
    print(f"Configs: {unique_configs}, samples per config: {[(c, (config_ids == c).sum()) for c in unique_configs]}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Global split for unified approaches
    train_idx, val_idx, test_idx = data.split(args.seed)

    results = {
        "dataset": str(args.dataset),
        "num_samples": len(samples),
        "snr_values_db": snr_values_db.tolist(),
        "configs": [{"id": c, "count": int((config_ids == c).sum())} for c in unique_configs],
        "approaches": {},
    }

    # ── Approach 1: Per-config baseline (re-read pre-trained metrics) ──
    print("\n--- Approach 1: Per-Config Threshold Regression (pre-trained) ---")
    per_config_dir = Path(args.per_config_dir)
    if per_config_dir.exists():
        summary_path = per_config_dir / "per_config_summary.json"
        if summary_path.exists():
            with open(summary_path) as f:
                pc_summary = json.load(f)
            # Average across configs weighted by sample count
            total_test = 0
            avg_mae = 0.0
            avg_regret = 0.0
            avg_acc = 0.0
            for key, m in pc_summary.items():
                n = m.get("num_test", 0)
                total_test += n
                avg_mae += n * m.get("test_threshold_mae_db", 0)
                avg_regret += n * m.get("test_regret_to_oracle", 0)
                avg_acc += n * m.get("test_grid_decision_accuracy", 0)
            results["approaches"]["1_per_config"] = {
                "weighted_test_mae_db": avg_mae / total_test if total_test else 0,
                "weighted_test_regret": avg_regret / total_test if total_test else 0,
                "weighted_test_grid_acc": avg_acc / total_test if total_test else 0,
                "per_config": pc_summary,
            }
            print(f"  Weighted MAE: {avg_mae / total_test:.4f} dB")
            print(f"  Weighted Regret: {avg_regret / total_test:.6f}")
            print(f"  Weighted Grid Acc: {avg_acc / total_test:.4f}")
    else:
        print("  Per-config results not available (skipping)")

    # ── Approach 2: Unified Threshold Regression ──
    print("\n--- Approach 2: Unified Threshold Regression ---")
    model2, preds2 = train_threshold_regressor(data, train_idx, val_idx, device, args)
    m2 = evaluate_threshold_predictions(
        data.thresholds_db[test_idx], preds2[test_idx],
        data.svd_rates[test_idx], data.ucd_rates[test_idx], data.snr_values_db,
    )
    results["approaches"]["2_unified_threshold"] = m2
    _print_metrics("Unified Threshold", m2)

    # ── Approach 3: Rate Regression ──
    print("\n--- Approach 3: Rate Regression ---")
    model3, preds3 = train_rate_regressor(data, train_idx, val_idx, device, args)
    m3 = evaluate_threshold_predictions(
        data.thresholds_db[test_idx], preds3[test_idx],
        data.svd_rates[test_idx], data.ucd_rates[test_idx], data.snr_values_db,
    )
    results["approaches"]["3_rate_regression"] = m3
    _print_metrics("Rate Regression", m3)

    # ── Approach 4: SNR-Conditioned Binary Classifier ──
    print("\n--- Approach 4: SNR-Conditioned Binary Classifier ---")
    model4, preds4 = train_snr_binary_classifier(data, train_idx, val_idx, device, args)
    m4 = evaluate_threshold_predictions(
        data.thresholds_db[test_idx], preds4[test_idx],
        data.svd_rates[test_idx], data.ucd_rates[test_idx], data.snr_values_db,
    )
    results["approaches"]["4_snr_binary"] = m4
    _print_metrics("SNR Binary Classifier", m4)

    # Save results (convert all numpy types to native Python for JSON)
    def clean(obj):
        if isinstance(obj, dict):
            return {str(k): clean(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [clean(v) for v in obj]
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    out_path = Path(args.out_dir) / "approach_comparison.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(clean(results), f, indent=2)
    print(f"\nSaved results: {out_path}")

    # Summary table
    print("\n" + "=" * 70)
    print("SUMMARY: Test Set Comparison")
    print("-" * 70)
    print(f"{'Approach':<35} {'MAE(dB)':>8} {'GridAcc':>8} {'Regret':>8}")
    print("-" * 70)
    for name, m in results["approaches"].items():
        print(f"{name:<35} {m.get('threshold_mae_db', 0):>8.4f} {m.get('grid_decision_accuracy', 0):>8.4f} {m.get('regret_to_oracle', 0):>8.6f}")
    print("=" * 70)


def _print_metrics(label: str, m: dict):
    print(f"  {label}:")
    print(f"    MAE: {m['threshold_mae_db']:.4f} dB")
    print(f"    RMSE: {m['threshold_rmse_db']:.4f} dB")
    print(f"    Grid Acc: {m['grid_decision_accuracy']:.4f}")
    print(f"    Selected Rate: {m['selected_rate']:.4f}")
    print(f"    Oracle Rate: {m['oracle_rate']:.4f}")
    print(f"    Regret to Oracle: {m['regret_to_oracle']:.6f}")


def parse_args():
    p = argparse.ArgumentParser(description="Compare threshold-selection approaches")
    p.add_argument("--dataset", type=str, required=True,
                   help="Threshold dataset .npz from generate_threshold_dataset_from_channel_pool.")
    p.add_argument("--per-config-dir", type=str, required=True,
                   help="Per-config expert dir from train_threshold_per_config (approach 1 baseline).")
    p.add_argument("--out-dir", type=str, required=True,
                   help="Destination for approach_comparison.json (created if absent).")
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--num-layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.01)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=40)
    p.add_argument("--seed", type=int, default=20260629)
    return p.parse_args()


if __name__ == "__main__":
    run_comparison(parse_args())
