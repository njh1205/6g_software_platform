from __future__ import annotations

import argparse
import itertools
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional

try:
    from ..bicm_metrics import get_constellation
    from ..digital_precoder import DigitalStructuredPrecoder
    from ..thp_precoding import qam_axis_order_and_spacing
    from .generator import MODE_NAMES
    from .labels import resolve_torch_device
    from .model import HierarchicalAttentionSelector, ModeSelector
except ImportError:
    from bicm_metrics import get_constellation
    from digital_precoder import DigitalStructuredPrecoder
    from thp_precoding import qam_axis_order_and_spacing
    from generator import MODE_NAMES
    from labels import resolve_torch_device
    from model import HierarchicalAttentionSelector, ModeSelector


MODE_TO_INDEX = {name: idx for idx, name in enumerate(MODE_NAMES)}


@dataclass(frozen=True)
class BicmSampleBank:
    scalar_indices: torch.Tensor
    scalar_noise: torch.Tensor
    pair_indices: torch.Tensor
    pair_noise: torch.Tensor


@dataclass(frozen=True)
class PowerRefinementResult:
    q: torch.Tensor
    baseline_fixed_rate: torch.Tensor
    refined_fixed_rate: torch.Tensor
    trace_mean_rate: list[float]
    acceptance_fraction: list[float]


def simplex_from_logits(
    logits: torch.Tensor,
    total_power: float | None = None,
) -> torch.Tensor:
    """Map unconstrained logits to a per-user simplex with fixed total power."""

    if logits.ndim < 1:
        raise ValueError("logits must have at least one dimension.")
    power = logits.shape[-1] if total_power is None else float(total_power)
    return float(power) * torch.softmax(logits, dim=-1)


def simplex_mirror_update(
    q: torch.Tensor,
    gradient: torch.Tensor,
    step_size: float,
    min_power: float = 1e-5,
) -> torch.Tensor:
    """Exponentiated-gradient update on each user's d-simplex."""

    if q.shape != gradient.shape:
        raise ValueError(f"q and gradient shapes differ: {q.shape} vs {gradient.shape}")
    stream_count = q.shape[-1]
    log_factor = torch.clamp(float(step_size) * gradient, min=-30.0, max=30.0)
    updated = torch.clamp(q, min=min_power) * torch.exp(log_factor)
    updated = torch.clamp(updated, min=min_power)
    return stream_count * updated / torch.sum(updated, dim=-1, keepdim=True)


def gaussian_q_reference_numpy(
    post_bd_snr: np.ndarray,
    q: np.ndarray,
    bits_per_symbol: int | None = None,
) -> np.ndarray:
    gamma = np.asarray(post_bd_snr, dtype=np.float64)
    q_array = np.asarray(q, dtype=np.float64)
    if gamma.shape != q_array.shape or gamma.ndim != 3:
        raise ValueError("post_bd_snr and q must share shape [batch, users, streams].")
    rates = np.sum(np.log2(1.0 + np.maximum(gamma, 0.0) * np.maximum(q_array, 0.0)), axis=(1, 2))
    if bits_per_symbol is not None:
        rates = np.minimum(rates, gamma.shape[1] * gamma.shape[2] * int(bits_per_symbol))
    return rates.astype(np.float32)


def gaussian_waterfill_upper_bound_numpy(
    post_bd_snr: np.ndarray,
    bits_per_symbol: int | None = None,
) -> np.ndarray:
    """Strict-BD Gaussian-input upper bound with per-user water filling."""

    gamma = np.asarray(post_bd_snr, dtype=np.float64)
    if gamma.ndim != 3:
        raise ValueError("post_bd_snr must have shape [batch, users, streams].")
    _, num_users, num_streams = gamma.shape
    output = np.zeros(gamma.shape[0], dtype=np.float64)
    for sample_idx in range(gamma.shape[0]):
        sample_rate = 0.0
        for user_idx in range(num_users):
            gains = np.maximum(gamma[sample_idx, user_idx], 0.0)
            positive = gains > 1e-12
            if not np.any(positive):
                continue
            inverse = np.sort(1.0 / gains[positive])
            active_count = len(inverse)
            water_level = 0.0
            for count in range(1, len(inverse) + 1):
                water_level = (float(num_streams) + float(np.sum(inverse[:count]))) / count
                if count == len(inverse) or water_level <= inverse[count]:
                    active_count = count
                    break
            power = np.zeros_like(gains)
            active_inverse = inverse[:active_count]
            active_power_sorted = np.maximum(water_level - active_inverse, 0.0)
            active_original = np.flatnonzero(positive)[np.argsort(1.0 / gains[positive])[:active_count]]
            power[active_original] = active_power_sorted
            sample_rate += float(np.sum(np.log2(1.0 + gains * power)))
        output[sample_idx] = sample_rate
    if bits_per_symbol is not None:
        output = np.minimum(output, num_users * num_streams * int(bits_per_symbol))
    return output.astype(np.float32)


def ucd_base_rho_from_post_bd_snr(post_bd_snr: torch.Tensor) -> torch.Tensor:
    """Label-consistent strict-UCD equal output SNR reconstructed from features."""

    if post_bd_snr.ndim != 3:
        raise ValueError("post_bd_snr must have shape [batch, users, streams].")
    shifted = torch.clamp(post_bd_snr, min=0.0) + 1.0
    log_mean = torch.mean(torch.log(torch.clamp(shifted, min=1e-12)), dim=-1)
    return torch.clamp(torch.exp(log_mean) - 1.0, min=0.0)


def compute_ucd_base_rho_numpy(post_bd_snr: np.ndarray) -> np.ndarray:
    """Reconstruct the label-consistent UCD output SNR from post-BD SNRs.

    The dataset stores gamma = snr_per_stream * sigma^2.  UCD with
    alpha_override = 1 / snr_per_stream is invariant to the common
    snr_per_stream scaling, so gamma can be treated as sigma^2 at SNR 1 with
    alpha = 1.
    """

    gamma = np.asarray(post_bd_snr, dtype=np.float64)
    if gamma.ndim != 3:
        raise ValueError("post_bd_snr must have shape [batch, users, streams].")
    batch_size, num_users, num_streams = gamma.shape
    designer = DigitalStructuredPrecoder(
        num_rf_chains=num_streams,
        num_streams=num_streams,
        ucd_waterfill=False,
    )
    eye = np.eye(num_streams, dtype=complex)
    out = np.zeros_like(gamma, dtype=np.float32)
    for sample_idx in range(batch_size):
        for user_idx in range(num_users):
            singular_values = np.sqrt(np.maximum(gamma[sample_idx, user_idx], 0.0))
            reduced = np.diag(singular_values).astype(complex)
            block = designer.design_ucd_transceiver_from_svd(
                u_eff=eye,
                v_eff=eye,
                singular_values=singular_values,
                snr_per_stream=1.0,
                alpha_override=1.0,
            )
            effective = block.w_ucd.conj().T @ reduced @ block.p_ucd
            noise_variance = np.maximum(
                np.real(np.diag(block.w_ucd.conj().T @ block.w_ucd)),
                1e-12,
            )
            out[sample_idx, user_idx] = (
                np.abs(np.diag(effective)) ** 2 / noise_variance
            ).astype(np.float32)
    return out


class DifferentiableBicmGmi:
    """Direct logsumexp BICM-GMI evaluator for power refinement."""

    def __init__(
        self,
        bits_per_symbol: int,
        labeling: str,
        num_samples: int,
        device: torch.device,
        replica_radius: int = 1,
        max_scalar_items: int = 2048,
        max_pair_items: int = 128,
    ) -> None:
        if num_samples <= 0:
            raise ValueError("num_samples must be positive.")
        if replica_radius < 0:
            raise ValueError("replica_radius must be non-negative.")
        self.bits_per_symbol = int(bits_per_symbol)
        self.num_samples = int(num_samples)
        self.device = device
        self.replica_radius = int(replica_radius)
        self.max_scalar_items = int(max_scalar_items)
        self.max_pair_items = int(max_pair_items)

        symbols_np, bits_np = get_constellation(
            self.bits_per_symbol,
            labeling=labeling,
        )
        self.symbols = torch.as_tensor(symbols_np, dtype=torch.complex64, device=device)
        self.bits = torch.as_tensor(bits_np, dtype=torch.int8, device=device)
        self.constellation_size = int(self.symbols.numel())

        vector_indices = np.asarray(
            list(itertools.product(range(self.constellation_size), repeat=2)),
            dtype=np.int64,
        )
        vector_index_tensor = torch.as_tensor(vector_indices, dtype=torch.long, device=device)
        self.vector_symbols = self.symbols[vector_index_tensor]
        self.vector_bits = self.bits[vector_index_tensor]

        m_axis, spacing = qam_axis_order_and_spacing(self.bits_per_symbol)
        self.modulo_period = float(m_axis * spacing)
        replica_symbols = []
        replica_bits = []
        for real_shift in range(-self.replica_radius, self.replica_radius + 1):
            for imag_shift in range(-self.replica_radius, self.replica_radius + 1):
                shift = self.modulo_period * (real_shift + 1j * imag_shift)
                replica_symbols.append(symbols_np + shift)
                replica_bits.append(bits_np)
        self.replica_symbols = torch.as_tensor(
            np.concatenate(replica_symbols),
            dtype=torch.complex64,
            device=device,
        )
        self.replica_bits = torch.as_tensor(
            np.concatenate(replica_bits, axis=0),
            dtype=torch.int8,
            device=device,
        )

    def make_sample_bank(
        self,
        batch_shape: tuple[int, int, int],
        seed: int,
    ) -> BicmSampleBank:
        batch_size, num_users, num_streams = batch_shape
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))

        scalar_shape = (batch_size, num_users, num_streams, self.num_samples)
        scalar_indices = torch.randint(
            low=0,
            high=self.constellation_size,
            size=scalar_shape,
            generator=generator,
            device=self.device,
        )
        scalar_noise = self._complex_normal(scalar_shape, generator)

        num_pairs = num_streams // 2
        pair_shape = (batch_size, num_users, num_pairs, self.num_samples, 2)
        pair_indices = torch.randint(
            low=0,
            high=self.constellation_size,
            size=pair_shape,
            generator=generator,
            device=self.device,
        )
        pair_noise = self._complex_normal(pair_shape, generator)
        return BicmSampleBank(
            scalar_indices=scalar_indices,
            scalar_noise=scalar_noise,
            pair_indices=pair_indices,
            pair_noise=pair_noise,
        )

    def selected_mode_rates(
        self,
        post_bd_snr: torch.Tensor,
        q: torch.Tensor,
        modes: torch.Tensor,
        samples: BicmSampleBank,
        ucd_base_rho: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if post_bd_snr.shape != q.shape:
            raise ValueError(
                "post_bd_snr and q must share shape [batch, users, streams]."
            )
        batch_size = post_bd_snr.shape[0]
        rates = torch.zeros(batch_size, dtype=torch.float32, device=self.device)
        modes = modes.to(device=self.device, dtype=torch.long)

        svd_mask = modes == MODE_TO_INDEX["SVD"]
        if torch.any(svd_mask):
            rho = post_bd_snr[svd_mask] * q[svd_mask]
            scalar_rates = self._scalar_rates_with_samples(
                rho=rho,
                sample_indices=samples.scalar_indices[svd_mask],
                sample_noise=samples.scalar_noise[svd_mask],
                periodic=False,
            )
            rates[svd_mask] = torch.sum(scalar_rates, dim=(1, 2))

        cbd_mask = modes == MODE_TO_INDEX["CBD"]
        if torch.any(cbd_mask):
            rates[cbd_mask] = self._cbd_rates(
                post_bd_snr=post_bd_snr[cbd_mask],
                q=q[cbd_mask],
                samples=BicmSampleBank(
                    scalar_indices=samples.scalar_indices[cbd_mask],
                    scalar_noise=samples.scalar_noise[cbd_mask],
                    pair_indices=samples.pair_indices[cbd_mask],
                    pair_noise=samples.pair_noise[cbd_mask],
                ),
            )

        ucd_mask = modes == MODE_TO_INDEX["UCD"]
        if torch.any(ucd_mask):
            if ucd_base_rho is None:
                base_rho = ucd_base_rho_from_post_bd_snr(
                    post_bd_snr[ucd_mask]
                ).unsqueeze(-1)
            else:
                if ucd_base_rho.shape != post_bd_snr.shape:
                    raise ValueError("ucd_base_rho must match post_bd_snr shape.")
                base_rho = ucd_base_rho[ucd_mask]
            rho = base_rho * q[ucd_mask]
            scalar_rates = self._scalar_rates_with_samples(
                rho=rho,
                sample_indices=samples.scalar_indices[ucd_mask],
                sample_noise=samples.scalar_noise[ucd_mask],
                periodic=True,
            )
            rates[ucd_mask] = torch.sum(scalar_rates, dim=(1, 2))

        return rates

    def _cbd_rates(
        self,
        post_bd_snr: torch.Tensor,
        q: torch.Tensor,
        samples: BicmSampleBank,
    ) -> torch.Tensor:
        batch_size, num_users, num_streams = post_bd_snr.shape
        num_pairs = num_streams // 2
        total = torch.zeros(batch_size, dtype=torch.float32, device=self.device)
        if num_pairs:
            strong_indices = torch.arange(num_pairs, device=self.device)
            weak_indices = torch.arange(
                num_streams - 1,
                num_streams - num_pairs - 1,
                -1,
                device=self.device,
            )
            pair_gamma = torch.stack(
                [
                    post_bd_snr[:, :, strong_indices],
                    post_bd_snr[:, :, weak_indices],
                ],
                dim=-1,
            )
            pair_q = torch.stack(
                [
                    q[:, :, strong_indices],
                    q[:, :, weak_indices],
                ],
                dim=-1,
            )
            blocks = self._cbd_pair_blocks_from_gamma(pair_gamma)
            blocks = blocks * torch.sqrt(torch.clamp(pair_q, min=1e-8)).unsqueeze(-2)
            pair_rates = self._pair_rates_with_samples(
                blocks=blocks,
                sample_indices=samples.pair_indices,
                sample_noise=samples.pair_noise,
            )
            total = total + torch.sum(pair_rates, dim=(1, 2))

        if num_streams % 2:
            center = num_streams // 2
            center_rates = self._scalar_rates_with_samples(
                rho=(post_bd_snr[:, :, center] * q[:, :, center]),
                sample_indices=samples.scalar_indices[:, :, center],
                sample_noise=samples.scalar_noise[:, :, center],
                periodic=False,
            )
            total = total + torch.sum(center_rates, dim=1)
        return total

    def _scalar_rates_with_samples(
        self,
        rho: torch.Tensor,
        sample_indices: torch.Tensor,
        sample_noise: torch.Tensor,
        periodic: bool,
    ) -> torch.Tensor:
        original_shape = rho.shape
        rho_flat = torch.reshape(torch.clamp(rho, min=0.0), (-1,))
        indices_flat = torch.reshape(sample_indices, (rho_flat.numel(), self.num_samples))
        noise_flat = torch.reshape(sample_noise, (rho_flat.numel(), self.num_samples))
        outputs = []
        for start in range(0, rho_flat.numel(), self.max_scalar_items):
            stop = min(start + self.max_scalar_items, rho_flat.numel())
            outputs.append(
                self._scalar_rates_chunk(
                    rho=rho_flat[start:stop],
                    sample_indices=indices_flat[start:stop],
                    sample_noise=noise_flat[start:stop],
                    periodic=periodic,
                )
            )
        return torch.cat(outputs, dim=0).reshape(original_shape)

    def _scalar_rates_chunk(
        self,
        rho: torch.Tensor,
        sample_indices: torch.Tensor,
        sample_noise: torch.Tensor,
        periodic: bool,
    ) -> torch.Tensor:
        safe_rho = torch.clamp(rho, min=1e-10)
        sqrt_rho = torch.sqrt(safe_rho)
        transmitted = self.symbols[sample_indices]
        transmitted_bits = self.bits[sample_indices]

        if periodic:
            equalized = transmitted + sample_noise / sqrt_rho[:, None]
            equalized = self._centered_modulo(equalized)
            received = sqrt_rho[:, None] * equalized
            candidates = sqrt_rho[:, None] * self.replica_symbols.unsqueeze(0)
            candidate_bits = self.replica_bits
        else:
            received = sqrt_rho[:, None] * transmitted + sample_noise
            candidates = sqrt_rho[:, None] * self.symbols.unsqueeze(0)
            candidate_bits = self.bits

        distances = torch.abs(received.unsqueeze(-1) - candidates.unsqueeze(1)) ** 2
        negative_distances = -distances
        loss = torch.zeros(rho.numel(), dtype=torch.float32, device=self.device)
        log_two = float(np.log(2.0))
        for bit_idx in range(self.bits_per_symbol):
            mask_one = candidate_bits[:, bit_idx] == 1
            mask_zero = ~mask_one
            llr = (
                torch.logsumexp(negative_distances[:, :, mask_one], dim=-1)
                - torch.logsumexp(negative_distances[:, :, mask_zero], dim=-1)
            )
            signed_llr = (
                2.0 * transmitted_bits[:, :, bit_idx].float() - 1.0
            ) * llr
            loss = loss + functional.softplus(-signed_llr).mean(dim=1) / log_two

        rates = torch.clamp(
            self.bits_per_symbol - loss,
            min=0.0,
            max=float(self.bits_per_symbol),
        )
        return torch.where(rho <= 1e-10, torch.zeros_like(rates), rates)

    def _pair_rates_with_samples(
        self,
        blocks: torch.Tensor,
        sample_indices: torch.Tensor,
        sample_noise: torch.Tensor,
    ) -> torch.Tensor:
        original_shape = blocks.shape[:-2]
        block_flat = torch.reshape(blocks, (-1, 2, 2)).to(torch.complex64)
        indices_flat = torch.reshape(
            sample_indices,
            (block_flat.shape[0], self.num_samples, 2),
        )
        noise_flat = torch.reshape(
            sample_noise,
            (block_flat.shape[0], self.num_samples, 2),
        )
        outputs = []
        for start in range(0, block_flat.shape[0], self.max_pair_items):
            stop = min(start + self.max_pair_items, block_flat.shape[0])
            outputs.append(
                self._pair_rates_chunk(
                    blocks=block_flat[start:stop],
                    sample_indices=indices_flat[start:stop],
                    sample_noise=noise_flat[start:stop],
                )
            )
        return torch.cat(outputs, dim=0).reshape(original_shape)

    def _pair_rates_chunk(
        self,
        blocks: torch.Tensor,
        sample_indices: torch.Tensor,
        sample_noise: torch.Tensor,
    ) -> torch.Tensor:
        transmitted_vectors = self.symbols[sample_indices]
        transmitted_bits = self.bits[sample_indices]
        received = torch.einsum("nij,nsj->nsi", blocks, transmitted_vectors) + sample_noise
        codewords = torch.einsum("nij,cj->nci", blocks, self.vector_symbols)
        distances = torch.sum(
            torch.abs(received.unsqueeze(2) - codewords.unsqueeze(1)) ** 2,
            dim=-1,
        )
        negative_distances = -distances
        loss = torch.zeros(blocks.shape[0], dtype=torch.float32, device=self.device)
        log_two = float(np.log(2.0))
        for stream_idx in range(2):
            for bit_idx in range(self.bits_per_symbol):
                mask_one = self.vector_bits[:, stream_idx, bit_idx] == 1
                mask_zero = ~mask_one
                llr = (
                    torch.logsumexp(negative_distances[:, :, mask_one], dim=-1)
                    - torch.logsumexp(negative_distances[:, :, mask_zero], dim=-1)
                )
                signed_llr = (
                    2.0 * transmitted_bits[:, :, stream_idx, bit_idx].float() - 1.0
                ) * llr
                loss = loss + functional.softplus(-signed_llr).mean(dim=1) / log_two
        return torch.clamp(
            2.0 * self.bits_per_symbol - loss,
            min=0.0,
            max=float(2 * self.bits_per_symbol),
        )

    def _cbd_pair_blocks_from_gamma(self, pair_gamma: torch.Tensor) -> torch.Tensor:
        strong = torch.sqrt(torch.clamp(pair_gamma[..., 0], min=1e-12))
        weak = torch.sqrt(torch.clamp(pair_gamma[..., 1], min=1e-12))
        sigma_bar = torch.sqrt(torch.clamp(strong * weak, min=1e-12))
        total = torch.clamp(strong + weak, min=1e-12)
        denominator = strong - weak
        nearly_equal = torch.abs(denominator) <= 1e-10
        safe_denominator = torch.where(
            nearly_equal,
            torch.ones_like(denominator),
            denominator,
        )
        frac = (strong - sigma_bar) / safe_denominator
        sine_arg = frac * (strong + sigma_bar) / total
        cosine_arg = (1.0 - frac) * (weak + sigma_bar) / total
        sine = torch.sqrt(torch.clamp(sine_arg, min=0.0))
        cosine = torch.sqrt(torch.clamp(cosine_arg, min=0.0))
        sine = torch.where(nearly_equal, torch.zeros_like(sine), sine)
        cosine = torch.where(nearly_equal, torch.ones_like(cosine), cosine)

        zeros = torch.zeros_like(strong)
        diag = torch.stack(
            [
                torch.stack([strong, zeros], dim=-1),
                torch.stack([zeros, weak], dim=-1),
            ],
            dim=-2,
        )
        right = torch.stack(
            [
                torch.stack([cosine, -sine], dim=-1),
                torch.stack([sine, cosine], dim=-1),
            ],
            dim=-2,
        )
        left = torch.stack(
            [
                torch.stack([cosine * strong / sigma_bar, -sine * weak / sigma_bar], dim=-1),
                torch.stack([sine * weak / sigma_bar, cosine * strong / sigma_bar], dim=-1),
            ],
            dim=-2,
        )
        return torch.matmul(torch.matmul(left.transpose(-1, -2), diag), right)

    def _centered_modulo(self, values: torch.Tensor) -> torch.Tensor:
        period = self.modulo_period
        real = values.real - torch.floor((values.real + period / 2.0) / period) * period
        imag = values.imag - torch.floor((values.imag + period / 2.0) / period) * period
        return torch.complex(real, imag)

    def _complex_normal(
        self,
        shape: tuple[int, ...],
        generator: torch.Generator,
    ) -> torch.Tensor:
        real = torch.randn(shape, generator=generator, device=self.device)
        imag = torch.randn(shape, generator=generator, device=self.device)
        return torch.complex(real, imag) / np.sqrt(2.0)


def _optimize_power_mirror(
    post_bd_snr: torch.Tensor,
    modes: torch.Tensor,
    evaluator: DifferentiableBicmGmi,
    iterations: int,
    step_size: float,
    seed: int,
    ucd_base_rho: torch.Tensor | None = None,
    acceptance_seed: int | None = None,
    backtracking_steps: int = 5,
    min_accept_gain: float = 1e-6,
) -> PowerRefinementResult:
    q = torch.ones_like(post_bd_snr, dtype=torch.float32, device=evaluator.device)
    modes = modes.to(device=evaluator.device, dtype=torch.long)
    samples = evaluator.make_sample_bank(tuple(post_bd_snr.shape), seed=seed)
    acceptance_samples = (
        evaluator.make_sample_bank(tuple(post_bd_snr.shape), seed=acceptance_seed)
        if acceptance_seed is not None
        else None
    )

    with torch.enable_grad():
        baseline_rate = evaluator.selected_mode_rates(
            post_bd_snr,
            q,
            modes,
            samples,
            ucd_base_rho=ucd_base_rho,
        ).detach()
        if acceptance_samples is not None:
            baseline_acceptance_rate = evaluator.selected_mode_rates(
                post_bd_snr,
                q,
                modes,
                acceptance_samples,
                ucd_base_rho=ucd_base_rho,
            ).detach()
        else:
            baseline_acceptance_rate = baseline_rate
        best_rate = baseline_rate.clone()
        best_acceptance_rate = baseline_acceptance_rate.clone()
        trace = [float(torch.mean(best_rate).detach().cpu())]
        acceptance_fraction = []

        for _ in range(int(iterations)):
            q_variable = q.detach().clone().requires_grad_(True)
            objective = evaluator.selected_mode_rates(
                post_bd_snr,
                q_variable,
                modes,
                samples,
                ucd_base_rho=ucd_base_rho,
            )
            gradient = torch.autograd.grad(torch.sum(objective), q_variable)[0]
            gradient = torch.nan_to_num(gradient, nan=0.0, posinf=0.0, neginf=0.0)

            accepted_q = q
            accepted_rate = best_rate
            accepted_acceptance_rate = best_acceptance_rate
            accepted = torch.zeros_like(best_rate, dtype=torch.bool)
            for backtrack_idx in range(int(backtracking_steps)):
                trial_step = float(step_size) * (0.5 ** backtrack_idx)
                candidate_q = simplex_mirror_update(q, gradient, trial_step)
                candidate_rate = evaluator.selected_mode_rates(
                    post_bd_snr,
                    candidate_q,
                    modes,
                    samples,
                    ucd_base_rho=ucd_base_rho,
                ).detach()
                if acceptance_samples is not None:
                    candidate_acceptance_rate = evaluator.selected_mode_rates(
                        post_bd_snr,
                        candidate_q,
                        modes,
                        acceptance_samples,
                        ucd_base_rho=ucd_base_rho,
                    ).detach()
                    acceptance_improved = (
                        candidate_acceptance_rate
                        > accepted_acceptance_rate + min_accept_gain
                    )
                else:
                    candidate_acceptance_rate = candidate_rate
                    acceptance_improved = torch.ones_like(accepted, dtype=torch.bool)
                improved = (
                    (candidate_rate > accepted_rate + min_accept_gain)
                    & acceptance_improved
                    & (~accepted)
                )
                accepted_q = torch.where(
                    improved[:, None, None],
                    candidate_q.detach(),
                    accepted_q,
                )
                accepted_rate = torch.where(improved, candidate_rate, accepted_rate)
                accepted_acceptance_rate = torch.where(
                    improved,
                    candidate_acceptance_rate,
                    accepted_acceptance_rate,
                )
                accepted = accepted | improved

            q = accepted_q.detach()
            best_rate = accepted_rate.detach()
            best_acceptance_rate = accepted_acceptance_rate.detach()
            trace.append(float(torch.mean(best_rate).detach().cpu()))
            acceptance_fraction.append(float(torch.mean(accepted.float()).detach().cpu()))

    return PowerRefinementResult(
        q=q.detach(),
        baseline_fixed_rate=baseline_rate.detach(),
        refined_fixed_rate=best_rate.detach(),
        trace_mean_rate=trace,
        acceptance_fraction=acceptance_fraction,
    )


def optimize_power(
    post_bd_snr: torch.Tensor,
    modes: torch.Tensor,
    evaluator: DifferentiableBicmGmi,
    iterations: int,
    step_size: float,
    seed: int,
    ucd_base_rho: torch.Tensor | None = None,
    acceptance_seed: int | None = None,
    backtracking_steps: int = 5,
    min_accept_gain: float = 1e-6,
) -> PowerRefinementResult:
    return _optimize_power_mirror(
        post_bd_snr=post_bd_snr,
        modes=modes,
        evaluator=evaluator,
        iterations=iterations,
        step_size=step_size,
        seed=seed,
        ucd_base_rho=ucd_base_rho,
        acceptance_seed=acceptance_seed,
        backtracking_steps=backtracking_steps,
        min_accept_gain=min_accept_gain,
    )


def optimize_power_adam(
    post_bd_snr: torch.Tensor,
    modes: torch.Tensor,
    evaluator: DifferentiableBicmGmi,
    iterations: int,
    learning_rate: float,
    seed: int,
    ucd_base_rho: torch.Tensor | None = None,
    acceptance_seed: int | None = None,
    min_accept_gain: float = 1e-6,
    beta1: float = 0.9,
    beta2: float = 0.999,
) -> PowerRefinementResult:
    modes = modes.to(device=evaluator.device, dtype=torch.long)
    logits = torch.zeros_like(
        post_bd_snr,
        dtype=torch.float32,
        device=evaluator.device,
        requires_grad=True,
    )
    optimizer = torch.optim.Adam(
        [logits],
        lr=float(learning_rate),
        betas=(float(beta1), float(beta2)),
    )
    samples = evaluator.make_sample_bank(tuple(post_bd_snr.shape), seed=seed)
    acceptance_samples = (
        evaluator.make_sample_bank(tuple(post_bd_snr.shape), seed=acceptance_seed)
        if acceptance_seed is not None
        else None
    )
    q_initial = torch.ones_like(post_bd_snr, dtype=torch.float32, device=evaluator.device)

    with torch.enable_grad():
        baseline_rate = evaluator.selected_mode_rates(
            post_bd_snr,
            q_initial,
            modes,
            samples,
            ucd_base_rho=ucd_base_rho,
        ).detach()
        if acceptance_samples is not None:
            baseline_acceptance_rate = evaluator.selected_mode_rates(
                post_bd_snr,
                q_initial,
                modes,
                acceptance_samples,
                ucd_base_rho=ucd_base_rho,
            ).detach()
        else:
            baseline_acceptance_rate = baseline_rate

        best_q = q_initial.clone()
        best_logits = logits.detach().clone()
        best_rate = baseline_rate.clone()
        best_acceptance_rate = baseline_acceptance_rate.clone()
        trace = [float(torch.mean(best_rate).detach().cpu())]
        acceptance_fraction = []

        for _ in range(int(iterations)):
            with torch.no_grad():
                logits.copy_(best_logits)
            optimizer.zero_grad(set_to_none=True)
            q_current = simplex_from_logits(logits)
            objective = evaluator.selected_mode_rates(
                post_bd_snr,
                q_current,
                modes,
                samples,
                ucd_base_rho=ucd_base_rho,
            )
            loss = -torch.sum(objective)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([logits], max_norm=10.0)
            optimizer.step()

            with torch.no_grad():
                candidate_logits = logits.detach().clone()
                candidate_q = simplex_from_logits(logits)
                candidate_rate = evaluator.selected_mode_rates(
                    post_bd_snr,
                    candidate_q,
                    modes,
                    samples,
                    ucd_base_rho=ucd_base_rho,
                ).detach()
                if acceptance_samples is not None:
                    candidate_acceptance_rate = evaluator.selected_mode_rates(
                        post_bd_snr,
                        candidate_q,
                        modes,
                        acceptance_samples,
                        ucd_base_rho=ucd_base_rho,
                    ).detach()
                    acceptance_improved = (
                        candidate_acceptance_rate
                        > best_acceptance_rate + min_accept_gain
                    )
                else:
                    candidate_acceptance_rate = candidate_rate
                    acceptance_improved = torch.ones_like(best_rate, dtype=torch.bool)

                improved = (
                    (candidate_rate > best_rate + min_accept_gain)
                    & acceptance_improved
                )
                best_q = torch.where(
                    improved[:, None, None],
                    candidate_q.detach(),
                    best_q,
                )
                best_logits = torch.where(
                    improved[:, None, None],
                    candidate_logits,
                    best_logits,
                )
                logits.copy_(best_logits)
                best_rate = torch.where(improved, candidate_rate, best_rate)
                best_acceptance_rate = torch.where(
                    improved,
                    candidate_acceptance_rate,
                    best_acceptance_rate,
                )
                acceptance_fraction.append(float(torch.mean(improved.float()).cpu()))
                trace.append(float(torch.mean(best_rate).cpu()))

    return PowerRefinementResult(
        q=best_q.detach(),
        baseline_fixed_rate=baseline_rate.detach(),
        refined_fixed_rate=best_rate.detach(),
        trace_mean_rate=trace,
        acceptance_fraction=acceptance_fraction,
    )


def load_selector_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, np.ndarray]]:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = dict(checkpoint.get("model_config", {}))
    model_type = config.get("model_type", "deepset")
    num_streams = int(config.get("num_streams", checkpoint["x_mean"].shape[-1]))
    hidden_dim = int(config.get("hidden_dim", 96))
    dropout = float(config.get("dropout", 0.0))
    if model_type == "attention":
        model = HierarchicalAttentionSelector(
            num_streams=num_streams,
            hidden_dim=hidden_dim,
            num_heads=int(config.get("num_heads", 4)),
            dropout=dropout,
        ).to(device)
    else:
        model = ModeSelector(
            num_streams=num_streams,
            hidden_dim=hidden_dim,
            dropout=dropout,
        ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    stats = {
        "x_mean": np.asarray(checkpoint["x_mean"], dtype=np.float32),
        "x_std": np.asarray(checkpoint["x_std"], dtype=np.float32),
        "gain_mean": np.asarray(checkpoint["gain_mean"], dtype=np.float32),
        "gain_std": np.asarray(checkpoint["gain_std"], dtype=np.float32),
    }
    return model, stats


@torch.no_grad()
def predict_modes_with_selector(
    features: np.ndarray,
    checkpoint_path: Path,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    model, stats = load_selector_checkpoint(checkpoint_path, device)
    gain_mean = torch.as_tensor(stats["gain_mean"], dtype=torch.float32, device=device)
    gain_std = torch.as_tensor(stats["gain_std"], dtype=torch.float32, device=device)
    predictions = []
    normalized = (features - stats["x_mean"]) / stats["x_std"]
    for start in range(0, len(normalized), batch_size):
        stop = min(start + batch_size, len(normalized))
        batch = torch.as_tensor(normalized[start:stop], dtype=torch.float32, device=device)
        predicted_gains = model(batch) * gain_std + gain_mean
        relative_rates = torch.cat(
            [
                torch.zeros((len(batch), 1), dtype=torch.float32, device=device),
                predicted_gains,
            ],
            dim=1,
        )
        predictions.append(torch.argmax(relative_rates, dim=1).cpu().numpy())
    return np.concatenate(predictions).astype(np.int64)


def choose_indices(
    arrays: dict[str, np.ndarray],
    samples_per_snr: int | None,
    max_samples: int | None,
    seed: int,
) -> np.ndarray:
    total = len(arrays["x_log10_post_bd_snr"])
    if samples_per_snr is None and max_samples is None:
        return np.arange(total, dtype=np.int64)
    rng = np.random.default_rng(seed)
    if samples_per_snr is not None:
        selected = []
        for snr_db in np.unique(arrays["snr_db"]):
            candidates = np.flatnonzero(np.isclose(arrays["snr_db"], snr_db))
            count = min(int(samples_per_snr), len(candidates))
            selected.extend(rng.choice(candidates, size=count, replace=False).tolist())
        return np.asarray(sorted(selected), dtype=np.int64)
    count = min(int(max_samples), total)
    return np.asarray(sorted(rng.choice(total, size=count, replace=False)), dtype=np.int64)


def load_split(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {name: data[name].copy() for name in data.files}


def metadata_config(dataset_dir: Path) -> dict[str, object]:
    metadata_path = dataset_dir / "metadata.json"
    if not metadata_path.exists():
        return {}
    with metadata_path.open(encoding="utf-8") as handle:
        metadata = json.load(handle)
    return dict(metadata.get("config", {}))


def default_checkpoint(dataset_dir: Path) -> Path:
    attention_path = dataset_dir / "attention_selector" / "best_selector.pt"
    if attention_path.exists():
        return attention_path
    return dataset_dir / "selector_model" / "best_selector.pt"


def summarize_results(
    snr_db: np.ndarray,
    modes: np.ndarray,
    baseline_eval: np.ndarray,
    refined_eval: np.ndarray,
    dataset_rates: np.ndarray,
    theory_upper_bound: np.ndarray | None = None,
) -> dict[str, object]:
    gain = refined_eval - baseline_eval
    oracle = np.max(dataset_rates, axis=1)
    dataset_achieved = dataset_rates[np.arange(len(dataset_rates)), modes]
    summary = {
        "samples": int(len(gain)),
        "mode_counts": {
            mode_name: int(np.count_nonzero(modes == mode_idx))
            for mode_idx, mode_name in enumerate(MODE_NAMES)
        },
        "selector_dataset_mean_achieved_gmi": float(np.mean(dataset_achieved)),
        "selector_dataset_mean_oracle_gmi": float(np.mean(oracle)),
        "selector_dataset_mean_regret": float(np.mean(oracle - dataset_achieved)),
        "independent_eval_baseline_mean_gmi": float(np.mean(baseline_eval)),
        "independent_eval_refined_mean_gmi": float(np.mean(refined_eval)),
        "independent_eval_mean_gain": float(np.mean(gain)),
        "independent_eval_median_gain": float(np.median(gain)),
        "independent_eval_min_gain": float(np.min(gain)),
        "independent_eval_positive_fraction": float(np.mean(gain > 0.0)),
        "by_snr": [],
    }
    if theory_upper_bound is not None:
        upper = np.asarray(theory_upper_bound, dtype=np.float64)
        if upper.shape != gain.shape:
            raise ValueError("theory_upper_bound must match refined_eval shape.")
        gap = upper - refined_eval
        summary.update(
            {
                "theory_upper_bound_mean_gmi": float(np.mean(upper)),
                "mean_gap_to_theory_upper_bound": float(np.mean(gap)),
                "median_gap_to_theory_upper_bound": float(np.median(gap)),
                "min_gap_to_theory_upper_bound": float(np.min(gap)),
            }
        )
    else:
        gap = None
    for value in sorted(float(v) for v in np.unique(snr_db)):
        mask = np.isclose(snr_db, value)
        snr_gain = gain[mask]
        item = {
            "snr_db": value,
            "samples": int(np.count_nonzero(mask)),
            "baseline_mean_gmi": float(np.mean(baseline_eval[mask])),
            "refined_mean_gmi": float(np.mean(refined_eval[mask])),
            "mean_gain": float(np.mean(snr_gain)),
            "median_gain": float(np.median(snr_gain)),
            "positive_fraction": float(np.mean(snr_gain > 0.0)),
        }
        if gap is not None:
            item.update(
                {
                    "theory_upper_bound_mean_gmi": float(np.mean(theory_upper_bound[mask])),
                    "mean_gap_to_theory_upper_bound": float(np.mean(gap[mask])),
                }
            )
        summary["by_snr"].append(item)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Refine AI-selected SVD/CBD/UCD modes by simplex power optimization."
    )
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation", "test"), default="test")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--mode-source",
        choices=("selector", "oracle", "fixed-svd", "fixed-cbd", "fixed-ucd"),
        default="selector",
    )
    parser.add_argument("--samples-per-snr", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--opt-samples", type=int, default=32)
    parser.add_argument("--eval-samples", type=int, default=64)
    parser.add_argument("--optimizer", choices=("adam", "mirror"), default="adam")
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--step-size", type=float, default=0.4)
    parser.add_argument("--adam-learning-rate", type=float, default=0.05)
    parser.add_argument("--adam-beta1", type=float, default=0.9)
    parser.add_argument("--adam-beta2", type=float, default=0.999)
    parser.add_argument("--backtracking-steps", type=int, default=5)
    parser.add_argument("--min-accept-gain", type=float, default=1e-6)
    parser.add_argument(
        "--single-sample-acceptance",
        action="store_true",
        help="Accept mirror steps using only the gradient sample bank.",
    )
    parser.add_argument("--replica-radius", type=int, default=None)
    parser.add_argument("--max-scalar-items", type=int, default=2048)
    parser.add_argument("--max-pair-items", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20260731)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_torch_device(args.device)
    config = metadata_config(args.dataset_dir)
    bits_per_symbol = int(config.get("bits_per_symbol", 6))
    labeling = str(config.get("labeling", "gray_standard"))
    replica_radius = (
        int(config.get("replica_radius", 1))
        if args.replica_radius is None
        else int(args.replica_radius)
    )

    arrays = load_split(args.dataset_dir / f"{args.split}.npz")
    indices = choose_indices(
        arrays,
        samples_per_snr=args.samples_per_snr,
        max_samples=args.max_samples,
        seed=args.seed,
    )
    features = arrays["x_log10_post_bd_snr"][indices].astype(np.float32)
    post_bd_snr = np.power(10.0, features, dtype=np.float32)

    if args.mode_source == "selector":
        checkpoint_path = args.checkpoint or default_checkpoint(args.dataset_dir)
        modes = predict_modes_with_selector(
            features=features,
            checkpoint_path=checkpoint_path,
            device=device,
            batch_size=max(args.batch_size, 128),
        )
    elif args.mode_source == "oracle":
        modes = arrays["optimal_mode"][indices].astype(np.int64)
    elif args.mode_source == "fixed-svd":
        modes = np.full(len(indices), MODE_TO_INDEX["SVD"], dtype=np.int64)
    elif args.mode_source == "fixed-cbd":
        modes = np.full(len(indices), MODE_TO_INDEX["CBD"], dtype=np.int64)
    else:
        modes = np.full(len(indices), MODE_TO_INDEX["UCD"], dtype=np.int64)

    ucd_base_rho = np.zeros_like(post_bd_snr, dtype=np.float32)
    if np.any(modes == MODE_TO_INDEX["UCD"]):
        ucd_start = time.perf_counter()
        ucd_base_rho = compute_ucd_base_rho_numpy(post_bd_snr)
        print(
            f"precomputed UCD base rho for {len(indices)} samples "
            f"in {time.perf_counter() - ucd_start:.2f}s",
            flush=True,
        )

    optimize_evaluator = DifferentiableBicmGmi(
        bits_per_symbol=bits_per_symbol,
        labeling=labeling,
        num_samples=args.opt_samples,
        device=device,
        replica_radius=replica_radius,
        max_scalar_items=args.max_scalar_items,
        max_pair_items=args.max_pair_items,
    )
    eval_evaluator = DifferentiableBicmGmi(
        bits_per_symbol=bits_per_symbol,
        labeling=labeling,
        num_samples=args.eval_samples,
        device=device,
        replica_radius=replica_radius,
        max_scalar_items=args.max_scalar_items,
        max_pair_items=args.max_pair_items,
    )

    q_results = []
    fixed_baseline = []
    fixed_refined = []
    independent_baseline = []
    independent_refined = []
    traces = []
    acceptance = []
    start_time = time.perf_counter()
    for start in range(0, len(indices), args.batch_size):
        stop = min(start + args.batch_size, len(indices))
        batch_id = start // args.batch_size
        gamma_batch = torch.as_tensor(
            post_bd_snr[start:stop],
            dtype=torch.float32,
            device=device,
        )
        ucd_rho_batch = torch.as_tensor(
            ucd_base_rho[start:stop],
            dtype=torch.float32,
            device=device,
        )
        mode_batch = torch.as_tensor(modes[start:stop], dtype=torch.long, device=device)
        acceptance_seed = (
            None
            if args.single_sample_acceptance
            else args.seed + 5000003 + 1009 * batch_id
        )
        if args.optimizer == "adam":
            result = optimize_power_adam(
                post_bd_snr=gamma_batch,
                modes=mode_batch,
                evaluator=optimize_evaluator,
                iterations=args.iterations,
                learning_rate=args.adam_learning_rate,
                seed=args.seed + 1009 * batch_id,
                ucd_base_rho=ucd_rho_batch,
                acceptance_seed=acceptance_seed,
                min_accept_gain=args.min_accept_gain,
                beta1=args.adam_beta1,
                beta2=args.adam_beta2,
            )
        else:
            result = optimize_power(
                post_bd_snr=gamma_batch,
                modes=mode_batch,
                evaluator=optimize_evaluator,
                iterations=args.iterations,
                step_size=args.step_size,
                seed=args.seed + 1009 * batch_id,
                ucd_base_rho=ucd_rho_batch,
                acceptance_seed=acceptance_seed,
                backtracking_steps=args.backtracking_steps,
                min_accept_gain=args.min_accept_gain,
            )
        eval_samples = eval_evaluator.make_sample_bank(
            tuple(gamma_batch.shape),
            seed=args.seed + 1000003 + 1009 * batch_id,
        )
        q_one = torch.ones_like(gamma_batch)
        with torch.no_grad():
            baseline_eval = eval_evaluator.selected_mode_rates(
                gamma_batch,
                q_one,
                mode_batch,
                eval_samples,
                ucd_base_rho=ucd_rho_batch,
            )
            refined_eval = eval_evaluator.selected_mode_rates(
                gamma_batch,
                result.q,
                mode_batch,
                eval_samples,
                ucd_base_rho=ucd_rho_batch,
            )

        q_results.append(result.q.cpu().numpy())
        fixed_baseline.append(result.baseline_fixed_rate.cpu().numpy())
        fixed_refined.append(result.refined_fixed_rate.cpu().numpy())
        independent_baseline.append(baseline_eval.cpu().numpy())
        independent_refined.append(refined_eval.cpu().numpy())
        traces.append(result.trace_mean_rate)
        acceptance.append(result.acceptance_fraction)

        gain = refined_eval - baseline_eval
        print(
            f"batch {batch_id + 1}/{int(np.ceil(len(indices) / args.batch_size))} "
            f"eval_gain={float(torch.mean(gain).cpu()):.6f} "
            f"fixed_gain={float(torch.mean(result.refined_fixed_rate - result.baseline_fixed_rate).cpu()):.6f}",
            flush=True,
        )

    q_array = np.concatenate(q_results, axis=0)
    fixed_baseline_array = np.concatenate(fixed_baseline, axis=0)
    fixed_refined_array = np.concatenate(fixed_refined, axis=0)
    independent_baseline_array = np.concatenate(independent_baseline, axis=0)
    independent_refined_array = np.concatenate(independent_refined, axis=0)
    theory_upper_bound = gaussian_waterfill_upper_bound_numpy(
        post_bd_snr,
        bits_per_symbol=bits_per_symbol,
    )
    gaussian_refined_reference = gaussian_q_reference_numpy(
        post_bd_snr,
        q_array,
        bits_per_symbol=bits_per_symbol,
    )

    elapsed = time.perf_counter() - start_time
    output_dir = args.output_dir or args.dataset_dir / "power_refinement"
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_dir / f"{args.split}_{args.mode_source}_power_refinement.npz",
        selected_indices=indices,
        snr_db=arrays["snr_db"][indices],
        modes=modes,
        q=q_array,
        fixed_sample_baseline_gmi=fixed_baseline_array,
        fixed_sample_refined_gmi=fixed_refined_array,
        independent_baseline_gmi=independent_baseline_array,
        independent_refined_gmi=independent_refined_array,
        dataset_mode_rates=arrays["mode_rates"][indices],
        ucd_base_rho=ucd_base_rho,
        theory_upper_bound_gmi=theory_upper_bound,
        gaussian_refined_reference_gmi=gaussian_refined_reference,
    )
    summary = summarize_results(
        snr_db=arrays["snr_db"][indices],
        modes=modes,
        baseline_eval=independent_baseline_array,
        refined_eval=independent_refined_array,
        dataset_rates=arrays["mode_rates"][indices],
        theory_upper_bound=theory_upper_bound,
    )
    summary.update(
        {
            "split": args.split,
            "mode_source": args.mode_source,
            "optimizer": args.optimizer,
            "device": str(device),
            "bits_per_symbol": bits_per_symbol,
            "labeling": labeling,
            "opt_samples": args.opt_samples,
            "eval_samples": args.eval_samples,
            "iterations": args.iterations,
            "step_size": args.step_size,
            "adam_learning_rate": args.adam_learning_rate,
            "adam_beta1": args.adam_beta1,
            "adam_beta2": args.adam_beta2,
            "backtracking_steps": args.backtracking_steps,
            "min_accept_gain": args.min_accept_gain,
            "dual_sample_acceptance": not args.single_sample_acceptance,
            "elapsed_seconds": elapsed,
            "mean_fixed_sample_gain": float(np.mean(fixed_refined_array - fixed_baseline_array)),
            "gaussian_refined_reference_mean_gmi": float(np.mean(gaussian_refined_reference)),
            "theory_upper_bound_mean_gmi": float(np.mean(theory_upper_bound)),
            "mean_gap_to_theory_upper_bound": float(
                np.mean(theory_upper_bound - independent_refined_array)
            ),
            "mean_acceptance_fraction_by_iteration": (
                np.mean(np.asarray(acceptance, dtype=float), axis=0).tolist()
                if acceptance
                else []
            ),
            "mean_trace_by_iteration": (
                np.mean(np.asarray(traces, dtype=float), axis=0).tolist()
                if traces
                else []
            ),
        }
    )
    with (output_dir / f"{args.split}_{args.mode_source}_power_refinement_summary.json").open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
