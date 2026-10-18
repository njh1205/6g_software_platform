from __future__ import annotations

import itertools

import numpy as np
import torch
import torch.nn.functional as functional

try:
    from ..bicm_metrics import get_constellation
    from ..thp_precoding import qam_axis_order_and_spacing
except ImportError:
    from bicm_metrics import get_constellation
    from thp_precoding import qam_axis_order_and_spacing


def resolve_torch_device(device: str) -> torch.device:
    normalized = str(device).strip().lower()
    if normalized == "auto":
        normalized = "cuda" if torch.cuda.is_available() else "cpu"
    if normalized.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
    return torch.device(normalized)


def build_cbd_pair_block(strong_gain: float, weak_gain: float, tol: float = 1e-12) -> np.ndarray:
    """Build the 2x2 GP-CBD block for one ordered singular-value pair."""

    delta1 = float(strong_gain)
    delta2 = float(weak_gain)
    if delta1 < delta2:
        raise ValueError("strong_gain must be greater than or equal to weak_gain.")
    if delta2 <= 0.0:
        raise ValueError("CBD pair gains must be positive.")

    sigma_bar = float(np.sqrt(max(delta1 * delta2, tol)))
    total_delta = delta1 + delta2
    if abs(delta1 - delta2) <= tol or total_delta <= tol:
        cosine = 1.0
        sine = 0.0
    else:
        frac = (delta1 - sigma_bar) / (delta1 - delta2)
        sine_arg = frac * (delta1 + sigma_bar) / total_delta
        cosine_arg = (1.0 - frac) * (delta2 + sigma_bar) / total_delta
        sine = float(np.sqrt(max(sine_arg, 0.0)))
        cosine = float(np.sqrt(max(cosine_arg, 0.0)))

    right_rotation = np.array(
        [[cosine, -sine], [sine, cosine]],
        dtype=float,
    )
    left_rotation = (1.0 / max(sigma_bar, tol)) * np.array(
        [
            [cosine * delta1, -sine * delta2],
            [sine * delta2, cosine * delta1],
        ],
        dtype=float,
    )
    return np.asarray(
        left_rotation.T @ np.diag([delta1, delta2]) @ right_rotation,
        dtype=complex,
    )


class TorchBicmLabelEngine:
    """Shared-random-number BICM-GMI labels with a CUDA batch path."""

    def __init__(
        self,
        bits_per_symbol: int,
        labeling: str,
        num_samples: int,
        seed: int,
        device: str = "auto",
        replica_radius: int = 1,
    ) -> None:
        if num_samples <= 0:
            raise ValueError("num_samples must be positive.")
        if replica_radius < 0:
            raise ValueError("replica_radius must be non-negative.")
        self.bits_per_symbol = int(bits_per_symbol)
        self.device = resolve_torch_device(device)
        self.replica_radius = int(replica_radius)
        symbols_np, bits_np = get_constellation(
            self.bits_per_symbol,
            labeling=labeling,
        )
        self.symbols = torch.as_tensor(symbols_np, dtype=torch.complex64, device=self.device)
        self.bits = torch.as_tensor(bits_np, dtype=torch.int8, device=self.device)
        self.constellation_size = len(symbols_np)

        vector_indices = np.asarray(
            list(itertools.product(range(self.constellation_size), repeat=2)),
            dtype=int,
        )
        self.vector_symbols = self.symbols[
            torch.as_tensor(vector_indices, dtype=torch.long, device=self.device)
        ]
        self.vector_bits = self.bits[
            torch.as_tensor(vector_indices, dtype=torch.long, device=self.device)
        ]

        self.num_samples = int(num_samples)
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))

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
            device=self.device,
        )
        self.replica_bits = torch.as_tensor(
            np.concatenate(replica_bits, axis=0),
            dtype=torch.int8,
            device=self.device,
        )

    @torch.no_grad()
    def pair_gmi(self, channel_blocks: np.ndarray, snr_per_stream: float) -> np.ndarray:
        """Evaluate 2x2 BICM-GMI with independent samples for every block."""

        blocks = torch.as_tensor(channel_blocks, dtype=torch.complex64, device=self.device)
        if blocks.ndim != 3 or blocks.shape[1:] != (2, 2):
            raise ValueError("channel_blocks must have shape [batch, 2, 2].")
        pair_indices, pair_noise = self._draw_pair_samples(len(blocks))
        return self._pair_gmi_with_samples(
            blocks=blocks,
            snr_per_stream=snr_per_stream,
            pair_indices=pair_indices,
            pair_noise=pair_noise,
        )

    @torch.no_grad()
    def paired_gmi(
        self,
        reference_blocks: np.ndarray,
        candidate_blocks: np.ndarray,
        snr_per_stream: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate two block batches using common samples pair by pair."""

        reference = torch.as_tensor(
            reference_blocks,
            dtype=torch.complex64,
            device=self.device,
        )
        candidate = torch.as_tensor(
            candidate_blocks,
            dtype=torch.complex64,
            device=self.device,
        )
        if reference.shape != candidate.shape or reference.ndim != 3:
            raise ValueError("reference_blocks and candidate_blocks must share [N,2,2].")
        if reference.shape[1:] != (2, 2):
            raise ValueError("Block comparisons require shape [N,2,2].")
        pair_indices, pair_noise = self._draw_pair_samples(len(reference))
        rates = self._pair_gmi_with_samples(
            blocks=torch.cat([reference, candidate], dim=0),
            snr_per_stream=snr_per_stream,
            pair_indices=torch.cat([pair_indices, pair_indices], dim=0),
            pair_noise=torch.cat([pair_noise, pair_noise], dim=0),
        )
        return rates[: len(reference)], rates[len(reference) :]

    def _draw_pair_samples(
        self,
        num_items: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        indices = torch.randint(
            low=0,
            high=self.constellation_size,
            size=(num_items, self.num_samples, 2),
            generator=self.generator,
            device=self.device,
        )
        noise_real = torch.randn(
            (num_items, self.num_samples, 2),
            generator=self.generator,
            device=self.device,
        )
        noise_imag = torch.randn(
            (num_items, self.num_samples, 2),
            generator=self.generator,
            device=self.device,
        )
        return indices, torch.complex(noise_real, noise_imag) / np.sqrt(2.0)

    def _pair_gmi_with_samples(
        self,
        blocks: torch.Tensor,
        snr_per_stream: float,
        pair_indices: torch.Tensor,
        pair_noise: torch.Tensor,
    ) -> np.ndarray:
        sqrt_snr = float(np.sqrt(max(float(snr_per_stream), 0.0)))
        transmitted_vectors = self.symbols[pair_indices]
        transmitted_bits = self.bits[pair_indices]
        received = (
            sqrt_snr * torch.einsum("nij,nsj->nsi", blocks, transmitted_vectors)
            + pair_noise
        )
        codewords = sqrt_snr * torch.einsum("nij,cj->nci", blocks, self.vector_symbols)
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
                loss += functional.softplus(-signed_llr).mean(dim=1) / log_two
        rates = torch.clamp(
            2.0 * self.bits_per_symbol - loss,
            min=0.0,
            max=float(2 * self.bits_per_symbol),
        )
        return rates.cpu().numpy().astype(float)

    @torch.no_grad()
    def scalar_gmi(self, rho_values: np.ndarray, periodic: bool = False) -> np.ndarray:
        """Evaluate scalar GMI with independent samples for every SNR value."""

        rho = torch.as_tensor(rho_values, dtype=torch.float32, device=self.device).reshape(-1)
        scalar_indices, scalar_noise = self._draw_scalar_samples(len(rho))
        return self._scalar_gmi_with_samples(
            rho=rho,
            periodic=periodic,
            scalar_indices=scalar_indices,
            scalar_noise=scalar_noise,
        )

    @torch.no_grad()
    def scalar_gmi_comparison(
        self,
        reference_rho: np.ndarray,
        candidate_rho: np.ndarray,
        reference_periodic: bool = False,
        candidate_periodic: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate two scalar modes using common samples stream by stream."""

        reference = torch.as_tensor(
            reference_rho,
            dtype=torch.float32,
            device=self.device,
        ).reshape(-1)
        candidate = torch.as_tensor(
            candidate_rho,
            dtype=torch.float32,
            device=self.device,
        ).reshape(-1)
        if reference.shape != candidate.shape:
            raise ValueError("reference_rho and candidate_rho must have equal shapes.")
        scalar_indices, scalar_noise = self._draw_scalar_samples(len(reference))
        reference_rates = self._scalar_gmi_with_samples(
            rho=reference,
            periodic=reference_periodic,
            scalar_indices=scalar_indices,
            scalar_noise=scalar_noise,
        )
        candidate_rates = self._scalar_gmi_with_samples(
            rho=candidate,
            periodic=candidate_periodic,
            scalar_indices=scalar_indices,
            scalar_noise=scalar_noise,
        )
        return reference_rates, candidate_rates

    def _draw_scalar_samples(
        self,
        num_items: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        indices = torch.randint(
            low=0,
            high=self.constellation_size,
            size=(num_items, self.num_samples),
            generator=self.generator,
            device=self.device,
        )
        noise_real = torch.randn(
            (num_items, self.num_samples),
            generator=self.generator,
            device=self.device,
        )
        noise_imag = torch.randn(
            (num_items, self.num_samples),
            generator=self.generator,
            device=self.device,
        )
        return indices, torch.complex(noise_real, noise_imag) / np.sqrt(2.0)

    def _scalar_gmi_with_samples(
        self,
        rho: torch.Tensor,
        periodic: bool,
        scalar_indices: torch.Tensor,
        scalar_noise: torch.Tensor,
    ) -> np.ndarray:
        rho = torch.clamp(rho, min=0.0)
        safe_rho = torch.clamp(rho, min=1e-10)
        sqrt_rho = torch.sqrt(safe_rho)
        transmitted = self.symbols[scalar_indices]
        transmitted_bits = self.bits[scalar_indices]

        if periodic:
            equalized = transmitted + scalar_noise / sqrt_rho[:, None]
            equalized = self._centered_modulo(equalized)
            received = sqrt_rho[:, None] * equalized
            candidates = sqrt_rho[:, None] * self.replica_symbols.unsqueeze(0)
            candidate_bits = self.replica_bits
        else:
            received = sqrt_rho[:, None] * transmitted + scalar_noise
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
            loss += functional.softplus(-signed_llr).mean(dim=1) / log_two
        rates = torch.clamp(
            self.bits_per_symbol - loss,
            min=0.0,
            max=float(self.bits_per_symbol),
        )
        rates = torch.where(rho <= 1e-10, torch.zeros_like(rates), rates)
        return rates.cpu().numpy().astype(float)

    def _centered_modulo(self, values: torch.Tensor) -> torch.Tensor:
        period = self.modulo_period
        real = values.real - torch.floor((values.real + period / 2.0) / period) * period
        imag = values.imag - torch.floor((values.imag + period / 2.0) / period) * period
        return torch.complex(real, imag)
