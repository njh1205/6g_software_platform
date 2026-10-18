from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from scipy.linalg import null_space, svd

try:
    from ..bicm_metrics import (
        SampleBatch,
        estimate_bicm_gmi_parallel_from_received,
        estimate_bicm_gmi_thp_from_received,
        estimate_bit_error_rate_parallel_from_received,
        estimate_bit_error_rate_thp_from_received,
        get_constellation,
    )
    from ..thp_precoding import (
        centered_modulo_complex,
        qam_axis_order_and_spacing,
        rq_decompose,
        thp_precoder_from_b1,
    )
except ImportError:
    from bicm_metrics import (
        SampleBatch,
        estimate_bicm_gmi_parallel_from_received,
        estimate_bicm_gmi_thp_from_received,
        estimate_bit_error_rate_parallel_from_received,
        estimate_bit_error_rate_thp_from_received,
        get_constellation,
    )
    from thp_precoding import (
        centered_modulo_complex,
        qam_axis_order_and_spacing,
        rq_decompose,
        thp_precoder_from_b1,
    )


@dataclass(frozen=True)
class JointMuThpDesign:
    """A jointly triangularized multi-user THP design."""

    user_order: tuple[int, ...]
    combiners: tuple[np.ndarray, ...]
    precoder: np.ndarray
    effective_channel: np.ndarray
    power_loading: np.ndarray
    regularization_alpha: float
    proxy_gmi: float


@dataclass(frozen=True)
class EvaluationResult:
    sum_rate: float
    sum_rate_std: float
    bit_error_rate: float
    user_rates: np.ndarray
    user_bit_error_rates: np.ndarray


class ScalarGmiEstimator:
    """Deterministic vectorized scalar BICM-GMI estimator for design scoring."""

    def __init__(
        self,
        bits_per_symbol: int,
        labeling: str = "gray_standard",
        num_samples: int = 128,
        seed: int = 0,
    ) -> None:
        if num_samples <= 0:
            raise ValueError("num_samples must be positive.")
        self.bits_per_symbol = int(bits_per_symbol)
        self.symbols, self.bits = get_constellation(
            self.bits_per_symbol,
            labeling=labeling,
        )
        rng = np.random.default_rng(seed)
        self.symbol_indices = rng.integers(
            0,
            len(self.symbols),
            size=int(num_samples),
            dtype=int,
        )
        self.noise = (
            rng.standard_normal(int(num_samples))
            + 1j * rng.standard_normal(int(num_samples))
        ) / np.sqrt(2.0)

    def estimate(self, rho_values: Iterable[float]) -> np.ndarray:
        """Estimate scalar GMI for one or more non-negative output SNRs."""

        rho_array = np.atleast_1d(np.asarray(list(rho_values), dtype=float))
        result = np.zeros(rho_array.size, dtype=float)
        transmitted = self.symbols[self.symbol_indices]
        transmitted_bits = self.bits[self.symbol_indices]
        log_two = np.log(2.0)

        for rho_idx, rho in enumerate(np.maximum(rho_array, 0.0)):
            received = np.sqrt(rho) * transmitted + self.noise
            distances = np.abs(
                received[:, None] - np.sqrt(rho) * self.symbols[None, :]
            ) ** 2
            loss = 0.0
            negative_distances = -distances
            for bit_idx in range(self.bits_per_symbol):
                mask_one = self.bits[:, bit_idx] == 1
                mask_zero = ~mask_one
                log_one = np.logaddexp.reduce(
                    negative_distances[:, mask_one],
                    axis=1,
                )
                log_zero = np.logaddexp.reduce(
                    negative_distances[:, mask_zero],
                    axis=1,
                )
                llr = log_one - log_zero
                signed_llr = (2 * transmitted_bits[:, bit_idx] - 1) * llr
                loss += float(
                    np.mean(np.logaddexp(0.0, -signed_llr)) / log_two
                )
            result[rho_idx] = np.clip(
                self.bits_per_symbol - loss,
                0.0,
                float(self.bits_per_symbol),
            )
        return result

    def sum_rate(self, rho_values: Iterable[float]) -> float:
        return float(np.sum(self.estimate(rho_values)))


def _normalize_precoder(precoder: np.ndarray, total_power: float) -> np.ndarray:
    precoder = np.asarray(precoder, dtype=complex)
    power = float(np.linalg.norm(precoder, "fro") ** 2)
    if power <= 1e-12:
        raise ValueError("Cannot normalize a zero precoder.")
    return precoder * np.sqrt(float(total_power) / power)


def _build_effective_user_blocks(
    user_channels: np.ndarray,
    combiners: Sequence[np.ndarray],
) -> list[np.ndarray]:
    return [
        np.asarray(combiners[user_idx], dtype=complex).conj().T
        @ np.asarray(user_channels[user_idx], dtype=complex)
        for user_idx in range(len(user_channels))
    ]


def _stack_user_blocks(
    user_blocks: Sequence[np.ndarray],
    user_order: Sequence[int],
) -> np.ndarray:
    return np.vstack([user_blocks[user_idx] for user_idx in user_order])


def _initial_combiners(
    user_channels: np.ndarray,
    num_streams_per_user: int,
) -> tuple[np.ndarray, ...]:
    combiners = []
    for channel in np.asarray(user_channels, dtype=complex):
        left_vectors, _, _ = svd(channel, full_matrices=False)
        if left_vectors.shape[1] < num_streams_per_user:
            raise ValueError("num_streams_per_user exceeds the receive rank.")
        combiners.append(left_vectors[:, :num_streams_per_user])
    return tuple(combiners)


def _update_combiners(
    user_channels: np.ndarray,
    precoder: np.ndarray,
    user_order: Sequence[int],
    num_streams_per_user: int,
) -> tuple[np.ndarray, ...]:
    positions = {
        user_idx: slice(
            order_idx * num_streams_per_user,
            (order_idx + 1) * num_streams_per_user,
        )
        for order_idx, user_idx in enumerate(user_order)
    }
    combiners = []
    for user_idx, channel in enumerate(np.asarray(user_channels, dtype=complex)):
        desired = channel @ precoder[:, positions[user_idx]]
        left_vectors, _, _ = svd(desired, full_matrices=False)
        combiners.append(left_vectors[:, :num_streams_per_user])
    return tuple(combiners)


def build_triangular_precoder(
    effective_channel: np.ndarray,
    regularization_alpha: float,
    total_power: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a regularized precoder whose effective channel is upper triangular.

    For alpha=0, this is the semi-unitary RQ/THP precoder. For alpha>0,
    a regularized right inverse is first formed and then triangularized by a
    small RQ rotation. The latter keeps the receiver-side THP recursion exact.
    """

    effective_channel = np.asarray(effective_channel, dtype=complex)
    if effective_channel.ndim != 2:
        raise ValueError("effective_channel must be a 2-D matrix.")
    num_streams, num_tx_antennas = effective_channel.shape
    if num_streams > num_tx_antennas:
        raise ValueError(
            "Joint THP requires total streams <= transmit antennas, got "
            f"{num_streams} > {num_tx_antennas}."
        )

    if regularization_alpha <= 0.0:
        _, q_factor = rq_decompose(effective_channel)
        precoder = q_factor.conj().T
    else:
        gram = effective_channel @ effective_channel.conj().T
        loaded = gram + float(regularization_alpha) * np.eye(
            num_streams,
            dtype=complex,
        )
        right_inverse = effective_channel.conj().T @ np.linalg.solve(
            loaded,
            np.eye(num_streams, dtype=complex),
        )
        provisional_channel = effective_channel @ right_inverse
        _, q_small = rq_decompose(provisional_channel)
        precoder = right_inverse @ q_small.conj().T

    precoder = _normalize_precoder(precoder, total_power=total_power)
    triangular_channel = effective_channel @ precoder
    lower_energy = float(np.linalg.norm(np.tril(triangular_channel, -1)) ** 2)
    scale = max(float(np.linalg.norm(triangular_channel, "fro") ** 2), 1.0)
    if lower_energy > 1e-8 * scale:
        raise RuntimeError(
            "Triangularization residual is too large: "
            f"lower_energy={lower_energy:g}, scale={scale:g}."
        )
    return precoder, np.triu(triangular_channel)


def _design_ordered_candidate(
    user_blocks: Sequence[np.ndarray],
    user_order: Sequence[int],
    regularization_alpha: float,
    total_power: float,
) -> tuple[np.ndarray, np.ndarray]:
    effective_channel = _stack_user_blocks(user_blocks, user_order)
    return build_triangular_precoder(
        effective_channel=effective_channel,
        regularization_alpha=regularization_alpha,
        total_power=total_power,
    )


def greedy_user_order(
    user_blocks: Sequence[np.ndarray],
    regularization_alpha: float,
    snr_per_stream: float,
    total_power: float,
    estimator: ScalarGmiEstimator,
) -> tuple[int, ...]:
    """Select a user order using a scalar BICM-GMI proxy."""

    num_users = len(user_blocks)
    num_streams_per_user = user_blocks[0].shape[0]
    remaining = list(range(num_users))
    selected: list[int] = []

    while remaining:
        best_user = None
        best_score = -np.inf
        trial_power = total_power * len(selected + [remaining[0]]) / num_users
        for user_idx in remaining:
            trial_order = selected + [user_idx]
            trial_power = total_power * len(trial_order) / num_users
            _, triangular = _design_ordered_candidate(
                user_blocks=user_blocks,
                user_order=trial_order,
                regularization_alpha=regularization_alpha,
                total_power=trial_power,
            )
            rho = float(snr_per_stream) * np.abs(np.diag(triangular)) ** 2
            score = estimator.sum_rate(rho)
            if score > best_score + 1e-12:
                best_score = score
                best_user = user_idx
        assert best_user is not None
        selected.append(best_user)
        remaining.remove(best_user)

    del num_streams_per_user
    return tuple(selected)


def improve_adjacent_order(
    user_blocks: Sequence[np.ndarray],
    user_order: Sequence[int],
    regularization_alpha: float,
    snr_per_stream: float,
    total_power: float,
    estimator: ScalarGmiEstimator,
    max_passes: int = 1,
) -> tuple[int, ...]:
    """Run a small adjacent-swap refinement without factorial search."""

    current = list(user_order)

    def score(order: Sequence[int]) -> float:
        _, triangular = _design_ordered_candidate(
            user_blocks=user_blocks,
            user_order=order,
            regularization_alpha=regularization_alpha,
            total_power=total_power,
        )
        rho = float(snr_per_stream) * np.abs(np.diag(triangular)) ** 2
        return estimator.sum_rate(rho)

    current_score = score(current)
    for _ in range(max(0, int(max_passes))):
        improved = False
        for idx in range(len(current) - 1):
            candidate = current.copy()
            candidate[idx], candidate[idx + 1] = candidate[idx + 1], candidate[idx]
            candidate_score = score(candidate)
            if candidate_score > current_score + 1e-8:
                current = candidate
                current_score = candidate_score
                improved = True
        if not improved:
            break
    return tuple(current)


def finite_alphabet_power_loading(
    precoder: np.ndarray,
    triangular_channel: np.ndarray,
    snr_per_stream: float,
    total_power: float,
    estimator: ScalarGmiEstimator,
    num_units: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Allocate finite-alphabet power with a small discrete marginal search."""

    precoder = np.asarray(precoder, dtype=complex)
    triangular_channel = np.asarray(triangular_channel, dtype=complex)
    num_streams = triangular_channel.shape[1]
    num_units = max(int(num_units), num_streams)
    column_power = np.maximum(np.sum(np.abs(precoder) ** 2, axis=0), 1e-12)
    delta = float(total_power) / num_units
    beta = float(snr_per_stream) * np.abs(np.diag(triangular_channel)) ** 2 / column_power

    utility = np.zeros((num_streams, num_units + 1), dtype=float)
    for stream_idx in range(num_streams):
        levels = beta[stream_idx] * delta * np.arange(num_units + 1, dtype=float)
        utility[stream_idx] = np.maximum.accumulate(estimator.estimate(levels))

    counts = np.ones(num_streams, dtype=int)
    remaining_units = num_units - num_streams
    for _ in range(remaining_units):
        available = counts < num_units
        marginal = np.full(num_streams, -np.inf, dtype=float)
        marginal[available] = utility[
            np.arange(num_streams)[available],
            counts[available] + 1,
        ] - utility[
            np.arange(num_streams)[available],
            counts[available],
        ]
        counts[int(np.argmax(marginal))] += 1

    allocated_power = counts.astype(float) * delta
    column_scale = np.sqrt(allocated_power / column_power)
    loaded_precoder = precoder * column_scale[None, :]
    loaded_channel = triangular_channel * column_scale[None, :]
    return loaded_precoder, loaded_channel, allocated_power / column_power


def normalize_thp_average_power(
    precoder: np.ndarray,
    triangular_channel: np.ndarray,
    bits_per_symbol: int,
    labeling: str,
    total_power: float,
    num_samples: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Apply one fixed scale that accounts for THP's modulo shaping power."""

    precoder = np.asarray(precoder, dtype=complex)
    triangular_channel = np.asarray(triangular_channel, dtype=complex)
    symbols, _ = get_constellation(bits_per_symbol, labeling=labeling)
    rng = np.random.default_rng(seed)
    symbol_indices = rng.integers(
        0,
        len(symbols),
        size=(triangular_channel.shape[0], max(int(num_samples), 256)),
    )
    cod_data = symbols[symbol_indices]
    dp_cod_data = thp_precoder_from_b1(
        cod_data=cod_data,
        b1=triangular_channel / np.diag(triangular_channel)[:, None],
        modem_bits=bits_per_symbol,
    )
    transmit_samples = precoder @ dp_cod_data
    average_power = float(np.mean(np.sum(np.abs(transmit_samples) ** 2, axis=0)))
    if average_power <= 1e-12:
        raise ValueError("THP average transmit power is zero.")
    scale = float(np.sqrt(float(total_power) / average_power))
    return precoder * scale, triangular_channel * scale, scale


def design_joint_mu_thp(
    user_channels: np.ndarray,
    num_streams_per_user: int,
    snr_per_stream: float,
    bits_per_symbol: int,
    labeling: str = "gray_standard",
    regularization_multipliers: Sequence[float] = (0.0, 0.1, 1.0, 10.0),
    order_samples: int = 64,
    loading_units: int = 128,
    receiver_refinements: int = 1,
    seed: int = 0,
) -> JointMuThpDesign:
    """Design a low-complexity greedy-ordered regularized MU-THP chain."""

    user_channels = np.asarray(user_channels, dtype=complex)
    if user_channels.ndim != 3:
        raise ValueError("user_channels must have shape [users, Nr, Nt].")
    num_users, _, num_tx_antennas = user_channels.shape
    total_streams = num_users * int(num_streams_per_user)
    if total_streams > num_tx_antennas:
        raise ValueError("Joint THP requires total streams <= transmit antennas.")
    if snr_per_stream < 0.0:
        raise ValueError("snr_per_stream must be non-negative.")

    estimator = ScalarGmiEstimator(
        bits_per_symbol=bits_per_symbol,
        labeling=labeling,
        num_samples=order_samples,
        seed=seed,
    )
    combiners = _initial_combiners(user_channels, num_streams_per_user)
    best: JointMuThpDesign | None = None
    total_power = float(total_streams)
    safe_snr = max(float(snr_per_stream), 1e-12)

    for multiplier in regularization_multipliers:
        alpha = 0.0 if float(multiplier) <= 0.0 else float(multiplier) / safe_snr
        local_combiners = tuple(np.array(item, copy=True) for item in combiners)
        user_blocks = _build_effective_user_blocks(user_channels, local_combiners)
        user_order = greedy_user_order(
            user_blocks=user_blocks,
            regularization_alpha=alpha,
            snr_per_stream=snr_per_stream,
            total_power=total_power,
            estimator=estimator,
        )
        user_order = improve_adjacent_order(
            user_blocks=user_blocks,
            user_order=user_order,
            regularization_alpha=alpha,
            snr_per_stream=snr_per_stream,
            total_power=total_power,
            estimator=estimator,
        )

        precoder = None
        triangular = None
        for _ in range(max(0, int(receiver_refinements)) + 1):
            user_blocks = _build_effective_user_blocks(user_channels, local_combiners)
            precoder, triangular = _design_ordered_candidate(
                user_blocks=user_blocks,
                user_order=user_order,
                regularization_alpha=alpha,
                total_power=total_power,
            )
            if _ < int(receiver_refinements):
                local_combiners = _update_combiners(
                    user_channels=user_channels,
                    precoder=precoder,
                    user_order=user_order,
                    num_streams_per_user=num_streams_per_user,
                )

        assert precoder is not None and triangular is not None
        precoder, triangular, power_loading = finite_alphabet_power_loading(
            precoder=precoder,
            triangular_channel=triangular,
            snr_per_stream=snr_per_stream,
            total_power=total_power,
            estimator=estimator,
            num_units=loading_units,
        )
        precoder, triangular, _ = normalize_thp_average_power(
            precoder=precoder,
            triangular_channel=triangular,
            bits_per_symbol=bits_per_symbol,
            labeling=labeling,
            total_power=total_power,
            num_samples=max(order_samples, 256),
            seed=seed + 7919,
        )
        rho = float(snr_per_stream) * np.abs(np.diag(triangular)) ** 2
        candidate = JointMuThpDesign(
            user_order=tuple(user_order),
            combiners=tuple(local_combiners),
            precoder=precoder,
            effective_channel=triangular,
            power_loading=power_loading,
            regularization_alpha=float(alpha),
            proxy_gmi=estimator.sum_rate(rho),
        )
        if best is None or candidate.proxy_gmi > best.proxy_gmi:
            best = candidate

    assert best is not None
    return best


def _ordered_user_symbols(
    batches: Sequence[SampleBatch],
    symbols: np.ndarray,
    user_order: Sequence[int],
) -> np.ndarray:
    return np.concatenate(
        [symbols[batches[user_idx].symbol_indices] for user_idx in user_order],
        axis=1,
    )


def evaluate_joint_thp(
    design: JointMuThpDesign,
    sample_average: Sequence[Sequence[SampleBatch]],
    snr_per_stream: float,
    bits_per_symbol: int,
    labeling: str = "gray_standard",
) -> EvaluationResult:
    """Evaluate the exact modulo-aware BICM-GMI and BER on shared batches."""

    symbols, _ = get_constellation(bits_per_symbol, labeling=labeling)
    num_users = len(design.user_order)
    total_streams = design.effective_channel.shape[0]
    num_streams_per_user = total_streams // num_users
    diag = np.diag(design.effective_channel)
    b1 = design.effective_channel / diag[:, None]
    sqrt_snr = float(np.sqrt(max(snr_per_stream, 1e-12)))
    period = qam_axis_order_and_spacing(bits_per_symbol)[0] * qam_axis_order_and_spacing(bits_per_symbol)[1]
    user_positions = {
        user_idx: slice(
            order_idx * num_streams_per_user,
            (order_idx + 1) * num_streams_per_user,
        )
        for order_idx, user_idx in enumerate(design.user_order)
    }
    repeat_rates = []
    user_rates = np.zeros(num_users, dtype=float)
    user_bers = np.zeros(num_users, dtype=float)

    for repeat_batches in sample_average:
        ordered_symbols = _ordered_user_symbols(
            batches=repeat_batches,
            symbols=symbols,
            user_order=design.user_order,
        )
        dp_cod_data = thp_precoder_from_b1(
            cod_data=ordered_symbols.T,
            b1=b1,
            modem_bits=bits_per_symbol,
        )
        noise = np.concatenate(
            [np.asarray(repeat_batches[user_idx].noise, dtype=complex) for user_idx in design.user_order],
            axis=1,
        )
        received = noise + sqrt_snr * (dp_cod_data.T @ design.effective_channel.T)
        normalized = received.T / sqrt_snr / diag[:, None]
        normalized = centered_modulo_complex(normalized, period)

        repeat_rate = 0.0
        for user_idx in range(num_users):
            positions = user_positions[user_idx]
            received_user = normalized[positions, :].T
            symbol_indices = repeat_batches[user_idx].symbol_indices
            rate = estimate_bicm_gmi_thp_from_received(
                diagonal_channel=diag[positions],
                snr_per_stream=snr_per_stream,
                bits_per_symbol=bits_per_symbol,
                symbol_indices=symbol_indices,
                received_samples=received_user,
                labeling=labeling,
            )
            ber = estimate_bit_error_rate_thp_from_received(
                diagonal_channel=diag[positions],
                snr_per_stream=snr_per_stream,
                bits_per_symbol=bits_per_symbol,
                symbol_indices=symbol_indices,
                received_samples=received_user,
                labeling=labeling,
            )
            repeat_rate += rate
            user_rates[user_idx] += rate
            user_bers[user_idx] += ber
        repeat_rates.append(repeat_rate)

    num_repeats = max(len(sample_average), 1)
    user_rates /= num_repeats
    user_bers /= num_repeats
    return EvaluationResult(
        sum_rate=float(np.mean(repeat_rates)) if repeat_rates else 0.0,
        sum_rate_std=float(np.std(repeat_rates)) if repeat_rates else 0.0,
        bit_error_rate=float(np.mean(user_bers)),
        user_rates=user_rates,
        user_bit_error_rates=user_bers,
    )


def build_bd_svd_precoder(
    user_channels: np.ndarray,
    num_streams_per_user: int,
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    """Build a strict full-digital BD-SVD baseline."""

    user_channels = np.asarray(user_channels, dtype=complex)
    num_users, _, num_tx_antennas = user_channels.shape
    blocks = []
    combiners = []
    for user_idx in range(num_users):
        interference = np.vstack(
            [user_channels[j] for j in range(num_users) if j != user_idx]
        )
        basis = null_space(interference)
        if basis.shape[1] < num_streams_per_user:
            raise ValueError("Strict BD null-space is too small.")
        u_eff, _, vh_eff = svd(
            user_channels[user_idx] @ basis,
            full_matrices=False,
        )
        blocks.append(basis @ vh_eff.conj().T[:, :num_streams_per_user])
        combiners.append(u_eff[:, :num_streams_per_user])
    precoder = _normalize_precoder(
        np.hstack(blocks),
        total_power=num_users * num_streams_per_user,
    )
    return precoder, tuple(combiners)


def evaluate_bd_svd(
    user_channels: np.ndarray,
    precoder: np.ndarray,
    combiners: Sequence[np.ndarray],
    sample_average: Sequence[Sequence[SampleBatch]],
    snr_per_stream: float,
    num_streams_per_user: int,
    bits_per_symbol: int,
    labeling: str = "gray_standard",
) -> EvaluationResult:
    """Evaluate strict BD-SVD with the same batches used by joint THP."""

    symbols, _ = get_constellation(bits_per_symbol, labeling=labeling)
    num_users = len(combiners)
    user_blocks = [
        precoder[:, user_idx * num_streams_per_user : (user_idx + 1) * num_streams_per_user]
        for user_idx in range(num_users)
    ]
    repeat_rates = []
    user_rates = np.zeros(num_users, dtype=float)
    user_bers = np.zeros(num_users, dtype=float)

    for repeat_batches in sample_average:
        repeat_rate = 0.0
        for user_idx in range(num_users):
            effective = (
                np.asarray(combiners[user_idx], dtype=complex).conj().T
                @ user_channels[user_idx]
                @ user_blocks[user_idx]
            )
            received = (
                np.asarray(repeat_batches[user_idx].noise, dtype=complex)
                + np.sqrt(max(snr_per_stream, 1e-12))
                * (symbols[repeat_batches[user_idx].symbol_indices] @ effective.T)
            )
            rate = estimate_bicm_gmi_parallel_from_received(
                diagonal_channel=effective,
                snr_per_stream=snr_per_stream,
                bits_per_symbol=bits_per_symbol,
                symbol_indices=repeat_batches[user_idx].symbol_indices,
                received_samples=received,
                labeling=labeling,
            )
            ber = estimate_bit_error_rate_parallel_from_received(
                diagonal_channel=effective,
                snr_per_stream=snr_per_stream,
                bits_per_symbol=bits_per_symbol,
                symbol_indices=repeat_batches[user_idx].symbol_indices,
                received_samples=received,
                labeling=labeling,
            )
            repeat_rate += rate
            user_rates[user_idx] += rate
            user_bers[user_idx] += ber
        repeat_rates.append(repeat_rate)

    num_repeats = max(len(sample_average), 1)
    user_rates /= num_repeats
    user_bers /= num_repeats
    return EvaluationResult(
        sum_rate=float(np.mean(repeat_rates)) if repeat_rates else 0.0,
        sum_rate_std=float(np.std(repeat_rates)) if repeat_rates else 0.0,
        bit_error_rate=float(np.mean(user_bers)),
        user_rates=user_rates,
        user_bit_error_rates=user_bers,
    )
