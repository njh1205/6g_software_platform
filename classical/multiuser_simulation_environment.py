from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import null_space
from scipy.linalg import svd

from analog_precoder import AnalogPrecoder
from bicm_metrics import (
    estimate_bicm_gmi_parallel_from_received,
    estimate_bicm_gmi_sic_from_received,
    estimate_bicm_gmi_thp_from_received,
    estimate_bit_error_rate_parallel_from_received,
    estimate_bit_error_rate_sic_from_received,
    estimate_bit_error_rate_thp_from_received,
    estimate_scalar_bicm_gmi,
    get_constellation,
)
from channel_model import ChannelModel
from digital_precoder import DigitalStructuredPrecoder
from thp_precoding import centered_modulo_complex, thp_receive_equalized, thp_transmit_from_upper


@dataclass
class ReceiverAverageEvaluation:
    sum_rate: float
    sum_rate_std: float
    bit_error_rate: float
    user_rates: np.ndarray
    user_bit_error_rates: np.ndarray
    user_rho: list[np.ndarray]
    leakage_matrix: np.ndarray
    offdiag_to_desired: float


@dataclass(frozen=True)
class StructuredChainDiagnostics:
    """Numerical diagnostics for one structured transmit/receive chain."""

    physical_power: float
    target_power: float
    relative_power_error: float
    triangular_residual: np.ndarray
    diagonal_coefficient_of_variation: np.ndarray
    diagonal_min_gain: np.ndarray
    diagonal_geometric_mean: np.ndarray


@dataclass(frozen=True)
class StructuredChain:
    f_bb: np.ndarray
    effective_channels: list[np.ndarray]
    bd_digital_bases: list[np.ndarray]
    f_blocks: list[np.ndarray]
    whitened_f_blocks: list[np.ndarray]
    power_whitenings: list["PhysicalPowerWhitening"]
    q_chains: list[np.ndarray]
    r_chains: list[np.ndarray]
    f_rf_blocks: list[np.ndarray]
    diagnostics: StructuredChainDiagnostics | None = None


@dataclass(frozen=True)
class PhysicalPowerWhitening:
    """Hermitian factors for the RF-BD physical-power metric.

    ``c_matrix`` is the exact Hermitianized Gram matrix
    ``N_k^H F_RF^H F_RF N_k``.  Matrix square roots use
    ``regularized_c_matrix``, whose eigenvalues are floored at
    ``max(1e-12, 1e-10 * lambda_max(C_k))`` by default.
    """

    c_matrix: np.ndarray
    regularized_c_matrix: np.ndarray
    sqrt: np.ndarray
    inverse_sqrt: np.ndarray
    eigenvalues: np.ndarray
    regularized_eigenvalues: np.ndarray
    eigenvalue_floor: float


class MultiUserSimulationEnvironment:
    """
    Exact-rate multi-user utilities under the current per-user-RF hybrid-precoding model.

    This class intentionally contains only:
    - channel generation
    - user-wise digital-BD helper
    - strict BD + THP/UCD receiver evaluation
    - structured SVD/GMD/UCD construction helpers

    Any optimizer built on top of this class should optimize the same exact
    multi-user bit-wise rate returned by the current receiver path.
    """

    def __init__(
        self,
        num_users: int,
        num_tx_antennas: int,
        num_rx_antennas: int,
        num_rf_chains: int,
        num_streams_per_user: int,
        channel_type: str = "cdl-a",
        digital_power_constraint: float | None = None,
        ucd_waterfill: bool = False,
        ucd_min_power_loading: float = 0.0,
    ):
        """????????????"""
        self.num_users = num_users
        self.num_tx_antennas = num_tx_antennas
        self.num_rx_antennas = num_rx_antennas
        self.num_rf_chains = num_rf_chains
        self.num_streams_per_user = num_streams_per_user
        self.total_streams = num_users * num_streams_per_user
        # The primary architecture is a shared RF matrix: BD and the digital
        # blocks may use all RF chains jointly.  Divisibility by K is therefore
        # not a feasibility condition.  ``user_rf_slice`` below is only a
        # balanced diagnostic partition for optional block-supported baselines.
        self.rf_chains_per_user = self.num_rf_chains // self.num_users

        if self.total_streams > num_rf_chains:
            raise ValueError(
                "Total user streams exceed available RF chains: "
                f"{self.total_streams} > {num_rf_chains}"
            )
        if digital_power_constraint is None:
            self.digital_power_constraint = float(self.total_streams)
        else:
            self.digital_power_constraint = float(digital_power_constraint)
            if self.digital_power_constraint <= 0.0:
                raise ValueError(
                    "digital_power_constraint must be positive, got "
                    f"{digital_power_constraint}."
                )

        self.channel_model = ChannelModel(
            num_tx_antennas=num_tx_antennas,
            num_rx_antennas=num_rx_antennas,
            channel_type=channel_type,
        )
        self.analog_precoder = AnalogPrecoder(num_tx_antennas, num_rf_chains)
        self.digital_precoder = DigitalStructuredPrecoder(
            num_rf_chains,
            num_streams_per_user,
            ucd_waterfill=ucd_waterfill,
            ucd_min_power_loading=ucd_min_power_loading,
        )

    def generate_user_channels(self) -> np.ndarray:
        """?????user channels?"""
        return np.stack([self.channel_model.generate_channel() for _ in range(self.num_users)], axis=0)

    def build_analog_precoder(self, user_channels: np.ndarray) -> np.ndarray:
        """?????analog precoder?"""
        return self.analog_precoder.build_precoder(
            user_channels=user_channels,
            num_streams_per_user=self.num_streams_per_user,
        )

    def build_effective_channels(self, user_channels: np.ndarray, f_rf: np.ndarray) -> list[np.ndarray]:
        """?????effective channels?"""
        return [user_channels[user_idx] @ f_rf for user_idx in range(self.num_users)]

    def split_rf_blocks(self, f_rf: np.ndarray) -> list[np.ndarray]:
        """Split the dedicated RF precoder into user-specific RF blocks."""
        f_rf = np.asarray(f_rf, dtype=complex)
        return [f_rf[:, self.user_rf_slice(user_idx)] for user_idx in range(self.num_users)]

    def user_rf_slice(self, user_index: int) -> slice:
        """Return a balanced diagnostic RF partition for optional baselines.

        Shared-RF BD does not use this partition.  When a block-supported
        baseline requests it and Nrf is not divisible by K, the first
        ``Nrf % K`` blocks receive one extra column.
        """
        user_index = int(user_index)
        if user_index < 0 or user_index >= self.num_users:
            raise IndexError(f"user_index out of range: {user_index}")
        remainder = self.num_rf_chains % self.num_users
        start = user_index * self.rf_chains_per_user + min(user_index, remainder)
        width = self.rf_chains_per_user + int(user_index < remainder)
        return slice(int(start), int(start + width))

    def build_bd_digital_basis(self, effective_channels: list[np.ndarray], user_index: int) -> np.ndarray:
        """Build the BD digital basis N_k used in F_BB = [N_1 F_1, ..., N_K F_K]."""
        if self.num_users == 1:
            return np.eye(self.num_rf_chains, dtype=complex)

        interference_stack = np.vstack(
            [effective_channels[idx] for idx in range(self.num_users) if idx != user_index]
        )
        basis = null_space(interference_stack)
        if basis.shape[1] < self.num_streams_per_user:
            raise ValueError(
                "Digital-BD null-space is too small for the requested per-user streams. "
                f"User {user_index}: nullity={basis.shape[1]}, "
                f"required={self.num_streams_per_user}. "
                "Try fewer users/streams or more RF chains."
            )
        return basis

    def build_physical_power_whitening(
        self,
        f_rf: np.ndarray,
        bd_basis: np.ndarray,
        relative_eigenvalue_floor: float = 1e-10,
        absolute_eigenvalue_floor: float = 1e-12,
    ) -> PhysicalPowerWhitening:
        """Build robust ``C_k^(+/-1/2)`` factors for an RF-BD basis.

        The eigenvalue floor only protects the inverse square root against a
        rank-deficient or numerically indefinite RF metric.  In the normal
        full-column-rank case it is inactive, so mapping a semi-unitary
        whitened block through ``inverse_sqrt`` gives its exact physical power.
        """

        f_rf = np.asarray(f_rf, dtype=complex)
        bd_basis = np.asarray(bd_basis, dtype=complex)
        if f_rf.ndim != 2 or bd_basis.ndim != 2:
            raise ValueError("f_rf and bd_basis must both be matrices.")
        if f_rf.shape[1] != bd_basis.shape[0]:
            raise ValueError(
                "RF/BD dimension mismatch: "
                f"f_rf has {f_rf.shape[1]} columns but bd_basis has "
                f"{bd_basis.shape[0]} rows."
            )
        if relative_eigenvalue_floor < 0.0 or absolute_eigenvalue_floor <= 0.0:
            raise ValueError(
                "Physical-power eigenvalue floors require relative >= 0 and absolute > 0."
            )

        rf_bd_basis = f_rf @ bd_basis
        c_matrix = rf_bd_basis.conj().T @ rf_bd_basis
        c_matrix = 0.5 * (c_matrix + c_matrix.conj().T)
        eigenvalues, eigenvectors = np.linalg.eigh(c_matrix)
        lambda_max = max(float(np.max(eigenvalues)), 0.0)
        eigenvalue_floor = max(
            float(absolute_eigenvalue_floor),
            float(relative_eigenvalue_floor) * lambda_max,
        )
        regularized_eigenvalues = np.maximum(
            np.asarray(eigenvalues, dtype=float),
            eigenvalue_floor,
        )

        regularized_c_matrix = (
            eigenvectors * regularized_eigenvalues[None, :]
        ) @ eigenvectors.conj().T
        sqrt = (
            eigenvectors * np.sqrt(regularized_eigenvalues)[None, :]
        ) @ eigenvectors.conj().T
        inverse_sqrt = (
            eigenvectors * (1.0 / np.sqrt(regularized_eigenvalues))[None, :]
        ) @ eigenvectors.conj().T
        regularized_c_matrix = 0.5 * (
            regularized_c_matrix + regularized_c_matrix.conj().T
        )
        sqrt = 0.5 * (sqrt + sqrt.conj().T)
        inverse_sqrt = 0.5 * (inverse_sqrt + inverse_sqrt.conj().T)
        return PhysicalPowerWhitening(
            c_matrix=np.asarray(c_matrix, dtype=complex),
            regularized_c_matrix=np.asarray(regularized_c_matrix, dtype=complex),
            sqrt=np.asarray(sqrt, dtype=complex),
            inverse_sqrt=np.asarray(inverse_sqrt, dtype=complex),
            eigenvalues=np.asarray(eigenvalues, dtype=float),
            regularized_eigenvalues=np.asarray(regularized_eigenvalues, dtype=float),
            eigenvalue_floor=float(eigenvalue_floor),
        )

    def build_power_whitened_bd_channel(
        self,
        effective_channels: list[np.ndarray],
        f_rf: np.ndarray,
        user_index: int,
        bd_basis: np.ndarray | None = None,
    ) -> tuple[np.ndarray, PhysicalPowerWhitening, np.ndarray]:
        """Return ``N_k``, its power metric, and ``Gbar_k = H_k F_RF N_k C_k^-1/2``."""

        if bd_basis is None:
            bd_basis = self.build_bd_digital_basis(effective_channels, user_index)
        else:
            bd_basis = np.asarray(bd_basis, dtype=complex)
        whitening = self.build_physical_power_whitening(f_rf=f_rf, bd_basis=bd_basis)
        reduced_channel = np.asarray(effective_channels[user_index], dtype=complex) @ bd_basis
        whitened_channel = reduced_channel @ whitening.inverse_sqrt
        return bd_basis, whitening, np.asarray(whitened_channel, dtype=complex)

    def qr_factors_with_positive_diagonal(self, channel_block: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """?? qr factors with positive diagonal ???"""
        q_factor, r_factor = np.linalg.qr(channel_block, mode="reduced")
        q_factor = q_factor[:, : self.num_streams_per_user]
        r_factor = r_factor[: self.num_streams_per_user, : self.num_streams_per_user]
        diagonal = np.diag(r_factor)
        phase = np.exp(-1j * np.angle(diagonal))
        phase_matrix = np.diag(phase)
        q_aligned = q_factor @ phase_matrix.conj().T
        r_aligned = phase_matrix @ r_factor
        return q_aligned, r_aligned

    def normalize_digital_precoder(self, f_rf: np.ndarray, f_bb: np.ndarray) -> np.ndarray:
        """??????digital precoder?"""
        full_precoder = f_rf @ f_bb
        power = float(np.linalg.norm(full_precoder, "fro") ** 2)
        if power <= 1e-12:
            return f_bb
        return f_bb * np.sqrt(self.digital_power_constraint / power)

    def build_rzf_digital_precoder(
        self,
        user_channels: np.ndarray,
        f_rf: np.ndarray,
        snr_per_stream: float,
    ) -> np.ndarray:
        """Build a reduced-digital RZF-BF baseline on the shared-RF channel.

        The baseline keeps the same RF front end and total transmit-power
        normalization as the structured SVD/GMD/UCD branches.  When fewer
        streams than receive antennas are requested, each user's dominant
        left-singular subspace supplies the ``d`` reduced receive dimensions.
        """

        if self.num_streams_per_user > self.num_rx_antennas:
            raise ValueError(
                "The reduced-digital RZF baseline requires d <= N_r; got "
                f"d={self.num_streams_per_user}, N_r={self.num_rx_antennas}."
            )

        effective_channels = self.build_effective_channels(user_channels, f_rf)
        if self.num_streams_per_user == self.num_rx_antennas:
            reduced_channels = effective_channels
        else:
            reduced_channels = []
            for channel in effective_channels:
                left_basis, _, _ = np.linalg.svd(channel, full_matrices=False)
                receive_subspace = left_basis[:, : self.num_streams_per_user]
                reduced_channels.append(receive_subspace.conj().T @ channel)
        stacked_channel = np.vstack(reduced_channels)
        regularization = 1.0 / max(float(snr_per_stream), 1e-12)
        gram = stacked_channel @ stacked_channel.conj().T
        identity = np.eye(gram.shape[0], dtype=complex)
        f_bb = stacked_channel.conj().T @ np.linalg.solve(
            gram + regularization * identity,
            identity,
        )
        return self.normalize_digital_precoder(f_rf=f_rf, f_bb=f_bb)

    def _qam_hard_decision(self, samples: np.ndarray, bits_per_symbol: int) -> np.ndarray:
        """Slice complex samples to the nearest normalized square-QAM constellation points."""

        symbols, bits = get_constellation(bits_per_symbol)
        sample_array = np.asarray(samples, dtype=complex).reshape(-1)
        distances = np.abs(sample_array[:, None] - symbols[None, :]) ** 2
        hard_indices = np.argmin(distances, axis=1)
        return symbols[hard_indices].reshape(np.shape(samples))

    def qam_modulo_period(self, bits_per_symbol: int) -> float:
        """Return the square-QAM THP modulo period for the normalized constellation."""

        m_axis = int(np.sqrt(2**bits_per_symbol))
        return float(m_axis * 2.0 / np.sqrt((2.0 / 3.0) * (2**bits_per_symbol - 1)))

    def _estimate_scalar_symbol_error_rate(
        self,
        channel_gain: complex,
        snr_per_stream: float,
        bits_per_symbol: int,
        num_samples: int = 256,
        seed: int | None = None,
    ) -> float:
        symbols, _ = get_constellation(bits_per_symbol)
        rng = np.random.default_rng(seed)
        sqrt_snr = float(np.sqrt(snr_per_stream))
        errors = 0
        for _ in range(num_samples):
            index = int(rng.integers(0, len(symbols)))
            transmitted_symbol = symbols[index]
            noise = (rng.standard_normal() + 1j * rng.standard_normal()) / np.sqrt(2.0)
            received = sqrt_snr * channel_gain * transmitted_symbol + noise
            distances = np.abs(received - sqrt_snr * channel_gain * symbols) ** 2
            hard_index = int(np.argmin(distances))
            if hard_index != index:
                errors += 1
        return float(errors / max(num_samples, 1))

    def build_structured_digital_chain(
        self,
        user_channels: np.ndarray,
        f_rf: np.ndarray,
        snr_per_stream: float,
        strategy: str,
    ) -> StructuredChain:
        """Build the user-wise digital blocks in the paper form F_BB = [N_1 F_1, ..., N_K F_K]."""

        strategy = strategy.lower()
        if strategy not in {"svd", "gmd", "ucd"}:
            raise ValueError(f"Unsupported strategy: {strategy}")

        user_channels = np.asarray(user_channels, dtype=complex)
        f_rf_blocks = self.split_rf_blocks(f_rf)
        effective_channels = self.build_effective_channels(user_channels, f_rf)
        bd_digital_bases = []
        user_blocks = []
        f_blocks = []
        whitened_f_blocks = []
        power_whitenings = []
        r_chains = []
        q_chains = []

        for user_idx in range(self.num_users):
            n_k = self.build_bd_digital_basis(effective_channels, user_idx)
            n_k, whitening, whitened_channel = self.build_power_whitened_bd_channel(
                effective_channels=effective_channels,
                f_rf=f_rf,
                user_index=user_idx,
                bd_basis=n_k,
            )
            u_eff, singular_values, vh_eff = svd(whitened_channel, full_matrices=False)
            singular_values = singular_values[: self.num_streams_per_user]
            u_eff = u_eff[:, : self.num_streams_per_user]
            v_eff = vh_eff.conj().T[:, : self.num_streams_per_user]

            if strategy == "svd":
                f_k_whitened = v_eff
                q_local = u_eff
                r_local = np.diag(singular_values)
            elif strategy == "gmd":
                gmd_block = self.digital_precoder.design_gmd_transceiver_from_svd(
                    u_eff=u_eff,
                    v_eff=v_eff,
                    singular_values=singular_values,
                )
                f_k_whitened = gmd_block.p_gmd
                q_local = gmd_block.q_gmd
                r_local = gmd_block.r_gmd
            else:
                ucd_block = self.digital_precoder.design_ucd_transceiver_from_svd(
                    u_eff=u_eff,
                    v_eff=v_eff,
                    singular_values=singular_values,
                    snr_per_stream=snr_per_stream,
                    # snr_per_stream is already the stream-level rho; MMSE-UCD uses alpha=1/rho.
                    alpha_override=1.0 / max(float(snr_per_stream), 1e-12),
                )
                f_k_whitened = ucd_block.p_ucd
                q_local = ucd_block.w_ucd
                r_local = ucd_block.r_aug_ucd

            f_k_local = whitening.inverse_sqrt @ f_k_whitened
            user_blocks.append(n_k @ f_k_local)
            f_blocks.append(np.asarray(f_k_local, dtype=complex))
            whitened_f_blocks.append(np.asarray(f_k_whitened, dtype=complex))
            power_whitenings.append(whitening)
            bd_digital_bases.append(n_k)
            r_chains.append(np.asarray(r_local, dtype=complex))
            q_chains.append(np.asarray(q_local, dtype=complex))

        f_bb = np.hstack(user_blocks)
        full_precoder = f_rf @ f_bb
        power = float(np.linalg.norm(full_precoder, "fro") ** 2)
        if power > 1e-12:
            correction_scale = np.sqrt(self.digital_power_constraint / power)
            f_bb = f_bb * correction_scale
            r_chains = [correction_scale * r_local for r_local in r_chains]
        physical_power = float(np.linalg.norm(f_rf @ f_bb, "fro") ** 2)
        triangular_residual = []
        diagonal_cv = []
        diagonal_min = []
        diagonal_geomean = []
        final_blocks = self.split_user_blocks(f_bb)
        for user_idx in range(self.num_users):
            b_data = (
                np.asarray(q_chains[user_idx], dtype=complex).conj().T
                @ effective_channels[user_idx]
                @ final_blocks[user_idx]
            )
            b_norm = max(float(np.linalg.norm(b_data, "fro")), 1e-12)
            triangular_residual.append(
                float(np.linalg.norm(np.tril(b_data, -1), "fro") / b_norm)
            )
            diagonal = np.abs(np.diag(b_data))
            diagonal_mean = max(float(np.mean(diagonal)), 1e-12)
            diagonal_cv.append(float(np.std(diagonal) / diagonal_mean))
            diagonal_min.append(float(np.min(diagonal)))
            diagonal_geomean.append(
                float(np.exp(np.mean(np.log(np.maximum(diagonal, 1e-12)))))
            )
        diagnostics = StructuredChainDiagnostics(
            physical_power=physical_power,
            target_power=float(self.digital_power_constraint),
            relative_power_error=(
                physical_power - float(self.digital_power_constraint)
            ) / max(float(self.digital_power_constraint), 1e-12),
            triangular_residual=np.asarray(triangular_residual, dtype=float),
            diagonal_coefficient_of_variation=np.asarray(diagonal_cv, dtype=float),
            diagonal_min_gain=np.asarray(diagonal_min, dtype=float),
            diagonal_geometric_mean=np.asarray(diagonal_geomean, dtype=float),
        )
        return StructuredChain(
            f_bb=f_bb,
            effective_channels=effective_channels,
            bd_digital_bases=bd_digital_bases,
            f_blocks=f_blocks,
            whitened_f_blocks=whitened_f_blocks,
            power_whitenings=power_whitenings,
            q_chains=q_chains,
            r_chains=r_chains,
            f_rf_blocks=f_rf_blocks,
            diagnostics=diagnostics,
        )

    def split_user_blocks(self, f_bb: np.ndarray) -> list[np.ndarray]:
        """?????user blocks?"""
        user_blocks = []
        start_col = 0
        for _ in range(self.num_users):
            end_col = start_col + self.num_streams_per_user
            user_blocks.append(f_bb[:, start_col:end_col])
            start_col = end_col
        return user_blocks

    def evaluate_precoder_gaussian_logdet_sum_rate(
        self,
        user_channels: np.ndarray,
        f_rf: np.ndarray,
        f_bb: np.ndarray,
        snr_per_stream: float,
    ) -> float:
        """Evaluate a same-structure Gaussian log-det sum-rate on the final hybrid+BD precoder.

        This uses the actual hybrid precoder blocks F_k = F_RF @ F_BB,k and computes
        per-user Gaussian achievable rates with interference treated as colored noise.
        """

        user_channels = np.asarray(user_channels, dtype=complex)
        f_rf = np.asarray(f_rf, dtype=complex)
        f_bb = np.asarray(f_bb, dtype=complex)
        user_blocks = self.split_user_blocks(f_bb)
        full_user_blocks = [f_rf @ block for block in user_blocks]

        total_rate = 0.0
        for rx_user in range(self.num_users):
            h_k = user_channels[rx_user]
            desired_precoder = full_user_blocks[rx_user]
            desired_covariance = (
                float(snr_per_stream)
                * h_k
                @ desired_precoder
                @ desired_precoder.conj().T
                @ h_k.conj().T
            )

            interference_covariance = np.eye(self.num_rx_antennas, dtype=complex)
            for tx_user in range(self.num_users):
                if tx_user == rx_user:
                    continue
                interference_precoder = full_user_blocks[tx_user]
                interference_covariance += (
                    float(snr_per_stream)
                    * h_k
                    @ interference_precoder
                    @ interference_precoder.conj().T
                    @ h_k.conj().T
                )

            total_covariance = interference_covariance + desired_covariance
            sign_total, logdet_total = np.linalg.slogdet(total_covariance)
            sign_interference, logdet_interference = np.linalg.slogdet(interference_covariance)
            if sign_total <= 0.0 or sign_interference <= 0.0:
                raise ValueError(
                    "Gaussian log-det rate encountered a non-positive covariance determinant."
                )
            total_rate += float((logdet_total - logdet_interference) / np.log(2.0))

        return total_rate

    def evaluate_precoder_current_receiver_average_fixed_chain(
        self,
        user_channels: np.ndarray,
        f_rf: np.ndarray,
        f_bb: np.ndarray,
        r_chains: list[np.ndarray],
        q_chains: list[np.ndarray],
        snr_per_stream: float,
        bits_per_symbol: int,
        sample_average,
        apply_modulo: bool = True,
        labeling: str = "gray_standard",
    ) -> ReceiverAverageEvaluation:
        """Evaluate a structured P/Q/R chain without rebuilding a new receive decomposition."""

        symbols, _ = get_constellation(bits_per_symbol, labeling=labeling)
        effective_channels = self.build_effective_channels(user_channels, f_rf)
        user_blocks = self.split_user_blocks(f_bb)

        leakage_matrix = np.zeros((self.num_users, self.num_users), dtype=float)
        g_chains: list[list[np.ndarray]] = []
        receiver_covariances: list[np.ndarray] = []
        effective_diagonals: list[np.ndarray] = []
        user_rho = []

        for rx_user in range(self.num_users):
            q_rx = np.asarray(q_chains[rx_user], dtype=complex)
            user_g_blocks = []
            for tx_user in range(self.num_users):
                leakage_block = effective_channels[rx_user] @ user_blocks[tx_user]
                leakage_matrix[rx_user, tx_user] = float(np.linalg.norm(leakage_block, "fro") ** 2)
                user_g_blocks.append(q_rx.conj().T @ leakage_block)
            g_chains.append(user_g_blocks)
            noise_covariance = q_rx.conj().T @ q_rx
            receiver_covariances.append(noise_covariance)
            noise_variance = np.maximum(np.real(np.diag(noise_covariance)), 1e-12)
            g_diag = np.diag(user_g_blocks[rx_user])
            effective_diagonals.append(g_diag / np.sqrt(noise_variance))
            design_diagonal = np.abs(g_diag) ** 2
            user_rho.append(
                np.maximum(
                    float(snr_per_stream) * design_diagonal / noise_variance,
                    1e-12,
                )
            )

        desired_power = float(np.trace(leakage_matrix))
        offdiag_power = float(np.sum(leakage_matrix) - desired_power)
        offdiag_to_desired = offdiag_power / max(desired_power, 1e-12)

        repeat_sum_rates = np.zeros(sample_average.num_repeats, dtype=float)
        user_rate_accum = np.zeros(self.num_users, dtype=float)
        user_ber_accum = np.zeros(self.num_users, dtype=float)
        sqrt_snr = float(np.sqrt(snr_per_stream))
        period = self.qam_modulo_period(bits_per_symbol)

        for repeat_idx, user_batches in enumerate(sample_average.batches):
            original_symbols = [symbols[batch.symbol_indices] for batch in user_batches]
            transmitted_symbols = []
            for user_idx in range(self.num_users):
                _, dp_cod_data, _ = thp_transmit_from_upper(
                    cod_data=original_symbols[user_idx].T,
                    upper_b=g_chains[user_idx][user_idx],
                    modem_bits=bits_per_symbol,
                )
                transmitted_symbols.append(dp_cod_data.T)

            for rx_user in range(self.num_users):
                noise_stream = np.asarray(user_batches[rx_user].noise, dtype=complex)
                noise_cov = receiver_covariances[rx_user]
                noise_cov = (noise_cov + noise_cov.conj().T) / 2.0
                chol_noise = np.linalg.cholesky(
                    noise_cov + 1e-12 * np.eye(noise_cov.shape[0], dtype=complex)
                )
                received = noise_stream @ chol_noise.T
                for tx_user in range(self.num_users):
                    received += sqrt_snr * (
                        transmitted_symbols[tx_user] @ g_chains[rx_user][tx_user].T
                    )

                y_equ = received.T / max(sqrt_snr, 1e-12)
                g_diag = np.diag(g_chains[rx_user][rx_user])
                y1 = y_equ / g_diag[:, None]
                dp_rx_data = centered_modulo_complex(y1, period) if apply_modulo else y1

                rate_value = estimate_bicm_gmi_thp_from_received(
                    diagonal_channel=effective_diagonals[rx_user],
                    snr_per_stream=snr_per_stream,
                    bits_per_symbol=bits_per_symbol,
                    symbol_indices=user_batches[rx_user].symbol_indices,
                    received_samples=dp_rx_data.T,
                    labeling=labeling,
                )
                ber_value = estimate_bit_error_rate_thp_from_received(
                    diagonal_channel=effective_diagonals[rx_user],
                    snr_per_stream=snr_per_stream,
                    bits_per_symbol=bits_per_symbol,
                    symbol_indices=user_batches[rx_user].symbol_indices,
                    received_samples=dp_rx_data.T,
                    labeling=labeling,
                )
                repeat_sum_rates[repeat_idx] += rate_value
                user_rate_accum[rx_user] += rate_value
                user_ber_accum[rx_user] += ber_value

        user_bit_error_rates = user_ber_accum / sample_average.num_repeats
        return ReceiverAverageEvaluation(
            sum_rate=float(np.mean(repeat_sum_rates)),
            sum_rate_std=float(np.std(repeat_sum_rates)),
            bit_error_rate=float(np.mean(user_bit_error_rates)),
            user_rates=user_rate_accum / sample_average.num_repeats,
            user_bit_error_rates=user_bit_error_rates,
            user_rho=user_rho,
            leakage_matrix=leakage_matrix,
            offdiag_to_desired=offdiag_to_desired,
        )

    def evaluate_precoder_designed_chain_average(
        self,
        design_user_channels: np.ndarray,
        propagation_user_channels: np.ndarray,
        f_rf: np.ndarray,
        f_bb: np.ndarray,
        q_chains: list[np.ndarray],
        snr_per_stream: float,
        bits_per_symbol: int,
        sample_average,
        receiver_mode: str,
        labeling: str = "gray_standard",
        apply_modulo: bool = True,
    ) -> ReceiverAverageEvaluation:
        """Evaluate a fixed design chain over a separate propagation channel.

        ``f_rf``, ``f_bb``, and ``q_chains`` are held fixed.  Raw-symbol or
        THP transmit operations and the receiver's assumed channel are formed
        only from ``design_user_channels``.  Samples are propagated through
        ``propagation_user_channels``, so estimation-error leakage remains in
        the received observations.  Post-combining noise is variance-scaled
        per stream; its off-diagonal covariance is simulated but not whitened.
        """

        receiver_mode = str(receiver_mode).lower()
        if receiver_mode not in {"parallel", "sic", "thp"}:
            raise ValueError(
                "receiver_mode must be one of {'parallel', 'sic', 'thp'}, "
                f"got {receiver_mode!r}."
            )
        if len(q_chains) != self.num_users:
            raise ValueError(
                f"Expected {self.num_users} receive chains, got {len(q_chains)}."
            )
        symbols, _ = get_constellation(bits_per_symbol, labeling=labeling)
        design_effective = self.build_effective_channels(design_user_channels, f_rf)
        propagation_effective = self.build_effective_channels(
            propagation_user_channels,
            f_rf,
        )
        user_blocks = self.split_user_blocks(f_bb)

        leakage_matrix = np.zeros((self.num_users, self.num_users), dtype=float)
        design_blocks: list[list[np.ndarray]] = []
        normalized_design_blocks: list[np.ndarray] = []
        normalized_propagation_blocks: list[list[np.ndarray]] = []
        normalized_noise_cholesky: list[np.ndarray] = []
        user_rho: list[np.ndarray] = []

        for rx_user in range(self.num_users):
            q_rx = np.asarray(q_chains[rx_user], dtype=complex)
            if q_rx.shape != (self.num_rx_antennas, self.num_streams_per_user):
                raise ValueError(
                    "Receive-chain shape mismatch for user "
                    f"{rx_user}: {q_rx.shape} != "
                    f"({self.num_rx_antennas}, {self.num_streams_per_user})."
                )

            design_user_blocks = []
            propagation_user_blocks = []
            for tx_user in range(self.num_users):
                design_leakage = design_effective[rx_user] @ user_blocks[tx_user]
                propagation_leakage = (
                    propagation_effective[rx_user] @ user_blocks[tx_user]
                )
                leakage_matrix[rx_user, tx_user] = float(
                    np.linalg.norm(propagation_leakage, "fro") ** 2
                )
                design_user_blocks.append(q_rx.conj().T @ design_leakage)
                propagation_user_blocks.append(q_rx.conj().T @ propagation_leakage)

            noise_covariance = q_rx.conj().T @ q_rx
            noise_covariance = (noise_covariance + noise_covariance.conj().T) / 2.0
            noise_variance = np.maximum(np.real(np.diag(noise_covariance)), 1e-12)
            noise_std = np.sqrt(noise_variance)
            noise_cholesky = np.linalg.cholesky(
                noise_covariance
                + 1e-12 * np.eye(self.num_streams_per_user, dtype=complex)
            )
            normalized_noise_cholesky.append(
                noise_cholesky / noise_std[:, None]
            )

            design_blocks.append(design_user_blocks)
            normalized_design = design_user_blocks[rx_user] / noise_std[:, None]
            normalized_design_blocks.append(normalized_design)
            normalized_propagation_blocks.append(
                [block / noise_std[:, None] for block in propagation_user_blocks]
            )
            user_rho.append(
                np.maximum(
                    float(snr_per_stream) * np.abs(np.diag(normalized_design)) ** 2,
                    1e-12,
                )
            )

        desired_power = float(np.trace(leakage_matrix))
        offdiag_power = float(np.sum(leakage_matrix) - desired_power)
        offdiag_to_desired = offdiag_power / max(desired_power, 1e-12)

        repeat_sum_rates = np.zeros(sample_average.num_repeats, dtype=float)
        user_rate_accum = np.zeros(self.num_users, dtype=float)
        user_ber_accum = np.zeros(self.num_users, dtype=float)
        sqrt_snr = float(np.sqrt(snr_per_stream))
        period = self.qam_modulo_period(bits_per_symbol)

        for repeat_idx, user_batches in enumerate(sample_average.batches):
            original_symbols = [symbols[batch.symbol_indices] for batch in user_batches]
            if receiver_mode == "thp":
                transmitted_symbols = []
                for user_idx in range(self.num_users):
                    _, precoded_symbols, _ = thp_transmit_from_upper(
                        cod_data=original_symbols[user_idx].T,
                        upper_b=design_blocks[user_idx][user_idx],
                        modem_bits=bits_per_symbol,
                    )
                    transmitted_symbols.append(precoded_symbols.T)
            else:
                transmitted_symbols = original_symbols

            for rx_user in range(self.num_users):
                noise = np.asarray(user_batches[rx_user].noise, dtype=complex)
                received = noise @ normalized_noise_cholesky[rx_user].T
                for tx_user in range(self.num_users):
                    received += sqrt_snr * (
                        transmitted_symbols[tx_user]
                        @ normalized_propagation_blocks[rx_user][tx_user].T
                    )

                assumed_channel = normalized_design_blocks[rx_user]
                symbol_indices = user_batches[rx_user].symbol_indices
                if receiver_mode == "parallel":
                    assumed_diagonal = np.diag(assumed_channel)
                    rate_value = estimate_bicm_gmi_parallel_from_received(
                        diagonal_channel=assumed_diagonal,
                        snr_per_stream=snr_per_stream,
                        bits_per_symbol=bits_per_symbol,
                        symbol_indices=symbol_indices,
                        received_samples=received,
                        labeling=labeling,
                    )
                    ber_value = estimate_bit_error_rate_parallel_from_received(
                        diagonal_channel=assumed_diagonal,
                        snr_per_stream=snr_per_stream,
                        bits_per_symbol=bits_per_symbol,
                        symbol_indices=symbol_indices,
                        received_samples=received,
                        labeling=labeling,
                    )
                elif receiver_mode == "sic":
                    rate_value = estimate_bicm_gmi_sic_from_received(
                        upper_triangular_channel=assumed_channel,
                        snr_per_stream=snr_per_stream,
                        bits_per_symbol=bits_per_symbol,
                        symbol_indices=symbol_indices,
                        received_samples=received,
                        labeling=labeling,
                    )
                    ber_value = estimate_bit_error_rate_sic_from_received(
                        upper_triangular_channel=assumed_channel,
                        snr_per_stream=snr_per_stream,
                        bits_per_symbol=bits_per_symbol,
                        symbol_indices=symbol_indices,
                        received_samples=received,
                        labeling=labeling,
                    )
                else:
                    assumed_diagonal = np.diag(assumed_channel)
                    equalized = received.T / max(sqrt_snr, 1e-12)
                    equalized = equalized / assumed_diagonal[:, None]
                    if apply_modulo:
                        equalized = centered_modulo_complex(equalized, period)
                    equalized = equalized.T
                    rate_value = estimate_bicm_gmi_thp_from_received(
                        diagonal_channel=assumed_diagonal,
                        snr_per_stream=snr_per_stream,
                        bits_per_symbol=bits_per_symbol,
                        symbol_indices=symbol_indices,
                        received_samples=equalized,
                        labeling=labeling,
                    )
                    ber_value = estimate_bit_error_rate_thp_from_received(
                        diagonal_channel=assumed_diagonal,
                        snr_per_stream=snr_per_stream,
                        bits_per_symbol=bits_per_symbol,
                        symbol_indices=symbol_indices,
                        received_samples=equalized,
                        labeling=labeling,
                    )

                repeat_sum_rates[repeat_idx] += rate_value
                user_rate_accum[rx_user] += rate_value
                user_ber_accum[rx_user] += ber_value

        user_bit_error_rates = user_ber_accum / sample_average.num_repeats
        return ReceiverAverageEvaluation(
            sum_rate=float(np.mean(repeat_sum_rates)),
            sum_rate_std=float(np.std(repeat_sum_rates)),
            bit_error_rate=float(np.mean(user_bit_error_rates)),
            user_rates=user_rate_accum / sample_average.num_repeats,
            user_bit_error_rates=user_bit_error_rates,
            user_rho=user_rho,
            leakage_matrix=leakage_matrix,
            offdiag_to_desired=offdiag_to_desired,
        )

    def evaluate_precoder_current_receiver_average_parallel(
        self,
        user_channels: np.ndarray,
        f_rf: np.ndarray,
        f_bb: np.ndarray,
        snr_per_stream: float,
        bits_per_symbol: int,
        sample_average,
        labeling: str = "gray_standard",
        q_chains: list[np.ndarray] | None = None,
    ) -> ReceiverAverageEvaluation:
        """Evaluate a diagonal/parallel chain with the supplied Monte Carlo batch.

        The previous implementation silently discarded ``sample_average`` and
        ``labeling`` and instead estimated a fresh scalar channel for every
        stream.  That made the SVD branch incomparable with the UCD branch: it
        ignored shared noise, residual multi-user leakage, and non-Gray labels.
        Rebuild the matched receive basis once, then route through the same
        design/propagation evaluator used by threshold-label generation.
        """

        effective_channels = self.build_effective_channels(user_channels, f_rf)
        user_blocks = self.split_user_blocks(f_bb)
        if q_chains is None:
            # QR preserves the transmit-stream ordering.  A left SVD alone
            # would rotate/permutate the streams unless its right factor were
            # also applied at the transmitter.
            q_chains = []
            for user_idx in range(self.num_users):
                desired_block = effective_channels[user_idx] @ user_blocks[user_idx]
                q_local, _ = self.qr_factors_with_positive_diagonal(desired_block)
                q_chains.append(np.asarray(q_local, dtype=complex))
        else:
            if len(q_chains) != self.num_users:
                raise ValueError(
                    f"Expected {self.num_users} parallel receive chains, got {len(q_chains)}."
                )
            q_chains = [np.asarray(q_chain, dtype=complex) for q_chain in q_chains]

        return self.evaluate_precoder_designed_chain_average(
            design_user_channels=user_channels,
            propagation_user_channels=user_channels,
            f_rf=f_rf,
            f_bb=f_bb,
            q_chains=q_chains,
            snr_per_stream=snr_per_stream,
            bits_per_symbol=bits_per_symbol,
            sample_average=sample_average,
            receiver_mode="parallel",
            labeling=labeling,
        )

    def evaluate_precoder_current_receiver_average(
        self,
        user_channels: np.ndarray,
        f_rf: np.ndarray,
        f_bb: np.ndarray,
        snr_per_stream: float,
        bits_per_symbol: int,
        sample_average,
        labeling: str = "gray_standard",
    ) -> ReceiverAverageEvaluation:
        """Evaluate a precoder with SIC detection on the projected upper-triangular channel."""

        symbols, _ = get_constellation(bits_per_symbol, labeling=labeling)
        effective_channels = self.build_effective_channels(user_channels, f_rf)
        user_blocks = self.split_user_blocks(f_bb)

        leakage_matrix = np.zeros((self.num_users, self.num_users), dtype=float)
        rotated_blocks: list[list[np.ndarray]] = []
        triangular_channels = []
        user_rho = []

        for rx_user in range(self.num_users):
            desired_block = effective_channels[rx_user] @ user_blocks[rx_user]
            q_factor, triangular_channel = self.qr_factors_with_positive_diagonal(desired_block)
            triangular_channels.append(triangular_channel)
            user_rho.append((np.abs(np.diag(triangular_channel)) ** 2) * float(snr_per_stream))

            rotated_user_blocks = []
            for tx_user in range(self.num_users):
                leakage_block = effective_channels[rx_user] @ user_blocks[tx_user]
                leakage_matrix[rx_user, tx_user] = float(np.linalg.norm(leakage_block, "fro") ** 2)
                rotated_user_blocks.append(q_factor.conj().T @ leakage_block)
            rotated_blocks.append(rotated_user_blocks)

        desired_power = float(np.trace(leakage_matrix))
        offdiag_power = float(np.sum(leakage_matrix) - desired_power)
        offdiag_to_desired = offdiag_power / max(desired_power, 1e-12)

        repeat_sum_rates = np.zeros(sample_average.num_repeats, dtype=float)
        user_rate_accum = np.zeros(self.num_users, dtype=float)
        user_ber_accum = np.zeros(self.num_users, dtype=float)
        sqrt_snr = float(np.sqrt(snr_per_stream))

        for repeat_idx, user_batches in enumerate(sample_average.batches):
            transmitted_symbols = [symbols[batch.symbol_indices] for batch in user_batches]
            for rx_user in range(self.num_users):
                received = np.asarray(user_batches[rx_user].noise, dtype=complex).copy()
                for tx_user in range(self.num_users):
                    received += sqrt_snr * (
                        transmitted_symbols[tx_user] @ rotated_blocks[rx_user][tx_user].T
                    )
                rate_value = estimate_bicm_gmi_sic_from_received(
                    upper_triangular_channel=triangular_channels[rx_user],
                    snr_per_stream=snr_per_stream,
                    bits_per_symbol=bits_per_symbol,
                    symbol_indices=user_batches[rx_user].symbol_indices,
                    received_samples=received,
                    labeling=labeling,
                )
                ber_value = estimate_bit_error_rate_sic_from_received(
                    upper_triangular_channel=triangular_channels[rx_user],
                    snr_per_stream=snr_per_stream,
                    bits_per_symbol=bits_per_symbol,
                    symbol_indices=user_batches[rx_user].symbol_indices,
                    received_samples=received,
                    labeling=labeling,
                )
                repeat_sum_rates[repeat_idx] += rate_value
                user_rate_accum[rx_user] += rate_value
                user_ber_accum[rx_user] += ber_value

        user_bit_error_rates = user_ber_accum / sample_average.num_repeats
        return ReceiverAverageEvaluation(
            sum_rate=float(np.mean(repeat_sum_rates)),
            sum_rate_std=float(np.std(repeat_sum_rates)),
            bit_error_rate=float(np.mean(user_bit_error_rates)),
            user_rates=user_rate_accum / sample_average.num_repeats,
            user_bit_error_rates=user_bit_error_rates,
            user_rho=user_rho,
            leakage_matrix=leakage_matrix,
            offdiag_to_desired=offdiag_to_desired,
        )

    def evaluate_precoder_current_receiver_average_thp(
        self,
        user_channels: np.ndarray,
        f_rf: np.ndarray,
        f_bb: np.ndarray,
        snr_per_stream: float,
        bits_per_symbol: int,
        sample_average,
        apply_modulo: bool = True,
        labeling: str = "gray_standard",
    ) -> ReceiverAverageEvaluation:
        """Evaluate a generic THP precoder by rebuilding per-user QR receiver chains."""

        effective_channels = self.build_effective_channels(user_channels, f_rf)
        user_blocks = self.split_user_blocks(f_bb)
        q_chains = []
        r_chains = []
        for user_idx in range(self.num_users):
            desired_block = effective_channels[user_idx] @ user_blocks[user_idx]
            q_local, r_local = self.qr_factors_with_positive_diagonal(desired_block)
            q_chains.append(np.asarray(q_local, dtype=complex))
            r_chains.append(np.asarray(r_local, dtype=complex))

        return self.evaluate_precoder_current_receiver_average_fixed_chain(
            user_channels=user_channels,
            f_rf=f_rf,
            f_bb=f_bb,
            r_chains=r_chains,
            q_chains=q_chains,
            snr_per_stream=snr_per_stream,
            bits_per_symbol=bits_per_symbol,
            sample_average=sample_average,
            apply_modulo=apply_modulo,
            labeling=labeling,
        )

    def evaluate_ucd_precoder_current_receiver_average_b_chain(
        self,
        user_channels: np.ndarray,
        f_rf: np.ndarray,
        f_bb: np.ndarray,
        q_chains: list[np.ndarray],
        r_chains: list[np.ndarray],
        snr_per_stream: float,
        bits_per_symbol: int,
        sample_average,
        apply_modulo: bool = True,
        labeling: str = "gray_standard",
    ) -> ReceiverAverageEvaluation:
        """Evaluate UCD exactly on the runtime effective matrix B = W^H H P."""

        symbols, _ = get_constellation(bits_per_symbol, labeling=labeling)
        effective_channels = self.build_effective_channels(user_channels, f_rf)
        user_blocks = self.split_user_blocks(f_bb)

        leakage_matrix = np.zeros((self.num_users, self.num_users), dtype=float)
        b_chains: list[list[np.ndarray]] = []
        receiver_covariances: list[np.ndarray] = []
        effective_diagonals: list[np.ndarray] = []
        user_rho = []

        for rx_user in range(self.num_users):
            w_rx = np.asarray(q_chains[rx_user], dtype=complex)
            user_b_blocks = []
            for tx_user in range(self.num_users):
                leakage_block = effective_channels[rx_user] @ user_blocks[tx_user]
                leakage_matrix[rx_user, tx_user] = float(np.linalg.norm(leakage_block, "fro") ** 2)
                user_b_blocks.append(w_rx.conj().T @ leakage_block)
            b_chains.append(user_b_blocks)
            noise_covariance = w_rx.conj().T @ w_rx
            receiver_covariances.append(noise_covariance)
            noise_variance = np.maximum(np.real(np.diag(noise_covariance)), 1e-12)
            b_diag = np.diag(user_b_blocks[rx_user])
            effective_diagonals.append(b_diag / np.sqrt(noise_variance))
            user_rho.append(
                np.maximum(
                    float(snr_per_stream) * (np.abs(b_diag) ** 2) / noise_variance,
                    1e-12,
                )
            )

        desired_power = float(np.trace(leakage_matrix))
        offdiag_power = float(np.sum(leakage_matrix) - desired_power)
        offdiag_to_desired = offdiag_power / max(desired_power, 1e-12)

        repeat_sum_rates = np.zeros(sample_average.num_repeats, dtype=float)
        user_rate_accum = np.zeros(self.num_users, dtype=float)
        user_ber_accum = np.zeros(self.num_users, dtype=float)
        sqrt_snr = float(np.sqrt(snr_per_stream))
        period = self.qam_modulo_period(bits_per_symbol)

        for repeat_idx, user_batches in enumerate(sample_average.batches):
            original_symbols = [symbols[batch.symbol_indices] for batch in user_batches]
            transmitted_symbols = []
            for user_idx in range(self.num_users):
                _, dp_cod_data, _ = thp_transmit_from_upper(
                    cod_data=original_symbols[user_idx].T,
                    upper_b=b_chains[user_idx][user_idx],
                    modem_bits=bits_per_symbol,
                )
                transmitted_symbols.append(dp_cod_data.T)

            for rx_user in range(self.num_users):
                noise_stream = np.asarray(user_batches[rx_user].noise, dtype=complex)
                noise_cov = receiver_covariances[rx_user]
                noise_cov = (noise_cov + noise_cov.conj().T) / 2.0
                chol_noise = np.linalg.cholesky(
                    noise_cov + 1e-12 * np.eye(noise_cov.shape[0], dtype=complex)
                )
                received = noise_stream @ chol_noise.T
                for tx_user in range(self.num_users):
                    received += sqrt_snr * (
                        transmitted_symbols[tx_user] @ b_chains[rx_user][tx_user].T
                    )

                y_equ = received.T / max(sqrt_snr, 1e-12)
                b_diag = np.diag(b_chains[rx_user][rx_user])
                y1 = y_equ / b_diag[:, None]
                dp_rx_data = centered_modulo_complex(y1, period) if apply_modulo else y1

                rate_value = estimate_bicm_gmi_thp_from_received(
                    diagonal_channel=effective_diagonals[rx_user],
                    snr_per_stream=snr_per_stream,
                    bits_per_symbol=bits_per_symbol,
                    symbol_indices=user_batches[rx_user].symbol_indices,
                    received_samples=dp_rx_data.T,
                    labeling=labeling,
                )
                ber_value = estimate_bit_error_rate_thp_from_received(
                    diagonal_channel=effective_diagonals[rx_user],
                    snr_per_stream=snr_per_stream,
                    bits_per_symbol=bits_per_symbol,
                    symbol_indices=user_batches[rx_user].symbol_indices,
                    received_samples=dp_rx_data.T,
                    labeling=labeling,
                )
                repeat_sum_rates[repeat_idx] += rate_value
                user_rate_accum[rx_user] += rate_value
                user_ber_accum[rx_user] += ber_value

        user_bit_error_rates = user_ber_accum / sample_average.num_repeats
        return ReceiverAverageEvaluation(
            sum_rate=float(np.mean(repeat_sum_rates)),
            sum_rate_std=float(np.std(repeat_sum_rates)),
            bit_error_rate=float(np.mean(user_bit_error_rates)),
            user_rates=user_rate_accum / sample_average.num_repeats,
            user_bit_error_rates=user_bit_error_rates,
            user_rho=user_rho,
            leakage_matrix=leakage_matrix,
            offdiag_to_desired=offdiag_to_desired,
        )





