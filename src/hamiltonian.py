"""Exact full-2^N 1D Rydberg atom chain Hamiltonian, expm propagator, and GRAPE gradients."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.linalg import expm


@dataclass(frozen=True)
class RydbergOperators:
    """Precomputed operators in the 2^N computational basis for a 1D Rydberg chain."""

    N: int
    V1: float
    dim: int
    A_plus: np.ndarray   # sum_i |0><1|_i
    A_minus: np.ndarray  # sum_i |1><0|_i
    H_det_diag: np.ndarray  # -sum_i n_i (diagonal)
    H_int_diag: np.ndarray  # sum_{i<j} V1 / |i-j|^6 n_i n_j (diagonal)
    psi0: np.ndarray     # |0...0>
    psi_ghz: np.ndarray  # (|0101...> + |1010...>) / sqrt(2)

    def build_hamiltonian(self, omega: float, phi: float, delta: float) -> np.ndarray:
        """Build dense 2^N x 2^N Hermitian Hamiltonian H(Omega, phi, Delta)."""
        half_omega = 0.5 * omega
        c_plus = half_omega * np.exp(1j * phi)
        c_minus = np.conj(c_plus)
        H = c_plus * self.A_plus + c_minus * self.A_minus
        diag = delta * self.H_det_diag + self.H_int_diag
        idx = np.arange(self.dim)
        H[idx, idx] += diag
        return H

    def dH_domega(self, phi: float) -> np.ndarray:
        """Partial derivative dH / dOmega."""
        c_plus = 0.5 * np.exp(1j * phi)
        return c_plus * self.A_plus + np.conj(c_plus) * self.A_minus

    def dH_dphi(self, omega: float, phi: float) -> np.ndarray:
        """Partial derivative dH / dphi."""
        c_plus = 0.5j * omega * np.exp(1j * phi)
        return c_plus * self.A_plus + np.conj(c_plus) * self.A_minus

    def dH_ddelta(self) -> np.ndarray:
        """Diagonal of dH / dDelta."""
        return self.H_det_diag


def build_symmetric_subspace_ops(ops: RydbergOperators) -> RydbergOperators:
    """Return exact even-parity reflection-symmetric subspace operators (i <-> N-1-i)."""
    N = ops.N
    dim = ops.dim
    cols: list[np.ndarray] = []
    for s in range(dim):
        # Bit-reverse s across N bits
        r = 0
        for i in range(N):
            if (s >> i) & 1:
                r |= 1 << (N - 1 - i)
        if s == r:
            v = np.zeros(dim, dtype=np.complex128)
            v[s] = 1.0
            cols.append(v)
        elif s < r:
            v = np.zeros(dim, dtype=np.complex128)
            v[s] = 1.0 / np.sqrt(2.0)
            v[r] = 1.0 / np.sqrt(2.0)
            cols.append(v)

    Q = np.column_stack(cols)
    d_sym = Q.shape[1]
    A_plus_sym = Q.conj().T @ ops.A_plus @ Q
    A_minus_sym = A_plus_sym.conj().T
    H_det_sym = np.real(np.diag(Q.conj().T @ (ops.H_det_diag[:, None] * Q)))
    H_int_sym = np.real(np.diag(Q.conj().T @ (ops.H_int_diag[:, None] * Q)))
    psi0_sym = Q.conj().T @ ops.psi0
    psi_ghz_sym = Q.conj().T @ ops.psi_ghz

    return RydbergOperators(
        N=N,
        V1=ops.V1,
        dim=d_sym,
        A_plus=A_plus_sym,
        A_minus=A_minus_sym,
        H_det_diag=H_det_sym,
        H_int_diag=H_int_sym,
        psi0=psi0_sym,
        psi_ghz=psi_ghz_sym,
    )


def build_rydberg_operators(N: int, V1: float) -> RydbergOperators:
    """Construct exact 2^N operators for an N-atom 1D Rydberg chain."""
    if N < 2:
        raise ValueError(f"N must be >= 2, got {N}")
    dim = 1 << N
    states = np.arange(dim, dtype=np.int64)

    # Occupation n_i in {0, 1} for atom i in 0..N-1 (atom i corresponds to bit N-1-i)
    occ = np.empty((N, dim), dtype=np.float64)
    for i in range(N):
        bit = N - 1 - i
        occ[i] = (states >> bit) & 1

    H_det_diag = -np.sum(occ, axis=0)

    H_int_diag = np.zeros(dim, dtype=np.float64)
    for i in range(N):
        for j in range(i + 1, N):
            v_ij = V1 / ((j - i) ** 6)
            H_int_diag += v_ij * (occ[i] * occ[j])

    A_plus = np.zeros((dim, dim), dtype=np.complex128)
    for i in range(N):
        bit = N - 1 - i
        mask = 1 << bit
        # |0><1|_i maps |...1...> -> |...0...>
        ket_indices = states[(states & mask) != 0]
        bra_indices = ket_indices ^ mask
        A_plus[bra_indices, ket_indices] += 1.0

    A_minus = A_plus.conj().T

    psi0 = np.zeros(dim, dtype=np.complex128)
    psi0[0] = 1.0

    psi_ghz = np.zeros(dim, dtype=np.complex128)
    idx_01 = sum(1 << (N - 1 - i) for i in range(1, N, 2))
    idx_10 = sum(1 << (N - 1 - i) for i in range(0, N, 2))
    psi_ghz[idx_01] = 1.0 / np.sqrt(2.0)
    psi_ghz[idx_10] = 1.0 / np.sqrt(2.0)

    return RydbergOperators(
        N=N,
        V1=float(V1),
        dim=dim,
        A_plus=A_plus,
        A_minus=A_minus,
        H_det_diag=H_det_diag,
        H_int_diag=H_int_diag,
        psi0=psi0,
        psi_ghz=psi_ghz,
    )


def propagate_expm(
    ops: RydbergOperators,
    dt: np.ndarray,
    omega: np.ndarray,
    phi: np.ndarray,
    delta: np.ndarray,
    psi_init: np.ndarray | None = None,
) -> np.ndarray:
    """Propagate state through piecewise-constant segments using scipy.linalg.expm."""
    psi = ops.psi0.copy() if psi_init is None else psi_init.astype(np.complex128, copy=True)
    for k in range(len(dt)):
        H_k = ops.build_hamiltonian(float(omega[k]), float(phi[k]), float(delta[k]))
        U_k = expm(-1j * float(dt[k]) * H_k)
        psi = U_k @ psi
    return psi


def state_fidelity(psi: np.ndarray, target: np.ndarray) -> float:
    """Compute |<target | psi>|^2."""
    overlap = np.vdot(target, psi)
    return float(np.real(overlap * np.conj(overlap)))


def evaluate_pulse_fidelity(
    ops: RydbergOperators,
    dt: np.ndarray,
    omega: np.ndarray,
    phi: np.ndarray,
    delta: np.ndarray,
    eps: float = 0.0,
) -> tuple[float, float, float]:
    """Evaluate nominal and robust fidelities using exact scipy.linalg.expm.

    Returns (f_nom, f_rob, norm_nom).
    """
    psi_nom = propagate_expm(ops, dt, omega, phi, delta)
    f_nom = state_fidelity(psi_nom, ops.psi_ghz)
    norm_nom = float(np.linalg.norm(psi_nom))
    if eps == 0.0:
        return f_nom, f_nom, norm_nom

    psi_minus = propagate_expm(ops, dt, (1.0 - eps) * omega, phi, delta)
    psi_plus = propagate_expm(ops, dt, (1.0 + eps) * omega, phi, delta)
    f_minus = state_fidelity(psi_minus, ops.psi_ghz)
    f_plus = state_fidelity(psi_plus, ops.psi_ghz)
    f_rob = 0.5 * (f_minus + f_plus)
    return f_nom, f_rob, norm_nom


def grape_fidelity_and_grad(
    ops: RydbergOperators,
    dt: np.ndarray,
    omega: np.ndarray,
    phi: np.ndarray,
    delta: np.ndarray,
    omega_scale: float = 1.0,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute fidelity F = |<GHZ | psi(T)>|^2 and exact analytical GRAPE gradients.

    If omega_scale != 1.0 (used for robust static amplitude error Omega -> omega_scale * Omega),
    the returned dF/dOmega is with respect to the unscaled control parameter Omega.

    Returns (F, grad_dt, grad_omega, grad_phi, grad_delta).
    """
    K = len(dt)
    dim = ops.dim
    dt_arr = np.asarray(dt, dtype=np.float64)
    om_arr = np.asarray(omega, dtype=np.float64)
    ph_arr = np.asarray(phi, dtype=np.float64)
    de_arr = np.asarray(delta, dtype=np.float64)

    # Batched Hamiltonian construction and eigendecomposition
    e_iphi = np.exp(1j * ph_arr)
    c_plus = 0.5 * (omega_scale * om_arr) * e_iphi
    H_batch = (
        c_plus[:, None, None] * ops.A_plus[None, :, :]
        + np.conj(c_plus)[:, None, None] * ops.A_minus[None, :, :]
    )
    diag_batch = de_arr[:, None] * ops.H_det_diag[None, :] + ops.H_int_diag[None, :]
    idx = np.arange(dim)
    H_batch[:, idx, idx] += diag_batch

    evals, evecs = np.linalg.eigh(H_batch)
    phases = np.exp(-1j * dt_arr[:, None] * evals)
    evecs_dag = np.conj(np.swapaxes(evecs, 1, 2))
    U_batch = (evecs * phases[:, None, :]) @ evecs_dag

    # Forward pass for states psi_fwd[k]
    psi_fwd = np.empty((K + 1, dim), dtype=np.complex128)
    psi_fwd[0] = ops.psi0
    for k in range(K):
        psi_fwd[k + 1] = U_batch[k] @ psi_fwd[k]

    overlap = np.vdot(ops.psi_ghz, psi_fwd[K])
    F = float(np.real(overlap * np.conj(overlap)))
    conj_overlap = np.conj(overlap)

    # Backward pass for adjoint states chi_bwd[k] = U_{k+1}^dag ... U_K^dag |GHZ>
    chi_bwd = np.empty((K, dim), dtype=np.complex128)
    chi = ops.psi_ghz.copy()
    for k in range(K - 1, -1, -1):
        chi_bwd[k] = chi
        chi = U_batch[k].conj().T @ chi

    # Transform states into eigenbasis of each H_k
    psi_tilde = np.einsum("kij,kj->ki", evecs_dag, psi_fwd[:-1])
    chi_tilde = np.einsum("kij,kj->ki", evecs_dag, chi_bwd)

    # Gradient wrt dt_k: dU_k/dt_k = -i U_k H_k
    dpsi_dt_tilde = (-1j * evals * phases) * psi_tilde
    grad_dt = 2.0 * np.real(conj_overlap * np.sum(np.conj(chi_tilde) * dpsi_dt_tilde, axis=1))

    # Frechet kernel G_{ab} = -i * dt_k * exp(-i*dt_k*(la+lb)/2) * sinc(dt_k*(la-lb)/(2*pi))
    diff = evals[:, :, None] - evals[:, None, :]
    avg = 0.5 * (evals[:, :, None] + evals[:, None, :])
    G = (
        (-1j * dt_arr[:, None, None])
        * np.exp(-1j * dt_arr[:, None, None] * avg)
        * np.sinc((0.5 * dt_arr[:, None, None] / np.pi) * diff)
    )

    # Sensitivity matrix in eigenbasis and back in computational basis
    M = (np.conj(chi_tilde)[:, :, None] * G) * psi_tilde[:, None, :]
    W = (evecs.conj() @ M) @ np.swapaxes(evecs, 1, 2)

    w_ap = np.einsum("kij,ij->k", W, ops.A_plus)
    w_am = np.einsum("kij,ij->k", W, ops.A_minus)
    grad_omega = 2.0 * np.real(
        conj_overlap * (0.5 * omega_scale * (e_iphi * w_ap + np.conj(e_iphi) * w_am))
    )
    grad_phi = 2.0 * np.real(
        conj_overlap * (0.5j * (omega_scale * om_arr) * (e_iphi * w_ap - np.conj(e_iphi) * w_am))
    )
    grad_delta = 2.0 * np.real(
        conj_overlap * (np.diagonal(W, axis1=1, axis2=2) @ ops.H_det_diag)
    )

    return F, grad_dt, grad_omega, grad_phi, grad_delta
