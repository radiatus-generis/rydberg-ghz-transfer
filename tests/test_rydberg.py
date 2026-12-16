"""Comprehensive unit test suite for rydberg-ghz-transfer-v1."""

from __future__ import annotations

import math
import unittest
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from src.check import INSTANCES_PATH, load_instances, verify_submission
from src.hamiltonian import (
    build_rydberg_operators,
    build_symmetric_subspace_ops,
    grape_fidelity_and_grad,
    propagate_expm,
    state_fidelity,
)

ROOT = Path(__file__).resolve().parent.parent


def _reflection_permutation(N: int) -> np.ndarray:
    """Return permutation array P such that P[s] is bit-reversed state s (i <-> N-1-i)."""
    dim = 1 << N
    perm = np.empty(dim, dtype=np.int64)
    for s in range(dim):
        r = 0
        for i in range(N):
            if (s >> i) & 1:
                r |= 1 << (N - 1 - i)
        perm[s] = r
    return perm


class TestRydbergBenchmark(unittest.TestCase):
    def test_expm_vs_solve_ivp_dop853(self) -> None:
        """Verify exact expm propagator against independent DOP853 ODE integration."""
        ops = build_rydberg_operators(4, 20.0)
        rng = np.random.default_rng(7)
        K = 8
        dt = rng.uniform(0.05, 0.35, K)
        omega = rng.uniform(0.1, 1.0, K)
        phi = rng.uniform(-math.pi, math.pi, K)
        delta = rng.uniform(-5.0, 5.0, K)

        psi_expm = propagate_expm(ops, dt, omega, phi, delta)

        psi_ode = ops.psi0.copy()
        for k in range(K):
            H_k = ops.build_hamiltonian(float(omega[k]), float(phi[k]), float(delta[k]))
            sol = solve_ivp(
                lambda _t, y, H=H_k: -1j * (H @ y),
                (0.0, float(dt[k])),
                psi_ode,
                method="DOP853",
                rtol=1e-12,
                atol=1e-13,
            )
            self.assertTrue(sol.success)
            psi_ode = sol.y[:, -1]

        err = float(np.linalg.norm(psi_expm - psi_ode))
        self.assertLess(err, 1e-10)
        self.assertLess(abs(float(np.linalg.norm(psi_expm)) - 1.0), 1e-13)

    def test_analytical_grape_gradients_vs_finite_diff(self) -> None:
        """Verify analytical GRAPE gradients against central finite differences."""
        ops = build_rydberg_operators(4, 20.0)
        sops = build_symmetric_subspace_ops(ops)
        rng = np.random.default_rng(42)
        K = 6
        dt = rng.uniform(0.1, 0.5, K)
        omega = rng.uniform(0.2, 1.0, K)
        phi = rng.uniform(-math.pi, math.pi, K)
        delta = rng.uniform(-4.0, 4.0, K)

        for scale in (1.0, 0.98):
            F_full, g_dt, g_om, g_ph, g_de = grape_fidelity_and_grad(
                ops, dt, omega, phi, delta, omega_scale=scale
            )
            F_sym, gs_dt, gs_om, gs_ph, gs_de = grape_fidelity_and_grad(
                sops, dt, omega, phi, delta, omega_scale=scale
            )
            self.assertAlmostEqual(F_full, F_sym, places=13)
            self.assertLess(float(np.max(np.abs(g_dt - gs_dt))), 1e-12)
            self.assertLess(float(np.max(np.abs(g_om - gs_om))), 1e-12)
            self.assertLess(float(np.max(np.abs(g_ph - gs_ph))), 1e-12)
            self.assertLess(float(np.max(np.abs(g_de - gs_de))), 1e-12)

            eps = 1e-6
            checks = [
                ("dt", dt, g_dt),
                ("omega", omega, g_om),
                ("phi", phi, g_ph),
                ("delta", delta, g_de),
            ]
            for name, arr, g_ana in checks:
                g_fd = np.zeros(K, dtype=np.float64)
                for k in range(K):
                    ap = arr.copy()
                    am = arr.copy()
                    ap[k] += eps
                    am[k] -= eps
                    if name == "dt":
                        fp = state_fidelity(propagate_expm(ops, ap, scale * omega, phi, delta), ops.psi_ghz)
                        fm = state_fidelity(propagate_expm(ops, am, scale * omega, phi, delta), ops.psi_ghz)
                    elif name == "omega":
                        fp = state_fidelity(propagate_expm(ops, dt, scale * ap, phi, delta), ops.psi_ghz)
                        fm = state_fidelity(propagate_expm(ops, dt, scale * am, phi, delta), ops.psi_ghz)
                    elif name == "phi":
                        fp = state_fidelity(propagate_expm(ops, dt, scale * omega, ap, delta), ops.psi_ghz)
                        fm = state_fidelity(propagate_expm(ops, dt, scale * omega, am, delta), ops.psi_ghz)
                    else:
                        fp = state_fidelity(propagate_expm(ops, dt, scale * omega, phi, ap), ops.psi_ghz)
                        fm = state_fidelity(propagate_expm(ops, dt, scale * omega, phi, am), ops.psi_ghz)
                    g_fd[k] = (fp - fm) / (2.0 * eps)

                rel_err = float(np.linalg.norm(g_ana - g_fd) / max(np.linalg.norm(g_fd), 1e-12))
                self.assertLess(rel_err, 1e-7, msg=f"{name} grad rel_err={rel_err}")

    def test_reflection_symmetry_and_norm_preservation(self) -> None:
        """Verify spatial reflection symmetry (i <-> N+1-i) and norm preservation."""
        for N in (4, 6):
            ops = build_rydberg_operators(N, 15.0)
            perm = _reflection_permutation(N)

            H = ops.build_hamiltonian(0.85, 0.7, -1.5)
            H_ref = H[np.ix_(perm, perm)]
            self.assertLess(float(np.max(np.abs(H - H_ref))), 1e-14)
            self.assertLess(float(np.max(np.abs(ops.psi_ghz - ops.psi_ghz[perm]))), 1e-14)

            rng = np.random.default_rng(N)
            dt = rng.uniform(0.05, 0.3, 10)
            omega = rng.uniform(0.1, 1.0, 10)
            phi = rng.uniform(-math.pi, math.pi, 10)
            delta = rng.uniform(-4.0, 4.0, 10)
            psi_T = propagate_expm(ops, dt, omega, phi, delta)

            self.assertLess(abs(float(np.linalg.norm(psi_T)) - 1.0), 1e-13)
            self.assertLess(float(np.max(np.abs(psi_T - psi_T[perm]))), 1e-13)

    def test_submissions_pass_and_challenger_faster(self) -> None:
        """Verify both baselines and challenger pass check.py with T_challenger < T_baseline."""
        base_path = ROOT / "baselines_submission.json"
        chal_path = ROOT / "challenger_submission.json"
        self.assertTrue(base_path.is_file(), "baselines_submission.json missing")
        self.assertTrue(chal_path.is_file(), "challenger_submission.json missing")

        b_pass, b_res, b_total = verify_submission(base_path, INSTANCES_PATH)
        c_pass, c_res, c_total = verify_submission(chal_path, INSTANCES_PATH, enforce_target=True)

        self.assertTrue(b_pass, f"Baseline failed: {b_res}")
        self.assertTrue(c_pass, f"Challenger failed: {c_res}")
        self.assertLess(c_total, b_total)

        for br, cr in zip(b_res, c_res):
            self.assertEqual(br["id"], cr["id"])
            self.assertLess(
                cr["T"],
                br["T"],
                msg=f"{br['id']}: challenger T={cr['T']} not < baseline T={br['T']}",
            )


if __name__ == "__main__":
    unittest.main()
