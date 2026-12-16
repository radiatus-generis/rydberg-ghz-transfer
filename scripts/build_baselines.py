"""Generate deterministic smooth trigonometric/adiabatic-style baseline pulses."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.optimize import minimize

from src.check import INSTANCES_PATH, load_instances, verify_submission
from src.hamiltonian import (
    build_rydberg_operators,
    build_symmetric_subspace_ops,
    evaluate_pulse_fidelity,
    grape_fidelity_and_grad,
)

T_REF_MAP = {
    "tier1_ghz4_ideal": 13.50,
    "tier2_ghz6_blockade": 24.00,
    "tier3_ghz8_robust": 52.00,
}


def _smooth_trig_perturbation(rng: np.random.Generator, s: np.ndarray, scale: float, n_modes: int = 6) -> np.ndarray:
    """Generate a smooth low-order trigonometric perturbation on s in (0, 1)."""
    modes = np.arange(1, n_modes + 1, dtype=np.float64)
    decay = 1.0 / modes
    coeffs = rng.normal(0.0, scale, size=n_modes) * decay
    return np.cos(math.pi * s[:, None] * modes[None, :]) @ coeffs


def solve_baseline_tier(tier_spec: dict, seed: int = 42) -> dict:
    """Find a deterministic smooth fixed-duration baseline pulse for one tier."""
    tid = tier_spec["id"]
    N = int(tier_spec["N"])
    V1 = float(tier_spec["V1"])
    K = int(tier_spec["max_segments"])
    omega_max = float(tier_spec["Omega_max"])
    delta_max = float(tier_spec["Delta_max"])
    f_target = float(tier_spec["target_fidelity"])
    eps = float(tier_spec["robust_eps"])
    f_rob_target = float(tier_spec["min_robust_fidelity"])

    ops = build_rydberg_operators(N, V1)
    sops = build_symmetric_subspace_ops(ops)

    T_ref = T_REF_MAP[tid]
    dt = np.full(K, T_ref / K, dtype=np.float64)

    bounds = (
        [(0.0, omega_max)] * K
        + [(None, None)] * K
        + [(-delta_max, delta_max)] * K
    )

    rng = np.random.default_rng(seed)
    best_pulse = None
    best_score = -1.0
    s = (np.arange(K, dtype=np.float64) + 0.5) / K
    n_trials = 4 if N <= 6 else 1

    for trial in range(n_trials):
        if N <= 6:
            om0 = np.clip(
                omega_max * np.sin(math.pi * s) ** 0.35 + _smooth_trig_perturbation(rng, s, 0.12),
                0.05,
                omega_max,
            )
            ph0 = _smooth_trig_perturbation(rng, s, 0.35)
            de0 = np.clip(
                -2.0 + 5.0 * s + _smooth_trig_perturbation(rng, s, 0.6),
                -delta_max,
                delta_max,
            )
        else:
            om0 = np.clip(
                0.8 * omega_max * np.sin(math.pi * s) ** 0.5 + _smooth_trig_perturbation(rng, s, 0.02 * trial),
                0.05,
                omega_max,
            )
            ph0 = _smooth_trig_perturbation(rng, s, 0.05 * trial)
            de0 = np.clip(
                -2.5 + 5.5 * s + _smooth_trig_perturbation(rng, s, 0.1 * trial),
                -delta_max,
                delta_max,
            )
        x0 = np.concatenate([om0, ph0, de0])

        def obj_nom_only(x: np.ndarray) -> tuple[float, np.ndarray]:
            omega = x[0:K]
            phi = x[K : 2 * K]
            delta = x[2 * K : 3 * K]
            f_nom, _, g_om, g_ph, g_de = grape_fidelity_and_grad(sops, dt, omega, phi, delta, 1.0)
            loss = 1.0 - f_nom
            tot_g_om, tot_g_ph, tot_g_de = -g_om, -g_ph, -g_de
            lam_smooth = 1e-7
            if K > 1:
                d_om = np.diff(omega)
                d_de = np.diff(delta) / delta_max
                loss += lam_smooth * (float(np.sum(d_om ** 2)) + float(np.sum(d_de ** 2)))
                tot_g_om[:-1] -= 2.0 * lam_smooth * d_om
                tot_g_om[1:] += 2.0 * lam_smooth * d_om
                tot_g_de[:-1] -= 2.0 * lam_smooth * d_de / delta_max
                tot_g_de[1:] += 2.0 * lam_smooth * d_de / delta_max
            return loss, np.concatenate([tot_g_om, tot_g_ph, tot_g_de])

        def obj_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
            omega = x[0:K]
            phi = x[K : 2 * K]
            delta = x[2 * K : 3 * K]

            f_nom, _, g_om, g_ph, g_de = grape_fidelity_and_grad(sops, dt, omega, phi, delta, 1.0)
            if eps > 0.0:
                fm, _, gm_om, gm_ph, gm_de = grape_fidelity_and_grad(
                    sops, dt, omega, phi, delta, 1.0 - eps
                )
                fp, _, gp_om, gp_ph, gp_de = grape_fidelity_and_grad(
                    sops, dt, omega, phi, delta, 1.0 + eps
                )
                f_rob = 0.5 * (fm + fp)
                loss = 0.7 * (1.0 - f_nom) + 0.3 * (1.0 - f_rob)
                tot_g_om = -0.7 * g_om - 0.15 * (gm_om + gp_om)
                tot_g_ph = -0.7 * g_ph - 0.15 * (gm_ph + gp_ph)
                tot_g_de = -0.7 * g_de - 0.15 * (gm_de + gp_de)
                if f_nom >= f_target + 2e-5 and f_rob >= f_rob_target + 2e-5:
                    best_early[0] = x.copy()
                    raise _EarlyConverged()
            else:
                loss = 1.0 - f_nom
                tot_g_om = -g_om
                tot_g_ph = -g_ph
                tot_g_de = -g_de

            lam_smooth = 5e-6 if N <= 6 else 0.0
            if K > 1:
                d_om = np.diff(omega)
                d_de = np.diff(delta) / delta_max
                loss += lam_smooth * (float(np.sum(d_om ** 2)) + float(np.sum(d_de ** 2)))
                tot_g_om[:-1] -= 2.0 * lam_smooth * d_om
                tot_g_om[1:] += 2.0 * lam_smooth * d_om
                tot_g_de[:-1] -= 2.0 * lam_smooth * d_de / delta_max
                tot_g_de[1:] += 2.0 * lam_smooth * d_de / delta_max

            return loss, np.concatenate([tot_g_om, tot_g_ph, tot_g_de])

        class _EarlyConverged(Exception):
            pass

        best_early: list[np.ndarray | None] = [None]

        if N == 8:
            res_warm = minimize(
                obj_nom_only,
                x0,
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 120, "maxcor": 40, "ftol": 1e-13, "gtol": 1e-8},
            )
            x0 = res_warm.x

        try:
            res = minimize(
                obj_and_grad,
                x0,
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                options={
                    "maxiter": 220 if N <= 6 else 900,
                    "maxcor": 60 if N <= 6 else 40,
                    "ftol": 1e-13,
                    "gtol": 1e-8,
                },
            )
            res_x = res.x
        except _EarlyConverged:
            assert best_early[0] is not None
            res_x = best_early[0]

        omega = res_x[0:K]
        phi_wrapped = ((res_x[K : 2 * K] + math.pi) % (2.0 * math.pi)) - math.pi
        delta = res_x[2 * K : 3 * K]

        f_nom, f_rob, _ = evaluate_pulse_fidelity(ops, dt, omega, phi_wrapped, delta, eps=eps)
        score = min(f_nom - f_target, f_rob - f_rob_target)
        print(
            f"[baseline] {tid} trial {trial}: T_ref={T_ref:.4f} F_nom={f_nom:.7f} F_rob={f_rob:.7f}",
            flush=True,
        )
        if score > best_score:
            best_score = score
            best_pulse = {
                "dt": [float(v) for v in dt],
                "omega": [float(v) for v in omega],
                "phi": [float(v) for v in phi_wrapped],
                "delta": [float(v) for v in delta],
            }
        if f_nom >= f_target + 1e-5 and f_rob >= f_rob_target + 1e-5:
            print(
                f"[baseline] {tid}: converged trial {trial} | "
                f"T_ref={T_ref:.4f} F_nom={f_nom:.8f} F_rob={f_rob:.8f}",
                flush=True,
            )
            return best_pulse

    print(f"[baseline] {tid}: best score={best_score:.6e} T_ref={T_ref:.4f}", flush=True)
    assert best_pulse is not None
    return best_pulse


def main() -> int:
    parser = argparse.ArgumentParser(description="Build deterministic smooth reference baselines.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "baselines_submission.json",
        help="Output JSON path (default: baselines_submission.json).",
    )
    args = parser.parse_args()

    instances = load_instances(INSTANCES_PATH)
    submission = {
        "benchmark": instances["benchmark"],
        "method": "deterministic-smooth-trigonometric-adiabatic-baseline",
        "seed": args.seed,
        "tiers": {},
    }
    for idx, tier_spec in enumerate(instances["tiers"]):
        submission["tiers"][tier_spec["id"]] = solve_baseline_tier(
            tier_spec, seed=args.seed + idx
        )

    out_path = args.out
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(submission, f, indent=2)
    print(f"Wrote {out_path}", flush=True)

    passed, _, total_T = verify_submission(out_path, INSTANCES_PATH)
    print(f"Baseline verification: {'PASS' if passed else 'FAIL'} | T_sum={total_T:.6f}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
