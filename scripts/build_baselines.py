"""Generate smooth adiabatic/counterdiabatic-inspired baseline pulses for all tiers."""

from __future__ import annotations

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


def solve_baseline_tier(tier_spec: dict, seed: int = 0) -> dict:
    """Find a valid smooth fixed-duration baseline pulse for one tier."""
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

    # Conservative fixed durations (uniform dt_k = T_total / K)
    T_map = {4: 13.5, 6: 24.0, 8: 32.0}
    T_total = T_map.get(N, 4.0 * N)
    dt = np.full(K, T_total / K, dtype=np.float64)

    bounds = (
        [(0.0, omega_max)] * K
        + [(None, None)] * K
        + [(-delta_max, delta_max)] * K
    )

    rng = np.random.default_rng(seed)
    best_pulse = None
    best_score = -1.0
    s = (np.arange(K, dtype=np.float64) + 0.5) / K

    for trial in range(4 if N <= 6 else 3):
        om0 = np.clip(
            omega_max * np.sin(math.pi * s) ** 0.35 + rng.normal(0.0, 0.08, K),
            0.05,
            omega_max,
        )
        ph0 = rng.normal(0.0, 0.25, K)
        de0 = np.clip(
            -2.0 + 5.0 * s + rng.normal(0.0, 0.5, K),
            -delta_max,
            delta_max,
        )
        x0 = np.concatenate([om0, ph0, de0])

        def make_obj(lam_smooth: float):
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
                    loss = 0.3 * (1.0 - f_nom) + 0.7 * (1.0 - f_rob)
                    tot_g_om = -0.3 * g_om - 0.35 * (gm_om + gp_om)
                    tot_g_ph = -0.3 * g_ph - 0.35 * (gm_ph + gp_ph)
                    tot_g_de = -0.3 * g_de - 0.35 * (gm_de + gp_de)
                else:
                    loss = 1.0 - f_nom
                    tot_g_om = -g_om
                    tot_g_ph = -g_ph
                    tot_g_de = -g_de

                if lam_smooth > 0.0 and K > 1:
                    d_om = np.diff(omega)
                    d_de = np.diff(delta) / delta_max
                    loss += lam_smooth * (float(np.sum(d_om ** 2)) + float(np.sum(d_de ** 2)))
                    tot_g_om[:-1] -= 2.0 * lam_smooth * d_om
                    tot_g_om[1:] += 2.0 * lam_smooth * d_om
                    tot_g_de[:-1] -= 2.0 * lam_smooth * d_de / delta_max
                    tot_g_de[1:] += 2.0 * lam_smooth * d_de / delta_max

                return loss, np.concatenate([tot_g_om, tot_g_ph, tot_g_de])

            return obj_and_grad

        res = minimize(
            make_obj(1e-5),
            x0,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 220 if N <= 6 else 140, "ftol": 1e-12},
        )
        omega = res.x[0:K]
        phi_wrapped = ((res.x[K : 2 * K] + math.pi) % (2.0 * math.pi)) - math.pi
        delta = res.x[2 * K : 3 * K]

        f_nom, f_rob, _ = evaluate_pulse_fidelity(ops, dt, omega, phi_wrapped, delta, eps=eps)
        score = min(f_nom - f_target, f_rob - f_rob_target)
        print(
            f"[baseline] {tid} trial {trial}: T={T_total:.4f} F_nom={f_nom:.7f} F_rob={f_rob:.7f}",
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
                f"T={T_total:.4f} F_nom={f_nom:.8f} F_rob={f_rob:.8f}"
            )
            return best_pulse

    print(f"[baseline] {tid}: best score={best_score:.6e} T={T_total:.4f}")
    assert best_pulse is not None
    return best_pulse


def main() -> int:
    instances = load_instances(INSTANCES_PATH)
    submission = {
        "benchmark": instances["benchmark"],
        "method": "smooth-adiabatic-counterdiabatic-baseline",
        "tiers": {},
    }
    for idx, tier_spec in enumerate(instances["tiers"]):
        submission["tiers"][tier_spec["id"]] = solve_baseline_tier(tier_spec, seed=100 + idx)

    out_path = ROOT / "baselines_submission.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(submission, f, indent=2)
    print(f"Wrote {out_path}")

    passed, _, total_T = verify_submission(out_path, INSTANCES_PATH)
    print(f"Baseline verification: {'PASS' if passed else 'FAIL'} | T_sum={total_T:.6f}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
