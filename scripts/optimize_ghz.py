"""Multi-start GRAPE / L-BFGS-B time-optimal robust GHZ pulse optimizer."""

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
    RydbergOperators,
    build_rydberg_operators,
    build_symmetric_subspace_ops,
    evaluate_pulse_fidelity,
    grape_fidelity_and_grad,
)


def _unpack(x: np.ndarray, K: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return x[0:K], x[K : 2 * K], x[2 * K : 3 * K], x[3 * K : 4 * K]


def _pack(dt: np.ndarray, omega: np.ndarray, phi: np.ndarray, delta: np.ndarray) -> np.ndarray:
    return np.concatenate([dt, omega, phi, delta])


def _make_bounds(K: int, min_dt: float, omega_max: float, delta_max: float) -> list[tuple[float | None, float | None]]:
    return (
        [(min_dt, 2.0)] * K
        + [(0.0, omega_max)] * K
        + [(None, None)] * K
        + [(-delta_max, delta_max)] * K
    )


def _eval_objective(
    x: np.ndarray,
    ops: RydbergOperators,
    K: int,
    eps: float,
    f_target_m: float,
    f_rob_target_m: float,
    alpha_T: float,
    w_pen: float,
) -> tuple[float, np.ndarray]:
    dt, omega, phi, delta = _unpack(x, K)
    f_nom, g_dt, g_om, g_ph, g_de = grape_fidelity_and_grad(ops, dt, omega, phi, delta, 1.0)

    obj = alpha_T * float(np.sum(dt))
    tot_g_dt = np.full(K, alpha_T, dtype=np.float64)
    tot_g_om = np.zeros(K, dtype=np.float64)
    tot_g_ph = np.zeros(K, dtype=np.float64)
    tot_g_de = np.zeros(K, dtype=np.float64)

    v_nom = f_target_m - f_nom
    if v_nom > 0.0:
        obj += w_pen * (v_nom ** 2)
        c = -2.0 * w_pen * v_nom
        tot_g_dt += c * g_dt
        tot_g_om += c * g_om
        tot_g_ph += c * g_ph
        tot_g_de += c * g_de

    if eps > 0.0:
        fm, gm_dt, gm_om, gm_ph, gm_de = grape_fidelity_and_grad(
            ops, dt, omega, phi, delta, 1.0 - eps
        )
        fp, gp_dt, gp_om, gp_ph, gp_de = grape_fidelity_and_grad(
            ops, dt, omega, phi, delta, 1.0 + eps
        )
        f_rob = 0.5 * (fm + fp)
        v_rob = f_rob_target_m - f_rob
        if v_rob > 0.0:
            obj += w_pen * (v_rob ** 2)
            c = -2.0 * w_pen * v_rob * 0.5
            tot_g_dt += c * (gm_dt + gp_dt)
            tot_g_om += c * (gm_om + gp_om)
            tot_g_ph += c * (gm_ph + gp_ph)
            tot_g_de += c * (gm_de + gp_de)

    return obj, _pack(tot_g_dt, tot_g_om, tot_g_ph, tot_g_de)


def _eval_fidelity_only(
    x: np.ndarray,
    ops: RydbergOperators,
    K: int,
    eps: float,
    alpha_T: float = 1e-4,
) -> tuple[float, np.ndarray]:
    dt, omega, phi, delta = _unpack(x, K)
    f_nom, g_dt, g_om, g_ph, g_de = grape_fidelity_and_grad(ops, dt, omega, phi, delta, 1.0)
    if eps > 0.0:
        fm, gm_dt, gm_om, gm_ph, gm_de = grape_fidelity_and_grad(
            ops, dt, omega, phi, delta, 1.0 - eps
        )
        fp, gp_dt, gp_om, gp_ph, gp_de = grape_fidelity_and_grad(
            ops, dt, omega, phi, delta, 1.0 + eps
        )
        f_rob = 0.5 * (fm + fp)
        loss = 0.3 * (1.0 - f_nom) + 0.7 * (1.0 - f_rob) + alpha_T * float(np.sum(dt))
        grad = _pack(
            alpha_T - 0.3 * g_dt - 0.35 * (gm_dt + gp_dt),
            -0.3 * g_om - 0.35 * (gm_om + gp_om),
            -0.3 * g_ph - 0.35 * (gm_ph + gp_ph),
            -0.3 * g_de - 0.35 * (gm_de + gp_de),
        )
    else:
        loss = (1.0 - f_nom) + alpha_T * float(np.sum(dt))
        grad = _pack(alpha_T - g_dt, -g_om, -g_ph, -g_de)
    return loss, grad


def optimize_tier(tier_spec: dict, seed: int = 0) -> dict:
    """Run multi-start time-optimal GRAPE for a single benchmark tier."""
    tid = tier_spec["id"]
    N = int(tier_spec["N"])
    V1 = float(tier_spec["V1"])
    K = min(48, int(tier_spec["max_segments"]))
    min_dt = float(tier_spec["min_dt"])
    omega_max = float(tier_spec["Omega_max"])
    delta_max = float(tier_spec["Delta_max"])
    f_target = float(tier_spec["target_fidelity"])
    eps = float(tier_spec["robust_eps"])
    f_rob_target = float(tier_spec["min_robust_fidelity"])

    ops = build_rydberg_operators(N, V1)
    sops = build_symmetric_subspace_ops(ops)
    bounds = _make_bounds(K, min_dt, omega_max, delta_max)
    rng = np.random.default_rng(seed)

    # Margin above threshold so expm verification is strictly satisfied
    margin = 2e-5
    f_target_m = min(0.99999, f_target + margin)
    f_rob_target_m = min(0.99999, f_rob_target + margin)

    if N == 8:
        T0 = 40.0
        dt0 = np.full(K, max(min_dt, T0 / K), dtype=np.float64)
        s = (np.arange(K, dtype=np.float64) + 0.5) / K
        om0 = np.clip(0.85 * omega_max * np.sin(math.pi * s) ** 0.4, 0.05, omega_max)
        ph0 = np.zeros(K, dtype=np.float64)
        de0 = np.clip(-2.5 + 5.5 * s, -delta_max, delta_max)
        x0 = _pack(dt0, om0, ph0, de0)

        res_warm = minimize(
            _eval_fidelity_only,
            x0,
            args=(sops, K, 0.0, 1e-4),
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 150, "maxcor": 40, "ftol": 1e-13},
        )

        class _EarlyConverged(Exception):
            pass

        best_early: list[np.ndarray | None] = [None]
        t_cap = float(tier_spec.get("target_duration", 41.6)) - 0.1

        def _obj_rob_n8(x: np.ndarray) -> tuple[float, np.ndarray]:
            dt_x, om_x, ph_x, de_x = _unpack(x, K)
            fn, gn_dt, gn_om, gn_ph, gn_de = grape_fidelity_and_grad(sops, dt_x, om_x, ph_x, de_x, 1.0)
            fm, gm_dt, gm_om, gm_ph, gm_de = grape_fidelity_and_grad(sops, dt_x, om_x, ph_x, de_x, 1.0 - eps)
            fp, gp_dt, gp_om, gp_ph, gp_de = grape_fidelity_and_grad(sops, dt_x, om_x, ph_x, de_x, 1.0 + eps)
            fr = 0.5 * (fm + fp)
            t_cur = float(np.sum(dt_x))
            if fn >= f_target_m and fr >= f_rob_target_m and t_cur <= t_cap:
                best_early[0] = x.copy()
                raise _EarlyConverged()
            alpha = 2e-4
            vn = max(0.0, f_target_m - fn)
            vr = max(0.0, f_rob_target_m - fr)
            w_p = 100.0
            loss = 0.80 * (1.0 - fn) + 0.20 * (1.0 - fr) + w_p * (vn ** 2 + vr ** 2) + alpha * t_cur
            cn = -0.80 - 2.0 * w_p * vn
            cr = -0.10 - w_p * vr
            grad = _pack(
                alpha + cn * gn_dt + cr * (gm_dt + gp_dt),
                cn * gn_om + cr * (gm_om + gp_om),
                cn * gn_ph + cr * (gm_ph + gp_ph),
                cn * gn_de + cr * (gm_de + gp_de),
            )
            return loss, grad

        try:
            res_rob = minimize(
                _obj_rob_n8,
                res_warm.x,
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 1150, "maxcor": 40, "ftol": 1e-13},
            )
            best_x = res_rob.x
        except _EarlyConverged:
            assert best_early[0] is not None
            best_x = best_early[0]

        dt, omega, phi, delta = _unpack(best_x, K)
        best_f_nom, best_f_rob, _ = evaluate_pulse_fidelity(ops, dt, omega, phi, delta, eps=eps)
        best_T = float(np.sum(dt))
        phi_wrapped = ((phi + math.pi) % (2.0 * math.pi)) - math.pi
        print(
            f"[grape] {tid} Final: T={best_T:.6f} F_nom={best_f_nom:.8f} F_rob={best_f_rob:.8f}"
        )
        return {
            "dt": [float(v) for v in dt],
            "omega": [float(v) for v in omega],
            "phi": [float(v) for v in phi_wrapped],
            "delta": [float(v) for v in delta],
        }

    # Stage 1: Multi-start feasibility search
    if N == 4:
        T_seeds = [7.5, 9.0]
    elif N == 6:
        T_seeds = [18.5, 20.5]
    else:
        T_seeds = [34.0, 38.0]
    n_per_T = 2 if N <= 6 else 1
    candidates: list[tuple[float, float, np.ndarray]] = []

    for T0 in T_seeds:
        for s_idx in range(n_per_T):
            dt0 = np.full(K, max(min_dt, T0 / K), dtype=np.float64)
            s = (np.arange(K, dtype=np.float64) + 0.5) / K
            om0 = np.clip(
                omega_max * np.sin(math.pi * s) ** 0.3 + rng.normal(0.0, 0.08, K),
                0.05,
                omega_max,
            )
            ph0 = rng.normal(0.0, 0.15, K)
            if N <= 6:
                de0 = np.clip(
                    -2.0 + 5.0 * s + rng.normal(0.0, 0.25, K),
                    -delta_max,
                    delta_max,
                )
            else:
                de0 = np.clip(
                    -4.0 + 8.0 * s + rng.normal(0.0, 0.4, K),
                    -delta_max,
                    delta_max,
                )
            x0 = _pack(dt0, om0, ph0, de0)
            res = minimize(
                _eval_fidelity_only,
                x0,
                args=(sops, K, eps, 1e-3 if N <= 6 else 1e-4),
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": 320 if N <= 6 else 450, "maxcor": 30, "ftol": 1e-13},
            )
            dt, omega, phi, delta = _unpack(res.x, K)
            f_nom, f_rob, _ = evaluate_pulse_fidelity(ops, dt, omega, phi, delta, eps=eps)
            T_cur = float(np.sum(dt))
            feas = (f_nom >= f_target + 1e-6) and (f_rob >= f_rob_target + 1e-6)
            candidates.append((0.0 if feas else 1.0, T_cur if feas else -min(f_nom, f_rob), res.x))

    candidates.sort(key=lambda item: (item[0], item[1]))
    best_x = candidates[0][2].copy()
    dt_b, om_b, ph_b, de_b = _unpack(best_x, K)
    best_f_nom, best_f_rob, _ = evaluate_pulse_fidelity(ops, dt_b, om_b, ph_b, de_b, eps=eps)
    best_T = float(np.sum(dt_b))
    best_feas = (best_f_nom >= f_target + 1e-6) and (best_f_rob >= f_rob_target + 1e-6)

    print(
        f"[grape] {tid} Stage 1: feas={best_feas} T={best_T:.4f} "
        f"F_nom={best_f_nom:.7f} F_rob={best_f_rob:.7f}"
    )

    # Stage 2: Time-optimal compression with exact penalty continuation
    cur_x = best_x.copy()
    shrink = 0.95
    n_rounds = 18 if N <= 6 else 8
    for rnd in range(n_rounds):
        dt_c, om_c, ph_c, de_c = _unpack(cur_x, K)
        dt_c = np.maximum(min_dt, dt_c * shrink)
        x_init = _pack(dt_c, om_c, ph_c, de_c)

        res = minimize(
            _eval_objective,
            x_init,
            args=(sops, K, eps, f_target_m, f_rob_target_m, 0.01, 5e5),
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 180 if N <= 6 else 70, "ftol": 1e-12},
        )
        dt_n, om_n, ph_n, de_n = _unpack(res.x, K)
        f_nom, f_rob, _ = evaluate_pulse_fidelity(ops, dt_n, om_n, ph_n, de_n, eps=eps)
        T_n = float(np.sum(dt_n))
        feas = (f_nom >= f_target + 1e-6) and (f_rob >= f_rob_target + 1e-6)

        if feas and (not best_feas or T_n < best_T - 1e-4):
            best_feas = True
            best_T = T_n
            best_f_nom = f_nom
            best_f_rob = f_rob
            best_x = res.x.copy()
            cur_x = res.x.copy()
        else:
            # Polish from best_x with gentler shrink
            if shrink < 0.988:
                shrink = 0.99 if shrink >= 0.98 else 0.985
                cur_x = best_x.copy()
            else:
                break

    # Final polish at fixed/gently penalized T to maximize safety margin
    res_pol = minimize(
        _eval_objective,
        best_x,
        args=(sops, K, eps, f_target_m, f_rob_target_m, 0.002, 5e5),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 80 if N <= 6 else 40, "ftol": 1e-13},
    )
    dt_p, om_p, ph_p, de_p = _unpack(res_pol.x, K)
    f_nom_p, f_rob_p, _ = evaluate_pulse_fidelity(ops, dt_p, om_p, ph_p, de_p, eps=eps)
    T_p = float(np.sum(dt_p))
    if (f_nom_p >= f_target + 1e-6) and (f_rob_p >= f_rob_target + 1e-6) and (T_p <= best_T + 1e-3):
        best_x = res_pol.x
        best_T = T_p
        best_f_nom = f_nom_p
        best_f_rob = f_rob_p

    dt, omega, phi, delta = _unpack(best_x, K)
    # Wrap phi into [-pi, pi] using 2*pi periodicity
    phi_wrapped = ((phi + math.pi) % (2.0 * math.pi)) - math.pi
    print(
        f"[grape] {tid} Final: T={best_T:.6f} F_nom={best_f_nom:.8f} F_rob={best_f_rob:.8f}"
    )
    return {
        "dt": [float(v) for v in dt],
        "omega": [float(v) for v in omega],
        "phi": [float(v) for v in phi_wrapped],
        "delta": [float(v) for v in delta],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Multi-start GRAPE / L-BFGS-B GHZ pulse optimizer.")
    parser.add_argument("--seed", type=int, default=42, help="Base RNG seed (default: 42).")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "challenger_submission.json",
        help="Output JSON path (default: challenger_submission.json).",
    )
    args = parser.parse_args()

    instances = load_instances(INSTANCES_PATH)
    submission = {
        "benchmark": instances["benchmark"],
        "method": "multi-start-grape-lbfgsb-time-optimal",
        "tiers": {},
    }
    for idx, tier_spec in enumerate(instances["tiers"]):
        submission["tiers"][tier_spec["id"]] = optimize_tier(tier_spec, seed=args.seed + idx)

    out_path = args.out
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(submission, f, indent=2)
    print(f"Wrote {out_path}")

    passed, _, total_T = verify_submission(out_path, INSTANCES_PATH)
    print(f"Challenger verification: {'PASS' if passed else 'FAIL'} | T_sum={total_T:.6f}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
