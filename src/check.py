"""Deterministic standalone verifier for rydberg-ghz-transfer-v1 submissions."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from src.hamiltonian import build_rydberg_operators, evaluate_pulse_fidelity

TOL = 1e-12
INSTANCES_PATH = Path(__file__).resolve().parent.parent / "instances.json"


def load_instances(path: Path = INSTANCES_PATH) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _check_array(name: str, arr: Any, length: int) -> tuple[np.ndarray | None, str | None]:
    if not isinstance(arr, list):
        return None, f"{name} must be a list"
    if len(arr) != length:
        return None, f"{name} length {len(arr)} != K={length}"
    try:
        vec = np.asarray(arr, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        return None, f"{name} contains non-numeric values: {exc}"
    if not np.all(np.isfinite(vec)):
        return None, f"{name} contains NaN or Inf"
    return vec, None


def verify_tier(tier_spec: dict[str, Any], tier_sub: Any) -> dict[str, Any]:
    """Verify a single tier's pulse schedule and return a result dict."""
    tier_id = tier_spec["id"]
    if not isinstance(tier_sub, dict):
        return {"id": tier_id, "passed": False, "error": "tier entry must be an object"}

    required_keys = ("dt", "omega", "phi", "delta")
    for key in required_keys:
        if key not in tier_sub:
            return {"id": tier_id, "passed": False, "error": f"missing key '{key}'"}

    if not isinstance(tier_sub["dt"], list):
        return {"id": tier_id, "passed": False, "error": "dt must be a list"}

    K = len(tier_sub["dt"])
    K_max = int(tier_spec["max_segments"])
    if K < 1 or K > K_max:
        return {
            "id": tier_id,
            "passed": False,
            "error": f"segment count K={K} outside [1, {K_max}]",
        }

    arrays: dict[str, np.ndarray] = {}
    for key in required_keys:
        vec, err = _check_array(key, tier_sub[key], K)
        if err is not None:
            return {"id": tier_id, "passed": False, "error": err}
        assert vec is not None
        arrays[key] = vec

    dt = arrays["dt"]
    omega = arrays["omega"]
    phi = arrays["phi"]
    delta = arrays["delta"]

    min_dt = float(tier_spec["min_dt"])
    omega_max = float(tier_spec["Omega_max"])
    delta_max = float(tier_spec["Delta_max"])

    if np.any(dt < min_dt - TOL):
        return {
            "id": tier_id,
            "passed": False,
            "error": f"dt min {np.min(dt):.6g} < min_dt {min_dt}",
        }
    if np.any(omega < -TOL) or np.any(omega > omega_max + TOL):
        return {
            "id": tier_id,
            "passed": False,
            "error": f"omega range [{np.min(omega):.6g}, {np.max(omega):.6g}] outside [0, {omega_max}]",
        }
    if np.any(phi < -math.pi - TOL) or np.any(phi > math.pi + TOL):
        return {
            "id": tier_id,
            "passed": False,
            "error": f"phi range [{np.min(phi):.6g}, {np.max(phi):.6g}] outside [-pi, pi]",
        }
    if np.any(np.abs(delta) > delta_max + TOL):
        return {
            "id": tier_id,
            "passed": False,
            "error": f"|delta| max {np.max(np.abs(delta)):.6g} > Delta_max {delta_max}",
        }

    ops = build_rydberg_operators(int(tier_spec["N"]), float(tier_spec["V1"]))
    eps = float(tier_spec["robust_eps"])
    f_nom, f_rob, norm_nom = evaluate_pulse_fidelity(ops, dt, omega, phi, delta, eps=eps)

    T_total = float(np.sum(dt))
    f_target = float(tier_spec["target_fidelity"])
    f_rob_target = float(tier_spec["min_robust_fidelity"])

    passed = (
        (f_nom >= f_target - TOL)
        and (f_rob >= f_rob_target - TOL)
        and (abs(norm_nom - 1.0) < 1e-10)
    )
    err_msg = None
    if not passed:
        reasons = []
        if f_nom < f_target - TOL:
            reasons.append(f"F_nom={f_nom:.8f} < {f_target}")
        if f_rob < f_rob_target - TOL:
            reasons.append(f"F_rob={f_rob:.8f} < {f_rob_target}")
        if abs(norm_nom - 1.0) >= 1e-10:
            reasons.append(f"norm={norm_nom:.12f}")
        err_msg = "; ".join(reasons)

    return {
        "id": tier_id,
        "N": int(tier_spec["N"]),
        "K": K,
        "T": T_total,
        "F_nom": f_nom,
        "F_rob": f_rob,
        "F_target": f_target,
        "F_rob_target": f_rob_target,
        "norm": norm_nom,
        "passed": passed,
        "error": err_msg,
    }


def verify_submission(
    submission_path: Path, instances_path: Path = INSTANCES_PATH
) -> tuple[bool, list[dict[str, Any]], float]:
    """Verify a submission JSON file against all benchmark tiers."""
    instances = load_instances(instances_path)
    with open(submission_path, "r", encoding="utf-8") as f:
        sub = json.load(f)

    if not isinstance(sub, dict) or "tiers" not in sub or not isinstance(sub["tiers"], dict):
        raise ValueError("Submission JSON must be an object with a 'tiers' dictionary.")

    results: list[dict[str, Any]] = []
    all_passed = True
    total_T = 0.0

    for tier_spec in instances["tiers"]:
        tid = tier_spec["id"]
        if tid not in sub["tiers"]:
            res = {"id": tid, "passed": False, "error": "missing tier in submission"}
        else:
            res = verify_tier(tier_spec, sub["tiers"][tid])
        results.append(res)
        if not res["passed"]:
            all_passed = False
        if "T" in res:
            total_T += float(res["T"])

    return all_passed, results, total_T


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("Usage: python3 -m src.check <submission.json>", file=sys.stderr)
        return 2

    sub_path = Path(args[0])
    if not sub_path.is_file():
        print(f"Error: file not found: {sub_path}", file=sys.stderr)
        return 2

    try:
        all_passed, results, total_T = verify_submission(sub_path)
    except Exception as exc:
        print(f"Error verifying {sub_path}: {exc}", file=sys.stderr)
        return 2

    print(f"=== rydberg-ghz-transfer-v1 Verification: {sub_path.name} ===")
    print(f"{'Tier':<22} {'K':>3} {'T':>10} {'F_nom':>12} {'F_rob':>12} {'Status':>8}")
    print("-" * 73)
    for r in results:
        if "T" in r:
            status = "PASS" if r["passed"] else "FAIL"
            print(
                f"{r['id']:<22} {r['K']:>3d} {r['T']:>10.6f} "
                f"{r['F_nom']:>12.8f} {r['F_rob']:>12.8f} {status:>8}"
            )
            if r["error"]:
                print(f"  -> {r['error']}")
        else:
            print(f"{r['id']:<22} {'-':>3} {'-':>10} {'-':>12} {'-':>12} {'FAIL':>8}")
            print(f"  -> {r['error']}")
    print("-" * 73)
    print(f"Overall T_sum = {total_T:.6f} | Result: {'PASS' if all_passed else 'FAIL'}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
