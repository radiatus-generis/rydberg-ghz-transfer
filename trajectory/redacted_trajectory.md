# Reproducible Benchmark Audit Trace (`rydberg-ghz-transfer-v1`)

## 1. Objective & Physical Formulation
Constructed a self-contained Physics Commons benchmark for time-optimal, amplitude-error-robust GHZ state preparation in 1D Rydberg atom chains ($N \in \{4, 6, 8\}$, $\Omega_{\max}=1.0$, $1/|i-j|^6$ van der Waals interactions, target state $|\text{GHZ}_N^{\text{Néel}}\rangle = \frac{1}{\sqrt{2}}(|0101\dots\rangle + |1010\dots\rangle)$).

- **Constructive Target Durations ($T_{\text{target}}$)**: Enforced in `instances.json` and `src/check.py --target` at 20% below the converged smooth reference baseline (`13.50`, `24.00`, `52.00`; $T_{\text{sum}} = 89.50$), giving `T_target = (10.80, 19.20, 41.60)` ($T_{\text{target,sum}} = 71.60$).
- **Exact Symmetry Acceleration**: Exact full-$2^N$ `scipy.linalg.expm` propagation and verification in `src/hamiltonian.py` and `src/check.py`, alongside an exact even-parity spatial reflection ($i \leftrightarrow N+1-i$) subspace reduction (`16->10`, `64->36`, `256->136`) for analytical Fréchet/GRAPE gradient evaluation.

## 2. Reproducible Reference Baseline Generation (`baselines_submission.json`)

Command:
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 scripts/build_baselines.py --out baselines_submission.json
```

Optimization log:
```text
[baseline] tier1_ghz4_ideal trial 0: T_ref=13.5000 F_nom=0.9997743 F_rob=0.9997743
[baseline] tier1_ghz4_ideal trial 1: T_ref=13.5000 F_nom=0.9999999 F_rob=0.9999999
[baseline] tier1_ghz4_ideal: converged trial 1 | T_ref=13.5000 F_nom=0.99999991 F_rob=0.99999991
[baseline] tier2_ghz6_blockade trial 0: T_ref=24.0000 F_nom=0.9991330 F_rob=0.9991330
[baseline] tier2_ghz6_blockade trial 1: T_ref=24.0000 F_nom=0.9997338 F_rob=0.9997338
[baseline] tier2_ghz6_blockade: converged trial 1 | T_ref=24.0000 F_nom=0.99973385 F_rob=0.99973385
[baseline] tier3_ghz8_robust trial 0: T_ref=52.0000 F_nom=0.9990254 F_rob=0.9952565
[baseline] tier3_ghz8_robust: converged trial 0 | T_ref=52.0000 F_nom=0.99902541 F_rob=0.99525645
Wrote baselines_submission.json
Baseline verification: PASS | T_sum=89.500000
```

Determinism check:
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 scripts/build_baselines.py --out /tmp/baselines_run2.json
cmp -s baselines_submission.json /tmp/baselines_run2.json
# Exit code 0 (byte-for-byte identical)
```

## 3. Reproducible Challenger Optimization (`challenger_submission.json`)

Command:
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 scripts/optimize_ghz.py --out challenger_submission.json
```

Optimization log:
```text
[grape] tier1_ghz4_ideal Stage 1: feas=True T=8.4632 F_nom=0.9999639 F_rob=0.9999639
[grape] tier1_ghz4_ideal Final: T=7.961272 F_nom=0.99991295 F_rob=0.99991295
[grape] tier2_ghz6_blockade Stage 1: feas=True T=21.7859 F_nom=0.9998267 F_rob=0.9998267
[grape] tier2_ghz6_blockade Final: T=19.193994 F_nom=0.99951699 F_rob=0.99951699
[grape] tier3_ghz8_robust Final: T=40.307885 F_nom=0.99902004 F_rob=0.99583935
Wrote challenger_submission.json
Challenger verification: PASS | T_sum=67.463151
```

Determinism check:
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 scripts/optimize_ghz.py --out /tmp/challenger_run2.json
cmp -s challenger_submission.json /tmp/challenger_run2.json
# Exit code 0 (byte-for-byte identical)
```

## 4. Standalone Full-$2^N$ Verification (`src.check`)

Commands & outputs:
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m src.check baselines_submission.json
```
```text
=== rydberg-ghz-transfer-v1 Verification: baselines_submission.json ===
Tier                     K          T   T_target        F_nom        F_rob   Status
------------------------------------------------------------------------------------
tier1_ghz4_ideal        24  13.500000      10.80   0.99999991   0.99999991     PASS
tier2_ghz6_blockade     36  24.000000      19.20   0.99973385   0.99973385     PASS
tier3_ghz8_robust       64  52.000000      41.60   0.99902541   0.99525645     PASS
------------------------------------------------------------------------------------
Overall T_sum = 89.500000 (T_target_sum = 71.60) | Result: PASS
```

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m src.check --target challenger_submission.json
```
```text
=== rydberg-ghz-transfer-v1 Verification: challenger_submission.json ===
Tier                     K          T   T_target        F_nom        F_rob   Status
------------------------------------------------------------------------------------
tier1_ghz4_ideal        24   7.961272      10.80   0.99991295   0.99991295     PASS
tier2_ghz6_blockade     36  19.193994      19.20   0.99951699   0.99951699     PASS
tier3_ghz8_robust       48  40.307885      41.60   0.99902004   0.99583935     PASS
------------------------------------------------------------------------------------
Overall T_sum = 67.463151 (T_target_sum = 71.60) | Result: PASS
```

## 5. Unit Test Suite (`tests/test_rydberg.py`)

Command & output:
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m unittest discover -s tests -v
```
```text
test_analytical_grape_gradients_vs_finite_diff (test_rydberg.TestRydbergBenchmark.test_analytical_grape_gradients_vs_finite_diff)
Verify analytical GRAPE gradients against central finite differences. ... ok
test_expm_vs_solve_ivp_dop853 (test_rydberg.TestRydbergBenchmark.test_expm_vs_solve_ivp_dop853)
Verify exact expm propagator against independent DOP853 ODE integration. ... ok
test_reflection_symmetry_and_norm_preservation (test_rydberg.TestRydbergBenchmark.test_reflection_symmetry_and_norm_preservation)
Verify spatial reflection symmetry (i <-> N+1-i) and norm preservation. ... ok
test_submissions_pass_and_challenger_faster (test_rydberg.TestRydbergBenchmark.test_submissions_pass_and_challenger_faster)
Verify both baselines and challenger pass check.py with T_challenger < T_baseline. ... ok

----------------------------------------------------------------------
Ran 4 tests in 204.347s

OK
```
