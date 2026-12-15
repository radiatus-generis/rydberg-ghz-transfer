# Benchmark Trajectory Summary (`rydberg-ghz-transfer-v1`)

## 1. Objective & Physical Formulation
Constructed a self-contained Physics Commons benchmark for time-optimal, amplitude-error-robust GHZ state preparation in 1D Rydberg atom chains ($N \in \{4, 6, 8\}$, $\Omega_{\max}=1.0$, $1/|i-j|^6$ van der Waals interactions).

- **Target State Resolution**: Under the blockade parameters $V_1 = (20.0, 15.0, 12.0)$ and $\Delta_{\max} = (5.0, 5.0, 6.0)$ with $K_{\max} = (24, 36, 48)$ piecewise-constant segments, $|1\cdots 1\rangle$ is separated by $\Delta E = V_1 - \Delta_{\max} = 15.0$ per nearest-neighbor bond on `tier1` (capping each segment's blockade rotation to $\le 2\arctan(1/15) \approx 0.133\text{ rad}$ and saturating `K=24` at $\mathcal{F} \approx 0.8836$). Following user confirmation, the target state was set to the standard blockade-free Néel GHZ state $|\text{GHZ}_N^{\text{Néel}}\rangle = \frac{1}{\sqrt{2}}(|0101\dots\rangle + |1010\dots\rangle)$.
- **Exact Symmetry Acceleration**: Implemented exact full-$2^N$ `scipy.linalg.expm` propagation and verification in `src/hamiltonian.py` and `src/check.py`, alongside an exact even-parity spatial reflection ($i \leftrightarrow N+1-i$) subspace reduction (`16->10`, `64->36`, `256->136`) for fast analytical Fréchet/GRAPE gradient evaluation (`< 1e-14` difference vs. full-$2^N$).

## 2. Verification & Speedup Results

| Tier | $T_{\text{baseline}}$ | $T_{\text{challenger}}$ | Speedup | $\mathcal{F}_{\text{nom}}$ (Chal.) | $\mathcal{F}_{\text{rob}}$ (Chal.) | Status |
|---|---:|---:|---:|---:|---:|---|
| `tier1_ghz4_ideal` | 13.500000 | 8.762879 | 35.09% | 0.99990932 | 0.99990932 | PASS |
| `tier2_ghz6_blockade` | 24.000000 | 18.302688 | 23.74% | 0.99952282 | 0.99952282 | PASS |
| `tier3_ghz8_robust` | 37.033905 | 36.996533 | 0.10% | 0.99901002 | 0.99501005 | PASS |
| **Overall (`T_sum`)** | **74.533905** | **64.062101** | **14.05%** | — | — | **PASS** |

## 3. Test Suite Summary (`tests/test_rydberg.py`)
All 4 `unittest` checks passed (`Ran 4 tests in 168.169s - OK`):
1. `test_expm_vs_solve_ivp_dop853`: Exact `expm` propagator vs. independent `DOP853` (`rtol=1e-12, atol=1e-13`).
2. `test_analytical_grape_gradients_vs_finite_diff`: Analytical GRAPE gradients wrt $(\Delta t_k, \Omega_k, \varphi_k, \Delta_k)$ vs. central finite differences (`rel_err < 1e-7`) for both nominal and $\pm 2\%$ scaled drives.
3. `test_reflection_symmetry_and_norm_preservation`: Spatial reflection invariance and unit norm preservation (`< 1e-13`).
4. `test_submissions_pass_and_challenger_faster`: Full-$2^N$ `src.check` verification of `baselines_submission.json` and `challenger_submission.json` with $T_{\text{challenger}} < T_{\text{baseline}}$ on every tier.
