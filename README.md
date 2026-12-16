# rydberg-ghz-transfer-v1

**Time-Optimal Robust GHZ State Preparation in 1D Rydberg Atom Chains**

A self-contained Physics Commons benchmark repository for synthesizing minimum-duration, amplitude-error-robust control pulses that prepare the $N$-atom Rydberg-blockade Néel GHZ state
$$|\text{GHZ}_N^{\text{Néel}}\rangle = \frac{1}{\sqrt{2}}\left(|0101\dots\rangle + |1010\dots\rangle\right)$$
starting from $|0\cdots 0\rangle$ under exact full-$2^N$ coherent Rydberg-chain dynamics.

## Physical Model

The piecewise-constant Hamiltonian on segment $k \in \{1, \dots, K\}$ of duration $\Delta t_k$ is:
$$H(\Omega_k, \varphi_k, \Delta_k) = \sum_{i=1}^N \left[\frac{\Omega_k}{2}\left(e^{i\varphi_k}|0\rangle\langle 1|_i + e^{-i\varphi_k}|1\rangle\langle 0|_i\right) - \Delta_k n_i\right] + \sum_{1 \le i < j \le N} \frac{V_1}{|i-j|^6} n_i n_j$$
with $\Omega_{\max} = 1.0$ (time in units of $1/\Omega_{\max}$), $0 \le \Omega_k \le \Omega_{\max}$, $-\pi \le \varphi_k \le \pi$, $|\Delta_k| \le \Delta_{\max}$, $\Delta t_k \ge \Delta t_{\min}$, and $1 \le K \le K_{\max}$.

For `tier3_ghz8_robust`, pulses must additionally satisfy static Rabi amplitude robustness ($\Omega \to (1 \pm \epsilon)\Omega$ with $\epsilon = 0.02$):
$$\mathcal{F}_{\text{rob}} = \frac{1}{2}\left[\mathcal{F}((1-\epsilon)\Omega) + \mathcal{F}((1+\epsilon)\Omega)\right] \ge 0.995.$$

## Benchmark Tiers (`instances.json`)

| Tier | $N$ | $V_1$ | $\Delta_{\max}$ | $K_{\max}$ | $\Delta t_{\min}$ | $T_{\text{target}}$ | $\mathcal{F}_{\text{target}}$ | $\epsilon$ | $\mathcal{F}_{\text{rob,min}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tier1_ghz4_ideal` | 4 | 20.0 | 5.0 | 24 | 0.02 | 10.80 | 0.9999 | 0.00 | 0.9999 |
| `tier2_ghz6_blockade` | 6 | 15.0 | 5.0 | 36 | 0.02 | 19.20 | 0.9995 | 0.00 | 0.9995 |
| `tier3_ghz8_robust` | 8 | 12.0 | 6.0 | 64 | 0.02 | 41.60 | 0.9990 | 0.02 | 0.9950 |

The explicit per-tier target durations $T_{\text{target}}$ (`10.80`, `19.20`, `41.60`; $T_{\text{target,sum}} = 71.60$) are set 20% below the converged smooth reference baseline (`13.50`, `24.00`, `52.00`; $T_{\text{sum}} = 89.50$), excluding trivial `0.9999 * dt` rescalings.

## Open Question

Minimize total pulse duration $T = \sum_{k=1}^K \Delta t_k$ per tier (and overall $T_{\text{sum}}$) subject to all control bounds ($\Delta t_k \ge \Delta t_{\min}$, $0 \le \Omega_k \le \Omega_{\max}$, $-\pi \le \varphi_k \le \pi$, $|\Delta_k| \le \Delta_{\max}$, $1 \le K \le K_{\max}$) and each tier's nominal and robust fidelity thresholds ($\mathcal{F}_{\text{nom}} \ge \mathcal{F}_{\text{target}}$ and $\mathcal{F}_{\text{rob}} \ge \mathcal{F}_{\text{rob,min}}$), achieving $T \le T_{\text{target}}$ per tier and improving upon the current challenger (`T_sum = 67.463151`).

## Repository Layout

- `instances.json` — Benchmark tier specifications and constraints.
- `src/hamiltonian.py` — Exact full-$2^N$ Rydberg Hamiltonian, `scipy.linalg.expm` propagator, exact reflection-symmetric subspace reduction, and analytical Fréchet/GRAPE gradients.
- `src/check.py` — Deterministic standalone verifier (`python3 -m src.check <submission.json>`).
- `scripts/build_baselines.py` — Smooth adiabatic/counterdiabatic-inspired baseline generator (`baselines_submission.json`).
- `scripts/optimize_ghz.py` — Multi-start time-optimal GRAPE / L-BFGS-B solver (`challenger_submission.json`).
- `tests/test_rydberg.py` — `unittest` suite (`expm` vs `DOP853`, analytical vs finite-difference gradients, reflection symmetry, norm preservation, and submission verification).
- `trajectory/redacted_trajectory.md` — Benchmark construction and verification log.
- `SHA256SUMS` — Cryptographic checksums of repository artifacts.

## Usage

```bash
# Verify a submission (use --target to also enforce T <= T_target)
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m src.check baselines_submission.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m src.check --target challenger_submission.json

# Run unit tests
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m unittest discover -s tests -v
```

## Tools Used

Gemini 4 Hydrogen (Medium) via Google Antigravity CLI (`agy`) and Python (NumPy, SciPy).
