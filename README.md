# Constrained Fine-Tuning of Language Models: Can the Method of Multipliers Estimate the Price of Forgetting?

EE 5239 Final Project codebase.

## Problem Formulation

$$\min_{\theta} L_{\text{task}}(\theta) \quad \text{s.t.} \quad g(\theta) = \|\theta - \theta_0\|_2 - r \le 0$$

- **Sign convention**: $\mu^* \ge 0$, so by the sensitivity theorem $\mu^* = -\frac{d L^*}{d r}$ (marginal task-loss reduction per unit increase in drift radius $r$).
- **Hypotheses tested**:
  - **H3 (Sensitivity)**: Converged Augmented Lagrangian multiplier $\mu^*$ approximates $-\frac{d L^*}{d r}$ estimated via finite differences across radii.
  - **H2 (Stability)**: The augmented quadratic term damps multiplier oscillation compared to plain primal-dual updates.
  - **H1 (Efficiency)**: Method of Multipliers reaches a target drift radius in fewer total gradient steps than sweeping an L2-SP $\lambda$ grid.
  - **H4 (Structure, optional)**: Per-layer radii $r_\ell = r \cdot \frac{\|\theta_{0,\ell}\|_2}{\|\theta_0\|_2}$ vs. a single global radius $r$.

### Implemented Methods
- `plain`: Unconstrained fine-tuning (calibrates $D = \|\theta_{\text{end}} - \theta_0\|_2$ and produces early-stopping trajectory checkpoints).
- `l2_sp`: Fixed quadratic penalty $L_{\text{task}}(\theta) + \frac{\lambda}{2}\|\theta - \theta_0\|_2^2$ over a $\lambda$ grid.
- `proj`: Projected optimizer (`sgd` exact Euclidean projection in optimizer geometry; `adamw` heuristic coordinate-rescaled projection).
- `aug_lag`: Method of Multipliers / Augmented Lagrangian (global or `per_layer=True`):
  $$L_c(\theta, \mu) = L_{\text{task}}(\theta) + \frac{1}{2c}\left(\max\{0, \mu + c \cdot g(\theta)\}^2 - \mu^2\right), \quad \mu \leftarrow \max\{0, \mu + c \cdot g(\theta)\}$$
- `primal_dual`: Plain primal-dual ablation ($L_{\text{task}}(\theta) + \mu \cdot g(\theta)$ without the augmented quadratic term).
- `lora`: Self-contained LoRA baseline for GPT-2 `Conv1D`/`Linear` layers with effective weight-drift tracking $\|\Delta W\|_2$.

---

## Progress & Verified Results So Far

### 1. Codebase & Test Suite
- Modular package under `src/constrained_ft/` (`convex/`, `lm/`, `analysis/`), YAML configs (`configs/laptop_dev.yaml`, `configs/msi_a40.yaml`), CLI runners (`scripts/`), and Slurm template (`scripts/slurm/msi_sweep.sh`) with atomic checkpoint/resume for 24-hour MSI sessions.
- **Test suite (`pytest -s tests/ -v` in CUDA `.venv`)**: **7/7 passing** — covers exact analytical gradient matching against PyTorch `autograd` (`aug_lag`, `l2_sp`, `primal_dual`), global & per-layer projections, convex KKT/L2-SP/H2 checks, and end-to-end GPU GPT-2 smoke tests including checkpoint/resume.

### 2. Convex Sanity Study (`outputs/convex_study/`)
Completed on strongly convex L2-regularized logistic regression with distribution shift ($\theta_0$ trained on pretraining split; $L_{\text{task}}$ on shifted adaptation split):
- **Unconstrained drift**: $D = 2.6402$; pretrain loss rises from `0.6140` at $\theta_0$ to `0.8228` unconstrained.
- **Sensitivity theorem verified**: Across active radii, $\max |\mu^*_{\text{AL}} - (-dL^*/dr)| = 1.45 \times 10^{-5}$; for non-binding radii ($r > D$), $\mu^* = 0.0$.
- **L2-SP equivalence verified**:
  - Squared penalty with $\lambda = \mu^*/r$ matches exact constrained $\theta^*(r)$ to $\|\theta - \theta^*\|_2 \le 7.45 \times 10^{-7}$.
  - Squared penalty with $\lambda = \mu^*$ (mismatched scaling) misses by up to `0.4974`.
  - Non-squared penalty with $\lambda_{\text{ns}} = \mu^*$ matches $\theta^*(r)$ to $\le 7.23 \times 10^{-7}$.
- **H2 stability verified** at $r = 0.5 D$ ($\mu^*_{\text{exact}} = 0.0647$): over the last 20 outer iterations with fixed-budget GD inner solves, $\text{std}(\mu) = 5.20 \times 10^{-11}$ for Augmented Lagrangian ($\mu_{\text{final}} = 0.0647$) vs. `0.4359` for plain primal-dual.
- Generated figures in `outputs/convex_study/`: `convex_sensitivity.png`, `convex_tradeoff.png`, `convex_l2sp_equivalence.png`, `convex_oscillation.png`.

### 3. GPT-2 Small Drift Calibration & Forgetting Check (`outputs/dev/plain_s0/`)
Completed unconstrained `gpt2` (124M) fine-tuning on Python code (`configs/laptop_dev.yaml`, `seed=0`, RTX 5070 Laptop GPU 8 GB):
- **Adaptation dataset**: `Nan-Do/code-search-net-python` (`apache-2.0`), `5,000` train docs (`2,596,271` tokens -> `10,141` windows of `256` tokens) and `500` val docs (`250,480` tokens -> `978` windows). *(Switched from legacy `code_search_net` / bare `wikitext` to Parquet-backed `Nan-Do/code-search-net-python` and `Salesforce/wikitext` for `datasets 5.2.0` compatibility.)*
- **Forgetting metrics**: `Salesforce/wikitext` (`wikitext-2-raw-v1`, test split, first `32,768` tokens in dev config) and `EleutherAI/lambada_openai` (`200` examples in dev config).
- **Measured unconstrained trajectory ($D = 13.8780$ at step 400)**:

| Step | Drift $\|\theta - \theta_0\|_2$ | Code Val Loss | WikiText-2 PPL | LAMBADA Acc | LAMBADA PPL |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.00 | 2.5287 | 25.63 | 36.0% | 17.73 |
| 100 | 9.41 | 1.7541 | 32.85 | 27.0% | 27.35 |
| 200 | 12.50 | 1.6854 | 37.12 | 17.5% | 39.22 |
| 300 | 13.67 | 1.6549 | 39.15 | 18.0% | 47.18 |
| 400 | **13.88** | **1.6503** | **39.72** | **16.0%** | **49.34** |

Forgetting is clearly measurable across both metrics (`WikiText PPL` +55%, `LAMBADA Acc` -20 pp), confirming strong signal for the constrained sweeps.

---

## Repository Structure

```text
├── configs/
│   ├── laptop_dev.yaml          # RTX 5070 (8 GB VRAM) dev configuration
│   └── msi_a40.yaml             # MSI A40/L40s (48 GB VRAM) full sweep configuration
├── src/constrained_ft/
│   ├── convex/                  # Logistic regression problem, KKT/AL/PD/L2-SP/Proj solvers, study
│   ├── lm/                      # ReferenceAnchor, LoRA, data loaders, evals, checkpointing, trainer
│   └── analysis/                # Multi-seed aggregation, H1/H2/H3 metrics, matplotlib plots
├── scripts/
│   ├── run_convex_study.py
│   ├── run_lm_experiment.py
│   ├── run_sweep.py             # Resumable sweep runner (calibrates D, runs all arms)
│   ├── analyze_results.py       # Generates summary CSVs/JSON and figures
│   └── slurm/msi_sweep.sh       # MSI Slurm batch script with --requeue
└── tests/                       # Unit & GPU smoke tests
```

---

## Environment Setup

### Local Laptop (Windows, RTX 5070 Laptop GPU 8 GB)
Python 3.12 `.venv` with CUDA PyTorch (`2.11.0+cu128`, `transformers 5.25.0`, `datasets 5.2.0`):
```powershell
uv venv .venv --python 3.12
.\.venv\Scripts\Activate.ps1
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install -r requirements.txt
```

### MSI Cluster (A40 / L40s 48 GB)
Use [scripts/slurm/msi_sweep.sh](scripts/slurm/msi_sweep.sh), which runs `scripts/run_sweep.py` with automatic checkpoint/resume across 24-hour walltime boundaries.

---

## Commands

```bash
# 1. Convex sanity study
python scripts/run_convex_study.py --out-dir outputs/convex_study

# 2. Unit & GPU smoke tests
pytest -s tests/ -v

# 3. Single LM experiment (e.g., plain baseline or AugLag vs. Primal-Dual check)
python scripts/run_lm_experiment.py --config configs/laptop_dev.yaml --method plain --seed 0 --out-dir outputs/dev/plain_s0
python scripts/run_lm_experiment.py --config configs/laptop_dev.yaml --method aug_lag --radius 6.94 --c 1.0 --seed 0 --out-dir outputs/dev/al_r6.94_c1_s0
python scripts/run_lm_experiment.py --config configs/laptop_dev.yaml --method primal_dual --radius 6.94 --seed 0 --out-dir outputs/dev/pd_r6.94_s0

# 4. Full sweep & analysis
python scripts/run_sweep.py --config configs/msi_a40.yaml --out-dir outputs/msi_sweep
python scripts/analyze_results.py --sweep-dir outputs/msi_sweep --out-dir outputs/msi_sweep/analysis
```

## Next Steps
1. Tune `aug_lag` penalty parameter $c$ and verify H2 damping vs. `primal_dual` at $r = 0.5 D \approx 6.94$ on `laptop_dev.yaml`.
2. Run the core dev sweep (`plain`, `aug_lag`, `proj_adamw`, `primal_dual`) locally to validate H3 sensitivity curves before launching the full 3-seed sweep on MSI.
3. Run the full MSI sweep (`configs/msi_a40.yaml`) including `proj_sgd`, `l2_sp`, `lora`, and optional H4 (`--include-per-layer`) / weak-shift contrast domain.
