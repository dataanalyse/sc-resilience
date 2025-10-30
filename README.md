# Transformer Time-Series Forecasting for Supply Chain Resilience

## Overview
This project trains and evaluates a **Seq2Seq Transformer** that forecasts 3 resilience indicators per timestep (Healthy%, LCC, Efficiency) from simulated network data.
Each simulation is controlled by parameters: network size, average degree, severity, infection, and recovery probabilities.

### Key Features
- **Condition vector** `cond = [N/500, deg/8, sev, pi, pr]` fused at every decoder step.
- **Delta decoding (`use_delta=True`)** prevents hand-off spikes by predicting residuals.
- **Scheduled sampling**: mixes ground-truth with autoregressive feedback during training.
- **Masked MSE loss**, optional derivative and early-step weighting losses.
- **Attention map visualization** (optional in inference).

---

## Data Layout
Each `.npy` file contains shape `(T, 3)` → `[Healthy%, LCC, Efficiency]`.

Example filename:
```
scale_free_N500_deg8_sev0.3_pi0.4_pr0.8_ss5_rep0_series.npy
```
Parameters are parsed from filenames during data loading.

---

## Directory Structure
```
sc-resilience/
├── train_seq_transformer_head.py    # training entrypoint
├── per_head_test_n700.py            # inference script
├── out_experiment_finer_time_slice/ # simulated .npy series
├── checkpoints/
│   ├── best_fused.pt                # trained model checkpoint
│   └── norm_stats.json              # normalization stats
└── test_plots/                      # saved inference plots
```

---

## Setup
```bash
pip install torch numpy pandas matplotlib
```

---

## Training
```bash
python train_seq_transformer_head.py
```

### What it does
- Scans `out_experiment_finer_time_slice/` for `.npy` data files.
- Computes normalization stats and saves to `checkpoints/norm_stats.json`.
- Trains transformer with condition fusion and delta decoding.
- Saves best model as `checkpoints/best_fused.pt`.

### Key Configuration Notes
- `use_delta=True` for stable delta decoding.
- `cond_proj` and `dec_in_fuse` layers enable per-step conditioning.
- Scheduled sampling probability decays with epochs.
- Learning rate scheduling via `ReduceLROnPlateau`.

### Optional Loss Extensions
- Early-step weighting:
  ```python
  w = torch.exp(-0.08 * t).view(1, Tf, 1)
  loss = ((diff**2) * mask * w).sum() / (mask * w).sum()
  ```
- Derivative loss (smoothness):
  ```python
  d_pred = out[:,1:] - out[:,:-1]
  d_true = tgt[:,1:] - tgt[:,:-1]
  loss += 0.3 * ((d_pred - d_true)**2).mean()
  ```

---

## Inference
```bash
python per_head_test_n700.py
```

### What it does
- Loads `best_fused.pt` and `norm_stats.json`.
- Parses `cond` from filename.
- Runs autoregressive inference with delta decoding.
- Evaluates forecast-only MSE and bucketed MSE.
- Saves plots for Healthy%, LCC, and Efficiency.

Example output:
```
cond:N 500.0, DEG 8.0, SEV 0.3, PI 0.4, PR 0.2
Forecast-only MSE: 0.047233
Saved: test_plots/scale_free_N500_deg8_sev0.3_pi0.4_pr0.2_pred.png
```

---

## Troubleshooting

| Issue | Cause | Fix |
|-------|--------|-----|
| `NaN` loss | invalid masks or Inf gradients | Use masked loss, grad clip=1.0 |
| Sudden jump at handoff | inconsistent delta usage | Ensure `use_delta=True` in both train & inference |
| Flat response to PR changes | `cond` not passed or fused | Pass `cond` every decoder step |
| Low MSE but poor plot | averaged over past+future | Compute forecast-only & bucketed MSE |

---

## Reproducibility
- Set `torch.manual_seed(42)` and `np.random.seed(42)`.
- Use fixed train/val/test split (537/115/116 default).
- Keep both checkpoints:
  - `best.pt` → baseline (unconditioned)
  - `best_fused.pt` → conditioned + delta decoding

---

## Run Summary

**Train:**  
```bash
python train_seq_transformer_head.py
```
Generates `best_fused.pt` and `norm_stats.json`.

**Infer:**  
```bash
python per_head_test_n700.py
```
Uses model & stats to evaluate and visualize predictions.

---

## Citation
If you use this repo, please cite it as:
```
@software{sc_resilience_transformer,
  title={Transformer for Simulated Supply-Chain Resilience Forecasting},
  author={Sankaran, Ram},
  year={2025},
  url={https://github.com/<your_repo_url>}
}
```
