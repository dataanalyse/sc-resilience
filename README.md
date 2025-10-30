# Transformer Time-Series Forecasting for Supply Chain Resilience

## 1. Overview
This project trains and evaluates a **Seq2Seq Transformer** that forecasts 3 resilience indicators per timestep — **Healthy%**, **LCC**, and **Efficiency** — from simulated network data.  
Each simulation is controlled by parameters: network size (N), average degree (deg), disruption severity, infection probability (pi), and recovery probability (pr).

### Key Features
- **Condition vector** `cond = [N/500, deg/8, sev, pi, pr]` injected each decoder step.  
- **Delta decoding (`use_delta=True`)** — predicts residuals, stabilizing transitions.  
- **Scheduled sampling** — mixes ground truth and autoregressive feedback.  
- **Masked MSE loss**, with optional early-step weighting and derivative loss.  
- **Visualization tools** to inspect individual runs before training.

---

## 2. Workflow Summary

### Step 1️⃣ – Run Supply Chain Simulation
This step generates the time-series `.npy` files that form the training dataset.

```bash
python run_supply_chain_experiment.py
```

- The script simulates network disruptions using parameter grids such as:
  ```python
  PARAM_GRID = {
      "N": [100, 300, 500],
      "network_type": ["scale_free"],
      "avg_degree": [2, 4, 6, 8],
      "disruption_severity": [0.10, 0.30, 0.50, 0.70],
      "p_infection": [0.20, 0.40, 0.60, 0.80],
      "p_recovery": [0.20, 0.40, 0.60, 0.80],
  }
  ```
- Each simulation outputs a file like:
  ```
  scale_free_N500_deg8_sev0.3_pi0.4_pr0.8_ss5_rep0_series.npy
  ```
- Files are saved under:
  ```
  out_experiment_finer_time_slice/
  ```

### Step 2️⃣ – Inspect the Generated Records
Before training, visually inspect generated time-series using:
```bash
python view_record.py
```
This script allows you to:
- Plot individual `.npy` files to check curve smoothness and step behavior.
- Verify that Healthy%, LCC, and Efficiency curves behave as expected (drop and recovery).

Example output plot:
```
Healthy% (blue) → LCC (green) → Efficiency (red)
```

---

## 3. Train the Transformer
Once data is verified, train the model:

```bash
python train_seq_transformer_head.py
```

### What it does
- Scans `out_experiment_finer_time_slice/` for `.npy` files.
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

## 4. Inference and Evaluation
```bash
python per_head_test_n700.py
```

### What it does
- Loads `best_fused.pt` and `norm_stats.json`.
- Parses condition parameters from filename.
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

## 5. Directory Structure
```
sc-resilience/
├── run_supply_chain_experiment.py    # simulation generator
├── view_record.py                    # visualize generated .npy files
├── train_seq_transformer_head.py     # transformer training
├── per_head_test_n700.py             # inference & plotting
├── out_experiment_finer_time_slice/  # generated data
├── checkpoints/
│   ├── best_fused.pt                 # trained model checkpoint
│   └── norm_stats.json               # normalization stats
└── test_plots/                       # inference plots
```

---

## 6. Troubleshooting

| Issue | Cause | Fix |
|-------|--------|-----|
| `NaN` loss | invalid masks or Inf gradients | Use masked loss, grad clip=1.0 |
| Sudden jump at handoff | inconsistent delta usage | Ensure `use_delta=True` in both train & inference |
| Flat response to PR changes | `cond` not passed or fused | Pass `cond` every decoder step |
| Low MSE but poor plot | averaged over past+future | Compute forecast-only & bucketed MSE |

---

## 7. Reproducibility
- Set `torch.manual_seed(42)` and `np.random.seed(42)`.
- Use fixed train/val/test split (537/115/116 default).
- Keep both checkpoints:
  - `best.pt` → baseline (unconditioned)
  - `best_fused.pt` → conditioned + delta decoding

---

## 8. Run Summary

**1️⃣ Generate simulations:**  
```bash
python run_supply_chain_experiment.py
```

**2️⃣ Visualize results:**  
```bash
python view_record.py
```

**3️⃣ Train model:**  
```bash
python train_seq_transformer_head.py
```

**4️⃣ Run inference:**  
```bash
python per_head_test_n700.py
```

---

## 9. Citation
If you use this repo, please cite it as:
```
@software{sc_resilience_transformer,
  title={Transformer for Simulated Supply-Chain Resilience Forecasting},
  author={Sankaran, Ram},
  year={2025},
  url={https://github.com/<your_repo_url>}
}
```
