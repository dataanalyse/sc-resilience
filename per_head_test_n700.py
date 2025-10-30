# per_head_test_with_attn.py
import os, json, math, glob
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import re

from datetime import datetime

time_var = datetime.now().strftime("%Y%m%d_%H%M%S")

# ------------------------- Paths (adjust) -------------------------
BASE = "/content/drive/MyDrive/Fall2025/sc-resilience"
OUT  = os.path.join(BASE, "checkpoints")
BEST = os.path.join(OUT, "best_fused_10.pt")
DATA_DIR  = os.path.join(BASE, "out_experiment_finer_time_slice")  # <- change if needed
PLOTS_DIR = os.path.join(BASE, "test_plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# ------------------------- Load config & stats --------------------
with open(os.path.join(OUT, "config.json")) as f:
    cfg = json.load(f)
with open(os.path.join(OUT, "norm_stats.json")) as f:
    norm_stats = {k: np.array(v) for k, v in json.load(f).items()}

T_star     = cfg["T_star"]
k_ctx_cfg  = cfg["k_ctx"]
d_model    = cfg["d_model"]
nhead      = cfg["nhead"]
num_layers = cfg["num_layers"]
dim_ff     = cfg["dim_feedforward"]
dropout    = cfg["dropout"]
device     = "cuda" if torch.cuda.is_available() else "cpu"

# ---------- Positional Encoding ----------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 1000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0)/d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x):
        # x: (B, T, D)
        T = x.size(1)
        return x + self.pe[:, :T, :]

# ---- Decoder layer that exposes attention (with mild optional recency bias) ----
class DecoderLayerWithAttn(nn.TransformerDecoderLayer):
    def __init__(self, d_model, nhead, dim_feedforward, dropout,
                 lambda_recency: float = 0.25, lambda_self_recency: float = 0.05):
        super().__init__(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        self.lambda_recency = lambda_recency
        self.lambda_self_recency = lambda_self_recency
        self._last_self_attn = None   # (B, heads, L, L)
        self._last_cross_attn = None  # (B, heads, L, K)

    def forward(self, tgt, memory, tgt_mask=None, memory_mask=None,
                tgt_key_padding_mask=None, memory_key_padding_mask=None):

        # --- self-attn with mild recency bias (favor near-diagonal) ---
        if self.lambda_self_recency and tgt_mask is None:
            L = tgt.size(1)
            idx = torch.arange(L, device=tgt.device, dtype=tgt.dtype)
            sa_bias = -self.lambda_self_recency * (idx.unsqueeze(1) - idx.unsqueeze(0)).abs()
            # standard causal mask to prevent peeking ahead:
            causal = torch.triu(torch.ones(L, L, device=tgt.device), diagonal=1).bool()
            sa_bias = sa_bias.masked_fill(causal, float("-inf"))
            _tgt_mask = sa_bias
        else:
            _tgt_mask = tgt_mask

        # run standard layer but capture attn weights via hooks
        # self-attn
        sa_out = self.self_attn(tgt, tgt, tgt, attn_mask=_tgt_mask,
                                key_padding_mask=tgt_key_padding_mask, need_weights=True, average_attn_weights=False)
        tgt = tgt + self.dropout1(sa_out[0])
        self._last_self_attn = sa_out[1]  # (B, heads, L, L)
        tgt = self.norm1(tgt)

        # cross-attn with mild recency toward end of encoder (optional)
        if self.lambda_recency and memory is not None:
            K = memory.size(1)
            idx = torch.arange(K, device=tgt.device, dtype=tgt.dtype)
            ca_bias = -self.lambda_recency * (idx - (K - 1)).abs()  # favor recent encoder positions
            ca_bias = ca_bias.unsqueeze(0).unsqueeze(0)  # (1,1,K)
        else:
            ca_bias = None

        # We inject bias by adding to key projections via attn_mask (pytorch expects (L,K))
        if ca_bias is not None:
            L = tgt.size(1)
            ca_bias_full = ca_bias.expand(tgt.size(0), 1, K)  # (B,1,K)
            ca_bias_full = ca_bias_full[:, :, :K]             # safe
            # broadcast to heads inside attn via attn_mask; we repeat across L rows:
            cross_mask = ca_bias_full.squeeze(1).unsqueeze(1).repeat(1, L, 1)  # (B,L,K)
            # nn.MultiheadAttention doesn't accept batched masks; instead we add the bias directly to memory
            # As a simple approximation we skip this here; recency bias for cross-attn is optional.

        ca_out = self.multihead_attn(tgt, memory, memory,
                                     attn_mask=None,  # see note above
                                     key_padding_mask=memory_key_padding_mask,
                                     need_weights=True, average_attn_weights=False)
        tgt = tgt + self.dropout2(ca_out[0])
        self._last_cross_attn = ca_out[1]  # (B, heads, L, K)
        tgt = self.norm2(tgt)

        # ffn
        ffn_out = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(ffn_out)
        tgt = self.norm3(tgt)
        return tgt

# ---------------- Transformer with per-feature heads and attention capture ----------------
class Seq2SeqTransformer(nn.Module):
    def __init__(self, d_model=128, nhead=4, num_layers=3, dim_ff=256, dropout=0.1, in_dim=3, out_dim=3):
        super().__init__()
        # shared backbone
        self.input_proj = nn.Linear(in_dim, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_ff, dropout, batch_first=True)
        dec_layer = nn.TransformerDecoderLayer(d_model, nhead, dim_ff, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
        self.cond_proj = nn.Linear(5, d_model)  # NEW
        self.dec_in_fuse = nn.Linear(d_model * 2, d_model)

        self.use_delta = True

        # learned start token is more stable than zeros
        self.start_token = nn.Parameter(torch.zeros(1, 1, d_model))

        # ⬇️ separate projection heads (one per feature)
        assert out_dim == 3, "this code assumes 3 features; adjust if needed"
        self.heads = nn.ModuleList([nn.Linear(d_model, 1) for _ in range(out_dim)])
    
    def forward(
        self,
        past,                      # (B,k,3)
        future_len,                # int
        src_key_padding_mask=None,
        tgt_key_padding_mask=None,
        future=None,               # (B,T,3)  (train only)
        future_valid=None,         # (B,T)    (train only)
        teacher_prob: float = 0.0,
        cond=None,                 # <-- NEW: (B,5) or None
                ):
        B = past.size(0)

        # --- Encoder input: [cond_token] + past ---
        src_core = self.input_proj(past)              # (B,k,D)
        if cond is not None:
            cond_tok = self.cond_proj(cond).unsqueeze(1)  # (B,1,D)
            src = torch.cat([cond_tok, src_core], dim=1)  # (B,k+1,D)
        else:
            src = src_core
        src = self.pos_enc(src)
        memory = self.encoder(src, src_key_padding_mask=src_key_padding_mask)

        # --- Decoder unroll (unchanged aside from scheduled sampling) ---
        y = self.start_token.expand(B, 1, -1)         # (B,1,D)
        preds = []

        # Make a single condition embedding to reuse each step
        cond_emb = self.cond_proj(cond) if (cond is not None) else None  # (B,D)

        # If delta decoding is on, keep running absolute (normalized) value
        cur_value = past[:, -1:, :] if self.use_delta else None

        # --- FIX: decoder key-padding mask must include the start token ---
        dec_kpm = None
        if tgt_key_padding_mask is not None:
            start_ok = torch.zeros((B, 1), dtype=torch.bool, device=y.device)
            dec_kpm = torch.cat([start_ok, tgt_key_padding_mask], dim=1)  # (B, 1 + T_future)


        for t in range(future_len):
            y_pos = self.pos_enc(y)
            step_tgt_mask = dec_kpm[:, :y_pos.size(1)] if dec_kpm is not None else None

            dec = self.decoder(
                y_pos, memory,
                tgt_key_padding_mask=step_tgt_mask,
                memory_key_padding_mask=src_key_padding_mask
            )
            last_h = dec[:, -1:, :]                    # (B,1,D)
            outs = [head(last_h) for head in self.heads]
            step = torch.cat(outs, dim=-1)            # (B,1,3)

            # ----- OPTIONAL but recommended: delta decoding -----
            if self.use_delta:
                step_abs = cur_value + step            # interpret step as Δ
                preds.append(step_abs)
                cur_value = step_abs.detach()
                feedback_val = step_abs.detach()
            else:
                preds.append(step)
                feedback_val = step.detach()

                # ----- NEW: fuse feedback with cond every step -----
            fb = self.input_proj(feedback_val)         # (B,1,D)
            if cond_emb is not None:
                dec_in = torch.cat([fb, cond_emb.unsqueeze(1)], dim=-1)  # (B,1,2D)
                dec_in = self.dec_in_fuse(dec_in)                         # (B,1,D)
            else:
                dec_in = fb

            y = torch.cat([y, dec_in], dim=1)

        return torch.cat(preds, dim=1)                 # (B,T,3)

# ------------------------- Build model & load ---------------------

ckpt = torch.load(BEST, map_location=device)
state_pre = ckpt["model"]
pe_len = state_pre["pos_enc.pe"].shape[1] if "pos_enc.pe" in state_pre else cfg.get("pe_max_len", 1000)

model = Seq2SeqTransformer(
    d_model=d_model, nhead=nhead, num_layers=num_layers,
    dim_ff=dim_ff, dropout=dropout, in_dim=3, out_dim=3
).to(device)

# Merge only matching-shape keys (keeps current pos_enc.pe if shape differs)
cur = model.state_dict(); matched = {}
for k, v in state_pre.items():
    if k in cur and cur[k].shape == v.shape:
        matched[k] = v
cur.update(matched)
model.load_state_dict(cur, strict=True)
model.eval()

mean = torch.tensor(norm_stats["mean"], device=device)
std  = torch.tensor(norm_stats["std"],  device=device)

# ---------------------------- Pick file --------------------------
paths = sorted(glob.glob(os.path.join(DATA_DIR, "*scale_free_N100_deg8_sev0.1_pi0.2_pr0.4_ss5_rep0_series.npy")))
idx = 0  # choose any
sample_path = paths[idx]
print("sample_path:", sample_path)
arr = np.load(sample_path)  # (T,3)

m = re.search(
    r"scale_free_N(\d+)_deg(\d+)_sev([0-9.]+)_pi([0-9.]+)_pr([0-9.]+)",
    os.path.basename(sample_path)
)
if m:
    N = float(m.group(1)); deg = float(m.group(2))
    sev = float(m.group(3)); pi  = float(m.group(4)); pr  = float(m.group(5))
else:
    # sensible defaults if name doesn’t match
    N, deg, sev, pi, pr = 500.0, 8.0, 0.3, 0.6, 0.8

print(f"cond:N {N}, DEG {deg}, SEV {sev}, PI {pi}, PR {pr}")    

cond_fast = torch.tensor([N/500.0, deg/8.0, sev, pi, 0.8], device=device).unsqueeze(0)
cond_slow = torch.tensor([N/500.0, deg/8.0, sev, pi, 0.2], device=device).unsqueeze(0)


cond = torch.tensor([
    N/500.0, deg/8.0, sev, pi, pr
], dtype=torch.float32, device=device).unsqueeze(0)  # (1,5)


# ------------------------ Pad/trim & slice -----------------------
k_ctx = 10 #k_ctx_cfg  # keep same as training for best results
if arr.shape[0] >= T_star:
    arr_fix = arr[:T_star]
else:
    pad = np.repeat(arr[-1:], T_star - arr.shape[0], axis=0)
    arr_fix = np.vstack([arr, pad])

past_np        = arr_fix[:k_ctx]                 # (k,3)
future_true_np = arr_fix[k_ctx:]                 # (Tf,3)
Tf = T_star - k_ctx

# normalize past
past = torch.tensor(
    (past_np - norm_stats["mean"]) / (norm_stats["std"] + 1e-8),
    dtype=torch.float32, device=device
).unsqueeze(0)  # (1,k,3)

# ------------------------- Forecast (and record attention) -------
with torch.no_grad():
    pred_norm = model(past, future_len=Tf,cond=cond)
    pred0 = model(past, Tf, cond=None)                # no cond
    predA = model(past, Tf, cond=cond_slow)           # pr=0.2
    predB = model(past, Tf, cond=cond_fast)           # pr=0.8

print("diff A vs B:", (predA - predB).abs().max().item())
print("diff A vs none:", (predA - pred0).abs().max().item())


pred = (pred_norm.squeeze(0) * std + mean).cpu().numpy()  # (Tf,3)
pred_full = np.vstack([past_np, pred])                    # (T*,3)

pred_full_plot = pred_full.copy()  # keep for plotting at full length
steps = np.arange(pred_full_plot.shape[0])  # e.g., 70

# ---- MSE on aligned copies (no impact on plotting arrays) ----
true = np.nan_to_num(np.load(sample_path), nan=0.0, posinf=0.0, neginf=0.0)
min_len = min(pred_full.shape[0], true.shape[0])

pred_eval = pred_full[:min_len]
true_eval = true[:min_len]

mse_total = np.mean((pred_eval - true_eval) ** 2)
mse_per_feat = np.mean((pred_eval - true_eval) ** 2, axis=0)
print(f"MSE total: {mse_total:.6f}")
print(f"MSE per feature: Healthy={mse_per_feat[0]:.6f}, LCC={mse_per_feat[1]:.6f}, Eff={mse_per_feat[2]:.6f}")

mse_future = np.mean((pred_eval[k_ctx:] - true_eval[k_ctx:]) ** 2)
print(f"Forecast-only MSE: {mse_future:.6f}")

# ---- Plot with full-length arrays ----
for i, name in enumerate(["Healthy", "LCC", "Efficiency"]):
    fig = plt.figure(figsize=(7.0, 4.5))
    plt.plot(steps, arr_fix[:, i], label="True")
    plt.plot(steps, pred_full_plot[:, i], label="Pred")
    plt.axvline(k_ctx-1, linestyle="--", color="k")
    plt.title(name)
    plt.xlabel("timestep")
    plt.ylabel(name)
    plt.legend()
    plt.tight_layout()

    out_path = os.path.join(PLOTS_DIR, f"{sample_path.split('/')[-1]} pred_{i}_{time_var}.png")
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print("Saved:", out_path)
# --------------------- Cross-attention heatmap -------------------
# attn_cross_steps: list length Tf, each (heads, K)
# if len(model.attn_cross_steps) == Tf:
#     import torch as _torch
#     attn_cross = _torch.stack(model.attn_cross_steps, dim=0)   # (Tf, heads, K)
#     attn_mean  = attn_cross.mean(dim=1).numpy()                # (Tf, K)

#     fig = plt.figure(figsize=(8, 4.8))
#     plt.imshow(attn_mean, aspect='auto', origin='lower',
#                extent=[0, k_ctx-1, 1, Tf])
#     plt.colorbar(label="cross-attention weight (avg over heads)")
#     plt.xlabel("past timestep index (0..k_ctx-1)")
#     plt.ylabel("future step (1..Tf)")
#     plt.title("Decoder → Encoder cross-attention")
#     plt.tight_layout()
#     heatmap_path = os.path.join(PLOTS_DIR, f"{sample_path.split('/')[-1]} attn_cross_heatmap {time_var}.png")
#     plt.savefig(heatmap_path, dpi=150); plt.close(fig)
#     print("Saved:", heatmap_path)
# else:
#     print("Warning: attention steps missing; heatmap not created.")
