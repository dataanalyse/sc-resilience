
# ---------------- train_seq_transformer.py ----------------
import os, glob, json, math, random
from dataclasses import dataclass, asdict
from typing import List, Tuple, Dict

import numpy as np,math
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

# ---------------- CONFIG ----------------
@dataclass
class Config:
    data_dir: str = "out_experiment_finer_time_slice"
    pattern: str = "*_series.npy"
    manifest_csv: str = "manifest.csv"

    T_star: int = 70           # keep fixed horizon
    k_ctx: int = 10            # was 5 → too little context; 20 worked better in *- tests

    batch_size: int = 32
    num_epochs: int = 50       # train longer w/ early stopping on val loss
    lr: float = 5e-4           # slightly lower LR for stability on wider model

    d_model: int = 128         # keep
    nhead: int = 8             # 4 → 8 helps attention richness more than depth alone
    num_layers: int = 3        # keep 3; widen heads first before going deeper
    dim_feedforward: int = 512 # a bit wider FFN helps nonlinearity after attention
    dropout: float = 0.1       # keep (you can try 0.15–0.2 if overfitting)

    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir: str = "checkpoints"
    plots_dir: str = "plots"
    save_every: int = 2        # fewer disk writes while training

    use_side_features: bool = False


cfg = Config()
os.makedirs(cfg.out_dir, exist_ok=True)
os.makedirs(cfg.plots_dir, exist_ok=True)

# ---------------- UTIL ----------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(cfg.seed)

def list_runs(data_dir: str, pattern: str) -> List[str]:
    return sorted(glob.glob(os.path.join(data_dir, pattern)))

def build_manifest(paths: List[str]) -> pd.DataFrame:
    """
    Creates a manifest with run_id and path. If your filenames encode parameters,
    you can parse them here into columns (severity, p_infection, etc.).
    """
    rows = []
    for i, p in enumerate(paths):
        # Example filename: scale_free_N300_deg4_sev0.3_pi0.4_pr0.6_rep7_series.npy
        base = os.path.basename(p)
        row = {"run_id": i, "path": p, "filename": base}
        # optional parsing
        tokens = base.replace(".npy","").split("_")
        try:
            row["network_type"] = tokens[0]
            row["N"] = int(tokens[1].replace("N",""))
            row["avg_degree"] = int(tokens[2].replace("deg",""))
            row["severity"] = float(tokens[3].replace("sev",""))
            row["p_infection"] = float(tokens[4].replace("pi",""))
            row["p_recovery"] = float(tokens[5].replace("pr",""))
            row["rep"] = int(tokens[6].replace("rep",""))
        except Exception:
            # filenames not in that format → ignore
            pass
        rows.append(row)
    return pd.DataFrame(rows)

# ---------------- DATASET ----------------
class TimeSeriesDataset(Dataset):
    def __init__(self, manifest: pd.DataFrame, split: str, split_mask: np.ndarray,
                 T_star: int, k_ctx: int, norm_stats: Dict[str, np.ndarray]):
        self.df = manifest.loc[split_mask].reset_index(drop=True)
        self.T_star = T_star
        self.k = k_ctx
        self.mean = norm_stats["mean"]  # shape (3,)
        self.std  = norm_stats["std"]   # shape (3,)

    def __len__(self): return len(self.df)

    def __getitem__(self, idx: int):
        path = self.df.loc[idx, "path"]
        x = np.load(path)               # shape (T, 3)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)  # sanitize
        T = x.shape[0]

        # pad/trim to T*
        if T >= self.T_star:
            x_fix = x[:self.T_star]
            valid = np.ones(self.T_star, dtype=np.float32)
        else:
            pad = np.repeat(x[-1:], self.T_star - T, axis=0)
            x_fix = np.vstack([x, pad])
            valid = np.zeros(self.T_star, dtype=np.float32)
            valid[:T] = 1.0

        # normalize per-channel using train stats
        x_norm = (x_fix - self.mean) / (self.std + 1e-8)
        x_norm = np.nan_to_num(x_norm, nan=0.0, posinf=0.0, neginf=0.0)  # sanitize again

        # split past/future
        past = x_norm[:self.k]                # (k, 3)
        future = x_norm[self.k:]              # (T*-k, 3)

        # masks (1 where real, 0 where padded)
        past_valid = valid[:self.k]           # (k,)
        future_valid = valid[self.k:]         # (T*-k,)

        row = self.df.loc[idx]

        # Build condition vector (normalize reasonable fields)        
        def _safe(v, default): 
            try:
                return float(v) if v is not None and not (isinstance(v, float) and math.isnan(v)) else default
            except Exception:
                return default

        cond_np = np.array([
            _safe(row.get("N", None), 500.0) / 500.0,
            _safe(row.get("avg_degree", None), 8.0) / 8.0,
            _safe(row.get("severity", None), 0.3),
            _safe(row.get("p_infection", None), 0.6),
            _safe(row.get("p_recovery", None), 0.8),
        ], dtype=np.float32)

        sample = {
            "past": torch.tensor(past, dtype=torch.float32),
            "future": torch.tensor(future, dtype=torch.float32),
            "past_valid": torch.tensor(past_valid, dtype=torch.bool),
            "future_valid": torch.tensor(future_valid, dtype=torch.bool),
            "run_id": self.df.loc[idx, "run_id"],
            "cond": torch.from_numpy(cond_np),   # <-- NEW (5,)
        }
        return sample


def compute_norm_stats(manifest: pd.DataFrame, train_mask: np.ndarray, T_star: int) -> Dict[str,np.ndarray]:
    """
    Compute channel-wise mean/std from TRAIN ONLY, after pad/trim with repeat-last.
    """
    vals = []
    for p in manifest.loc[train_mask, "path"]:
        x = np.load(p)  # (T, 3)
        T = x.shape[0]
        if T >= T_star:
            x_fix = x[:T_star]
        else:
            pad = np.repeat(x[-1:], T_star - T, axis=0)
            x_fix = np.vstack([x, pad])
        vals.append(x_fix)
    arr = np.concatenate(vals, axis=0)   # (num_runs*T_star, 3)
    mean = arr.mean(axis=0)
    std  = arr.std(axis=0)
    return {"mean": mean, "std": std}

def stratified_split(df: pd.DataFrame, seed: int = 42) -> Tuple[np.ndarray,np.ndarray,np.ndarray]:
    """
    70/15/15 split by runs, with light stratification if columns exist.
    Falls back to random if not.
    """
    rng = np.random.default_rng(seed)
    N = len(df)
    idx = np.arange(N)

    # Stratify by available cols
    strata_cols = [c for c in ["network_type","N","avg_degree","severity","p_infection","p_recovery"] if c in df.columns]
    if strata_cols:
        # create a simple hash key per row for grouping
        keys = df[strata_cols].astype(str).agg("|".join, axis=1).values
        unique_keys = pd.unique(keys)
        train_mask = np.zeros(N, dtype=bool)
        val_mask   = np.zeros(N, dtype=bool)
        test_mask  = np.zeros(N, dtype=bool)
        for k in unique_keys:
            group_idx = idx[keys == k]
            rng.shuffle(group_idx)
            n = len(group_idx)
            t = int(0.70*n)
            v = int(0.85*n)
            train_mask[group_idx[:t]] = True
            val_mask[group_idx[t:v]]  = True
            test_mask[group_idx[v:]]  = True
    else:
        rng.shuffle(idx)
        t = int(0.70*N); v = int(0.85*N)
        train_mask = np.zeros(N, dtype=bool); train_mask[idx[:t]] = True
        val_mask   = np.zeros(N, dtype=bool); val_mask[idx[t:v]]  = True
        test_mask  = np.zeros(N, dtype=bool); test_mask[idx[v:]]  = True
    return train_mask, val_mask, test_mask

# ---------------- MODEL ----------------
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
            
            # # --- scheduled sampling ---
            # if self.training and teacher_prob > 0.0 and future is not None:
            #     use_teacher = (torch.rand(B, 1, 1, device=step.device) < teacher_prob)
            #     if future_valid is not None:
            #         valid_t = future_valid[:, t:t+1].unsqueeze(-1)
            #         use_teacher = use_teacher & valid_t
            #     teacher_tok = future[:, t:t+1, :]
            #     student_tok = step.detach()
            #     feedback_val = torch.where(use_teacher, teacher_tok, student_tok)
            # else:
            #     feedback_val = step.detach()

                # ----- NEW: fuse feedback with cond every step -----
            fb = self.input_proj(feedback_val)         # (B,1,D)
            if cond_emb is not None:
                dec_in = torch.cat([fb, cond_emb.unsqueeze(1)], dim=-1)  # (B,1,2D)
                dec_in = self.dec_in_fuse(dec_in)                         # (B,1,D)
            else:
                dec_in = fb

            y = torch.cat([y, dec_in], dim=1)

        return torch.cat(preds, dim=1)                 # (B,T,3)


# ---------------- TRAINING ----------------
def masked_mse(pred, target, mask):
    # pred/target: (B,T,C)  mask: (B,T) True=valid
    pred = torch.nan_to_num(pred, nan=0.0, posinf=1e6, neginf=-1e6)
    target = torch.nan_to_num(target, nan=0.0, posinf=1e6, neginf=-1e6)

    valid = mask.unsqueeze(-1).float()          # (B,T,1)
    diff2 = ((pred - target) ** 2) * valid      # (B,T,C)

    denom = (valid.sum() * pred.size(-1)).clamp_min(1.0)
    return diff2.sum() / denom                  # scalar, never NaN                           # scalar (0..)

def masked_mse_per_feature_safe(pred, target, mask):
    """
    Per-feature MSE with safe denominators.
    Returns (C,), with 0.0 for features that have no valid positions.
    """
    valid = mask.unsqueeze(-1).float()                       # (B,T,1)
    diff2 = ((pred - target) ** 2) * valid                   # (B,T,C)
    num   = diff2.sum(dim=(0,1))                             # (C,)
    denom = valid.sum(dim=(0,1)).clamp_min(1.0)              # (C,)
    return num / denom                                       # (C,)



def run_epoch(model, loader, optimizer, device, train=True,
              epoch=None, num_epochs=None, teacher_start=0.7, teacher_end=0.0):

    def _teacher_prob(epoch, num_epochs, start, end):
        if (epoch is None) or (num_epochs is None) or (not train): return 0.0
        import math
        cos = 0.5 * (1 + math.cos(math.pi * epoch / max(1, num_epochs-1)))
        return end + (start - end) * cos

    p_tf = _teacher_prob(epoch, num_epochs, teacher_start, teacher_end)

    model.train() if train else model.eval()
    running = 0.0

    for batch in loader:
        past         = batch["past"].to(device)
        future       = batch["future"].to(device)
        future_valid = batch["future_valid"].to(device)
        cond         = batch.get("cond", None)
        if cond is not None: cond = cond.to(device)

        with torch.set_grad_enabled(train):
            out = model(
                past,
                future_len=future.size(1),
                src_key_padding_mask=None,
                tgt_key_padding_mask=(~future_valid),  # optional
                future=(future if train else None),
                future_valid=(future_valid if train else None),
                teacher_prob=(p_tf if train else 0.0),
                cond=cond,                              # <-- pass it
            )

                # NEW: sanitize model outputs
            if torch.isnan(out).any() or torch.isinf(out).any():
                if not train:
                    print("[VAL] NaN/Inf in model outputs — sanitizing this batch")
                out = torch.nan_to_num(out, nan=0.0, posinf=1e6, neginf=-1e6)


            loss = masked_mse(out, future, future_valid)

            if train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            if not train:
                b0 = 0
                print(f"[VAL] out shape={tuple(out.shape)} future shape={tuple(future.shape)}")
                print("[VAL] any_nan out/future:",
                    torch.isnan(out).any().item(), torch.isnan(future).any().item())
                Tshow = min(5, out.size(1))
                print("[VAL] future_valid[0, :Tshow]:", future_valid[b0, :Tshow].to(torch.int32).tolist())
                print("[VAL] valid sum this batch:", future_valid.sum().item())


        running += loss.item() * past.size(0)

    return running / len(loader.dataset)



def plot_example(model, ds, cfg, norm_stats, device, fname):
    model.eval()
    with torch.no_grad():
        sample = ds[0]
        past = sample["past"].unsqueeze(0).to(device)
        future = sample["future"].unsqueeze(0).to(device)

        # try:
        #     src_path = ds.df.loc[idx, "path"]
        # except Exception:
        #     src_path = "<unknown>"

        #print("Plotting example from:", src_path)
        
        future_valid = sample["future_valid"].unsqueeze(0).to(device)
        out = model(past, future_len=future.size(1),
                    src_key_padding_mask=None,
                    tgt_key_padding_mask=~future_valid)

        # denormalize
        mean = torch.tensor(norm_stats["mean"], device=device)
        std  = torch.tensor(norm_stats["std"], device=device)
        past_dn   = past * std + mean
        future_dn = future * std + mean
        out_dn    = out * std + mean

        # concat for plotting
        k = cfg.k_ctx
        true_curve = torch.cat([past_dn, future_dn], dim=1).squeeze(0).cpu().numpy()   # (T*,3)
        pred_curve = torch.cat([past_dn, out_dn], dim=1).squeeze(0).cpu().numpy()

        T = cfg.T_star
        steps = np.arange(T)
        names = ["Healthy%", "LCC_norm", "Eff_ratio"]
        for i in range(3):
            plt.figure()
            plt.plot(steps, true_curve[:, i], label="True")
            plt.plot(steps, pred_curve[:, i], label="Pred")
            plt.axvline(k-1, linestyle="--")  # boundary between past and future
            plt.legend()
            plt.title(names[i])
            plt.xlabel("timestep")
            plt.ylabel(names[i])
            plt.savefig(os.path.join(cfg.plots_dir, f"{fname}_{names[i]}.png"))
            plt.close()

def main(cfg: Config):
    # 1) Find runs and build manifest
    paths = list_runs(cfg.data_dir, cfg.pattern)
    assert len(paths) > 0, f"No files matching {cfg.pattern} in {cfg.data_dir}"
    manifest = build_manifest(paths)
    manifest.to_csv(cfg.manifest_csv, index=False)

    # 2) Splits
    train_mask, val_mask, test_mask = stratified_split(manifest, seed=cfg.seed)

    # 3) Norm stats from train only
    norm_stats = compute_norm_stats(manifest, train_mask, cfg.T_star)
    with open(os.path.join(cfg.out_dir, "norm_stats.json"), "w") as f:
        json.dump({k: v.tolist() for k,v in norm_stats.items()}, f)

    # 4) Datasets/Loaders
    ds_train = TimeSeriesDataset(manifest, "train", train_mask, cfg.T_star, cfg.k_ctx, norm_stats)
    ds_val   = TimeSeriesDataset(manifest, "val",   val_mask,   cfg.T_star, cfg.k_ctx, norm_stats)
    ds_test  = TimeSeriesDataset(manifest, "test",  test_mask,  cfg.T_star, cfg.k_ctx, norm_stats)


    dl_train = DataLoader(ds_train, batch_size=cfg.batch_size, shuffle=True, num_workers=0, drop_last=False)
    dl_val   = DataLoader(ds_val,   batch_size=cfg.batch_size, shuffle=False, num_workers=0)
    dl_test  = DataLoader(ds_test,  batch_size=cfg.batch_size, shuffle=False, num_workers=0)

    print("Splits:", len(ds_train), len(ds_val), len(ds_test))
    print("Loaders:", len(dl_train), len(dl_val), len(dl_test))

    # 5) Model/Opt
    model = Seq2SeqTransformer(d_model=cfg.d_model, nhead=cfg.nhead, num_layers=cfg.num_layers,
                               dim_ff=cfg.dim_feedforward, dropout=cfg.dropout,
                               in_dim=3, out_dim=3).to(cfg.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    # ckpt_path = "checkpoints/best.pt"   # your previous best
    # state = torch.load(ckpt_path, map_location=cfg.device)
    # model.load_state_dict(state["model"], strict=False)

    best_val = float("inf"); 
    best_path = os.path.join(cfg.out_dir, "best_fused_10.pt")

    print("Saving best to:", repr(best_path))
    os.makedirs(os.path.dirname(best_path), exist_ok=True)

    # 6) Train

    for epoch in range(1, cfg.num_epochs + 1):
        tr_loss = run_epoch(
            model, dl_train, opt, cfg.device,
            train=True,
            epoch=epoch, num_epochs=cfg.num_epochs,
            teacher_start=0.7, teacher_end=0.0,   # tweak if you like
        )
        va_loss = run_epoch(
            model, dl_val, opt, cfg.device,
            train=False,                           # validation never uses teacher forcing
            epoch=epoch, num_epochs=cfg.num_epochs,    # harmless here
            teacher_start=0.7, teacher_end=0.0,
        )
        print(f"Epoch {epoch:03d} | train {tr_loss:.4f} | val {va_loss:.4f}")

        #save best (weights only)
        if va_loss < best_val and not math.isnan(va_loss):
            best_val = va_loss
            os.makedirs(os.path.dirname(best_path), exist_ok=True)
            torch.save({"model": model.state_dict()}, best_path)
            # also persist config & norm stats as JSON (safe, no pickle)
            with open(os.path.join(cfg.out_dir, "config.json"), "w") as f:
                json.dump(asdict(cfg), f)
            with open(os.path.join(cfg.out_dir, "norm_stats.json"), "w") as f:
                json.dump({k: v.tolist() for k, v in norm_stats.items()}, f)
            print(f"  ↳ Saved best model to {best_path}")


        # optional: epoch snapshots (weights only)
        if epoch % cfg.save_every == 0:
            torch.save({"model": model.state_dict()},
                       os.path.join(cfg.out_dir, f"epoch_{epoch}.pt"))

    # ---------------- 7) TEST (load best) ----------------
    # Load best weights (weights-only format is fine with PyTorch 2.6 default)
    ckpt = torch.load(best_path, map_location=cfg.device)
    model.load_state_dict(ckpt["model"])
    model.to(cfg.device).eval()

    # Load JSON config & norm stats for plotting / postproc
    with open(os.path.join(cfg.out_dir, "config.json")) as f:
        cfg_loaded = json.load(f)
    with open(os.path.join(cfg.out_dir, "norm_stats.json")) as f:
        norm_stats = json.load(f)

    # Evaluate on test set
    te_loss = run_epoch(model, dl_test, opt, cfg.device, train=False)
    print(f"Test MSE: {te_loss:.4f}")

    # ---------------- 8) DIAGNOSTIC PLOTS ----------------
    # plot_example expects numpy arrays for stats
    import numpy as np
    norm_stats = {k: np.array(v) for k, v in norm_stats.items()}

    # Plot on first val sample (fallback to test if val empty)
    if len(ds_val) > 0:
        plot_example(model, ds_val, cfg, norm_stats, cfg.device, fname="val_example")
    elif len(ds_test) > 0:
        plot_example(model, ds_test, cfg, norm_stats, cfg.device, fname="test_example")
    else:
        print("No samples available for plotting.")

if __name__ == "__main__":
    main(cfg)
# ---------------- /train_seq_transformer.py ----------------
