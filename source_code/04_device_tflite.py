"""
04_device_tflite.py
Tang Device (TensorFlow Lite):
Xay dung mo hinh DeviceEncoderModule tich hop:
- Co che chu y theo thoi gian (Time-Aware Attention) tong hop Local Subgraph (1-hop & 2-hop)
- Cong hieu chinh cong tac thich nghi gamma_u (Collaborative Correction Gate)
Huan luyen tren tap Validation (tuong tac gan nhat tren thiet bi) va chuyen doi bang
tf.lite.TFLiteConverter thanh 6 tep .tflite (1-hop va 2-hop o 3 muc FP32, FP16, INT8).
"""
import argparse
import os
import json
import time
from pathlib import Path
import numpy as np
import tensorflow as tf

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
MODELS_DIR = OUT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

HOP2_DISCOUNT_CONST = 0.55


def compute_time_aware_weights(h_ids, h_rank_age, h_dt_days, h_is_hop2=None,
                               alpha_rank=0.25, alpha_time=0.25,
                               hop2_discount=HOP2_DISCOUNT_CONST):
    """
    Trong so suy giam thoi gian ket hop (strictly causal):
      w = exp(-alpha_rank * age - alpha_time * log1p(max(dt_days, 0)))
    Nhan he so hang so hop2_discount (=0.55, KHONG phu thuoc bac nut) cho nut mo rong 2-hop.
    """
    valid = h_ids >= 0
    safe_age = np.maximum(h_rank_age, 0.0).astype(np.float32)
    safe_dt = np.maximum(h_dt_days, 0.0).astype(np.float32)
    w = np.exp(-alpha_rank * safe_age - alpha_time * np.log1p(safe_dt)).astype(np.float32)
    if h_is_hop2 is not None:
        w = np.where(h_is_hop2 > 0, w * np.float32(hop2_discount), w).astype(np.float32)
    return np.where(valid, w, 0.0).astype(np.float32)


def compute_metrics_np(scores_matrix):
    target = scores_matrix[:, 0:1]
    ranks = np.sum(scores_matrix > target, axis=1) + 1
    r10 = float(np.mean(ranks <= 10))
    n10 = float(np.mean(np.where(ranks <= 10, 1.0 / np.log2(ranks + 1.0), 0.0)))
    return r10, n10


class DeviceEncoderModule(tf.Module):
    def __init__(self, emb_dim=64, hidden_dim=32, dropout_rate=0.15, seed=42, name="device_encoder"):
        super().__init__(name=name)
        self.dropout_rate = float(dropout_rate)
        init = tf.initializers.GlorotUniform(seed=seed)
        self.W_att1 = tf.Variable(init(shape=(2 * emb_dim, hidden_dim)), name="W_att1")
        self.b_att1 = tf.Variable(tf.zeros((hidden_dim,)), name="b_att1")
        self.W_att2 = tf.Variable(init(shape=(hidden_dim, 1)), name="W_att2")
        self.b_att2 = tf.Variable(tf.zeros((1,)), name="b_att2")

        self.W_proj = tf.Variable(init(shape=(emb_dim, emb_dim)), name="W_proj")
        self.b_proj = tf.Variable(tf.zeros((emb_dim,)), name="b_proj")

        # Similarity-aware Collaborative Correction Gate (gamma_u)
        self.W_gate1 = tf.Variable(init(shape=(4 * emb_dim, 16)), name="W_gate1")
        self.b_gate1 = tf.Variable(tf.zeros((16,)), name="b_gate1")
        self.W_gate2 = tf.Variable(init(shape=(16, 1)), name="W_gate2")
        self.b_gate2 = tf.Variable(tf.zeros((1,)), name="b_gate2")

    @property
    def reg_matrices(self):
        return [self.W_att1, self.W_att2, self.W_proj, self.W_gate1, self.W_gate2]

    def __call__(self, user_global, local_items, local_weights, cand_items,
                 training=False, return_logit=False):
        m_steps = tf.shape(local_items)[1]
        u_tile = tf.tile(tf.expand_dims(user_global, axis=1), [1, m_steps, 1])

        att_in = tf.concat([local_items, u_tile], axis=-1)
        h = tf.nn.tanh(tf.matmul(att_in, self.W_att1) + self.b_att1)
        if training and self.dropout_rate > 0.0:
            h = tf.nn.dropout(h, rate=self.dropout_rate)
        logits = tf.matmul(h, self.W_att2) + self.b_att2

        mask = tf.cast(local_weights > 0.0, tf.float32)
        prior_bias = tf.math.log(tf.maximum(local_weights, 1e-6)) * mask
        masked_logits = (logits + prior_bias) * mask + (1.0 - mask) * (-1e9)

        alpha = tf.nn.softmax(masked_logits, axis=1) * mask
        local_agg = tf.reduce_sum(alpha * local_items, axis=1)
        user_local = local_agg + 0.1 * tf.nn.tanh(tf.matmul(local_agg, self.W_proj) + self.b_proj)

        diff = tf.abs(user_global - user_local)
        prod = user_global * user_local
        gate_in = tf.concat([user_global, user_local, diff, prod], axis=-1)
        gh = tf.nn.relu(tf.matmul(gate_in, self.W_gate1) + self.b_gate1)
        if training and self.dropout_rate > 0.0:
            gh = tf.nn.dropout(gh, rate=self.dropout_rate)
        gate_logit = tf.matmul(gh, self.W_gate2) + self.b_gate2
        gamma = tf.nn.sigmoid(gate_logit)

        user_final = (1.0 - gamma) * user_global + gamma * user_local
        scores = tf.squeeze(tf.matmul(cand_items, tf.expand_dims(user_final, axis=-1)), axis=-1)
        if return_logit:
            return scores, gamma, gate_logit
        return scores, gamma


def lookup_padded_embs(item_emb, id_matrix):
    pad_row = np.zeros((1, item_emb.shape[1]), dtype=np.float32)
    padded_table = np.vstack([item_emb, pad_row])
    safe_ids = np.where(id_matrix < 0, item_emb.shape[0], id_matrix)
    return padded_table[safe_ids]


def make_dev_split(n_users, val_frac=0.20, seed=42):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_users)
    n_val = int(round(n_users * val_frac))
    val_idx = np.sort(perm[:n_val])
    tr_idx = np.sort(perm[n_val:])
    return tr_idx, val_idx


def select_best_fixed_gamma(u_emb, i_emb, h_ids, h_w, cands, idx):
    local_embs = lookup_padded_embs(i_emb, h_ids[idx])
    w = h_w[idx].astype(np.float32)
    w_norm = w / (np.sum(w, axis=1, keepdims=True) + 1e-8)
    u_local = np.sum(local_embs * w_norm[:, :, None], axis=1)
    u_g = u_emb[idx]
    cand_e = i_emb[cands[idx]]
    best_g, best_n10, best_r10 = 0.0, -1.0, 0.0
    sweep = {}
    for g in [0.0, 0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]:
        u_f = (1.0 - g) * u_g + g * u_local
        sc = np.sum(u_f[:, None, :] * cand_e, axis=-1)
        r10, n10 = compute_metrics_np(sc)
        sweep[f"{g:.2f}"] = {"Recall@10": round(r10, 4), "NDCG@10": round(n10, 4)}
        if n10 > best_n10:
            best_n10, best_r10, best_g = n10, r10, g
    return {"best_gamma": best_g, "dev_val_r10": round(best_r10, 4), "dev_val_n10": round(best_n10, 4), "sweep": sweep}


def fit_device_encoder(u_emb, i_emb, h_ids, h_w, cands, tr_idx, va_idx,
                       epochs=60, patience=12, batch_size=256, lr=2e-3,
                       l2_weight=1e-3, lambda_gate=0.02, dropout_rate=0.15,
                       seed=42, name="device_encoder", verbose=False):
    tf.random.set_seed(seed)
    np.random.seed(seed)
    emb_dim = u_emb.shape[1]

    local_item_embs = lookup_padded_embs(i_emb, h_ids)
    local_weights = h_w[:, :, None].astype(np.float32)
    cand_embs = i_emb[cands]

    model = DeviceEncoderModule(emb_dim=emb_dim, hidden_dim=32, dropout_rate=dropout_rate, seed=seed, name=name)
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)

    @tf.function
    def train_step(b_u, b_li, b_lw, b_ci, labels):
        with tf.GradientTape() as tape:
            scores, _, gate_logit = model(b_u, b_li, b_lw, b_ci, training=True, return_logit=True)
            ce_loss = tf.reduce_mean(
                tf.nn.sparse_softmax_cross_entropy_with_logits(labels=labels, logits=scores)
            )
            l2_loss = l2_weight * tf.add_n([tf.reduce_sum(tf.square(v)) for v in model.reg_matrices])
            gate_pen = lambda_gate * tf.reduce_mean(tf.square(gate_logit))
            total_loss = ce_loss + l2_loss + gate_pen
        grads = tape.gradient(total_loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return ce_loss, total_loss

    va_u = tf.convert_to_tensor(u_emb[va_idx], dtype=tf.float32)
    va_li = tf.convert_to_tensor(local_item_embs[va_idx], dtype=tf.float32)
    va_lw = tf.convert_to_tensor(local_weights[va_idx], dtype=tf.float32)
    va_ci = tf.convert_to_tensor(cand_embs[va_idx], dtype=tf.float32)

    best_n10 = -1.0
    best_r10 = 0.0
    best_ep = 0
    best_vars = [v.numpy().copy() for v in model.trainable_variables]
    best_gamma_stats = {}
    history = {"epoch": [], "train_ce_loss": [], "train_total_loss": [], "dev_val_r10": [], "dev_val_n10": [], "dev_val_gamma_mean": []}
    bad_epochs = 0

    for ep in range(1, epochs + 1):
        perm = np.random.permutation(tr_idx)
        ep_ce, ep_tot, steps = 0.0, 0.0, 0
        for s in range(0, len(perm), batch_size):
            idx = perm[s:s + batch_size]
            b_u = tf.convert_to_tensor(u_emb[idx], dtype=tf.float32)
            b_li = tf.convert_to_tensor(local_item_embs[idx], dtype=tf.float32)
            b_lw = tf.convert_to_tensor(local_weights[idx], dtype=tf.float32)
            b_ci = tf.convert_to_tensor(cand_embs[idx], dtype=tf.float32)
            labels = tf.zeros((len(idx),), dtype=tf.int32)
            ce_l, tot_l = train_step(b_u, b_li, b_lw, b_ci, labels)
            ep_ce += float(ce_l.numpy())
            ep_tot += float(tot_l.numpy())
            steps += 1

        va_scores, va_gamma = model(va_u, va_li, va_lw, va_ci, training=False)
        r10, n10 = compute_metrics_np(va_scores.numpy())
        g_np = va_gamma.numpy().reshape(-1)
        g_mean = float(np.mean(g_np))

        history["epoch"].append(int(ep))
        history["train_ce_loss"].append(round(ep_ce / max(steps, 1), 4))
        history["train_total_loss"].append(round(ep_tot / max(steps, 1), 4))
        history["dev_val_r10"].append(round(r10, 4))
        history["dev_val_n10"].append(round(n10, 4))
        history["dev_val_gamma_mean"].append(round(g_mean, 4))

        if n10 > best_n10 + 1e-6:
            best_n10, best_r10, best_ep = n10, r10, ep
            best_vars = [v.numpy().copy() for v in model.trainable_variables]
            best_gamma_stats = {
                "min": round(float(g_np.min()), 4),
                "p10": round(float(np.quantile(g_np, 0.10)), 4),
                "median": round(float(np.median(g_np)), 4),
                "mean": round(float(g_np.mean()), 4),
                "p90": round(float(np.quantile(g_np, 0.90)), 4),
                "max": round(float(g_np.max()), 4),
                "pct_gt_095": round(100.0 * float(np.mean(g_np > 0.95)), 2),
                "pct_gt_099": round(100.0 * float(np.mean(g_np > 0.99)), 2),
            }
            bad_epochs = 0
        else:
            bad_epochs += 1

        if verbose and (ep == 1 or ep % 5 == 0 or bad_epochs >= patience):
            print(f"  Ep {ep:02d}/{epochs} | CE: {ep_ce/steps:.4f} | Tot: {ep_tot/steps:.4f} | "
                  f"dev_val R@10: {r10:.4f} | NDCG@10: {n10:.4f} | γ_mean: {g_mean:.4f}", flush=True)

        if bad_epochs >= patience:
            break

    for var, arr in zip(model.trainable_variables, best_vars):
        var.assign(arr)

    return model, {
        "best_epoch": int(best_ep),
        "epochs_run": int(len(history["epoch"])),
        "dev_val_r10": round(float(best_r10), 4),
        "dev_val_n10": round(float(best_n10), 4),
        "dev_val_gamma_stats": best_gamma_stats,
        "history": history,
    }


def export_tflite_modes(model, tag, emb_dim, m_len, n_cands):
    @tf.function(input_signature=[
        tf.TensorSpec(shape=(1, emb_dim), dtype=tf.float32, name="user_global"),
        tf.TensorSpec(shape=(1, m_len, emb_dim), dtype=tf.float32, name="local_items"),
        tf.TensorSpec(shape=(1, m_len, 1), dtype=tf.float32, name="local_weights"),
        tf.TensorSpec(shape=(1, n_cands, emb_dim), dtype=tf.float32, name="cand_items"),
    ])
    def serve_fn(user_global, local_items, local_weights, cand_items):
        scores, gamma = model(user_global, local_items, local_weights, cand_items, training=False)
        return {"scores": scores, "gamma": gamma}

    cf = serve_fn.get_concrete_function()
    sizes = {}
    for mode in ["fp32", "fp16", "int8"]:
        conv = tf.lite.TFLiteConverter.from_concrete_functions([cf], model)
        if mode == "fp16":
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
            conv.target_spec.supported_types = [tf.float16]
        elif mode == "int8":
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
        path = MODELS_DIR / f"device_{tag}_{mode}.tflite"
        with open(path, "wb") as f:
            f.write(conv.convert())
        sizes[f"{tag}_{mode}_kb"] = round(os.path.getsize(path) / 1024, 2)
    return sizes


def train_and_export_variant(tag, u_emb, i_emb, h_ids, h_age, h_dt, cands,
                             h_is_exp=None, tr_idx=None, va_idx=None,
                             tune_on_dev_val=True, cfg_override=None, seed=42):
    emb_dim, m_len, n_cands = u_emb.shape[1], h_ids.shape[1], cands.shape[1]
    print(f"\n[STEP 4 - Device TFLite] Huan luyen Device-Encoder (Time-Aware + Regularized): {tag} (M={m_len}, seed={seed})", flush=True)
    t0 = time.time()
    if tr_idx is None or va_idx is None:
        tr_idx, va_idx = make_dev_split(len(u_emb), val_frac=0.20, seed=seed)

    trials = []
    if tune_on_dev_val and cfg_override is None:
        # Compare rank-only vs real log1p(dt_days) time-aware decay AND gate anti-saturation penalties strictly on dev_val
        cand_configs = [
            {"alpha_rank": 0.45, "alpha_time": 0.00, "l2_weight": 1e-3, "lambda_gate": 0.02, "dropout_rate": 0.15, "lr": 2e-3, "label": "rank_only"},
            {"alpha_rank": 0.25, "alpha_time": 0.25, "l2_weight": 1e-3, "lambda_gate": 0.00, "dropout_rate": 0.15, "lr": 2e-3, "label": "time_aware_nogatepen"},
            {"alpha_rank": 0.25, "alpha_time": 0.25, "l2_weight": 1e-3, "lambda_gate": 0.02, "dropout_rate": 0.15, "lr": 2e-3, "label": "time_aware_l2_g002"},
            {"alpha_rank": 0.25, "alpha_time": 0.25, "l2_weight": 1e-3, "lambda_gate": 0.05, "dropout_rate": 0.15, "lr": 2e-3, "label": "time_aware_l2_g005"},
            {"alpha_rank": 0.20, "alpha_time": 0.35, "l2_weight": 1e-3, "lambda_gate": 0.03, "dropout_rate": 0.15, "lr": 2e-3, "label": "time_strong_g003"},
            {"alpha_rank": 0.15, "alpha_time": 0.50, "l2_weight": 2e-3, "lambda_gate": 0.05, "dropout_rate": 0.20, "lr": 2e-3, "label": "time_heavy_g005"},
        ]
        best_pack = None
        for cfg in cand_configs:
            hw = compute_time_aware_weights(h_ids, h_age, h_dt, h_is_exp, cfg["alpha_rank"], cfg["alpha_time"], HOP2_DISCOUNT_CONST)
            m_c, info_c = fit_device_encoder(
                u_emb, i_emb, h_ids, hw, cands, tr_idx, va_idx,
                epochs=55, patience=10, batch_size=256, lr=cfg["lr"],
                l2_weight=cfg["l2_weight"], lambda_gate=cfg["lambda_gate"],
                dropout_rate=cfg["dropout_rate"], seed=seed, name=f"device_{tag}", verbose=False
            )
            trials.append({
                "label": cfg["label"],
                "alpha_rank": cfg["alpha_rank"],
                "alpha_time": cfg["alpha_time"],
                "l2_weight": cfg["l2_weight"],
                "lambda_gate": cfg["lambda_gate"],
                "dropout_rate": cfg["dropout_rate"],
                "best_epoch": info_c["best_epoch"],
                "dev_val_r10": info_c["dev_val_r10"],
                "dev_val_n10": info_c["dev_val_n10"],
                "gamma_mean": info_c["dev_val_gamma_stats"]["mean"],
                "gamma_pct_gt_095": info_c["dev_val_gamma_stats"]["pct_gt_095"],
                "gamma_pct_gt_099": info_c["dev_val_gamma_stats"]["pct_gt_099"],
            })
            print(f"  [Tune {tag}: {cfg['label']}] ep={info_c['best_epoch']:02d} | dev_val R@10={info_c['dev_val_r10']:.4f} | "
                  f"NDCG@10={info_c['dev_val_n10']:.4f} | γ={info_c['dev_val_gamma_stats']['mean']:.4f} "
                  f"(>0.99: {info_c['dev_val_gamma_stats']['pct_gt_099']:.1f}%)", flush=True)
            if best_pack is None or info_c["dev_val_n10"] > best_pack[2]["dev_val_n10"]:
                best_pack = (cfg, m_c, info_c, hw)

        chosen_cfg, model, info, chosen_hw = best_pack
    else:
        chosen_cfg = cfg_override or {"alpha_rank": 0.25, "alpha_time": 0.25, "l2_weight": 1e-3, "lambda_gate": 0.02, "dropout_rate": 0.15, "lr": 2e-3, "label": "default_time_aware"}
        chosen_hw = compute_time_aware_weights(h_ids, h_age, h_dt, h_is_exp, chosen_cfg["alpha_rank"], chosen_cfg["alpha_time"], HOP2_DISCOUNT_CONST)
        model, info = fit_device_encoder(
            u_emb, i_emb, h_ids, chosen_hw, cands, tr_idx, va_idx,
            epochs=55, patience=10, batch_size=256, lr=chosen_cfg["lr"],
            l2_weight=chosen_cfg["l2_weight"], lambda_gate=chosen_cfg["lambda_gate"],
            dropout_rate=chosen_cfg["dropout_rate"], seed=seed, name=f"device_{tag}", verbose=True
        )

    # Also compute best non-learned Fixed gamma on dev_val with the exact chosen time-aware weights
    fixed_g_dev = select_best_fixed_gamma(u_emb, i_emb, h_ids, chosen_hw, cands, va_idx)

    sizes = export_tflite_modes(model, tag, emb_dim, m_len, n_cands)
    dt_sec = round(time.time() - t0, 2)
    print(f"  [SELECTED {tag}] {chosen_cfg['label']} | α_r={chosen_cfg['alpha_rank']}, α_t={chosen_cfg['alpha_time']}, "
          f"l2={chosen_cfg['l2_weight']}, λ_g={chosen_cfg['lambda_gate']}, drop={chosen_cfg['dropout_rate']} | "
          f"dev_val NDCG@10={info['dev_val_n10']:.4f} (vs Fixed γ={fixed_g_dev['best_gamma']:.2f}: {fixed_g_dev['dev_val_n10']:.4f}) | {dt_sec:.1f}s", flush=True)
    print(f"  [EXPORTED] {tag} -> FP32: {sizes[f'{tag}_fp32_kb']} KB | "
          f"FP16: {sizes[f'{tag}_fp16_kb']} KB | INT8: {sizes[f'{tag}_int8_kb']} KB", flush=True)

    meta_out = {
        "chosen_config": chosen_cfg,
        "hop2_discount_const": HOP2_DISCOUNT_CONST,
        "dev_train_size": int(len(tr_idx)),
        "dev_val_size": int(len(va_idx)),
        "train_sec": dt_sec,
        "fixed_gamma_dev_val": fixed_g_dev,
        "trials": trials,
        **info,
    }
    return sizes, meta_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data = np.load(DATA_DIR / "processed_data.npz")
    u_emb = np.load(MODELS_DIR / "cloud_user_emb_fp32.npy")
    i_emb = np.load(MODELS_DIR / "cloud_item_emb_fp32.npy")

    tr_idx, va_idx = make_dev_split(len(u_emb), val_frac=0.20, seed=args.seed)
    print(f"[STEP 4] Internal Device-Encoder split (Test untouched): dev_train={len(tr_idx):,} | dev_val={len(va_idx):,} | seed={args.seed}")

    sizes = {}
    s1, info1 = train_and_export_variant(
        "1hop", u_emb, i_emb,
        data["val_h1_ids"], data["val_h1_age"], data["val_h1_dt"], data["val_cands"],
        h_is_exp=None, tr_idx=tr_idx, va_idx=va_idx, tune_on_dev_val=True, seed=args.seed
    )
    sizes.update(s1)

    s2, info2 = train_and_export_variant(
        "2hop", u_emb, i_emb,
        data["val_h2_ids"], data["val_h2_age"], data["val_h2_dt"], data["val_cands"],
        h_is_exp=data["val_h2_is_exp"], tr_idx=tr_idx, va_idx=va_idx, tune_on_dev_val=True, seed=args.seed
    )
    sizes.update(s2)

    with open(OUT_DIR / "tflite_model_sizes.json", "w", encoding="utf-8") as f:
        json.dump(sizes, f, indent=2)
    with open(OUT_DIR / "device_train_history.json", "w", encoding="utf-8") as f:
        json.dump({"seed": args.seed, "split": "80/20 internal dev_train/dev_val (Test strictly untouched)", "1hop": info1, "2hop": info2}, f, indent=2)
    print("\n[DONE] Da xuat 6 tep .tflite tai outputs/models/ va outputs/device_train_history.json!")


if __name__ == "__main__":
    main()
