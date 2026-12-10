"""
04_device_tflite.py
Tang Device (TensorFlow Lite):
Xay dung mo hinh DeviceEncoderModule tich hop:
- Co che chu y theo thoi gian (Time-Aware Attention) tong hop Local Subgraph (1-hop & 2-hop)
- Cong hieu chinh cong tac thich nghi gamma_u (Collaborative Correction Gate)
Huan luyen tren tap Validation (tuong tac gan nhat tren thiet bi) va chuyen doi bang
tf.lite.TFLiteConverter thanh 6 tep .tflite (1-hop va 2-hop o 3 muc FP32, FP16, INT8).
"""
import os
import json
from pathlib import Path
import numpy as np
import tensorflow as tf

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
tf.random.set_seed(42)
np.random.seed(42)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
MODELS_DIR = OUT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


class DeviceEncoderModule(tf.Module):
    def __init__(self, emb_dim=64, hidden_dim=32, name="device_encoder"):
        super().__init__(name=name)
        init = tf.initializers.GlorotUniform(seed=42)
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

    def __call__(self, user_global, local_items, local_weights, cand_items):
        m_steps = tf.shape(local_items)[1]
        u_tile = tf.tile(tf.expand_dims(user_global, axis=1), [1, m_steps, 1])

        att_in = tf.concat([local_items, u_tile], axis=-1)
        h = tf.nn.tanh(tf.matmul(att_in, self.W_att1) + self.b_att1)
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
        gamma = tf.nn.sigmoid(tf.matmul(gh, self.W_gate2) + self.b_gate2)

        user_final = (1.0 - gamma) * user_global + gamma * user_local
        scores = tf.squeeze(tf.matmul(cand_items, tf.expand_dims(user_final, axis=-1)), axis=-1)
        return scores, gamma


def lookup_padded_embs(item_emb, id_matrix):
    pad_row = np.zeros((1, item_emb.shape[1]), dtype=np.float32)
    padded_table = np.vstack([item_emb, pad_row])
    safe_ids = np.where(id_matrix < 0, item_emb.shape[0], id_matrix)
    return padded_table[safe_ids]


def train_and_export_variant(tag, u_emb, i_emb, h_ids, h_w, cands, epochs=35, batch_size=256):
    emb_dim, m_len, n_cands = u_emb.shape[1], h_ids.shape[1], cands.shape[1]
    print(f"\n[STEP 4 - Device TFLite] Huan luyen Device-Encoder: {tag} (M={m_len})")

    local_item_embs = lookup_padded_embs(i_emb, h_ids)
    local_weights = h_w[:, :, None].astype(np.float32)
    cand_embs = i_emb[cands]

    model = DeviceEncoderModule(emb_dim=emb_dim, hidden_dim=32, name=f"device_{tag}")
    optimizer = tf.keras.optimizers.Adam(learning_rate=3e-3)

    @tf.function
    def train_step(b_u, b_li, b_lw, b_ci, labels):
        with tf.GradientTape() as tape:
            scores, _ = model(b_u, b_li, b_lw, b_ci)
            loss = tf.reduce_mean(
                tf.nn.sparse_softmax_cross_entropy_with_logits(labels=labels, logits=scores)
            )
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    n_users = len(u_emb)
    for ep in range(1, epochs + 1):
        perm = np.random.permutation(n_users)
        ep_loss, steps = 0.0, 0
        for s in range(0, n_users, batch_size):
            idx = perm[s:s + batch_size]
            b_u = tf.convert_to_tensor(u_emb[idx], dtype=tf.float32)
            b_li = tf.convert_to_tensor(local_item_embs[idx], dtype=tf.float32)
            b_lw = tf.convert_to_tensor(local_weights[idx], dtype=tf.float32)
            b_ci = tf.convert_to_tensor(cand_embs[idx], dtype=tf.float32)
            labels = tf.zeros((len(idx),), dtype=tf.int32)

            loss = train_step(b_u, b_li, b_lw, b_ci, labels)
            ep_loss += float(loss.numpy())
            steps += 1

        if ep == 1 or ep % 10 == 0 or ep == epochs:
            print(f"  Epoch {ep:02d}/{epochs} | On-Device Ranking Loss: {ep_loss / steps:.4f}", flush=True)

    @tf.function(input_signature=[
        tf.TensorSpec(shape=(1, emb_dim), dtype=tf.float32, name="user_global"),
        tf.TensorSpec(shape=(1, m_len, emb_dim), dtype=tf.float32, name="local_items"),
        tf.TensorSpec(shape=(1, m_len, 1), dtype=tf.float32, name="local_weights"),
        tf.TensorSpec(shape=(1, n_cands, emb_dim), dtype=tf.float32, name="cand_items"),
    ])
    def serve_fn(user_global, local_items, local_weights, cand_items):
        scores, gamma = model(user_global, local_items, local_weights, cand_items)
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

    print(f"  [EXPORTED] {tag} -> FP32: {sizes[f'{tag}_fp32_kb']} KB | "
          f"FP16: {sizes[f'{tag}_fp16_kb']} KB | INT8: {sizes[f'{tag}_int8_kb']} KB")
    return sizes


def main():
    data = np.load(DATA_DIR / "processed_data.npz")
    u_emb = np.load(MODELS_DIR / "cloud_user_emb_fp32.npy")
    i_emb = np.load(MODELS_DIR / "cloud_item_emb_fp32.npy")

    sizes = {}
    sizes.update(train_and_export_variant(
        "1hop", u_emb, i_emb, data["val_h1_ids"], data["val_h1_w"], data["val_cands"]
    ))
    sizes.update(train_and_export_variant(
        "2hop", u_emb, i_emb, data["val_h2_ids"], data["val_h2_w"], data["val_cands"]
    ))

    with open(OUT_DIR / "tflite_model_sizes.json", "w", encoding="utf-8") as f:
        json.dump(sizes, f, indent=2)
    print("\n[DONE] Da xuat 6 tep .tflite tai outputs/models/!")


if __name__ == "__main__":
    main()
