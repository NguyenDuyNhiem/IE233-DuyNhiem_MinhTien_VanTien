"""
run_multiseed.py
Chay danh gia do vung da hat giong (seeds = [42, 123, 2026]) cho cac mo hinh chinh:
  - Cloud-Only LightGCN (60 epoch, PyG LGConv)
  - Cloud-Only GraphSAGE (60 epoch, PyG SAGEConv, emb+conv L2, lr chon tu seed 42)
  - Fixed gamma (0 tham so, lay gamma tot nhat tu dev_val cua seed do)
  - Device-Cloud 1-hop INT8 (Time-Aware + Regularized, internal 80/20 split)
  - Device-Cloud 2-hop INT8 (Time-Aware + Regularized, internal 80/20 split)
  - Device-Cloud 2-hop INT8 + SNA degree penalty (clamp <= 1.0)
Luu ket qua mean ± std tai outputs/multiseed_results.json.
KHONG ghi de cac tep model/artifact chinh cua seed=42.
"""
import importlib.util
import json
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
import torch
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
MODELS_DIR = OUT_DIR / "models"


def _load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def summarize_runs(runs, key_paths):
    summary = {}
    for kp in key_paths:
        vals = []
        for r in runs:
            cur = r
            for p in kp:
                cur = cur[p]
            vals.append(float(cur))
        label = ".".join(kp)
        summary[label] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
            "values": [round(v, 4) for v in vals],
        }
    return summary


def main():
    m03 = _load_mod("mod_03", BASE_DIR / "03_cloud_pyg_models.py")
    m04 = _load_mod("mod_04", BASE_DIR / "04_device_tflite.py")
    m05 = _load_mod("mod_05", BASE_DIR / "05_evaluate_and_plot.py")

    data = np.load(DATA_DIR / "processed_data.npz")
    with open(DATA_DIR / "meta_stats.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(OUT_DIR / "cloud_train_history.json", "r", encoding="utf-8") as f:
        cloud_h42 = json.load(f)
    with open(OUT_DIR / "device_train_history.json", "r", encoding="utf-8") as f:
        dev_h42 = json.load(f)

    num_users = meta["num_users"]
    num_items = meta["num_items"]
    cloud_edges = data["cloud_edges"]
    val_cands = data["val_cands"]
    test_cands = data["test_cands"]
    item_neighbors = data["item_neighbors"]

    # Precompute item-item degree for SNA penalty
    adj_sets = [set() for _ in range(num_items)]
    for ii in range(num_items):
        for nb in item_neighbors[ii]:
            if nb != -1 and int(nb) != ii:
                adj_sets[ii].add(int(nb))
                adj_sets[int(nb)].add(ii)
    deg_ii = np.array([len(s) for s in adj_sets], dtype=np.float32)
    med_deg_ii = float(np.median(deg_ii[deg_ii > 0])) if np.any(deg_ii > 0) else 5.0

    src_u = torch.tensor(cloud_edges[:, 0], dtype=torch.long)
    dst_i = torch.tensor(cloud_edges[:, 1] + num_users, dtype=torch.long)
    edge_index = torch.stack([torch.cat([src_u, dst_i]), torch.cat([dst_i, src_u])], dim=0)
    user_pos_set = [set() for _ in range(num_users)]
    for u, i in cloud_edges:
        user_pos_set[u].add(int(i))

    sage_lr = float(cloud_h42["graphsage"].get("lr", 1e-2))
    cfg_1h = dev_h42["1hop"]["chosen_config"]
    cfg_2h = dev_h42["2hop"]["chosen_config"]
    seeds = [42, 123, 2026]
    per_seed = []

    t_all = time.time()
    for seed in seeds:
        print(f"\n================ MULTISEED RUN: seed={seed} ================", flush=True)
        t0 = time.time()
        if seed == 42:
            # Reuse canonical seed=42 models directly so multiseed seed=42 matches reported tables identically
            u_lgcn = np.load(MODELS_DIR / "cloud_user_emb_fp32.npy")
            i_lgcn = np.load(MODELS_DIR / "cloud_item_emb_fp32.npy")
            q_data = np.load(MODELS_DIR / "cloud_item_emb_int8.npz")
            i_int8_deq = q_data["q"].astype(np.float32) * q_data["scale"].astype(np.float32)
            u_sage = np.load(MODELS_DIR / "cloud_sage_user_emb_fp32.npy")
            i_sage = np.load(MODELS_DIR / "cloud_sage_item_emb_fp32.npy")
            tfl_1h_path = MODELS_DIR / "device_1hop_int8.tflite"
            tfl_2h_path = MODELS_DIR / "device_2hop_int8.tflite"
            best_fg = float(dev_h42["1hop"]["fixed_gamma_dev_val"]["best_gamma"])
            cleanup_tmp = None
        else:
            torch.manual_seed(seed)
            np.random.seed(seed)
            lgcn = m03.CloudLightGCN(num_users, num_items, emb_dim=64, num_layers=3)
            u_lgcn, i_lgcn, _, _ = m03.train_cloud_gnn(
                lgcn, f"LightGCN(s={seed})", edge_index, cloud_edges, user_pos_set,
                num_users, num_items, val_cands, epochs=60, batch_size=16384,
                lr=2e-2, reg_weight=1e-4, conv_reg_weight=0.0, device="cpu"
            )
            i_q, i_sc = m03.quantize_int8(i_lgcn)
            i_int8_deq = i_q.astype(np.float32) * i_sc.astype(np.float32)

            torch.manual_seed(seed)
            np.random.seed(seed)
            sage = m03.CloudGraphSAGE(num_users, num_items, emb_dim=64)
            u_sage, i_sage, _, _ = m03.train_cloud_gnn(
                sage, f"GraphSAGE(s={seed})", edge_index, cloud_edges, user_pos_set,
                num_users, num_items, val_cands, epochs=60, batch_size=16384,
                lr=sage_lr, reg_weight=1e-4, conv_reg_weight=1e-4, device="cpu"
            )

            tr_idx, va_idx = m04.make_dev_split(num_users, val_frac=0.20, seed=seed)
            vh1_w = m04.compute_time_aware_weights(
                data["val_h1_ids"], data["val_h1_age"], data["val_h1_dt"], None,
                cfg_1h["alpha_rank"], cfg_1h["alpha_time"], m04.HOP2_DISCOUNT_CONST
            )
            vh2_w = m04.compute_time_aware_weights(
                data["val_h2_ids"], data["val_h2_age"], data["val_h2_dt"], data["val_h2_is_exp"],
                cfg_2h["alpha_rank"], cfg_2h["alpha_time"], m04.HOP2_DISCOUNT_CONST
            )
            dev_1h, _ = m04.fit_device_encoder(
                u_lgcn, i_lgcn, data["val_h1_ids"], vh1_w, val_cands, tr_idx, va_idx,
                epochs=55, patience=10, batch_size=256, lr=cfg_1h["lr"],
                l2_weight=cfg_1h["l2_weight"], lambda_gate=cfg_1h["lambda_gate"],
                dropout_rate=cfg_1h["dropout_rate"], seed=seed, name=f"dev1h_s{seed}"
            )
            dev_2h, _ = m04.fit_device_encoder(
                u_lgcn, i_lgcn, data["val_h2_ids"], vh2_w, val_cands, tr_idx, va_idx,
                epochs=55, patience=10, batch_size=256, lr=cfg_2h["lr"],
                l2_weight=cfg_2h["l2_weight"], lambda_gate=cfg_2h["lambda_gate"],
                dropout_rate=cfg_2h["dropout_rate"], seed=seed, name=f"dev2h_s{seed}"
            )
            best_fg = float(m04.select_best_fixed_gamma(u_lgcn, i_lgcn, data["val_h1_ids"], vh1_w, val_cands, va_idx)["best_gamma"])

            cleanup_tmp = tempfile.TemporaryDirectory()
            tmp_dir = Path(cleanup_tmp.name)

            def _export_int8(mdl, m_len, out_p):
                @tf.function(input_signature=[
                    tf.TensorSpec(shape=(1, 64), dtype=tf.float32, name="user_global"),
                    tf.TensorSpec(shape=(1, m_len, 64), dtype=tf.float32, name="local_items"),
                    tf.TensorSpec(shape=(1, m_len, 1), dtype=tf.float32, name="local_weights"),
                    tf.TensorSpec(shape=(1, 100, 64), dtype=tf.float32, name="cand_items"),
                ])
                def serve(user_global, local_items, local_weights, cand_items):
                    sc, gm = mdl(user_global, local_items, local_weights, cand_items, training=False)
                    return {"scores": sc, "gamma": gm}
                conv = tf.lite.TFLiteConverter.from_concrete_functions([serve.get_concrete_function()], mdl)
                conv.optimizations = [tf.lite.Optimize.DEFAULT]
                out_p.write_bytes(conv.convert())

            tfl_1h_path = tmp_dir / "d1h_int8.tflite"
            tfl_2h_path = tmp_dir / "d2h_int8.tflite"
            _export_int8(dev_1h, data["val_h1_ids"].shape[1], tfl_1h_path)
            _export_int8(dev_2h, data["val_h2_ids"].shape[1], tfl_2h_path)

        # Evaluate on Test
        th1_w = m05.compute_time_aware_weights(
            data["test_h1_ids"], data["test_h1_age"], data["test_h1_dt"], None,
            cfg_1h["alpha_rank"], cfg_1h["alpha_time"], m05.HOP2_DISCOUNT_CONST
        )
        th2_w = m05.compute_time_aware_weights(
            data["test_h2_ids"], data["test_h2_age"], data["test_h2_dt"], data["test_h2_is_exp"],
            cfg_2h["alpha_rank"], cfg_2h["alpha_time"], m05.HOP2_DISCOUNT_CONST
        )
        th2_w_sna = th2_w.copy()
        for u_idx in range(num_users):
            h1_set = {int(x) for x in data["test_h1_ids"][u_idx] if x >= 0}
            for slot_k in range(data["test_h2_ids"].shape[1]):
                iid = int(data["test_h2_ids"][u_idx, slot_k])
                if iid >= 0 and iid not in h1_set:
                    d_val = max(float(deg_ii[iid]), 1.0)
                    th2_w_sna[u_idx, slot_k] = th2_w[u_idx, slot_k] * min(1.0, float(np.sqrt(med_deg_ii / d_val)))

        sc_lgcn = np.sum(u_lgcn[:, None, :] * i_lgcn[test_cands], axis=-1)
        sc_sage = np.sum(u_sage[:, None, :] * i_sage[test_cands], axis=-1)
        sc_fg = m05.compute_fixed_gamma_scores(u_lgcn, i_int8_deq, data["test_h1_ids"], th1_w, test_cands, best_fg)
        m_lgcn, _ = m05.compute_metrics(sc_lgcn)
        m_sage, _ = m05.compute_metrics(sc_sage)
        m_fg, _ = m05.compute_metrics(sc_fg)
        m_1h, _, sc_1h, g_1h, _ = m05.run_tflite_inference(tfl_1h_path, u_lgcn, i_int8_deq, data["test_h1_ids"], th1_w, test_cands)
        m_2h, _, sc_2h, g_2h, _ = m05.run_tflite_inference(tfl_2h_path, u_lgcn, i_int8_deq, data["test_h2_ids"], th2_w, test_cands)
        m_2hsna, _, _, _, _ = m05.run_tflite_inference(tfl_2h_path, u_lgcn, i_int8_deq, data["test_h2_ids"], th2_w_sna, test_cands)

        rec2 = m05.lookup_padded_embs(i_lgcn, data["test_h1_ids"][:, -2:])
        r2m = np.mean(rec2, axis=1)
        cos_s = np.sum(u_lgcn * r2m, axis=1) / ((np.linalg.norm(u_lgcn, axis=1) * np.linalg.norm(r2m, axis=1)) + 1e-8)
        drift_m = cos_s <= float(np.quantile(cos_s, 0.35))
        m_cl_d, _ = m05.compute_metrics(sc_lgcn[drift_m])
        m_1h_d, _ = m05.compute_metrics(sc_1h[drift_m])
        m_fg_d, _ = m05.compute_metrics(sc_fg[drift_m])

        if cleanup_tmp is not None:
            cleanup_tmp.cleanup()

        entry = {
            "seed": seed,
            "best_fixed_gamma": best_fg,
            "cloud_graphsage": m_sage,
            "cloud_lightgcn": m_lgcn,
            "fixed_gamma": m_fg,
            "dc_1hop_int8": m_1h,
            "dc_2hop_int8": m_2h,
            "dc_2hop_sna_int8": m_2hsna,
            "gamma_1h_mean": round(float(g_1h.mean()), 4),
            "gamma_2h_mean": round(float(g_2h.mean()), 4),
            "high_drift_cloud_n10": m_cl_d["NDCG@10"],
            "high_drift_fixed_n10": m_fg_d["NDCG@10"],
            "high_drift_dc1h_n10": m_1h_d["NDCG@10"],
            "elapsed_sec": round(time.time() - t0, 1),
        }
        per_seed.append(entry)
        print(f"  [seed={seed}] SAGE N@10={m_sage['NDCG@10']:.4f} | LGCN={m_lgcn['NDCG@10']:.4f} | "
              f"Fixedγ({best_fg:.2f})={m_fg['NDCG@10']:.4f} | DC1h={m_1h['NDCG@10']:.4f} | "
              f"DC2h={m_2h['NDCG@10']:.4f} | 2hSNA={m_2hsna['NDCG@10']:.4f} | {entry['elapsed_sec']}s", flush=True)

    summary_keys = [
        ("cloud_graphsage", "Recall@10"), ("cloud_graphsage", "NDCG@10"),
        ("cloud_lightgcn", "Recall@10"), ("cloud_lightgcn", "NDCG@10"),
        ("fixed_gamma", "Recall@10"), ("fixed_gamma", "NDCG@10"),
        ("dc_1hop_int8", "Recall@5"), ("dc_1hop_int8", "NDCG@5"),
        ("dc_1hop_int8", "Recall@10"), ("dc_1hop_int8", "NDCG@10"),
        ("dc_2hop_int8", "Recall@10"), ("dc_2hop_int8", "NDCG@10"),
        ("dc_2hop_sna_int8", "Recall@10"), ("dc_2hop_sna_int8", "NDCG@10"),
        ("gamma_1h_mean",), ("gamma_2h_mean",),
        ("high_drift_cloud_n10",), ("high_drift_fixed_n10",), ("high_drift_dc1h_n10",),
    ]
    out = {
        "seeds": seeds,
        "sage_lr_from_seed42": sage_lr,
        "device_1h_cfg_from_seed42": cfg_1h,
        "device_2h_cfg_from_seed42": cfg_2h,
        "per_seed": per_seed,
        "summary_mean_std": summarize_runs(per_seed, summary_keys),
        "total_sec": round(time.time() - t_all, 1),
    }
    with open(OUT_DIR / "multiseed_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Da luu outputs/multiseed_results.json ({out['total_sec']}s)!")


if __name__ == "__main__":
    main()
