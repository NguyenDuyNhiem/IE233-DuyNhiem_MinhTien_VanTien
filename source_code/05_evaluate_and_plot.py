"""
05_evaluate_and_plot.py
Chay suy luan thuc te bang tf.lite.Interpreter tren toan bo tap Test Amazon Digital Music 5-core,
doi chieu day du cac cau hinh (Popularity, Cloud GraphSAGE, Cloud LightGCN, Device-Only,
Fixed gamma 0-param baseline, Device-Cloud 1-hop FP32/FP16/INT8, Device-Cloud 2-hop FP32/FP16/INT8),
kiem dinh thong ke cap (paired t-test & Wilcoxon), phan tach dt==0 / dt>0 / dt>30d,
Win/Tie/Loss & failure cases, Silhouette score (64-d Euclidean/Cosine & 2-d t-SNE),
do do tre thuc te toan gian hang, trich xuat Case Study va xuat bo bieu do 300 DPI.
"""
import os
import json
import time
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import tensorflow as tf
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.ticker import FuncFormatter
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
MODELS_DIR = OUT_DIR / "models"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25

HOP2_DISCOUNT_CONST = 0.55


def vn(val, decimals=4):
    return f"{val:.{decimals}f}".replace(".", ",")


def compute_time_aware_weights(h_ids, h_rank_age, h_dt_days, h_is_hop2=None,
                               alpha_rank=0.25, alpha_time=0.25,
                               hop2_discount=HOP2_DISCOUNT_CONST):
    valid = h_ids >= 0
    safe_age = np.maximum(h_rank_age, 0.0).astype(np.float32)
    safe_dt = np.maximum(h_dt_days, 0.0).astype(np.float32)
    w = np.exp(-alpha_rank * safe_age - alpha_time * np.log1p(safe_dt)).astype(np.float32)
    if h_is_hop2 is not None:
        w = np.where(h_is_hop2 > 0, w * np.float32(hop2_discount), w).astype(np.float32)
    return np.where(valid, w, 0.0).astype(np.float32)


def compute_metrics(scores_matrix):
    """Tinh Recall@5, NDCG@5, Recall@10, NDCG@10 (cot 0 la san pham dich thuc te)."""
    target = scores_matrix[:, 0:1]
    ranks = np.sum(scores_matrix > target, axis=1) + 1
    res = {}
    for k in [5, 10]:
        res[f"Recall@{k}"] = round(float(np.mean(ranks <= k)), 4)
        res[f"NDCG@{k}"] = round(float(np.mean(np.where(ranks <= k, 1.0 / np.log2(ranks + 1.0), 0.0))), 4)
    return res, ranks


def per_user_ndcg_recall(scores_matrix, k=10):
    target = scores_matrix[:, 0:1]
    ranks = np.sum(scores_matrix > target, axis=1) + 1
    hit = (ranks <= k).astype(np.float64)
    ndcg = np.where(ranks <= k, 1.0 / np.log2(ranks + 1.0), 0.0).astype(np.float64)
    return hit, ndcg, ranks


def tie_sensitivity(scores_matrix):
    target = scores_matrix[:, 0:1]
    tie_rate = float(np.mean(np.any(scores_matrix[:, 1:] == target, axis=1)))
    m_gt, _ = compute_metrics(scores_matrix)
    ranks_ge = np.sum(scores_matrix[:, 1:] >= target, axis=1) + 1
    m_ge = {
        "Recall@5": round(float(np.mean(ranks_ge <= 5)), 4),
        "NDCG@5": round(float(np.mean(np.where(ranks_ge <= 5, 1.0 / np.log2(ranks_ge + 1.0), 0.0))), 4),
        "Recall@10": round(float(np.mean(ranks_ge <= 10)), 4),
        "NDCG@10": round(float(np.mean(np.where(ranks_ge <= 10, 1.0 / np.log2(ranks_ge + 1.0), 0.0))), 4),
    }
    return {
        "tie_rate_pct": round(100.0 * tie_rate, 2),
        "strict_gt": m_gt,
        "conservative_ge": m_ge,
    }


def paired_test(scores_a, scores_b, mask=None, label=""):
    """Paired t-test & Wilcoxon signed-rank test on per-user NDCG@10 and Recall@10 (A - B)."""
    ha, na, _ = per_user_ndcg_recall(scores_a if mask is None else scores_a[mask], k=10)
    hb, nb, _ = per_user_ndcg_recall(scores_b if mask is None else scores_b[mask], k=10)
    dn = na - nb
    dh = ha - hb
    n = int(len(dn))

    def _run(d):
        mean_d = float(np.mean(d))
        if n < 2 or np.allclose(d, 0.0):
            return {"mean_diff": round(mean_d, 5), "t_stat": 0.0, "p_ttest": 1.0, "w_stat": 0.0, "p_wilcoxon": 1.0, "sig_005": False}
        t_res = stats.ttest_rel(d, np.zeros_like(d))
        try:
            w_res = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided")
            w_stat, p_w = float(w_res.statistic), float(w_res.pvalue)
        except ValueError:
            w_stat, p_w = 0.0, 1.0
        p_t = float(t_res.pvalue) if np.isfinite(t_res.pvalue) else 1.0
        t_s = float(t_res.statistic) if np.isfinite(t_res.statistic) else 0.0
        return {
            "mean_diff": round(mean_d, 5),
            "t_stat": round(t_s, 4),
            "p_ttest": float(f"{p_t:.4e}") if p_t < 0.001 else round(p_t, 4),
            "w_stat": round(w_stat, 2),
            "p_wilcoxon": float(f"{p_w:.4e}") if p_w < 0.001 else round(p_w, 4),
            "sig_005": bool(p_t < 0.05 and p_w < 0.05),
        }

    return {"comparison": label, "n": n, "ndcg10": _run(dn), "recall10": _run(dh)}


def win_tie_loss(ranks_a, ranks_b, ndcg_a, ndcg_b):
    win_r = int(np.sum(ranks_a < ranks_b))
    tie_r = int(np.sum(ranks_a == ranks_b))
    loss_r = int(np.sum(ranks_a > ranks_b))
    n = max(len(ranks_a), 1)
    win_n = int(np.sum(ndcg_a > ndcg_b + 1e-12))
    tie_n = int(np.sum(np.abs(ndcg_a - ndcg_b) <= 1e-12))
    loss_n = int(np.sum(ndcg_a < ndcg_b - 1e-12))
    return {
        "n": int(len(ranks_a)),
        "by_rank": {
            "win": win_r, "win_pct": round(100.0 * win_r / n, 2),
            "tie": tie_r, "tie_pct": round(100.0 * tie_r / n, 2),
            "loss": loss_r, "loss_pct": round(100.0 * loss_r / n, 2),
        },
        "by_ndcg10": {
            "win": win_n, "win_pct": round(100.0 * win_n / n, 2),
            "tie": tie_n, "tie_pct": round(100.0 * tie_n / n, 2),
            "loss": loss_n, "loss_pct": round(100.0 * loss_n / n, 2),
        },
    }


def lookup_padded_embs(item_emb, id_matrix):
    pad_row = np.zeros((1, item_emb.shape[1]), dtype=np.float32)
    padded_table = np.vstack([item_emb, pad_row])
    safe_ids = np.where(id_matrix < 0, item_emb.shape[0], id_matrix)
    return padded_table[safe_ids]


def compute_fixed_gamma_scores(u_emb, i_emb, h_ids, h_w, cands, gamma):
    local_embs = lookup_padded_embs(i_emb, h_ids)
    w_norm = h_w / (np.sum(h_w, axis=1, keepdims=True) + 1e-8)
    u_local = np.sum(local_embs * w_norm[:, :, None], axis=1)
    u_final = (1.0 - gamma) * u_emb + gamma * u_local
    return np.sum(u_final[:, None, :] * i_emb[cands], axis=-1)


def run_tflite_inference(tflite_path, u_emb, i_emb, h_ids, h_w, cands):
    model_bytes = Path(tflite_path).read_bytes()
    interpreter = tf.lite.Interpreter(model_content=model_bytes)
    interpreter.allocate_tensors()

    in_details = {d["name"].split(":")[0]: d["index"] for d in interpreter.get_input_details()}

    def get_idx(mapping, kw):
        for k, v in mapping.items():
            if kw in k:
                return v
        raise KeyError(kw)

    idx_u = get_idx(in_details, "user_global")
    idx_li = get_idx(in_details, "local_items")
    idx_lw = get_idx(in_details, "local_weights")
    idx_ci = get_idx(in_details, "cand_items")

    out_list = interpreter.get_output_details()
    idx_scores = [d["index"] for d in out_list if d["shape"][-1] == cands.shape[1]][0]
    idx_gamma = [d["index"] for d in out_list if d["shape"][-1] == 1][0]

    local_embs = lookup_padded_embs(i_emb, h_ids)
    n_users = len(u_emb)
    all_scores = np.zeros((n_users, cands.shape[1]), dtype=np.float32)
    all_gammas = np.zeros(n_users, dtype=np.float32)

    t0 = time.perf_counter()
    for u in range(n_users):
        interpreter.set_tensor(idx_u, u_emb[u:u + 1].astype(np.float32))
        interpreter.set_tensor(idx_li, local_embs[u:u + 1].astype(np.float32))
        interpreter.set_tensor(idx_lw, h_w[u:u + 1, :, None].astype(np.float32))
        interpreter.set_tensor(idx_ci, i_emb[cands[u]][None, :, :].astype(np.float32))
        interpreter.invoke()
        all_scores[u] = interpreter.get_tensor(idx_scores)[0]
        all_gammas[u] = interpreter.get_tensor(idx_gamma)[0, 0]
    lat_ms = (time.perf_counter() - t0) * 1000.0 / n_users

    metrics, ranks = compute_metrics(all_scores)
    return metrics, ranks, all_scores, all_gammas, round(lat_ms, 4)


def benchmark_full_catalog_latency(tflite_path, u_emb, i_emb, h_ids, h_w, cands_100, n_sample=100):
    """Do do tre thuc te tren toan bo gian hang (num_items) theo 2 che do:
    (1) Demo chunked loop (goi TFLite theo lo 100 SP giong 06_demo_streamlit.py)
    (2) Fast single-pass (lay user_final qua ma tran don vi I_64 + nhan ma tran numpy toan danh muc)
    """
    model_bytes = Path(tflite_path).read_bytes()
    interpreter = tf.lite.Interpreter(model_content=model_bytes)
    interpreter.allocate_tensors()
    in_details = {d["name"].split(":")[0]: d["index"] for d in interpreter.get_input_details()}

    def get_idx(kw):
        for k, v in in_details.items():
            if kw in k:
                return v
        raise KeyError(kw)

    idx_u, idx_li, idx_lw, idx_ci = get_idx("user_global"), get_idx("local_items"), get_idx("local_weights"), get_idx("cand_items")
    out_list = interpreter.get_output_details()
    idx_sc = [d["index"] for d in out_list if d["shape"][-1] == 100][0]
    idx_g = [d["index"] for d in out_list if d["shape"][-1] == 1][0]

    n_items, emb_dim = i_emb.shape
    local_embs = lookup_padded_embs(i_emb, h_ids)
    rng = np.random.default_rng(42)
    sample_users = rng.choice(len(u_emb), size=min(n_sample, len(u_emb)), replace=False)

    # Probe matrix [I_64; zeros_36] to extract exact user_final from a single TFLite invoke
    probe = np.zeros((1, 100, emb_dim), dtype=np.float32)
    probe[0, :emb_dim, :] = np.eye(emb_dim, dtype=np.float32)

    # Warmup
    for u in sample_users[:10]:
        interpreter.set_tensor(idx_u, u_emb[u:u + 1].astype(np.float32))
        interpreter.set_tensor(idx_li, local_embs[u:u + 1].astype(np.float32))
        interpreter.set_tensor(idx_lw, h_w[u:u + 1, :, None].astype(np.float32))
        interpreter.set_tensor(idx_ci, probe)
        interpreter.invoke()
        _ = i_emb @ interpreter.get_tensor(idx_sc)[0, :emb_dim]

    # 1. 100-candidate single invoke
    lat_100 = []
    for u in sample_users:
        t0 = time.perf_counter()
        interpreter.set_tensor(idx_u, u_emb[u:u + 1].astype(np.float32))
        interpreter.set_tensor(idx_li, local_embs[u:u + 1].astype(np.float32))
        interpreter.set_tensor(idx_lw, h_w[u:u + 1, :, None].astype(np.float32))
        interpreter.set_tensor(idx_ci, i_emb[cands_100[u]][None, :, :].astype(np.float32))
        interpreter.invoke()
        _ = interpreter.get_tensor(idx_sc)[0]
        _ = interpreter.get_tensor(idx_g)[0, 0]
        lat_100.append((time.perf_counter() - t0) * 1000.0)

    # 2. Full-catalog fast single-pass (1 TFLite invoke w/ probe + numpy dot over all items)
    lat_fast_tfl, lat_fast_dot, lat_fast_tot = [], [], []
    for u in sample_users:
        t0 = time.perf_counter()
        interpreter.set_tensor(idx_u, u_emb[u:u + 1].astype(np.float32))
        interpreter.set_tensor(idx_li, local_embs[u:u + 1].astype(np.float32))
        interpreter.set_tensor(idx_lw, h_w[u:u + 1, :, None].astype(np.float32))
        interpreter.set_tensor(idx_ci, probe)
        interpreter.invoke()
        u_fin = interpreter.get_tensor(idx_sc)[0, :emb_dim]
        t1 = time.perf_counter()
        _ = i_emb @ u_fin
        t2 = time.perf_counter()
        lat_fast_tfl.append((t1 - t0) * 1000.0)
        lat_fast_dot.append((t2 - t1) * 1000.0)
        lat_fast_tot.append((t2 - t0) * 1000.0)

    # 3. Demo chunked loop over all items (sample 20 users to keep runtime snappy)
    n_batches = math.ceil(n_items / 100)
    all_idx = np.arange(n_items, dtype=np.int32)
    lat_chunked = []
    for u in sample_users[:20]:
        u_vec = u_emb[u:u + 1].astype(np.float32)
        loc_e = local_embs[u:u + 1].astype(np.float32)
        loc_w = h_w[u:u + 1, :, None].astype(np.float32)
        t0 = time.perf_counter()
        for b in range(n_batches):
            chunk = all_idx[b * 100:(b + 1) * 100]
            if len(chunk) < 100:
                chunk = np.concatenate([chunk, np.zeros(100 - len(chunk), dtype=np.int32)])
            interpreter.set_tensor(idx_u, u_vec)
            interpreter.set_tensor(idx_li, loc_e)
            interpreter.set_tensor(idx_lw, loc_w)
            interpreter.set_tensor(idx_ci, i_emb[chunk][None, :, :].astype(np.float32))
            interpreter.invoke()
            _ = interpreter.get_tensor(idx_sc)[0]
        lat_chunked.append((time.perf_counter() - t0) * 1000.0)

    def _s(arr):
        return {
            "mean_ms": round(float(np.mean(arr)), 4),
            "median_ms": round(float(np.median(arr)), 4),
            "p95_ms": round(float(np.quantile(arr, 0.95)), 4),
            "min_ms": round(float(np.min(arr)), 4),
            "max_ms": round(float(np.max(arr)), 4),
        }

    return {
        "num_items_catalog": int(n_items),
        "num_users_sampled": int(len(sample_users)),
        "num_users_chunked_sampled": 20,
        "tflite_100cands": _s(lat_100),
        "full_catalog_single_pass_total": _s(lat_fast_tot),
        "full_catalog_single_pass_tflite": _s(lat_fast_tfl),
        "full_catalog_single_pass_dot": _s(lat_fast_dot),
        "full_catalog_chunked_100": _s(lat_chunked),
        "hardware": "CPU (Windows, single-thread Python/TFLite/NumPy)",
    }


def draw_architecture_diagram(meta, size_stats, best_tag, best_size_kb, best_metrics, best_lat):
    """Ve so do kien truc he thong 2 tang chuan hoc thuat (den-trang-xam trung tinh)."""
    fig, ax = plt.subplots(figsize=(10.8, 6.2))
    ax.set_xlim(0, 10.8)
    ax.set_ylim(0, 6.4)
    ax.axis("off")

    ax.text(5.4, 6.12, "KIẾN TRÚC HỆ THỐNG DEVICE–CLOUD COLLABORATIVE GNN",
            ha="center", va="center", fontsize=12.2, fontweight="bold", color="#111111")

    cloud_box = patches.FancyBboxPatch((0.3, 3.70), 10.2, 2.10, boxstyle="round,pad=0.10,rounding_size=0.14",
                                       linewidth=1.5, edgecolor="#333333", facecolor="#F4F6F8")
    ax.add_patch(cloud_box)
    ax.text(0.55, 5.58, "TẦNG CLOUD (Máy chủ trung tâm — PyTorch Geometric)",
            fontsize=10.2, fontweight="bold", color="#111111", va="center")

    def draw_box(x, y, w, h, title, body):
        b = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.10",
                                   linewidth=1.2, edgecolor="#444444", facecolor="#FFFFFF")
        ax.add_patch(b)
        ax.text(x + w/2, y + h - 0.20, title, ha="center", va="top", fontsize=9.1, fontweight="bold", color="#111111")
        ax.text(x + w/2, y + h/2 - 0.16, body, ha="center", va="center", fontsize=8.0, color="#222222", linespacing=1.36)

    draw_box(0.55, 3.90, 2.85, 1.42, "Đồ thị toàn cục (Global Graph)",
             f"{meta['num_users']:,} người dùng × {meta['num_items']:,} sản phẩm\n"
             f"{meta['num_cloud_edges']:,} cạnh lịch sử (Amazon)\n"
             f"Đồ thị Item–Item ({meta['num_item_item_edges']:,} cạnh)")

    draw_box(3.98, 3.90, 2.85, 1.42, "Cloud LightGCN & GraphSAGE",
             "Lan truyền tin nhắn đa bậc (PyG)\nHọc biểu diễn toàn cục ($d = 64$)\nTối ưu hàm mất mát BPR Loss")

    draw_box(7.40, 3.90, 2.85, 1.42, "Nén và lượng tử hóa",
             f"FP32: {vn(size_stats['item_emb_fp32_kb'], 2)} KB → FP16: {vn(size_stats['item_emb_fp16_kb'], 2)} KB\n"
             f"INT8 + Scale: {vn(size_stats['item_emb_int8_kb'], 2)} KB\n"
             f"(Giảm {vn(size_stats['saving_int8_pct'], 2)}% so với Raw JSON)")

    ax.annotate("", xy=(3.94, 4.61), xytext=(3.44, 4.61), arrowprops=dict(arrowstyle="->", lw=1.8, color="#333333"))
    ax.annotate("", xy=(7.36, 4.61), xytext=(6.87, 4.61), arrowprops=dict(arrowstyle="->", lw=1.8, color="#333333"))

    dev_box = patches.FancyBboxPatch((0.3, 0.25), 10.2, 2.15, boxstyle="round,pad=0.10,rounding_size=0.14",
                                     linewidth=1.5, edgecolor="#333333", facecolor="#F7F7F7")
    ax.add_patch(dev_box)
    ax.text(0.55, 2.18, "TẦNG DEVICE (Thiết bị người dùng — TensorFlow Lite)",
            fontsize=10.2, fontweight="bold", color="#111111", va="center")

    draw_box(0.55, 0.45, 2.85, 1.45, "Đồ thị con cục bộ (Local Subgraph)",
             "1-hop: tối đa 5 sản phẩm gần nhất\n2-hop: mở rộng tối đa 12 nút\nTrọng số $\\Delta t$ thực từ unixReviewTime")

    draw_box(3.98, 0.45, 2.85, 1.45, "Device-Encoder (.tflite)",
             "Time-Aware Attention + Regularization\nCổng hợp nhất thích nghi $\\gamma_u$\n"
             f"Bản {best_tag}: {vn(best_size_kb, 2)} KB ({vn(best_lat, 4)} ms)")

    draw_box(7.40, 0.45, 2.85, 1.45, "Xếp hạng cộng tác (Ranking)",
             "Hợp nhất biểu diễn Global và Local\nXếp hạng danh sách Top-K cục bộ\n"
             f"R@10: {vn(best_metrics['Recall@10'], 4)} | NDCG@10: {vn(best_metrics['NDCG@10'], 4)}")

    ax.annotate("", xy=(3.94, 1.18), xytext=(3.44, 1.18), arrowprops=dict(arrowstyle="->", lw=1.8, color="#333333"))
    ax.annotate("", xy=(7.36, 1.18), xytext=(6.87, 1.18), arrowprops=dict(arrowstyle="->", lw=1.8, color="#333333"))

    ax.annotate("", xy=(1.8, 3.63), xytext=(1.8, 2.48), arrowprops=dict(arrowstyle="->", lw=1.8, ls="--", color="#555555"))
    ax.text(3.65, 3.05, "Không đẩy dữ liệu tương tác thô lên Cloud\n(Bản thực nghiệm đóng băng Cloud sau huấn luyện;\nhướng mở rộng: gửi gradient ẩn danh [2], [4])",
            fontsize=7.9, color="#222222", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.28", fc="#FFFFFF", ec="#777777", lw=0.9))

    ax.annotate("", xy=(8.8, 2.48), xytext=(8.8, 3.63), arrowprops=dict(arrowstyle="->", lw=2.0, color="#222222"))
    ax.text(7.05, 3.05, "Đồng bộ định kỳ xuống thiết bị:\nBảng Item Embeddings nén và tệp .tflite",
            fontsize=8.1, color="#222222", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.28", fc="#FFFFFF", ec="#444444", lw=0.9))

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_arch_system.png", dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close()


def draw_execution_flowchart():
    """Ve luu do cac buoc chay chuong trinh."""
    fig, ax = plt.subplots(figsize=(10.6, 5.2))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    ax.text(5.3, 5.10, "LƯU ĐỒ QUY TRÌNH THỰC THI CHƯƠNG TRÌNH (END-TO-END PIPELINE)",
            ha="center", va="center", fontsize=11.8, fontweight="bold", color="#111111")

    steps = [
        (0.35, 3.05, 2.95, 1.55, "Bước 1: Tiền xử lý dữ liệu",
         "01_prepare_data.py\n• Nạp Digital_Music_5.json.gz\n• Khử trùng tất định & Δt thực\n• Tạo Global & Local Subgraphs"),
        (3.82, 3.05, 2.95, 1.55, "Bước 2: Phân tích SNA",
         "02_sna_analysis.py\n• Power-Law CSN MLE + KS\n• Clustering & 5 độ đo Centrality\n• Louvain Community Detection"),
        (7.30, 3.05, 2.95, 1.55, "Bước 3: Huấn luyện Cloud GNN",
         "03_cloud_pyg_models.py\n• LightGCN & GraphSAGE (60 ep)\n• Optimizer/Grid Search (PyG)\n• Xuất Embeddings FP32/16/INT8"),
        (7.30, 0.55, 2.95, 1.55, "Bước 4: Đóng gói biên TFLite",
         "04_device_tflite.py\n• Tách 80/20 dev_train/dev_val\n• Time-Aware + L2 + Gate penalty\n• Xuất 6 tệp .tflite cục bộ"),
        (3.82, 0.55, 2.95, 1.55, "Bước 5: Đánh giá & Thống kê",
         "05_evaluate_and_plot.py\n• Ablation + Fixed γ + t-test/W\n• Phân tách Δt, Win/Tie/Loss\n• Đo trễ toàn danh mục & biểu đồ"),
        (0.35, 0.55, 2.95, 1.55, "Bước 6: Demo tương tác",
         "06_demo_streamlit.py\n• Giả lập thiết bị biên\n• Thử nghiệm click 1h/2h + SNA\n• Quan sát $\\gamma_u$ & Top-5 tức thời"),
    ]

    for x, y, w, h, title, body in steps:
        box = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.12",
                                     linewidth=1.3, edgecolor="#333333", facecolor="#F8FAFC")
        ax.add_patch(box)
        hdr = patches.FancyBboxPatch((x, y + h - 0.38), w, 0.38, boxstyle="round,pad=0.03,rounding_size=0.08",
                                     linewidth=1.0, edgecolor="#333333", facecolor="#E6E6E6")
        ax.add_patch(hdr)
        ax.text(x + w/2, y + h - 0.19, title, ha="center", va="center", fontsize=8.8, fontweight="bold", color="#111111")
        ax.text(x + 0.14, y + (h - 0.38)/2, body, ha="left", va="center", fontsize=7.9, color="#222222", linespacing=1.35)

    ax.annotate("", xy=(3.78, 3.82), xytext=(3.34, 3.82), arrowprops=dict(arrowstyle="->", lw=1.8, color="#222222"))
    ax.annotate("", xy=(7.26, 3.82), xytext=(6.81, 3.82), arrowprops=dict(arrowstyle="->", lw=1.8, color="#222222"))
    ax.annotate("", xy=(8.77, 2.16), xytext=(8.77, 3.00), arrowprops=dict(arrowstyle="->", lw=1.8, color="#222222"))
    ax.annotate("", xy=(6.81, 1.32), xytext=(7.26, 1.32), arrowprops=dict(arrowstyle="->", lw=1.8, color="#222222"))
    ax.annotate("", xy=(3.34, 1.32), xytext=(3.78, 1.32), arrowprops=dict(arrowstyle="->", lw=1.8, color="#222222"))

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_execution_flowchart.png", dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close()


def draw_local_subgraph_diagram(alpha_rank=0.25, alpha_time=0.25):
    """Ve so do cau truc Local Subgraph 1-hop vs 2-hop (M1=5, M2=12) voi cong thuc time-aware & hang so 0,55."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.9))
    for ax in (ax1, ax2):
        ax.set_xlim(-3.05, 3.05)
        ax.set_ylim(-2.65, 2.65)
        ax.axis("off")

    ax1.set_title(
        f"Local Subgraph 1-hop ($M_1 = 5$)\n$w_m = \\exp(-{vn(alpha_rank,2)}\\cdot age_m - {vn(alpha_time,2)}\\cdot \\ln(1+\\Delta t_m))$",
        fontsize=9.6, fontweight="bold", color="#111111", pad=8
    )
    angles1 = [18, 90, 162, 234, 306]
    r1 = 1.48
    w_lbls = [
        "t-1 (Δt=0d)\nw=1,00",
        "t-2 (Δt=0d)\nw=0,78",
        "t-3 (Δt=7d)\nw=0,36",
        "t-4 (Δt=30d)\nw=0,20",
        "t-5 (Δt=90d)\nw=0,12",
    ]
    offs = [(0.24, 0.48), (0.0, 0.56), (-0.24, 0.48), (0.0, -0.58), (0.0, -0.58)]
    for idx, (ang, wlbl, (ox, oy)) in enumerate(zip(angles1, w_lbls, offs)):
        rad = np.deg2rad(ang)
        x, y = r1 * np.cos(rad), r1 * np.sin(rad)
        lw = 3.0 if idx == 0 else (2.1 if idx == 1 else 1.2)
        ax1.plot([0, x], [0, y], color="#3B6998", lw=lw, zorder=1)
        ax1.scatter([x], [y], s=560, color="#4C72B0", edgecolors="#1A365D", lw=1.5, zorder=3)
        ax1.text(x, y, f"I{idx+1}", ha="center", va="center", color="white", fontweight="bold", fontsize=9.2, zorder=4)
        ax1.text(x + ox, y + oy, wlbl, ha="center", va="center", fontsize=7.6, color="#1A365D", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.16", fc="#F4F6F8", ec="#A0AEC0", lw=0.8))

    ax1.scatter([0], [0], s=1800, color="#C44E52", edgecolors="#5C191B", lw=2.0, zorder=5)
    ax1.text(0, 0, "Thiết bị\n(User)", ha="center", va="center", color="white", fontweight="bold", fontsize=7.6, zorder=6)

    ax2.set_title(
        "Local Subgraph 2-hop ($M_2 = 12$)\nMở rộng Item–Item (chiết khấu hằng số $0,55\\cdot w_{parent}$)",
        fontsize=9.6, fontweight="bold", color="#111111", pad=8
    )
    r1_b, r2_b = 1.24, 2.24
    hop1_pts = []
    for idx, ang in enumerate(angles1):
        rad = np.deg2rad(ang)
        x, y = r1_b * np.cos(rad), r1_b * np.sin(rad)
        hop1_pts.append((x, y, ang))
        ax2.plot([0, x], [0, y], color="#2C7A7B", lw=2.5 if idx < 2 else 1.3, zorder=1)
        ax2.scatter([x], [y], s=490, color="#319795", edgecolors="#1D4044", lw=1.5, zorder=3)
        ax2.text(x, y, f"I{idx+1}", ha="center", va="center", color="white", fontweight="bold", fontsize=8.8, zorder=4)

    nbr_offsets = {0: [-20, 18], 1: [-20, 20], 2: [-18, 20], 3: [0]}
    nc = 1
    for p_idx, ofs in nbr_offsets.items():
        px, py, bang = hop1_pts[p_idx]
        for of in ofs:
            rad2 = np.deg2rad(bang + of)
            nx_, ny_ = r2_b * np.cos(rad2), r2_b * np.sin(rad2)
            ax2.plot([px, nx_], [py, ny_], color="#DD8452", lw=1.4, ls="--", zorder=1)
            ax2.scatter([nx_], [ny_], s=370, color="#DD8452", edgecolors="#8C4A27", lw=1.2, zorder=3)
            ax2.text(nx_, ny_, f"N{nc}", ha="center", va="center", color="white", fontweight="bold", fontsize=7.9, zorder=4)
            nc += 1

    ax2.scatter([0], [0], s=1800, color="#C44E52", edgecolors="#5C191B", lw=2.0, zorder=5)
    ax2.text(0, 0, "Thiết bị\n(User)", ha="center", va="center", color="white", fontweight="bold", fontsize=7.6, zorder=6)

    ax2.scatter([], [], s=100, color="#C44E52", label="Nút User cục bộ")
    ax2.scatter([], [], s=100, color="#319795", label="Sản phẩm 1-hop (vừa xem)")
    ax2.scatter([], [], s=100, color="#DD8452", label="Sản phẩm 2-hop (×0,55 hằng số)")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.10), ncol=3, fontsize=7.8, frameon=True)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_local_subgraph.png", dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close()


def draw_data_distribution_chart(meta):
    raw = meta["raw_stats"]
    ratings = raw["rating_distribution"]
    styles = raw["style_distribution"]
    total = float(raw["total_records"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.3))

    r_keys = ["1", "2", "3", "4", "5"]
    r_vals = [ratings[k] for k in r_keys]
    r_lbls = [f"{k} sao" for k in r_keys]
    bars1 = ax1.bar(r_lbls, r_vals, color=["#A0AEC0", "#A0AEC0", "#64B5CD", "#4C72B0", "#2B6CB0"],
                    edgecolor="#222222", lw=0.6, width=0.55)
    ax1.set_title("Phân bổ điểm đánh giá (Class Rating 1–5 sao)", fontsize=10.6, fontweight="bold")
    ax1.set_ylabel("Số lượt tương tác gốc")
    ax1.set_ylim(0, max(r_vals) * 1.18)
    for b, v in zip(bars1, r_vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + max(r_vals) * 0.02,
                 f"{v:,}\n({vn(100.0 * v / total, 1)}%)", ha="center", va="bottom", fontsize=7.9, fontweight="bold")

    other_cnt = styles.get("Vinyl", 0) + styles.get("DVD", 0) + styles.get("Audio Cassette", 0)
    f_lbls = ["MP3 Music", "Unknown", "Audio CD", "Vinyl / Khác"]
    f_vals = [styles.get("MP3 Music", 0), styles.get("Unknown", 0), styles.get("Audio CD", 0), other_cnt]
    bars2 = ax2.barh(f_lbls[::-1], f_vals[::-1], color=["#A0AEC0", "#64B5CD", "#DD8452", "#319795"],
                     edgecolor="#222222", lw=0.6, height=0.55)
    ax2.set_title("Phân bổ định dạng sản phẩm & Đặc trưng chính", fontsize=10.6, fontweight="bold")
    ax2.set_xlabel("Số lượt tương tác gốc")
    ax2.set_xlim(0, max(f_vals) * 1.45)
    ax2.set_xticks([0, 50000, 100000, 150000])
    ax2.set_xticklabels(["0", "50k", "100k", "150k"])
    for b, v in zip(bars2, f_vals[::-1]):
        ax2.text(v + max(f_vals) * 0.015, b.get_y() + b.get_height() / 2,
                 f"{v:,} ({vn(100.0 * v / total, 2)}%)", ha="left", va="center", fontsize=8.0, fontweight="bold")

    fig.suptitle(f"Khảo sát phân bố nhãn & đặc trưng: Amazon Digital Music 5-core ({int(total):,} bản ghi gốc)",
                 fontsize=11.0, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(FIG_DIR / "fig0_data_distribution.png", dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close()


def main():
    print("[STEP 5] Chay danh gia thuc te tren TFLite Interpreter + kiem dinh thong ke & bieu do...")
    data = np.load(DATA_DIR / "processed_data.npz")
    item_comm = np.load(DATA_DIR / "item_communities.npy")
    with open(DATA_DIR / "meta_stats.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(DATA_DIR / "id_mappings.json", "r", encoding="utf-8") as f:
        mappings = json.load(f)
    with open(OUT_DIR / "size_comparison.json", "r", encoding="utf-8") as f:
        size_stats = json.load(f)
    with open(OUT_DIR / "cloud_train_history.json", "r", encoding="utf-8") as f:
        cloud_hist = json.load(f)
    with open(OUT_DIR / "tflite_model_sizes.json", "r", encoding="utf-8") as f:
        tflite_sizes = json.load(f)

    dev_hist_path = OUT_DIR / "device_train_history.json"
    if dev_hist_path.exists():
        with open(dev_hist_path, "r", encoding="utf-8") as f:
            dev_hist = json.load(f)
        c1 = dev_hist["1hop"]["chosen_config"]
        c2 = dev_hist["2hop"]["chosen_config"]
        best_fixed_g_dev = float(dev_hist["1hop"]["fixed_gamma_dev_val"]["best_gamma"])
    else:
        dev_hist = {}
        c1 = {"alpha_rank": 0.25, "alpha_time": 0.25}
        c2 = {"alpha_rank": 0.25, "alpha_time": 0.25}
        best_fixed_g_dev = 0.75

    u_fp32 = np.load(MODELS_DIR / "cloud_user_emb_fp32.npy")
    i_fp32 = np.load(MODELS_DIR / "cloud_item_emb_fp32.npy")
    i_fp16 = np.load(MODELS_DIR / "cloud_item_emb_fp16.npy").astype(np.float32)
    q_data = np.load(MODELS_DIR / "cloud_item_emb_int8.npz")
    i_int8_deq = q_data["q"].astype(np.float32) * q_data["scale"].astype(np.float32)

    u_sage = np.load(MODELS_DIR / "cloud_sage_user_emb_fp32.npy")
    i_sage = np.load(MODELS_DIR / "cloud_sage_item_emb_fp32.npy")

    test_cands = data["test_cands"]
    test_h1_ids = data["test_h1_ids"]
    test_h2_ids = data["test_h2_ids"]
    test_h1_w = compute_time_aware_weights(
        test_h1_ids, data["test_h1_age"], data["test_h1_dt"], None,
        c1["alpha_rank"], c1["alpha_time"], HOP2_DISCOUNT_CONST
    )
    test_h2_w = compute_time_aware_weights(
        test_h2_ids, data["test_h2_age"], data["test_h2_dt"], data["test_h2_is_exp"],
        c2["alpha_rank"], c2["alpha_time"], HOP2_DISCOUNT_CONST
    )
    test_gap_days = data["test_gap_days"]
    item_content = data["item_content_feat"]
    item_pop = data["item_cloud_pop"]

    rows = []

    # 1. Popularity
    pop_scores = item_pop[test_cands]
    m_pop, _ = compute_metrics(pop_scores)
    rows.append({"Model": "Popularity (Baseline)", **m_pop, "Size_KB": "-", "Latency_ms": "-"})

    # 2. Cloud-Only GraphSAGE (fair 60ep + conv L2 + tuned lr)
    sage_scores = np.sum(u_sage[:, None, :] * i_sage[test_cands], axis=-1)
    m_sage, _ = compute_metrics(sage_scores)
    rows.append({"Model": "Cloud-Only (PyG GraphSAGE)", **m_sage, "Size_KB": "-", "Latency_ms": "-"})

    # 3. Cloud-Only LightGCN
    cloud_scores = np.sum(u_fp32[:, None, :] * i_fp32[test_cands], axis=-1)
    m_cloud, r_cloud = compute_metrics(cloud_scores)
    rows.append({"Model": "Cloud-Only (PyG LightGCN)", **m_cloud, "Size_KB": "-", "Latency_ms": "-"})

    # 4. Device-Only (Local Content, time-aware weights)
    local_c = lookup_padded_embs(item_content, test_h1_ids)
    w_norm = test_h1_w / (np.sum(test_h1_w, axis=1, keepdims=True) + 1e-8)
    u_dev_only = np.sum(local_c * w_norm[:, :, None], axis=1)
    dev_scores = np.sum(u_dev_only[:, None, :] * item_content[test_cands], axis=-1)
    m_dev, _ = compute_metrics(dev_scores)
    rows.append({"Model": "Device-Only (Local Content)", **m_dev, "Size_KB": "-", "Latency_ms": "-"})

    # 5. Non-learned Fixed gamma baseline (0 trainable params, selected on dev_val)
    fixed_sweep = {}
    fixed_scores_map = {}
    for g_val in [0.00, 0.50, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00]:
        sc_fg = compute_fixed_gamma_scores(u_fp32, i_int8_deq, test_h1_ids, test_h1_w, test_cands, g_val)
        m_fg, _ = compute_metrics(sc_fg)
        fixed_sweep[f"{g_val:.2f}"] = m_fg
        fixed_scores_map[f"{g_val:.2f}"] = sc_fg
    fg_key = f"{best_fixed_g_dev:.2f}"
    if fg_key not in fixed_scores_map:
        fixed_scores_map[fg_key] = compute_fixed_gamma_scores(u_fp32, i_int8_deq, test_h1_ids, test_h1_w, test_cands, best_fixed_g_dev)
        fixed_sweep[fg_key], _ = compute_metrics(fixed_scores_map[fg_key])
    sc_fg_best = fixed_scores_map[fg_key]
    m_fg_best, _ = compute_metrics(sc_fg_best)
    rows.append({"Model": f"Fixed γ={fg_key} (0-param, 1-hop)", **m_fg_best, "Size_KB": "0.00", "Latency_ms": "-"})

    # 6–11. Device-Cloud 1-hop & 2-hop (FP32 / FP16 / INT8)
    m_1h_32, r_1h_32, sc_1h_32, g_1h_32, lat_1h_32 = run_tflite_inference(
        MODELS_DIR / "device_1hop_fp32.tflite", u_fp32, i_fp32, test_h1_ids, test_h1_w, test_cands
    )
    rows.append({"Model": "Device-Cloud (1-hop, FP32)", **m_1h_32, "Size_KB": tflite_sizes["1hop_fp32_kb"], "Latency_ms": lat_1h_32})

    m_1h_16, r_1h_16, sc_1h_16, g_1h_16, lat_1h_16 = run_tflite_inference(
        MODELS_DIR / "device_1hop_fp16.tflite", u_fp32, i_fp16, test_h1_ids, test_h1_w, test_cands
    )
    rows.append({"Model": "Device-Cloud (1-hop, FP16)", **m_1h_16, "Size_KB": tflite_sizes["1hop_fp16_kb"], "Latency_ms": lat_1h_16})

    m_1h_8, r_1h_8, sc_1h_8, g_1h_8, lat_1h_8 = run_tflite_inference(
        MODELS_DIR / "device_1hop_int8.tflite", u_fp32, i_int8_deq, test_h1_ids, test_h1_w, test_cands
    )
    rows.append({"Model": "Device-Cloud (1-hop, INT8)", **m_1h_8, "Size_KB": tflite_sizes["1hop_int8_kb"], "Latency_ms": lat_1h_8})

    m_2h_32, r_2h_32, sc_2h_32, g_2h_32, lat_2h_32 = run_tflite_inference(
        MODELS_DIR / "device_2hop_fp32.tflite", u_fp32, i_fp32, test_h2_ids, test_h2_w, test_cands
    )
    rows.append({"Model": "Device-Cloud (2-hop, FP32)", **m_2h_32, "Size_KB": tflite_sizes["2hop_fp32_kb"], "Latency_ms": lat_2h_32})

    m_2h_16, r_2h_16, sc_2h_16, g_2h_16, lat_2h_16 = run_tflite_inference(
        MODELS_DIR / "device_2hop_fp16.tflite", u_fp32, i_fp16, test_h2_ids, test_h2_w, test_cands
    )
    rows.append({"Model": "Device-Cloud (2-hop, FP16)", **m_2h_16, "Size_KB": tflite_sizes["2hop_fp16_kb"], "Latency_ms": lat_2h_16})

    m_2h_8, r_2h_8, sc_2h_8, g_2h_8, lat_2h_8 = run_tflite_inference(
        MODELS_DIR / "device_2hop_int8.tflite", u_fp32, i_int8_deq, test_h2_ids, test_h2_w, test_cands
    )
    rows.append({"Model": "Device-Cloud (2-hop, INT8)", **m_2h_8, "Size_KB": tflite_sizes["2hop_int8_kb"], "Latency_ms": lat_2h_8})

    df_res = pd.DataFrame(rows)
    df_res.to_csv(OUT_DIR / "ablation_results.csv", index=False)
    print("\n=== KET QUA THUC NGHIEM TREN AMAZON DIGITAL MUSIC 5-CORE ===")
    print(df_res.to_string(index=False))

    # ==================== PHAN TICH CONG GAMMA_U THEO MUC DO DICH CHUYEN SO THICH ====================
    recent2_embs = lookup_padded_embs(i_fp32, test_h1_ids[:, -2:])
    recent2_mean = np.mean(recent2_embs, axis=1)
    cos_sim = np.sum(u_fp32 * recent2_mean, axis=1) / (
        (np.linalg.norm(u_fp32, axis=1) * np.linalg.norm(recent2_mean, axis=1)) + 1e-8
    )
    drift_thr = float(np.quantile(cos_sim, 0.35))
    drift_mask = cos_sim <= drift_thr
    stable_mask = ~drift_mask

    use_1hop_primary = m_1h_8["NDCG@10"] >= m_2h_8["NDCG@10"]
    primary_tag = "1-hop INT8" if use_1hop_primary else "2-hop INT8"
    primary_size_kb = tflite_sizes["1hop_int8_kb"] if use_1hop_primary else tflite_sizes["2hop_int8_kb"]
    primary_metrics = m_1h_8 if use_1hop_primary else m_2h_8
    primary_lat = lat_1h_8 if use_1hop_primary else lat_2h_8
    g_prim = g_1h_8 if use_1hop_primary else g_2h_8
    sc_prim = sc_1h_8 if use_1hop_primary else sc_2h_8
    r_prim = r_1h_8 if use_1hop_primary else r_2h_8

    mc_d, _ = compute_metrics(cloud_scores[drift_mask])
    md_d, _ = compute_metrics(dev_scores[drift_mask])
    m1_d, _ = compute_metrics(sc_1h_8[drift_mask])
    m2_d, _ = compute_metrics(sc_2h_8[drift_mask])
    mfg_d, _ = compute_metrics(sc_fg_best[drift_mask])

    mc_s, _ = compute_metrics(cloud_scores[stable_mask])
    md_s, _ = compute_metrics(dev_scores[stable_mask])
    m1_s, _ = compute_metrics(sc_1h_8[stable_mask])
    m2_s, _ = compute_metrics(sc_2h_8[stable_mask])
    mfg_s, _ = compute_metrics(sc_fg_best[stable_mask])

    m_prim_d = m1_d if use_1hop_primary else m2_d
    m_prim_s = m1_s if use_1hop_primary else m2_s
    m_prim_all = m_1h_8 if use_1hop_primary else m_2h_8

    tie_all = {
        "popularity": tie_sensitivity(pop_scores),
        "device_only": tie_sensitivity(dev_scores),
        "cloud_graphsage": tie_sensitivity(sage_scores),
        "cloud_lightgcn": tie_sensitivity(cloud_scores),
        f"fixed_gamma_{fg_key}": tie_sensitivity(sc_fg_best),
        "dc_1hop_int8": tie_sensitivity(sc_1h_8),
        "dc_2hop_int8": tie_sensitivity(sc_2h_8),
    }

    segment_stats = {
        "primary_variant": primary_tag,
        "cosine_threshold_35pct": round(drift_thr, 4),
        "best_fixed_gamma_dev_val": best_fixed_g_dev,
        "tie_sensitivity": {
            "popularity_tie_rate_pct": tie_all["popularity"]["tie_rate_pct"],
            "popularity_strict_gt": tie_all["popularity"]["strict_gt"],
            "popularity_conservative_ge": tie_all["popularity"]["conservative_ge"],
            "device_only_tie_rate_pct": tie_all["device_only"]["tie_rate_pct"],
            "device_only_strict_gt": tie_all["device_only"]["strict_gt"],
            "device_only_conservative_ge": tie_all["device_only"]["conservative_ge"],
            "all_models": tie_all,
        },
        "gamma_distribution_1hop": {
            "min": round(float(g_1h_8.min()), 4),
            "p10": round(float(np.quantile(g_1h_8, 0.10)), 4),
            "median": round(float(np.median(g_1h_8)), 4),
            "mean": round(float(g_1h_8.mean()), 4),
            "std": round(float(g_1h_8.std()), 4),
            "p90": round(float(np.quantile(g_1h_8, 0.90)), 4),
            "max": round(float(g_1h_8.max()), 4),
            "pct_gt_095": round(100.0 * float(np.mean(g_1h_8 > 0.95)), 2),
            "pct_gt_099": round(100.0 * float(np.mean(g_1h_8 > 0.99)), 2),
        },
        "high_drift": {
            "count": int(drift_mask.sum()),
            "pct": round(100.0 * drift_mask.sum() / len(drift_mask), 1),
            "gamma_mean": round(float(g_prim[drift_mask].mean()), 4),
            "gamma_1h_mean": round(float(g_1h_8[drift_mask].mean()), 4),
            "gamma_2h_mean": round(float(g_2h_8[drift_mask].mean()), 4),
            "cloud_r10": mc_d["Recall@10"], "cloud_n10": mc_d["NDCG@10"],
            "dev_r10": md_d["Recall@10"], "dev_n10": md_d["NDCG@10"],
            "fixed_gamma_r10": mfg_d["Recall@10"], "fixed_gamma_n10": mfg_d["NDCG@10"],
            "dc_primary_r10": m_prim_d["Recall@10"], "dc_primary_n10": m_prim_d["NDCG@10"],
            "dc1h_r10": m1_d["Recall@10"], "dc1h_n10": m1_d["NDCG@10"],
            "dc2h_r10": m2_d["Recall@10"], "dc2h_n10": m2_d["NDCG@10"],
        },
        "stable": {
            "count": int(stable_mask.sum()),
            "pct": round(100.0 * stable_mask.sum() / len(stable_mask), 1),
            "gamma_mean": round(float(g_prim[stable_mask].mean()), 4),
            "gamma_1h_mean": round(float(g_1h_8[stable_mask].mean()), 4),
            "gamma_2h_mean": round(float(g_2h_8[stable_mask].mean()), 4),
            "cloud_r10": mc_s["Recall@10"], "cloud_n10": mc_s["NDCG@10"],
            "dev_r10": md_s["Recall@10"], "dev_n10": md_s["NDCG@10"],
            "fixed_gamma_r10": mfg_s["Recall@10"], "fixed_gamma_n10": mfg_s["NDCG@10"],
            "dc_primary_r10": m_prim_s["Recall@10"], "dc_primary_n10": m_prim_s["NDCG@10"],
            "dc1h_r10": m1_s["Recall@10"], "dc1h_n10": m1_s["NDCG@10"],
            "dc2h_r10": m2_s["Recall@10"], "dc2h_n10": m2_s["NDCG@10"],
        },
        "overall": {
            "gamma_mean": round(float(g_prim.mean()), 4),
            "gamma_1h_mean": round(float(g_1h_8.mean()), 4),
            "gamma_2h_mean": round(float(g_2h_8.mean()), 4),
            "cloud_r10": m_cloud["Recall@10"], "cloud_n10": m_cloud["NDCG@10"],
            "dev_r10": m_dev["Recall@10"], "dev_n10": m_dev["NDCG@10"],
            "fixed_gamma_r10": m_fg_best["Recall@10"], "fixed_gamma_n10": m_fg_best["NDCG@10"],
            "dc_primary_r10": m_prim_all["Recall@10"], "dc_primary_n10": m_prim_all["NDCG@10"],
            "dc1h_r10": m_1h_8["Recall@10"], "dc1h_n10": m_1h_8["NDCG@10"],
            "dc2h_r10": m_2h_8["Recall@10"], "dc2h_n10": m_2h_8["NDCG@10"],
        }
    }
    with open(OUT_DIR / "segment_gamma_stats.json", "w", encoding="utf-8") as f:
        json.dump(segment_stats, f, indent=2)

    # ==================== KIEM CHUNG CAU TRUC DO THI SNA TREN 2-HOP (FIX CLAMP <= 1.0) ====================
    item_neighbors = data["item_neighbors"]
    n_items = meta["num_items"]
    adj_sets = [set() for _ in range(n_items)]
    for ii in range(n_items):
        for nb in item_neighbors[ii]:
            if nb != -1 and int(nb) != ii:
                adj_sets[ii].add(int(nb))
                adj_sets[int(nb)].add(ii)
    deg_ii = np.array([len(s) for s in adj_sets], dtype=np.float32)
    med_deg_ii = float(np.median(deg_ii[deg_ii > 0])) if np.any(deg_ii > 0) else 5.0
    hub_thr_deg = float(np.quantile(deg_ii[deg_ii > 0], 0.90)) if np.any(deg_ii > 0) else 20.0

    # Phat bac nut SNA (clamp <= 1.0 de KHONG khuech dai nut bac < median)
    test_h2_w_sna = test_h2_w.copy()
    has_hub_in_2hop = np.zeros(len(test_h2_ids), dtype=bool)
    for u_idx in range(len(test_h2_ids)):
        h1_set = {int(x) for x in test_h1_ids[u_idx] if x >= 0}
        for slot_k in range(test_h2_ids.shape[1]):
            iid = int(test_h2_ids[u_idx, slot_k])
            if iid >= 0 and iid not in h1_set:
                d_val = max(float(deg_ii[iid]), 1.0)
                if d_val >= hub_thr_deg:
                    has_hub_in_2hop[u_idx] = True
                penalty = min(1.0, float(np.sqrt(med_deg_ii / d_val)))
                test_h2_w_sna[u_idx, slot_k] = test_h2_w[u_idx, slot_k] * penalty

    m_2h_sna, _, sc_2h_sna, _, lat_2h_sna = run_tflite_inference(
        MODELS_DIR / "device_2hop_int8.tflite", u_fp32, i_int8_deq, test_h2_ids, test_h2_w_sna, test_cands
    )
    m_1h_hub, _ = compute_metrics(sc_1h_8[has_hub_in_2hop])
    m_2h_hub, _ = compute_metrics(sc_2h_8[has_hub_in_2hop])
    m_2hsna_hub, _ = compute_metrics(sc_2h_sna[has_hub_in_2hop])
    no_hub_mask = ~has_hub_in_2hop
    m_1h_nonhub, _ = compute_metrics(sc_1h_8[no_hub_mask])
    m_2h_nonhub, _ = compute_metrics(sc_2h_8[no_hub_mask])
    m_2hsna_nonhub, _ = compute_metrics(sc_2h_sna[no_hub_mask])

    sna_graph_ablation = {
        "penalty_formula": "min(1.0, sqrt(median_deg_ii / d_i)) applied only to expanded 2-hop neighbors",
        "hub_degree_threshold_p90": round(hub_thr_deg, 1),
        "median_item_item_degree": round(med_deg_ii, 1),
        "users_hitting_hub_in_2hop": int(has_hub_in_2hop.sum()),
        "users_hitting_hub_pct": round(100.0 * float(has_hub_in_2hop.mean()), 2),
        "overall": {
            "dc_1hop_int8": m_1h_8,
            "dc_2hop_int8_standard": m_2h_8,
            "dc_2hop_int8_sna_deg_penalty": m_2h_sna,
            "latency_2hop_sna_ms": lat_2h_sna,
        },
        "hub_exposed_users": {
            "count": int(has_hub_in_2hop.sum()),
            "dc_1hop_int8": m_1h_hub,
            "dc_2hop_int8_standard": m_2h_hub,
            "dc_2hop_int8_sna_deg_penalty": m_2hsna_hub,
        },
        "non_hub_users": {
            "count": int(no_hub_mask.sum()),
            "dc_1hop_int8": m_1h_nonhub,
            "dc_2hop_int8_standard": m_2h_nonhub,
            "dc_2hop_int8_sna_deg_penalty": m_2hsna_nonhub,
        },
    }
    with open(OUT_DIR / "sna_graph_ablation.json", "w", encoding="utf-8") as f:
        json.dump(sna_graph_ablation, f, indent=2)

    # ==================== TRANSPARENCY STATS: Δt, STAT TESTS, WIN/TIE/LOSS, FAILURES, SILHOUETTE, BANDWIDTH ====================
    dt_masks = {
        "full": np.ones(len(test_gap_days), dtype=bool),
        "dt_eq_0": test_gap_days == 0,
        "dt_gt_0": test_gap_days > 0,
        "dt_gt_30d": test_gap_days > 30.0,
        "dt_gt_365d": test_gap_days > 365.0,
    }
    dt_decomp = {}
    for key, msk in dt_masks.items():
        if int(msk.sum()) == 0:
            continue
        dt_decomp[key] = {
            "count": int(msk.sum()),
            "pct": round(100.0 * float(msk.mean()), 2),
            "cloud_lgcn": compute_metrics(cloud_scores[msk])[0],
            "fixed_gamma_075": compute_metrics(fixed_scores_map["0.75"][msk])[0],
            "fixed_gamma_080": compute_metrics(fixed_scores_map["0.80"][msk])[0],
            f"fixed_gamma_best_{fg_key}": compute_metrics(sc_fg_best[msk])[0],
            "dc_1hop_int8": compute_metrics(sc_1h_8[msk])[0],
            "dc_2hop_int8": compute_metrics(sc_2h_8[msk])[0],
            "gamma_1h_mean": round(float(g_1h_8[msk].mean()), 4),
        }

    stat_tests = [
        paired_test(sc_1h_8, cloud_scores, None, "DC 1h INT8 vs Cloud LightGCN (Full)"),
        paired_test(sc_1h_8, sc_2h_8, None, "DC 1h INT8 vs DC 2h INT8 (Full)"),
        paired_test(sc_1h_8, sc_1h_32, None, "DC 1h INT8 vs DC 1h FP32 (Full)"),
        paired_test(sc_1h_8, sc_fg_best, None, f"DC 1h INT8 vs Fixed γ={fg_key} (Full)"),
        paired_test(sc_1h_8, fixed_scores_map["0.75"], None, "DC 1h INT8 vs Fixed γ=0.75 (Full)"),
    ]
    if fg_key != "0.80":
        stat_tests.append(paired_test(sc_1h_8, fixed_scores_map["0.80"], None, "DC 1h INT8 vs Fixed γ=0.80 (Full)"))
    stat_tests.extend([
        paired_test(sc_1h_8, cloud_scores, drift_mask, "DC 1h INT8 vs Cloud LightGCN (High Drift)"),
        paired_test(sc_1h_8, cloud_scores, stable_mask, "DC 1h INT8 vs Cloud LightGCN (Stable)"),
        paired_test(sc_1h_8, sc_fg_best, drift_mask, f"DC 1h INT8 vs Fixed γ={fg_key} (High Drift)"),
        paired_test(sc_1h_8, sc_fg_best, stable_mask, f"DC 1h INT8 vs Fixed γ={fg_key} (Stable)"),
        paired_test(sc_1h_8, cloud_scores, dt_masks["dt_eq_0"], "DC 1h INT8 vs Cloud LightGCN (Δt==0)"),
        paired_test(sc_1h_8, cloud_scores, dt_masks["dt_gt_0"], "DC 1h INT8 vs Cloud LightGCN (Δt>0)"),
        paired_test(sc_1h_8, cloud_scores, dt_masks["dt_gt_30d"], "DC 1h INT8 vs Cloud LightGCN (Δt>30d)"),
        paired_test(sc_1h_8, sc_fg_best, dt_masks["dt_gt_0"], f"DC 1h INT8 vs Fixed γ={fg_key} (Δt>0)"),
        paired_test(sc_1h_8, sc_fg_best, dt_masks["dt_gt_30d"], f"DC 1h INT8 vs Fixed γ={fg_key} (Δt>30d)"),
        paired_test(sc_2h_8, sc_1h_8, no_hub_mask, f"DC 2h vs DC 1h (Non-Hub, n={int(no_hub_mask.sum())})"),
        paired_test(sc_2h_sna, sc_2h_8, None, "2h_SNA vs 2h (Full)"),
        paired_test(sc_2h_sna, sc_2h_8, has_hub_in_2hop, f"2h_SNA vs 2h (Hub-Exposed, n={int(has_hub_in_2hop.sum())})"),
        paired_test(sc_2h_sna, sc_1h_8, None, "2h_SNA vs 1h (Full)"),
        paired_test(sc_2h_sna, sc_1h_8, no_hub_mask, f"2h_SNA vs 1h (Non-Hub, n={int(no_hub_mask.sum())})"),
    ])

    _, ndcg_1h, ranks_1h = per_user_ndcg_recall(sc_1h_8, k=10)
    _, ndcg_cl, ranks_cl = per_user_ndcg_recall(cloud_scores, k=10)
    _, ndcg_fg, ranks_fg = per_user_ndcg_recall(sc_fg_best, k=10)
    wtl_vs_cloud = win_tie_loss(ranks_1h, ranks_cl, ndcg_1h, ndcg_cl)
    wtl_vs_fixed = win_tie_loss(ranks_1h, ranks_fg, ndcg_1h, ndcg_fg)

    # Top-3 honest failure cases where DC 1h INT8 lost badly to Cloud-Only
    id2user = mappings["id2user_full"]
    id2item = mappings["id2item_full"]
    item_labels = mappings["item_labels"]
    drop_order = np.argsort(ranks_cl - ranks_1h)  # most negative first
    failure_cases = []
    for u_i in drop_order:
        if ranks_cl[u_i] <= 5 and ranks_1h[u_i] >= 30:
            tgt = int(test_cands[u_i, 0])
            rec_items = [item_labels[int(x)] for x in test_h1_ids[u_i] if x >= 0][-3:]
            failure_cases.append({
                "user_index": int(u_i),
                "user_id_raw": id2user[int(u_i)],
                "cloud_rank": int(ranks_cl[u_i]),
                "dc_1hop_int8_rank": int(ranks_1h[u_i]),
                "rank_drop": int(ranks_1h[u_i] - ranks_cl[u_i]),
                "gamma_u": round(float(g_1h_8[u_i]), 4),
                "cosine_sim": round(float(cos_sim[u_i]), 4),
                "test_gap_days": round(float(test_gap_days[u_i]), 1),
                "ground_truth_asin": id2item[tgt],
                "ground_truth_label": item_labels[tgt],
                "recent_local_1hop": rec_items,
            })
        if len(failure_cases) >= 3:
            break

    # t-SNE + Quantitative Silhouette Score (64-d Euclidean, 64-d Cosine, 2-d t-SNE)
    top6_mask = (item_comm >= 0) & (item_comm < 6)
    sel_idx = np.where(top6_mask)[0]
    rng = np.random.default_rng(42)
    if len(sel_idx) > 700:
        sel_idx = rng.choice(sel_idx, size=700, replace=False)
    sel_labels = item_comm[sel_idx]
    sel_embs = i_fp32[sel_idx]
    tsne_2d = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(sel_embs)
    sil_64_euc = float(silhouette_score(sel_embs, sel_labels, metric="euclidean"))
    sil_64_cos = float(silhouette_score(sel_embs, sel_labels, metric="cosine"))
    sil_2d_tsne = float(silhouette_score(tsne_2d, sel_labels, metric="euclidean"))

    # Apples-to-apples bandwidth comparison
    emb_int8_kb = float(size_stats["item_emb_int8_kb"])
    tfl_1h_kb = float(tflite_sizes["1hop_int8_kb"])
    tfl_2h_kb = float(tflite_sizes["2hop_int8_kb"])
    nbr_i16_kb = float(size_stats.get("item_neighbors_int16_kb", 0.0))
    nbr_i32_kb = float(size_stats.get("item_neighbors_int32_kb", 0.0))
    nbr_npz_kb = float(size_stats.get("item_neighbors_npz_kb", 0.0))
    bandwidth_table = {
        "raw_json_kept_kb": float(size_stats["raw_data_kb"]),
        "raw_gz_kept_kb": float(size_stats.get("raw_gz_kept_kb") or meta.get("raw_gz_kb_kept", 0.0)),
        "binary_tuple_kept_12b_kb": float(size_stats.get("binary_tuple_kept_12b_kb") or meta.get("binary_tuple_kb_kept_12b", 0.0)),
        "binary_tuple_cloud_12b_kb": float(size_stats.get("binary_tuple_cloud_12b_kb") or meta.get("binary_tuple_kb_cloud_12b", 0.0)),
        "item_emb_fp32_kb": float(size_stats["item_emb_fp32_kb"]),
        "item_emb_fp16_kb": float(size_stats["item_emb_fp16_kb"]),
        "item_emb_int8_kb": emb_int8_kb,
        "tflite_1hop_int8_kb": tfl_1h_kb,
        "tflite_2hop_int8_kb": tfl_2h_kb,
        "item_neighbors_int16_kb": nbr_i16_kb,
        "item_neighbors_int32_kb": nbr_i32_kb,
        "item_neighbors_npz_kb": nbr_npz_kb,
        "total_pkg_1hop_int8_kb": round(emb_int8_kb + tfl_1h_kb, 2),
        "total_pkg_2hop_int8_i16_kb": round(emb_int8_kb + tfl_2h_kb + nbr_i16_kb, 2),
        "total_pkg_2hop_int8_i32_kb": round(emb_int8_kb + tfl_2h_kb + nbr_i32_kb, 2),
        "total_pkg_2hop_int8_npz_kb": round(emb_int8_kb + tfl_2h_kb + nbr_npz_kb, 2),
    }

    transparency = {
        "best_fixed_gamma_dev_val": best_fixed_g_dev,
        "fixed_gamma_test_sweep": fixed_sweep,
        "timestamp_gap_decomposition": dt_decomp,
        "paired_statistical_tests": stat_tests,
        "win_tie_loss_dc1h_vs_cloud": wtl_vs_cloud,
        "win_tie_loss_dc1h_vs_fixed_gamma": wtl_vs_fixed,
        "failure_cases_dc1h_vs_cloud": failure_cases,
        "tsne_silhouette": {
            "n_samples": int(len(sel_idx)),
            "n_communities": 6,
            "silhouette_64d_euclidean": round(sil_64_euc, 4),
            "silhouette_64d_cosine": round(sil_64_cos, 4),
            "silhouette_2d_tsne": round(sil_2d_tsne, 4),
        },
        "bandwidth_apples_to_apples": bandwidth_table,
    }
    with open(OUT_DIR / "transparency_stats.json", "w", encoding="utf-8") as f:
        json.dump(transparency, f, indent=2, ensure_ascii=False)

    print("\n=== FULL-CATALOG LATENCY BENCHMARK ===")
    lat_bench = benchmark_full_catalog_latency(
        MODELS_DIR / "device_1hop_int8.tflite", u_fp32, i_int8_deq, test_h1_ids, test_h1_w, test_cands, n_sample=100
    )
    with open(OUT_DIR / "latency_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(lat_bench, f, indent=2)
    print(json.dumps(lat_bench, indent=2))

    print("\n=== SILHOUETTE & WIN/TIE/LOSS ===")
    print(json.dumps(transparency["tsne_silhouette"], indent=2))
    print("W/T/L vs Cloud (rank):", wtl_vs_cloud["by_rank"])
    print(f"W/T/L vs Fixed γ={fg_key} (rank):", wtl_vs_fixed["by_rank"])

    # ==================== TRICH XUAT CASE STUDY THUC TE ====================
    imp = r_cloud - r_prim
    cs_cands = np.where((r_cloud >= 15) & (r_prim <= 2) & drift_mask)[0]
    if len(cs_cands) == 0:
        cs_cands = np.where((r_cloud >= 10) & (r_prim <= 3))[0]
    best_u = int(cs_cands[np.argmax(imp[cs_cands])]) if len(cs_cands) > 0 else int(np.argmax(imp))

    cloud_top5_idx = np.argsort(-cloud_scores[best_u])[:5]
    dc_top5_idx = np.argsort(-sc_prim[best_u])[:5]
    target_iid = int(test_cands[best_u, 0])
    recent_1hop = [int(i) for i in test_h1_ids[best_u] if i >= 0]
    cloud_edges = data["cloud_edges"]
    u_cloud_items = [int(i) for u, i in cloud_edges if u == best_u]

    case_study = {
        "primary_variant": primary_tag,
        "user_index": best_u,
        "user_id_raw": id2user[best_u],
        "cloud_history_count": len(u_cloud_items),
        "cloud_history_sample": [item_labels[i] for i in u_cloud_items[:3]],
        "recent_local_1hop_items": [item_labels[i] for i in recent_1hop[-3:]],
        "recent_local_1hop_asins": [id2item[i] for i in recent_1hop[-3:]],
        "test_gap_days": round(float(test_gap_days[best_u]), 1),
        "ground_truth_asin": id2item[target_iid],
        "ground_truth_label": item_labels[target_iid],
        "cosine_sim_cloud_vs_recent": round(float(cos_sim[best_u]), 4),
        "cloud_only_rank": int(r_cloud[best_u]),
        "device_cloud_primary_rank": int(r_prim[best_u]),
        "device_cloud_1hop_rank": int(r_1h_8[best_u]),
        "device_cloud_2hop_rank": int(r_2h_8[best_u]),
        "learned_gamma_u": round(float(g_prim[best_u]), 4),
        "learned_gamma_1hop": round(float(g_1h_8[best_u]), 4),
        "learned_gamma_2hop": round(float(g_2h_8[best_u]), 4),
        "cloud_only_top5": [item_labels[int(test_cands[best_u, idx])] for idx in cloud_top5_idx],
        "cloud_only_top5_asins": [id2item[int(test_cands[best_u, idx])] for idx in cloud_top5_idx],
        "device_cloud_top5": [item_labels[int(test_cands[best_u, idx])] for idx in dc_top5_idx],
        "device_cloud_top5_asins": [id2item[int(test_cands[best_u, idx])] for idx in dc_top5_idx],
    }
    with open(OUT_DIR / "case_study.json", "w", encoding="utf-8") as f:
        json.dump(case_study, f, indent=2, ensure_ascii=False)
    print("\n=== CASE STUDY THUC TE (AMAZON DIGITAL MUSIC) ===")
    print(json.dumps(case_study, indent=2, ensure_ascii=False))

    # ==================== XUAT BO BIEU DO 300 DPI ====================
    draw_data_distribution_chart(meta)
    draw_architecture_diagram(meta, size_stats, primary_tag, primary_size_kb, primary_metrics, primary_lat)
    draw_execution_flowchart()
    draw_local_subgraph_diagram(c1["alpha_rank"], c1["alpha_time"])

    vn_y_fmt = FuncFormatter(lambda v, _: vn(v, 2))

    # Fig 1: Data size comparison (apples-to-apples including gzip & binary tuple 12B!)
    fig, ax = plt.subplots(figsize=(9.8, 4.9))
    labels = [
        "Raw JSON\n(không nén)",
        "Gzip JSON\n(.json.gz)",
        "Binary Tuple\n12B/cạnh",
        "Item Emb\nFP32",
        "Item Emb\nFP16",
        "Gói 1-hop\nINT8 tổng",
    ]
    vals = [
        bandwidth_table["raw_json_kept_kb"],
        bandwidth_table["raw_gz_kept_kb"],
        bandwidth_table["binary_tuple_kept_12b_kb"],
        bandwidth_table["item_emb_fp32_kb"],
        bandwidth_table["item_emb_fp16_kb"],
        bandwidth_table["total_pkg_1hop_int8_kb"],
    ]
    cols = ["#C44E52", "#D97706", "#8B5CF6", "#4C72B0", "#64B5CD", "#55A868"]
    bars = ax.bar(labels, vals, color=cols, edgecolor="#333333", lw=0.6, width=0.58)
    ax.set_ylabel("Dung lượng (KB)")
    ax.set_ylim(0, max(vals) * 1.22)
    ax.set_title("So sánh dung lượng đối chứng công bằng: Raw / Gzip / Binary 12B vs Embeddings INT8", fontsize=10.6, fontweight="bold")
    for bar, v in zip(bars, vals):
        pct = 100.0 * v / vals[0]
        ax.text(bar.get_x() + bar.get_width()/2, v + max(vals)*0.02, f"{vn(v, 1)} KB\n({vn(pct, 2)}%)",
                ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_data_size_comparison.png", dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close()

    # Fig 2: Cloud Training Curves (LightGCN vs fair GraphSAGE)
    hl, hs = cloud_hist["lightgcn"], cloud_hist["graphsage"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.5))
    ax1.plot(hl["epoch"], hl["bpr_loss"], "o-", color="#C44E52", lw=2, label="LightGCN (3 lớp LGConv)")
    ax1.plot(hs["epoch"], hs["bpr_loss"], "s--", color="#4C72B0", lw=2, label=f"GraphSAGE (2 lớp, lr={hs.get('lr', 0.01):g})")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("BPR Loss (Train)")
    ax1.set_title("Hội tụ hàm mất mát BPR Loss trên Cloud (60 epoch)", fontsize=10.5, fontweight="bold")
    ax1.legend(fontsize=8.3, frameon=True)

    ax2.plot(hl["epoch"], hl["val_ndcg10"], "o-", color="#C44E52", lw=2, label="LightGCN Val NDCG@10")
    ax2.plot(hs["epoch"], hs["val_ndcg10"], "s--", color="#4C72B0", lw=2, label="GraphSAGE Val NDCG@10")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation NDCG@10")
    ax2.set_title("Validation NDCG@10: LightGCN vs GraphSAGE (công bằng)", fontsize=10.5, fontweight="bold")
    ax2.legend(fontsize=8.3, frameon=True)
    ax2.yaxis.set_major_formatter(vn_y_fmt)
    fig.suptitle("Huấn luyện Cloud GNN trên tập Amazon Digital Music 5-core", fontsize=11.4, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(FIG_DIR / "fig2_training_curve.png", dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close()

    # Fig 3: Ablation Study Bar Chart (including Fixed gamma baseline)
    fig, ax = plt.subplots(figsize=(10.6, 5.0))
    main_models = [
        "Popularity (Baseline)",
        "Cloud-Only (PyG GraphSAGE)",
        "Cloud-Only (PyG LightGCN)",
        "Device-Only (Local Content)",
        f"Fixed γ={fg_key} (0-param, 1-hop)",
        "Device-Cloud (1-hop, INT8)",
        "Device-Cloud (2-hop, INT8)",
    ]
    sub = df_res[df_res["Model"].isin(main_models)].reset_index(drop=True)
    x = np.arange(len(sub))
    w = 0.36
    b1 = ax.bar(x - w/2, sub["Recall@10"], width=w, label="Recall@10", color="#3B6998", edgecolor="#1E3A5F", lw=0.6)
    b2 = ax.bar(x + w/2, sub["NDCG@10"], width=w, label="NDCG@10", color="#DD8452", edgecolor="#8C4A27", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([
        "Popularity", "Cloud\nGraphSAGE", "Cloud\nLightGCN", "Device-Only\n(Content)",
        f"Fixed γ={vn(best_fixed_g_dev,2)}\n(0 tham số)", "Device–Cloud\n(1-hop INT8)", "Device–Cloud\n(2-hop INT8)"
    ], fontsize=8.3)
    ax.set_ylabel("Giá trị chỉ số")
    ax.set_ylim(0, max(sub["Recall@10"].max(), 0.7) * 1.18)
    ax.yaxis.set_major_formatter(vn_y_fmt)
    ax.set_title("So sánh hiệu năng khuyến nghị giữa các mô hình (Amazon Digital Music 5-core)", fontsize=10.6, fontweight="bold")
    ax.legend(loc="upper left", frameon=True)
    for grp in [b1, b2]:
        for bar in grp:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.012, vn(h, 4), ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_ablation_metrics.png", dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close()

    # Fig 4: Quantization Tradeoff (1-hop & 2-hop: FP32 vs FP16 vs INT8)
    fig, ax1 = plt.subplots(figsize=(8.8, 5.0))
    q_labels = ["TFLite FP32", "TFLite FP16", "TFLite INT8"]
    q_sizes = [tflite_sizes["1hop_fp32_kb"], tflite_sizes["1hop_fp16_kb"], tflite_sizes["1hop_int8_kb"]]
    q_ndcg_1h = [m_1h_32["NDCG@10"], m_1h_16["NDCG@10"], m_1h_8["NDCG@10"]]
    q_ndcg_2h = [m_2h_32["NDCG@10"], m_2h_16["NDCG@10"], m_2h_8["NDCG@10"]]
    q_lat_1h = [lat_1h_32, lat_1h_16, lat_1h_8]

    bars = ax1.bar(q_labels, q_sizes, width=0.40, color="#319795", edgecolor="#1D4044", lw=0.6, alpha=0.82, label="Kích thước .tflite (KB)")
    ax1.set_ylabel("Kích thước tệp .tflite (KB)", color="#1D4044")
    ax1.set_ylim(0, max(q_sizes) * 2.25)
    for bar, sv, lv in zip(bars, q_sizes, q_lat_1h):
        ax1.text(bar.get_x() + bar.get_width()/2, sv + 1.5, f"{vn(sv, 2)} KB\n({vn(lv, 4)} ms)",
                 ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1D4044")

    ax2 = ax1.twinx()
    ax2.plot(q_labels, q_ndcg_1h, "o-", color="#C44E52", lw=2.4, ms=7.5, label="NDCG@10 (1-hop)")
    ax2.plot(q_labels, q_ndcg_2h, "s--", color="#2B6CB0", lw=2.0, ms=6.8, label="NDCG@10 (2-hop)")
    ax2.set_ylabel("NDCG@10", color="#1A202C")
    all_q_n = q_ndcg_1h + q_ndcg_2h
    lo = max(0.0, min(all_q_n) - 0.24)
    hi = min(1.0, max(all_q_n) + 0.065)
    ax2.set_ylim(lo, hi)
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: vn(v, 3)))
    for idx_q, (n1, n2) in enumerate(zip(q_ndcg_1h, q_ndcg_2h)):
        ax2.text(idx_q, n1 + (hi - lo) * 0.025, vn(n1, 4), ha="center", va="bottom", color="#C44E52", fontsize=8.5, fontweight="bold")
        ax2.text(idx_q, n2 - (hi - lo) * 0.035, vn(n2, 4), ha="center", va="top", color="#2B6CB0", fontsize=8.5, fontweight="bold")
    lines1, lbls1 = ax1.get_legend_handles_labels()
    lines2, lbls2 = ax2.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, lbls1 + lbls2, loc="upper right", fontsize=8.2, frameon=True)
    plt.title("Quan hệ kích thước nén TFLite, độ trễ & NDCG@10\n(Amazon Digital Music 5-core)", fontsize=10.6, fontweight="bold")
    fig.tight_layout()
    plt.savefig(FIG_DIR / "fig4_quantization_tradeoff.png", dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close()

    # Fig 5: Segment, Fixed gamma & Gamma_u Histogram (4 decimals, Vietnamese commas!)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 4.4))
    grp_labels = [
        f"Dịch chuyển cao\n(35% — {segment_stats['high_drift']['count']:,})",
        f"Ổn định hơn\n(65% — {segment_stats['stable']['count']:,})"
    ]
    x = np.arange(2)
    w = 0.25
    b1 = ax1.bar(x - w, [mc_d["NDCG@10"], mc_s["NDCG@10"]], w, label="Cloud LightGCN", color="#A0AEC0", edgecolor="#4A5568", lw=0.6)
    b2 = ax1.bar(x, [mfg_d["NDCG@10"], mfg_s["NDCG@10"]], w, label=f"Fixed γ={vn(best_fixed_g_dev,2)}", color="#DD8452", edgecolor="#8C4A27", lw=0.6)
    b3 = ax1.bar(x + w, [m_prim_d["NDCG@10"], m_prim_s["NDCG@10"]], w,
                 label=f"DC ({segment_stats['primary_variant']})", color="#3B6998", edgecolor="#1E3A5F", lw=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(grp_labels, fontsize=8.4)
    ax1.set_ylabel("NDCG@10")
    ax1.set_ylim(0, max(m_prim_d["NDCG@10"], m_prim_s["NDCG@10"], mc_s["NDCG@10"], mfg_s["NDCG@10"]) * 1.28)
    ax1.yaxis.set_major_formatter(vn_y_fmt)
    ax1.set_title("NDCG@10 theo phân khúc dịch chuyển", fontsize=9.8, fontweight="bold")
    ax1.legend(fontsize=7.3, loc="upper left", frameon=True)
    for grp in [b1, b2, b3]:
        for bar in grp:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, h + 0.010, vn(h, 4), ha="center", va="bottom", fontsize=6.7, fontweight="bold", rotation=90)

    g_lbls = ["Dịch chuyển\ncao", "Ổn định\nhơn", "Toàn tập\nTest"]
    g_vals = [segment_stats["high_drift"]["gamma_mean"], segment_stats["stable"]["gamma_mean"], segment_stats["overall"]["gamma_mean"]]
    gb = ax2.bar(g_lbls, g_vals, width=0.50, color=["#C44E52", "#4C72B0", "#55A868"], edgecolor="#333333", lw=0.6)
    ax2.set_ylabel(r"Giá trị cổng $\gamma_u$")
    ax2.set_ylim(0, 1.08)
    ax2.yaxis.set_major_formatter(vn_y_fmt)
    ax2.axhline(0.5, color="#555555", ls="--", lw=1.0, label="Ngưỡng 0,50")
    ax2.set_title(r"Trung bình cổng $\gamma_u$ theo phân khúc", fontsize=9.8, fontweight="bold")
    ax2.legend(fontsize=7.6, loc="lower right", frameon=True)
    for bar, v in zip(gb, g_vals):
        ax2.text(bar.get_x() + bar.get_width()/2, v + 0.025, vn(v, 4), ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    ax3.hist(g_prim, bins=25, range=(0.0, 1.0), color="#319795", edgecolor="#1D4044", alpha=0.85)
    ax3.axvline(float(np.mean(g_prim)), color="#C44E52", ls="--", lw=1.6, label=f"TB = {vn(float(np.mean(g_prim)), 4)}")
    ax3.axvline(best_fixed_g_dev, color="#DD8452", ls=":", lw=1.6, label=f"Fixed γ = {vn(best_fixed_g_dev, 2)}")
    ax3.set_xlabel(r"Giá trị $\gamma_u$")
    ax3.set_ylabel("Số người dùng")
    ax3.set_title(r"Phân bố giá trị cổng $\gamma_u$ (Histogram)", fontsize=9.8, fontweight="bold")
    ax3.legend(fontsize=7.5, loc="upper left", frameon=True)

    fig.suptitle(f"Phân tích cổng thích nghi $\\gamma_u$ ({segment_stats['primary_variant']}, Time-Aware & Regularized)",
                 fontsize=10.8, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(FIG_DIR / "fig5_gamma_analysis.png", dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close()

    # Fig 6: t-SNE of Cloud Item Embeddings with Quantitative Silhouette Scores
    fig, ax = plt.subplots(figsize=(8.8, 5.5))
    cmap = plt.get_cmap("tab10")
    for c_id in range(6):
        m = sel_labels == c_id
        if m.sum() > 0:
            ax.scatter(tsne_2d[m, 0], tsne_2d[m, 1], s=20, alpha=0.80, color=cmap(c_id),
                       label=f"Cộng đồng Louvain C{c_id+1} (n={int(m.sum())})")
    ax.set_title(
        "Trực quan hóa t-SNE không gian Global Item Embeddings theo 6 cộng đồng Louvain\n"
        f"Silhouette: 64-d Cosine = {vn(sil_64_cos, 4)} | 64-d Euclidean = {vn(sil_64_euc, 4)} | 2-d t-SNE = {vn(sil_2d_tsne, 4)}",
        fontsize=9.8, fontweight="bold"
    )
    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")
    ax.legend(title="Cộng đồng sản phẩm", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.0)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig6_tsne_embeddings.png", dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close()

    # Fig 7: Optimizer & Hyperparameter Grid Search (fixed AdamW decoupled + real ep30 time + best_val_recall10 at best_ep)
    hp_path = OUT_DIR / "hyperparam_tuning.json"
    if hp_path.exists():
        with open(hp_path, "r", encoding="utf-8") as f:
            hp = json.load(f)
        opt_list = hp["optimizer_study"]
        grid_list = hp["grid_study"]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.7))
        styles_opt = [
            ("o-", "#C44E52", 2.3),
            ("s--", "#2B6CB0", 2.0),
            ("^:", "#0D9488", 2.1),
            ("D-.", "#D97706", 2.0),
        ]
        for item, (fmt, col, lw) in zip(opt_list, styles_opt):
            lbl = (item["name"]
                   .replace(", chuan", ", chuẩn")
                   .replace("Mom", "Momentum")
                   .replace(", decoupled", " (decoupled)"))
            ax1.plot(item["epoch"], item["val_ndcg10"], fmt, color=col, lw=lw, ms=5.4, label=lbl)
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Validation NDCG@10")
        ax1.yaxis.set_major_formatter(vn_y_fmt)
        ax1.set_title("So sánh bộ tối ưu & tốc độ học (L = 3, d = 64)", fontsize=10.2, fontweight="bold")
        ax1.legend(fontsize=7.6, loc="center right", frameon=True)

        g_names = [g["name"].replace(" (Chuan)", "\n(Chọn)") for g in grid_list]
        g_vals = [g["best_val_ndcg10"] for g in grid_list]
        g_cols = ["#94A3B8" if "Chuan" not in g["name"] else "#0D9488" for g in grid_list]
        bars = ax2.bar(g_names, g_vals, width=0.55, color=g_cols, edgecolor="#1E293B", lw=0.7)
        ax2.set_ylabel("Best Validation NDCG@10")
        ax2.set_ylim(0, max(g_vals) * 1.24)
        ax2.yaxis.set_major_formatter(vn_y_fmt)
        ax2.tick_params(axis="x", labelsize=8.1)
        ax2.set_title("Grid Search kiến trúc LightGCN (Số lớp L & Chiều d)", fontsize=10.2, fontweight="bold")
        for bar, g in zip(bars, grid_list):
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2, h + 0.008,
                f"{vn(h, 4)}\n({vn(g['item_emb_int8_kb'], 0)} KB)",
                ha="center", va="bottom", fontsize=7.4, fontweight="bold"
            )
        fig.suptitle("Tối ưu hóa mô hình Cloud LightGCN trên tập Amazon Digital Music 5-core (30 Epochs)",
                     fontsize=10.9, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        plt.savefig(FIG_DIR / "fig7_hyperparam_tuning.png", dpi=300, bbox_inches="tight", pad_inches=0.18)
        plt.close()

    print("\n[DONE] Da xuat day du ket qua thuc nghiem, transparency_stats.json, latency_benchmark.json va bieu do 300 DPI!")


if __name__ == "__main__":
    main()
