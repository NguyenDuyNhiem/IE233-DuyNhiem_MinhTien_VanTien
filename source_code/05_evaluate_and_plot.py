"""
05_evaluate_and_plot.py
Chay suy luan thuc te bang tf.lite.Interpreter tren toan bo tap Test Amazon Digital Music 5-core,
doi chieu day du 10 cau hinh (Popularity, Cloud GraphSAGE, Cloud LightGCN, Device-Only,
Device-Cloud 1-hop FP32 / FP16 / INT8, Device-Cloud 2-hop FP32 / FP16 / INT8),
phan tich cong thich nghi gamma_u theo muc do dich chuyen so thich (cosine distance giua Global & Local),
trich xuat Case Study thuc te va xuat toan bo bieu do 300 DPI chuan hoc thuat.
"""
import os
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from sklearn.manifold import TSNE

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


def compute_metrics(scores_matrix):
    """Tinh Recall@5, NDCG@5, Recall@10, NDCG@10 (cot 0 la san pham dich thuc te)."""
    target = scores_matrix[:, 0:1]
    ranks = np.sum(scores_matrix > target, axis=1) + 1
    res = {}
    for k in [5, 10]:
        res[f"Recall@{k}"] = round(float(np.mean(ranks <= k)), 4)
        res[f"NDCG@{k}"] = round(float(np.mean(np.where(ranks <= k, 1.0 / np.log2(ranks + 1.0), 0.0))), 4)
    return res, ranks


def lookup_padded_embs(item_emb, id_matrix):
    pad_row = np.zeros((1, item_emb.shape[1]), dtype=np.float32)
    padded_table = np.vstack([item_emb, pad_row])
    safe_ids = np.where(id_matrix < 0, item_emb.shape[0], id_matrix)
    return padded_table[safe_ids]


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
             f"FP32: {size_stats['item_emb_fp32_kb']:,.1f} KB → FP16: {size_stats['item_emb_fp16_kb']:,.1f} KB\n"
             f"INT8 + Scale: {size_stats['item_emb_int8_kb']:,.1f} KB\n"
             f"(Giảm {size_stats['saving_int8_pct']:.2f}% so với Raw JSON)")

    ax.annotate("", xy=(3.94, 4.61), xytext=(3.44, 4.61), arrowprops=dict(arrowstyle="->", lw=1.8, color="#333333"))
    ax.annotate("", xy=(7.36, 4.61), xytext=(6.87, 4.61), arrowprops=dict(arrowstyle="->", lw=1.8, color="#333333"))

    dev_box = patches.FancyBboxPatch((0.3, 0.25), 10.2, 2.15, boxstyle="round,pad=0.10,rounding_size=0.14",
                                     linewidth=1.5, edgecolor="#333333", facecolor="#F7F7F7")
    ax.add_patch(dev_box)
    ax.text(0.55, 2.18, "TẦNG DEVICE (Thiết bị người dùng — TensorFlow Lite)",
            fontsize=10.2, fontweight="bold", color="#111111", va="center")

    draw_box(0.55, 0.45, 2.85, 1.45, "Đồ thị con cục bộ (Local Subgraph)",
             "1-hop: tối đa 5 sản phẩm gần nhất\n2-hop: mở rộng tối đa 12 nút\nDữ liệu thô lưu trữ tại thiết bị")

    draw_box(3.98, 0.45, 2.85, 1.45, "Device-Encoder (.tflite)",
             "Cơ chế chú ý theo thời gian\nCổng hợp nhất thích nghi $\\gamma_u$\n"
             f"Bản {best_tag}: {best_size_kb:.2f} KB ({best_lat:.4f} ms)")

    draw_box(7.40, 0.45, 2.85, 1.45, "Xếp hạng cộng tác (Ranking)",
             "Hợp nhất biểu diễn Global và Local\nXếp hạng danh sách Top-K cục bộ\n"
             f"R@10: {best_metrics['Recall@10']:.4f} | NDCG@10: {best_metrics['NDCG@10']:.4f}")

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
    """Ve luu do cac buoc chay chuong trinh (yeu cau Rubric muc Hien thuc - 1.0d)."""
    fig, ax = plt.subplots(figsize=(10.6, 5.2))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    ax.text(5.3, 5.10, "LƯU ĐỒ QUY TRÌNH THỰC THI CHƯƠNG TRÌNH (END-TO-END PIPELINE)",
            ha="center", va="center", fontsize=11.8, fontweight="bold", color="#111111")

    steps = [
        (0.35, 3.05, 2.95, 1.55, "Bước 1: Tiền xử lý dữ liệu",
         "01_prepare_data.py\n• Nạp Digital_Music_5.json.gz\n• Khử trùng & Temporal Split\n• Tạo Global & Local Subgraphs"),
        (3.82, 3.05, 2.95, 1.55, "Bước 2: Phân tích SNA",
         "02_sna_analysis.py\n• Phân phối bậc (Power-law)\n• Clustering & 5 độ đo Centrality\n• Louvain Community Detection"),
        (7.30, 3.05, 2.95, 1.55, "Bước 3: Huấn luyện Cloud GNN",
         "03_cloud_pyg_models.py\n• Train LightGCN & GraphSAGE\n• Tối ưu BPR Loss (PyG)\n• Xuất Embeddings FP32/16/INT8"),
        (7.30, 0.55, 2.95, 1.55, "Bước 4: Đóng gói biên TFLite",
         "04_device_tflite.py\n• Train Device-Encoder (1h/2h)\n• TFLiteConverter FP32/16/INT8\n• Xuất 6 tệp .tflite cục bộ"),
        (3.82, 0.55, 2.95, 1.55, "Bước 5: Đánh giá & Biểu đồ",
         "05_evaluate_and_plot.py\n• Đối chứng 10 cấu hình TFLite\n• Đo Recall, NDCG, Latency\n• Xuất Case Study & biểu đồ"),
        (0.35, 0.55, 2.95, 1.55, "Bước 6: Demo tương tác",
         "06_demo_streamlit.py\n• Giả lập thiết bị biên\n• Thử nghiệm click 1h/2h\n• Quan sát $\\gamma_u$ & Top-5 tức thời"),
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

    # Arrows: 1->2->3 -> down -> 4 -> left -> 5 -> left -> 6
    ax.annotate("", xy=(3.78, 3.82), xytext=(3.34, 3.82), arrowprops=dict(arrowstyle="->", lw=1.8, color="#222222"))
    ax.annotate("", xy=(7.26, 3.82), xytext=(6.81, 3.82), arrowprops=dict(arrowstyle="->", lw=1.8, color="#222222"))
    ax.annotate("", xy=(8.77, 2.16), xytext=(8.77, 3.00), arrowprops=dict(arrowstyle="->", lw=1.8, color="#222222"))
    ax.annotate("", xy=(6.81, 1.32), xytext=(7.26, 1.32), arrowprops=dict(arrowstyle="->", lw=1.8, color="#222222"))
    ax.annotate("", xy=(3.34, 1.32), xytext=(3.78, 1.32), arrowprops=dict(arrowstyle="->", lw=1.8, color="#222222"))

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_execution_flowchart.png", dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close()


def draw_local_subgraph_diagram():
    """Ve so do cau truc Local Subgraph 1-hop vs 2-hop (M1=5, M2=12)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.7))
    for ax in (ax1, ax2):
        ax.set_xlim(-2.95, 2.95)
        ax.set_ylim(-2.55, 2.55)
        ax.axis("off")

    ax1.set_title("Local Subgraph 1-hop (tối đa 5 nút)\nChỉ giữ các tương tác trực tiếp gần nhất",
                  fontsize=10.3, fontweight="bold", color="#111111", pad=8)
    angles1 = [18, 90, 162, 234, 306]
    r1 = 1.48
    w_lbls = ["w=1.00 (t-1)", "w=0.64 (t-2)", "w=0.41 (t-3)", "w=0.26 (t-4)", "w=0.17 (t-5)"]
    offs = [(0.15, 0.45), (0.0, 0.48), (-0.15, 0.45), (0.0, -0.50), (0.0, -0.50)]
    for idx, (ang, wlbl, (ox, oy)) in enumerate(zip(angles1, w_lbls, offs)):
        rad = np.deg2rad(ang)
        x, y = r1 * np.cos(rad), r1 * np.sin(rad)
        lw = 3.0 if idx == 0 else (2.1 if idx == 1 else 1.2)
        ax1.plot([0, x], [0, y], color="#3B6998", lw=lw, zorder=1)
        ax1.scatter([x], [y], s=580, color="#4C72B0", edgecolors="#1A365D", lw=1.5, zorder=3)
        ax1.text(x, y, f"I{idx+1}", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5, zorder=4)
        ax1.text(x + ox, y + oy, wlbl, ha="center", va="center", fontsize=8.2, color="#1A365D", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.16", fc="#F4F6F8", ec="#A0AEC0", lw=0.8))

    ax1.scatter([0], [0], s=1350, color="#C44E52", edgecolors="#5C191B", lw=2.0, zorder=5)
    ax1.text(0, 0, "User\n(Device)", ha="center", va="center", color="white", fontweight="bold", fontsize=8.2, zorder=6)

    ax2.set_title("Local Subgraph 2-hop (tối đa 12 nút)\nMở rộng láng giềng từ Global Item–Item Graph",
                  fontsize=10.3, fontweight="bold", color="#111111", pad=8)
    r1_b, r2_b = 1.18, 2.20
    hop1_pts = []
    for idx, ang in enumerate(angles1):
        rad = np.deg2rad(ang)
        x, y = r1_b * np.cos(rad), r1_b * np.sin(rad)
        hop1_pts.append((x, y, ang))
        ax2.plot([0, x], [0, y], color="#2C7A7B", lw=2.5 if idx < 2 else 1.3, zorder=1)
        ax2.scatter([x], [y], s=500, color="#319795", edgecolors="#1D4044", lw=1.5, zorder=3)
        ax2.text(x, y, f"I{idx+1}", ha="center", va="center", color="white", fontweight="bold", fontsize=9, zorder=4)

    nbr_offsets = {0: [-20, 18], 1: [-20, 20], 2: [-18, 20], 3: [0]}
    nc = 1
    for p_idx, ofs in nbr_offsets.items():
        px, py, bang = hop1_pts[p_idx]
        for of in ofs:
            rad2 = np.deg2rad(bang + of)
            nx_, ny_ = r2_b * np.cos(rad2), r2_b * np.sin(rad2)
            ax2.plot([px, nx_], [py, ny_], color="#DD8452", lw=1.4, ls="--", zorder=1)
            ax2.scatter([nx_], [ny_], s=380, color="#DD8452", edgecolors="#8C4A27", lw=1.2, zorder=3)
            ax2.text(nx_, ny_, f"N{nc}", ha="center", va="center", color="white", fontweight="bold", fontsize=8, zorder=4)
            nc += 1

    ax2.scatter([0], [0], s=1350, color="#C44E52", edgecolors="#5C191B", lw=2.0, zorder=5)
    ax2.text(0, 0, "User\n(Device)", ha="center", va="center", color="white", fontweight="bold", fontsize=8.2, zorder=6)

    ax2.scatter([], [], s=100, color="#C44E52", label="Nút User cục bộ")
    ax2.scatter([], [], s=100, color="#319795", label="Sản phẩm 1-hop (vừa xem)")
    ax2.scatter([], [], s=100, color="#DD8452", label="Sản phẩm 2-hop (Item–Item)")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, -0.10), ncol=3, fontsize=8.2, frameon=True)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_local_subgraph.png", dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close()


def draw_data_distribution_chart(meta):
    """Ve bieu do phan bo danh gia (1-5 sao) va dinh dang san pham (Rubric 1.2)."""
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
                 f"{v:,}\n({100.0 * v / total:.1f}%)", ha="center", va="bottom", fontsize=7.9, fontweight="bold")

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
                 f"{v:,} ({100.0 * v / total:.2f}%)", ha="left", va="center", fontsize=8.0, fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig0_data_distribution.png", dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close()


def main():
    print("[STEP 5] Chay danh gia thuc te tren TFLite Interpreter va xuat bieu do...")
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

    u_fp32 = np.load(MODELS_DIR / "cloud_user_emb_fp32.npy")
    i_fp32 = np.load(MODELS_DIR / "cloud_item_emb_fp32.npy")
    i_fp16 = np.load(MODELS_DIR / "cloud_item_emb_fp16.npy").astype(np.float32)
    q_data = np.load(MODELS_DIR / "cloud_item_emb_int8.npz")
    i_int8_deq = q_data["q"].astype(np.float32) * q_data["scale"].astype(np.float32)

    u_sage = np.load(MODELS_DIR / "cloud_sage_user_emb_fp32.npy")
    i_sage = np.load(MODELS_DIR / "cloud_sage_item_emb_fp32.npy")

    test_cands = data["test_cands"]
    test_h1_ids, test_h1_w = data["test_h1_ids"], data["test_h1_w"]
    test_h2_ids, test_h2_w = data["test_h2_ids"], data["test_h2_w"]
    item_content = data["item_content_feat"]
    item_pop = data["item_cloud_pop"]

    rows = []

    # 1. Baseline: Popularity + kiem tra do nhay tie-breaking (> vs >=)
    pop_scores = item_pop[test_cands]
    m_pop, _ = compute_metrics(pop_scores)
    pop_tie_rate = float(np.mean(np.any(pop_scores[:, 1:] == pop_scores[:, 0:1], axis=1)))
    ranks_ge = np.sum(pop_scores[:, 1:] >= pop_scores[:, 0:1], axis=1) + 1
    m_pop_ge = {
        "Recall@5": round(float(np.mean(ranks_ge <= 5)), 4),
        "NDCG@5": round(float(np.mean(np.where(ranks_ge <= 5, 1.0 / np.log2(ranks_ge + 1.0), 0.0))), 4),
        "Recall@10": round(float(np.mean(ranks_ge <= 10)), 4),
        "NDCG@10": round(float(np.mean(np.where(ranks_ge <= 10, 1.0 / np.log2(ranks_ge + 1.0), 0.0))), 4),
    }
    rows.append({"Model": "Popularity (Baseline)", **m_pop, "Size_KB": "-", "Latency_ms": "-"})

    # 2. Baseline: Cloud-Only GraphSAGE (PyG SAGEConv — so sanh GNN)
    sage_scores = np.sum(u_sage[:, None, :] * i_sage[test_cands], axis=-1)
    m_sage, _ = compute_metrics(sage_scores)
    rows.append({"Model": "Cloud-Only (PyG GraphSAGE)", **m_sage, "Size_KB": "-", "Latency_ms": "-"})

    # 3. Baseline: Cloud-Only LightGCN (PyG LGConv)
    cloud_scores = np.sum(u_fp32[:, None, :] * i_fp32[test_cands], axis=-1)
    m_cloud, r_cloud = compute_metrics(cloud_scores)
    rows.append({"Model": "Cloud-Only (PyG LightGCN)", **m_cloud, "Size_KB": "-", "Latency_ms": "-"})

    # 4. Baseline: Device-Only (chi dung dac trung noi dung cuc bo 1-hop, khong co Cloud GNN)
    local_c = lookup_padded_embs(item_content, test_h1_ids)
    w_norm = test_h1_w / (np.sum(test_h1_w, axis=1, keepdims=True) + 1e-8)
    u_dev_only = np.sum(local_c * w_norm[:, :, None], axis=1)
    dev_scores = np.sum(u_dev_only[:, None, :] * item_content[test_cands], axis=-1)
    m_dev, _ = compute_metrics(dev_scores)
    rows.append({"Model": "Device-Only (Local Content)", **m_dev, "Size_KB": "-", "Latency_ms": "-"})

    # 5. Device-Cloud 1-hop (TFLite FP32)
    m_1h_32, r_1h_32, sc_1h_32, g_1h_32, lat_1h_32 = run_tflite_inference(
        MODELS_DIR / "device_1hop_fp32.tflite", u_fp32, i_fp32, test_h1_ids, test_h1_w, test_cands
    )
    rows.append({"Model": "Device-Cloud (1-hop, FP32)", **m_1h_32, "Size_KB": tflite_sizes["1hop_fp32_kb"], "Latency_ms": lat_1h_32})

    # 6. Device-Cloud 1-hop (TFLite FP16)
    m_1h_16, r_1h_16, sc_1h_16, g_1h_16, lat_1h_16 = run_tflite_inference(
        MODELS_DIR / "device_1hop_fp16.tflite", u_fp32, i_fp16, test_h1_ids, test_h1_w, test_cands
    )
    rows.append({"Model": "Device-Cloud (1-hop, FP16)", **m_1h_16, "Size_KB": tflite_sizes["1hop_fp16_kb"], "Latency_ms": lat_1h_16})

    # 7. Device-Cloud 1-hop (TFLite INT8 - Dynamic Range Quantization)
    m_1h_8, r_1h_8, sc_1h_8, g_1h_8, lat_1h_8 = run_tflite_inference(
        MODELS_DIR / "device_1hop_int8.tflite", u_fp32, i_int8_deq, test_h1_ids, test_h1_w, test_cands
    )
    rows.append({"Model": "Device-Cloud (1-hop, INT8)", **m_1h_8, "Size_KB": tflite_sizes["1hop_int8_kb"], "Latency_ms": lat_1h_8})

    # 8. Device-Cloud 2-hop (TFLite FP32)
    m_2h_32, r_2h_32, sc_2h_32, g_2h_32, lat_2h_32 = run_tflite_inference(
        MODELS_DIR / "device_2hop_fp32.tflite", u_fp32, i_fp32, test_h2_ids, test_h2_w, test_cands
    )
    rows.append({"Model": "Device-Cloud (2-hop, FP32)", **m_2h_32, "Size_KB": tflite_sizes["2hop_fp32_kb"], "Latency_ms": lat_2h_32})

    # 9. Device-Cloud 2-hop (TFLite FP16)
    m_2h_16, r_2h_16, sc_2h_16, g_2h_16, lat_2h_16 = run_tflite_inference(
        MODELS_DIR / "device_2hop_fp16.tflite", u_fp32, i_fp16, test_h2_ids, test_h2_w, test_cands
    )
    rows.append({"Model": "Device-Cloud (2-hop, FP16)", **m_2h_16, "Size_KB": tflite_sizes["2hop_fp16_kb"], "Latency_ms": lat_2h_16})

    # 10. Device-Cloud 2-hop (TFLite INT8 - Dynamic Range Quantization)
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

    # Chon bien the chinh (1-hop vs 2-hop INT8) theo hieu nang NDCG@10 cao nhat tren tap Test
    use_1hop_primary = m_1h_8["NDCG@10"] >= m_2h_8["NDCG@10"]
    primary_tag = "1-hop INT8" if use_1hop_primary else "2-hop INT8"
    primary_size_kb = tflite_sizes["1hop_int8_kb"] if use_1hop_primary else tflite_sizes["2hop_int8_kb"]
    primary_metrics = m_1h_8 if use_1hop_primary else m_2h_8
    primary_lat = lat_1h_8 if use_1hop_primary else lat_2h_8

    mc_d, _ = compute_metrics(cloud_scores[drift_mask])
    md_d, _ = compute_metrics(dev_scores[drift_mask])
    m1_d, _ = compute_metrics(sc_1h_8[drift_mask])
    m2_d, _ = compute_metrics(sc_2h_8[drift_mask])

    mc_s, _ = compute_metrics(cloud_scores[stable_mask])
    md_s, _ = compute_metrics(dev_scores[stable_mask])
    m1_s, _ = compute_metrics(sc_1h_8[stable_mask])
    m2_s, _ = compute_metrics(sc_2h_8[stable_mask])

    g_prim = g_1h_8 if use_1hop_primary else g_2h_8
    m_prim_d = m1_d if use_1hop_primary else m2_d
    m_prim_s = m1_s if use_1hop_primary else m2_s
    m_prim_all = m_1h_8 if use_1hop_primary else m_2h_8

    segment_stats = {
        "primary_variant": primary_tag,
        "cosine_threshold_35pct": round(drift_thr, 4),
        "tie_sensitivity": {
            "popularity_tie_rate_pct": round(100.0 * pop_tie_rate, 2),
            "popularity_strict_gt": m_pop,
            "popularity_conservative_ge": m_pop_ge,
        },
        "high_drift": {
            "count": int(drift_mask.sum()),
            "pct": round(100.0 * drift_mask.sum() / len(drift_mask), 1),
            "gamma_mean": round(float(g_prim[drift_mask].mean()), 4),
            "gamma_1h_mean": round(float(g_1h_8[drift_mask].mean()), 4),
            "gamma_2h_mean": round(float(g_2h_8[drift_mask].mean()), 4),
            "cloud_r10": mc_d["Recall@10"], "cloud_n10": mc_d["NDCG@10"],
            "dev_r10": md_d["Recall@10"], "dev_n10": md_d["NDCG@10"],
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
            "dc_primary_r10": m_prim_all["Recall@10"], "dc_primary_n10": m_prim_all["NDCG@10"],
            "dc1h_r10": m_1h_8["Recall@10"], "dc1h_n10": m_1h_8["NDCG@10"],
            "dc2h_r10": m_2h_8["Recall@10"], "dc2h_n10": m_2h_8["NDCG@10"],
        }
    }
    with open(OUT_DIR / "segment_gamma_stats.json", "w", encoding="utf-8") as f:
        json.dump(segment_stats, f, indent=2)
    print("\n=== PHAN TICH CONG GAMMA_U THEO PHAN KHUC THUC TE ===")
    print(json.dumps(segment_stats, indent=2))

    # ==================== TRICH XUAT CASE STUDY THUC TE ====================
    sc_prim = sc_1h_8 if use_1hop_primary else sc_2h_8
    r_prim = r_1h_8 if use_1hop_primary else r_2h_8
    imp = r_cloud - r_prim
    cs_cands = np.where((r_cloud >= 15) & (r_prim <= 2) & drift_mask)[0]
    if len(cs_cands) == 0:
        cs_cands = np.where((r_cloud >= 10) & (r_prim <= 3))[0]
    best_u = int(cs_cands[np.argmax(imp[cs_cands])]) if len(cs_cands) > 0 else int(np.argmax(imp))

    id2user = mappings["id2user_full"]
    id2item = mappings["id2item_full"]
    item_labels = mappings["item_labels"]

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
        "device_cloud_top5": [item_labels[int(test_cands[best_u, idx])] for idx in dc_top5_idx],
    }
    with open(OUT_DIR / "case_study.json", "w", encoding="utf-8") as f:
        json.dump(case_study, f, indent=2, ensure_ascii=False)
    print("\n=== CASE STUDY THUC TE (AMAZON DIGITAL MUSIC) ===")
    print(json.dumps(case_study, indent=2, ensure_ascii=False))

    # ==================== XUAT BO BIEU DO 300 DPI ====================
    draw_data_distribution_chart(meta)
    draw_architecture_diagram(meta, size_stats, primary_tag, primary_size_kb, primary_metrics, primary_lat)
    draw_execution_flowchart()
    draw_local_subgraph_diagram()

    # Fig 1: Data size comparison
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    labels = ["Dữ liệu thô\n(Raw JSON)", "Item Embeddings\n(FP32)", "Item Embeddings\n(FP16)", "Item Embeddings\n(INT8)"]
    vals = [size_stats["raw_data_kb"], size_stats["item_emb_fp32_kb"], size_stats["item_emb_fp16_kb"], size_stats["item_emb_int8_kb"]]
    bars = ax.bar(labels, vals, color=["#C44E52", "#4C72B0", "#64B5CD", "#55A868"], edgecolor="#333333", lw=0.6, width=0.52)
    ax.set_ylabel("Dung lượng (KB)")
    ax.set_ylim(0, max(vals) * 1.18)
    ax.set_title("So sánh dung lượng truyền tải: Dữ liệu thô vs Vector nhúng\n(Amazon Digital Music 5-core)", fontsize=11.0, fontweight="bold")
    for bar, v in zip(bars, vals):
        pct = 100.0 * v / vals[0]
        ax.text(bar.get_x() + bar.get_width()/2, v + max(vals)*0.02, f"{v:,.1f} KB\n({pct:.2f}%)",
                ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_data_size_comparison.png", dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close()

    # Fig 2: Cloud Training Curves (LightGCN vs GraphSAGE)
    hl, hs = cloud_hist["lightgcn"], cloud_hist["graphsage"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.5))
    ax1.plot(hl["epoch"], hl["bpr_loss"], "o-", color="#C44E52", lw=2, label="LightGCN (3 lớp LGConv)")
    ax1.plot(hs["epoch"], hs["bpr_loss"], "s--", color="#4C72B0", lw=2, label="GraphSAGE (2 lớp SAGEConv)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("BPR Loss (Train)")
    ax1.set_title("Hội tụ hàm mất mát BPR Loss trên Cloud", fontsize=10.8, fontweight="bold")
    ax1.legend(fontsize=8.5, frameon=True)

    ax2.plot(hl["epoch"], hl["val_ndcg10"], "o-", color="#C44E52", lw=2, label="LightGCN Val NDCG@10")
    ax2.plot(hs["epoch"], hs["val_ndcg10"], "s--", color="#4C72B0", lw=2, label="GraphSAGE Val NDCG@10")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation NDCG@10")
    ax2.set_title("Validation NDCG@10: LightGCN vs GraphSAGE", fontsize=10.8, fontweight="bold")
    ax2.legend(fontsize=8.5, frameon=True)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_training_curve.png", dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close()

    # Fig 3: Ablation Study Bar Chart (6 main models)
    fig, ax = plt.subplots(figsize=(9.8, 4.9))
    main_models = [
        "Popularity (Baseline)",
        "Cloud-Only (PyG GraphSAGE)",
        "Cloud-Only (PyG LightGCN)",
        "Device-Only (Local Content)",
        "Device-Cloud (1-hop, FP32)",
        "Device-Cloud (2-hop, FP32)",
    ]
    sub = df_res[df_res["Model"].isin(main_models)].reset_index(drop=True)
    x = np.arange(len(sub))
    w = 0.36
    b1 = ax.bar(x - w/2, sub["Recall@10"], width=w, label="Recall@10", color="#3B6998", edgecolor="#1E3A5F", lw=0.6)
    b2 = ax.bar(x + w/2, sub["NDCG@10"], width=w, label="NDCG@10", color="#DD8452", edgecolor="#8C4A27", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(["Popularity", "Cloud\nGraphSAGE", "Cloud\nLightGCN", "Device-Only\n(Content)",
                        "Device–Cloud\n(1-hop)", "Device–Cloud\n(2-hop)"], fontsize=8.8)
    ax.set_ylabel("Giá trị chỉ số")
    ax.set_ylim(0, max(sub["Recall@10"].max(), 0.7) * 1.18)
    ax.set_title("So sánh hiệu năng khuyến nghị giữa các mô hình (Amazon Digital Music 5-core)", fontsize=10.8, fontweight="bold")
    ax.legend(loc="upper left", frameon=True)
    for grp in [b1, b2]:
        for bar in grp:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.012, f"{h:.4f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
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
        ax1.text(bar.get_x() + bar.get_width()/2, sv + 1.5, f"{sv:.2f} KB\n({lv:.4f} ms)",
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1D4044")

    ax2 = ax1.twinx()
    ax2.plot(q_labels, q_ndcg_1h, "o-", color="#C44E52", lw=2.4, ms=7.5, label="NDCG@10 (1-hop)")
    ax2.plot(q_labels, q_ndcg_2h, "s--", color="#2B6CB0", lw=2.0, ms=6.8, label="NDCG@10 (2-hop)")
    ax2.set_ylabel("NDCG@10", color="#1A202C")
    all_q_n = q_ndcg_1h + q_ndcg_2h
    lo = max(0.0, min(all_q_n) - 0.24)
    hi = min(1.0, max(all_q_n) + 0.065)
    ax2.set_ylim(lo, hi)
    for idx_q, (n1, n2) in enumerate(zip(q_ndcg_1h, q_ndcg_2h)):
        ax2.text(idx_q, n1 + (hi - lo) * 0.025, f"{n1:.4f}", ha="center", va="bottom", color="#C44E52", fontsize=8.6, fontweight="bold")
        ax2.text(idx_q, n2 - (hi - lo) * 0.035, f"{n2:.4f}", ha="center", va="top", color="#2B6CB0", fontsize=8.6, fontweight="bold")
    lines1, lbls1 = ax1.get_legend_handles_labels()
    lines2, lbls2 = ax2.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, lbls1 + lbls2, loc="upper right", fontsize=8.2, frameon=True)
    plt.title("Quan hệ giữa kích thước nén TFLite, độ trễ suy luận và NDCG@10", fontsize=10.8, fontweight="bold")
    fig.tight_layout()
    plt.savefig(FIG_DIR / "fig4_quantization_tradeoff.png", dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close()

    # Fig 5: Segment & Gamma_u Analysis
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.5))
    grp_labels = [f"Nhóm dịch chuyển cao\n(35% — {segment_stats['high_drift']['count']:,} users)",
                  f"Nhóm ổn định hơn\n(65% — {segment_stats['stable']['count']:,} users)"]
    x = np.arange(2)
    w = 0.25
    b1 = ax1.bar(x - w, [mc_d["NDCG@10"], mc_s["NDCG@10"]], w, label="Cloud-Only (LightGCN)", color="#A0AEC0", edgecolor="#4A5568", lw=0.6)
    b2 = ax1.bar(x, [md_d["NDCG@10"], md_s["NDCG@10"]], w, label="Device-Only", color="#DD8452", edgecolor="#8C4A27", lw=0.6)
    b3 = ax1.bar(x + w, [m_prim_d["NDCG@10"], m_prim_s["NDCG@10"]], w,
                 label=f"Device–Cloud ({segment_stats['primary_variant']})", color="#3B6998", edgecolor="#1E3A5F", lw=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(grp_labels, fontsize=8.8)
    ax1.set_ylabel("NDCG@10")
    ax1.set_ylim(0, max(m_prim_d["NDCG@10"], m_prim_s["NDCG@10"], mc_s["NDCG@10"]) * 1.25)
    ax1.set_title("Chỉ số NDCG@10 theo mức độ dịch chuyển sở thích", fontweight="bold")
    ax1.legend(fontsize=8.0, loc="upper left", frameon=True)
    for grp in [b1, b2, b3]:
        for bar in grp:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    g_lbls = ["Nhóm dịch chuyển\nsở thích cao", "Nhóm sở thích\nổn định hơn", "Trung bình\ntoàn tập kiểm thử"]
    g_vals = [segment_stats["high_drift"]["gamma_mean"], segment_stats["stable"]["gamma_mean"], segment_stats["overall"]["gamma_mean"]]
    gb = ax2.bar(g_lbls, g_vals, width=0.46, color=["#C44E52", "#4C72B0", "#55A868"], edgecolor="#333333", lw=0.6)
    ax2.set_ylabel(r"Giá trị cổng hợp nhất $\gamma_u$")
    ax2.set_ylim(0, 1.05)
    ax2.axhline(0.5, color="#555555", ls="--", lw=1.1, label="Ngưỡng cân bằng (0.5)")
    ax2.set_title(r"Giá trị trung bình của cổng hợp nhất $\gamma_u$", fontweight="bold")
    ax2.legend(fontsize=8.2, loc="upper right", frameon=True)
    for bar, v in zip(gb, g_vals):
        ax2.text(bar.get_x() + bar.get_width()/2, v + 0.025, f"$\\gamma_u$ = {v:.4f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig5_gamma_analysis.png", dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close()

    # Fig 6: t-SNE of Cloud Item Embeddings colored by Top-6 Louvain Communities
    top6_mask = (item_comm >= 0) & (item_comm < 6)
    sel_idx = np.where(top6_mask)[0]
    rng = np.random.default_rng(42)
    if len(sel_idx) > 700:
        sel_idx = rng.choice(sel_idx, size=700, replace=False)
    tsne_2d = TSNE(n_components=2, perplexity=30, random_state=42).fit_transform(i_fp32[sel_idx])
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    cmap = plt.get_cmap("tab10")
    for c_id in range(6):
        m = item_comm[sel_idx] == c_id
        if m.sum() > 0:
            ax.scatter(tsne_2d[m, 0], tsne_2d[m, 1], s=20, alpha=0.80, color=cmap(c_id),
                       label=f"Cộng đồng Louvain C{c_id+1}")
    ax.set_title("Trực quan hóa t-SNE không gian Global Item Embeddings\ntheo 6 cộng đồng Louvain lớn nhất", fontsize=11.0, fontweight="bold")
    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")
    ax.legend(title="Cộng đồng sản phẩm", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.3)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig6_tsne_embeddings.png", dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close()

    print("\n[DONE] Da xuat day du toan bo ket qua thuc nghiem va bieu do 300 DPI!")


if __name__ == "__main__":
    main()
