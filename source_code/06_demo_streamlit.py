"""
06_demo_streamlit.py
Ung dung Demo tuong tac truc tiep cho do an cuoi ky IE233 (chay lenh: streamlit run source_code/06_demo_streamlit.py).
Gom 3 tab:
  1. Mo phong Thiet bi Bien (On-Device TFLite Inference & Local Subgraph 1-hop/2-hop)
  2. Phan tich Dac trung Mang Xa Hoi (SNA: Degree, Key Players, Community Detection)
  3. Tong hop ket qua Thuc nghiem & Luong tu hoa (Ablation Study & TFLite INT8)
"""
import os
import json
import time
import math
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
import tensorflow as tf

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
MODELS_DIR = OUT_DIR / "models"
FIG_DIR = OUT_DIR / "figures"

st.set_page_config(
    page_title="Gợi ý Mua sắm Cá nhân hóa Trên Thiết bị (Device–Cloud GNN)",
    layout="wide",
)

# Giu metric ro rang khong bi cat dau '...' va tao khoang thoang cho tieu de bang
st.markdown(
    """
    <style>
    div[data-testid="stMetricValue"] {
        font-size: 1.50rem !important;
        line-height: 1.25 !important;
    }
    div[data-testid="stMetricLabel"] p {
        font-size: 0.88rem !important;
        font-weight: 600 !important;
    }
    .block-container {
        padding-top: 1.8rem !important;
        padding-bottom: 2.0rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Gợi ý Mua sắm Cá nhân hóa Trên Thiết bị (Device–Cloud GNN)")
st.caption(
    "Môn học: IE233 – Phân tích và Mô hình Mạng xã hội | Dữ liệu mua hàng thực tế: "
    "Amazon Digital Music 5-core (UCSD 2018) | Cloud: PyTorch Geometric | Device: TensorFlow Lite"
)

if not (MODELS_DIR / "device_2hop_int8.tflite").exists() or not (MODELS_DIR / "device_1hop_int8.tflite").exists():
    st.error("Chưa có đầy đủ tệp mô hình .tflite. Hãy chạy lần lượt các script 01 -> 05 trước khi mở Demo.")
    st.stop()


@st.cache_resource
def load_all():
    data = np.load(DATA_DIR / "processed_data.npz")
    with open(DATA_DIR / "id_mappings.json", "r", encoding="utf-8") as f:
        mappings = json.load(f)
    with open(OUT_DIR / "sna_stats.json", "r", encoding="utf-8") as f:
        sna = json.load(f)
    with open(OUT_DIR / "size_comparison.json", "r", encoding="utf-8") as f:
        sz = json.load(f)
    with open(OUT_DIR / "case_study.json", "r", encoding="utf-8") as f:
        cs = json.load(f)
    ablation = pd.read_csv(OUT_DIR / "ablation_results.csv")

    u_emb = np.load(MODELS_DIR / "cloud_user_emb_fp32.npy")
    i_emb_fp32 = np.load(MODELS_DIR / "cloud_item_emb_fp32.npy")
    q_data = np.load(MODELS_DIR / "cloud_item_emb_int8.npz")
    i_emb_int8 = q_data["q"].astype(np.float32) * q_data["scale"].astype(np.float32)

    interp_1h = tf.lite.Interpreter(model_content=(MODELS_DIR / "device_1hop_int8.tflite").read_bytes())
    interp_1h.allocate_tensors()
    interp_2h = tf.lite.Interpreter(model_content=(MODELS_DIR / "device_2hop_int8.tflite").read_bytes())
    interp_2h.allocate_tensors()

    # Lap bang lich su Cloud theo tung user de hien thi gu dai han
    cloud_edges = data["cloud_edges"]
    cloud_hist = {}
    for u_idx, i_idx in cloud_edges:
        cloud_hist.setdefault(int(u_idx), []).append(int(i_idx))

    return (
        data, mappings, sna, sz, cs, ablation,
        u_emb, i_emb_fp32, i_emb_int8, interp_1h, interp_2h, cloud_hist,
    )


(
    data, mappings, sna, sz, cs, ablation,
    u_emb, i_emb_fp32, i_emb, interp_1h, interp_2h, cloud_hist,
) = load_all()
item_neighbors = data["item_neighbors"]
id2user = mappings["id2user_full"]
id2item = mappings["id2item_full"]
item_labels = mappings["item_labels"]
item_formats = mappings.get("item_formats", ["Digital Music"] * len(id2item))
real_album_ids = [
    idx for idx, (asin, lbl) in enumerate(zip(id2item, item_labels))
    if not lbl.startswith(f"{asin} [")
]


def parse_item_info(idx):
    """Tach ma ASIN, dinh dang va phan biet ten album that voi tom tat danh gia."""
    asin = id2item[idx]
    fmt = item_formats[idx] if idx < len(item_formats) else "Digital Music"
    raw = item_labels[idx]
    prefix = f"{asin} ["
    if raw.startswith(prefix) and " — " in raw:
        review_txt = raw.split(" — ", 1)[1].strip()
        return asin, fmt, f"Review: {review_txt}"
    return asin, fmt, f"Album: {raw}"


def format_option_label(idx):
    asin, fmt, desc = parse_item_info(idx)
    return f"[{idx}] {asin} ({fmt}) — {desc[:48]}"


def run_tflite_for_candidates(interp, uid, local_embs, h_w, cand_indices):
    """Chay suy luan TFLite theo lo 100 ung vien, ho tro ca 100 SP test lan toan bo 9.938 SP."""
    in_det = {d["name"].split(":")[0]: d["index"] for d in interp.get_input_details()}

    def gidx(kw):
        return [v for k, v in in_det.items() if kw in k][0]

    out_list = interp.get_output_details()
    idx_sc = [d["index"] for d in out_list if d["shape"][-1] == 100][0]
    idx_g = [d["index"] for d in out_list if d["shape"][-1] == 1][0]

    u_vec = u_emb[uid:uid + 1].astype(np.float32)
    loc_e = local_embs.astype(np.float32)
    loc_w = h_w[None, :, None].astype(np.float32)

    n_total = len(cand_indices)
    n_batches = math.ceil(n_total / 100)
    all_scores = []
    gamma_val = 0.0

    t0 = time.perf_counter()
    for b in range(n_batches):
        chunk = cand_indices[b * 100:(b + 1) * 100]
        actual_len = len(chunk)
        if actual_len < 100:
            pad_c = np.zeros(100 - actual_len, dtype=np.int32)
            chunk_padded = np.concatenate([chunk, pad_c])
        else:
            chunk_padded = chunk

        interp.set_tensor(gidx("user_global"), u_vec)
        interp.set_tensor(gidx("local_items"), loc_e)
        interp.set_tensor(gidx("local_weights"), loc_w)
        interp.set_tensor(gidx("cand_items"), i_emb[chunk_padded][None, :, :].astype(np.float32))
        interp.invoke()
        sc = interp.get_tensor(idx_sc)[0][:actual_len]
        all_scores.append(sc)
        if b == 0:
            gamma_val = float(interp.get_tensor(idx_g)[0, 0])
    lat_ms = (time.perf_counter() - t0) * 1000.0
    return np.concatenate(all_scores), gamma_val, lat_ms


def describe_gamma_behavior(gamma_val):
    """Dien giai co che thich nghi gamma_u theo ngon ngu mua sam (nhat quan nguong thuc nghiem)."""
    pct_local = gamma_val * 100.0
    if gamma_val >= 0.85:
        return (
            "warning",
            f"**Ưu tiên mạnh hành vi tức thời (`γ_u = {gamma_val:.4f}`):** Thiết bị ưu tiên **{pct_local:.1f}%** tín hiệu vừa xem "
            "ngay tại máy để bắt kịp thay đổi sở thích, giảm phụ thuộc lịch sử cũ trên Cloud.",
        )
    if gamma_val >= 0.55:
        return (
            "info",
            f"**Kết hợp thiên về Thiết bị (`γ_u = {gamma_val:.4f}`):** Dùng **{pct_local:.1f}%** ngữ cảnh phiên gần đây tại máy "
            f"hòa trộn cùng **{100.0 - pct_local:.1f}%** biểu diễn dài hạn từ Cloud.",
        )
    return (
        "info",
        f"**Giữ tri thức Cloud làm chủ đạo (`γ_u = {gamma_val:.4f}`):** Hành vi hiện tại ổn định — "
        f"hệ thống ưu tiên **{100.0 - pct_local:.1f}%** tri thức toàn cục từ Cloud.",
    )


tab1, tab2, tab3 = st.tabs([
    "1. Mô phỏng Suy luận Trên Thiết bị (TFLite INT8)",
    "2. Phân tích Mạng xã hội (SNA & Cộng đồng)",
    "3. Đối chứng Mô hình & Nén Băng thông",
])

with tab1:
    # Hang chon ho so khach hang mau & che do goi y
    p_col1, p_col2 = st.columns([1.25, 1.0], gap="large")
    default_cs_uid = int(cs.get("user_index", 232))
    presets = {
        f"Khách #{default_cs_uid} ({id2user[default_cs_uid]}) — Đổi gu đột ngột (Cổ điển → Country / Sôi động)": default_cs_uid,
        f"Khách #843 ({id2user[843]}) — Người nghe Classic Rock (nhiều Album thật)": 843,
        f"Khách #4818 ({id2user[4818]}) — Gu ổn định (Christian Hip-Hop)": 4818,
        "Chọn thủ công mã thiết bị bất kỳ (0 – 5.268)": None,
    }
    with p_col1:
        selected_preset = st.selectbox(
            "Hồ sơ khách hàng trải nghiệm:",
            options=list(presets.keys()),
            index=0,
        )
    with p_col2:
        rec_mode = st.radio(
            "Phạm vi xếp hạng gợi ý:",
            options=[
                "Kiểm chứng Tập Test (100 ứng viên 1-vs-99)",
                f"Khám phá Toàn Gian hàng ({len(id2item):,} sản phẩm)",
            ],
            index=0,
            horizontal=True,
        )
    is_full_catalog = rec_mode.startswith("Khám phá Toàn Gian hàng")

    col_l, col_r = st.columns([1.02, 1.15], gap="large")
    with col_l:
        st.subheader("1. Hồ sơ Mua sắm & Thiết bị Biên")
        if presets[selected_preset] is None:
            uid = st.number_input(
                "Nhập chỉ số thiết bị (User Index)",
                min_value=0,
                max_value=len(id2user) - 1,
                value=default_cs_uid,
            )
        else:
            uid = int(presets[selected_preset])

        # Hien thi lich su mua sam dai han tren Cloud de doi chieu gu cu vs gu moi
        u_cloud_items = cloud_hist.get(uid, [])
        cloud_preview = " · ".join(
            f"`{id2item[i]}` ({parse_item_info(i)[2][:36]})" for i in u_cloud_items[:3]
        )
        with st.container(border=True):
            st.markdown(f"**Sở thích dài hạn lưu trên Cloud ({len(u_cloud_items)} sản phẩm đã mua trước đó)**")
            st.caption(cloud_preview if cloud_preview else "Chưa có lịch sử trên Cloud.")

        use_2hop = st.checkbox(
            "Kích hoạt mở rộng láng giềng 2-hop từ đồ thị Sản phẩm–Sản phẩm",
            value=False,
        )
        st.caption(
            "Mặc định bật cấu hình tối ưu **1-hop INT8** (NDCG@10 = 0,3431). Tích chọn **2-hop** khi muốn mở rộng thêm láng giềng liên đới trên đồ thị."
        )

        default_recent = [int(i) for i in data["test_h1_ids"][uid] if i >= 0]
        pop_top = list(np.argsort(-data["item_cloud_pop"])[:180])
        options_pool = sorted(list(set(default_recent + real_album_ids + pop_top)))

        clicked = st.multiselect(
            "Sản phẩm vừa xem / mua gần đây trên điện thoại (thử thêm Album khác để xem gợi ý đổi):",
            options=options_pool,
            default=default_recent,
            format_func=format_option_label,
        )

        active_model_name = "device_2hop_int8.tflite" if use_2hop else "device_1hop_int8.tflite"
        interp = interp_2h if use_2hop else interp_1h
        tfl_kb = os.path.getsize(MODELS_DIR / active_model_name) / 1024.0
        st.caption(
            f"Thiết bị `{id2user[uid]}` · Tệp tại máy `{active_model_name}` (`{tfl_kb:.2f} KB`) · "
            f"Embedding INT8 đệm RAM `{sz['item_emb_int8_kb']:,.2f} KB` (giảm `{sz['saving_int8_pct']}%`)."
        )

        # Xay dung Local Subgraph dong (M=12 cho 2-hop, M=5 cho 1-hop)
        max_len = 12 if use_2hop else 5
        h_ids = np.full(max_len, -1, dtype=np.int32)
        h_w = np.zeros(max_len, dtype=np.float32)
        seen, ptr = set(), 0
        recent_5 = clicked[-5:]
        n_r = len(recent_5)
        for idx, iid in enumerate(recent_5):
            age = (n_r - 1) - idx
            h_ids[ptr] = iid
            h_w[ptr] = np.exp(-0.45 * age)
            seen.add(iid)
            ptr += 1

        hop1_set = list(seen)
        hop2_edges = []
        if use_2hop:
            for idx in range(ptr - 1, -1, -1):
                iid, wp = int(h_ids[idx]), float(h_w[idx])
                for nbr in item_neighbors[iid]:
                    if nbr != -1 and int(nbr) not in seen and ptr < max_len:
                        h_ids[ptr] = int(nbr)
                        h_w[ptr] = 0.55 * wp
                        seen.add(int(nbr))
                        hop2_edges.append((iid, int(nbr)))
                        ptr += 1

    # Chuan bi embedding cuc bo va suy luan TFLite
    pad_row = np.zeros((1, i_emb.shape[1]), dtype=np.float32)
    padded = np.vstack([i_emb, pad_row])
    safe_ids = np.where(h_ids < 0, i_emb.shape[0], h_ids)
    local_embs = padded[safe_ids][None, :, :]

    if is_full_catalog:
        excluded = set(u_cloud_items) | set(clicked)
        cands = np.array([i for i in range(len(id2item)) if i not in excluded], dtype=np.int32)
    else:
        cands = data["test_cands"][uid].astype(np.int32)

    dc_scores, gamma_val, lat_ms = run_tflite_for_candidates(interp, uid, local_embs, h_w, cands)
    cloud_scores = np.sum(u_emb[uid:uid + 1] * i_emb_fp32[cands], axis=-1)

    gt_iid = int(data["test_cands"][uid][0])
    rank_cloud = int(np.sum(cloud_scores > cloud_scores[0]) + 1) if not is_full_catalog else None
    rank_dc = int(np.sum(dc_scores > dc_scores[0]) + 1) if not is_full_catalog else None

    with col_r:
        st.subheader("2. Kết quả Gợi ý Cá nhân hóa Tức thời")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Cổng γ_u", f"{gamma_val:.4f}")
        m2.metric("Độ trễ TFLite", f"{lat_ms:.2f} ms")
        if is_full_catalog:
            m3.metric("SP đã quét", f"{len(cands):,}")
            overlap_top5 = len(set(cands[np.argsort(-cloud_scores)[:5]].tolist()) & set(cands[np.argsort(-dc_scores)[:5]].tolist()))
            m4.metric("Mới ở Top-5", f"{5 - overlap_top5}/5")
        else:
            m3.metric("Hạng Cloud", f"#{rank_cloud}/100")
            m4.metric("Device–Cloud", f"#{rank_dc}/100", delta=f"{rank_cloud - rank_dc:+d} bậc")

        level, msg = describe_gamma_behavior(gamma_val)
        getattr(st, level)(msg)

        if not is_full_catalog:
            gt_asin, gt_fmt, gt_desc = parse_item_info(gt_iid)
            st.success(f"**Sản phẩm khách thực sự mua tiếp theo:** `{gt_asin}` ({gt_fmt}) — {gt_desc}")

        # Ve truc quan Local Subgraph
        G_loc = nx.Graph()
        G_loc.add_node("USER", layer=0)
        for iid in hop1_set:
            G_loc.add_node(f"I{iid}", layer=1)
            G_loc.add_edge("USER", f"I{iid}")
        for p_id, n_id in hop2_edges:
            G_loc.add_node(f"N{n_id}", layer=2)
            G_loc.add_edge(f"I{p_id}", f"N{n_id}")

        fig, ax = plt.subplots(figsize=(6.0, 2.85))
        pos = nx.spring_layout(G_loc, seed=42)
        node_cols = [
            "#C44E52" if n == "USER" else ("#319795" if n.startswith("I") else "#DD8452")
            for n in G_loc.nodes()
        ]
        nx.draw_networkx(
            G_loc, pos, ax=ax, node_color=node_cols, node_size=380,
            font_size=7, font_color="white", edge_color="#718096", width=1.4,
        )
        ax.set_title(
            f"Đồ thị con trên thiết bị ({ptr} nút: Đỏ = Thiết bị, Xanh = 1-hop, Cam = 2-hop)",
            fontsize=9.2, fontweight="bold",
        )
        ax.axis("off")
        st.pyplot(fig)
        plt.close(fig)

    st.divider()
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("#### Top-5 Gợi ý theo Cloud-Only (Gu dài hạn cũ)")
        rows_c = []
        for r_i, idx_c in enumerate(np.argsort(-cloud_scores)[:5], 1):
            iid = int(cands[idx_c])
            asin, fmt, desc = parse_item_info(iid)
            mark = " ★ [Đích]" if (not is_full_catalog and iid == gt_iid) else ""
            rows_c.append({
                "Hạng": f"#{r_i}",
                "Mã ASIN": asin,
                "Định dạng": fmt,
                "Tên sản phẩm / Tóm tắt review": f"{desc[:36]}{mark}",
                "Điểm": round(float(cloud_scores[idx_c]), 3),
            })
        st.dataframe(pd.DataFrame(rows_c), hide_index=True, width="stretch")

    with c2:
        st.markdown("#### Top-5 Gợi ý Device–Cloud (Cá nhân hóa tại máy)")
        rows_d = []
        for r_i, idx_c in enumerate(np.argsort(-dc_scores)[:5], 1):
            iid = int(cands[idx_c])
            asin, fmt, desc = parse_item_info(iid)
            mark = " ★ [Đích]" if (not is_full_catalog and iid == gt_iid) else ""
            rows_d.append({
                "Hạng": f"#{r_i}",
                "Mã ASIN": asin,
                "Định dạng": fmt,
                "Tên sản phẩm / Tóm tắt review": f"{desc[:36]}{mark}",
                "Điểm": round(float(dc_scores[idx_c]), 3),
            })
        st.dataframe(pd.DataFrame(rows_d), hide_index=True, width="stretch")

with tab2:
    st.subheader("Phân tích Đặc trưng Mạng xã hội (Amazon Digital Music 5-core)")
    bg = sna["bipartite_graph"]
    ig = sna["item_item_graph"]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Nút Global Graph", f"{bg['num_nodes']:,}", f"{bg['num_edges']:,} cạnh")
    k2.metric("Hệ số phân cụm (Item–Item)", f"{ig['avg_clustering']:.4f}", f"Transitivity: {ig['transitivity']:.4f}")
    k3.metric("Cộng đồng Louvain", f"{ig['num_communities_louvain']}", f"Modularity Q = {ig['modularity_q']:.4f}")
    k4.metric("Đường đi ngắn nhất TB", f"{ig['est_avg_shortest_path']:.2f}", f"GCC: {ig['gcc_ratio_pct']}%")

    st.markdown("#### Top-8 Nút Trung tâm (Key Players trên đồ thị Sản phẩm–Sản phẩm)")
    st.caption(
        "Tính toán đủ 5 độ đo mạng xã hội trên đồ thị Item–Item (bảng dưới hiển thị Bậc, Degree, Betweenness, PageRank; Bảng 2.4 báo cáo đủ Closeness & Eigenvector)."
    )
    kp_rows = []
    for rank_i, row in enumerate(sna["key_players_top8"], 1):
        idx_item = int(row["item_idx"])
        asin, fmt, desc = parse_item_info(idx_item)
        kp_rows.append({
            "Hạng": f"#{rank_i}",
            "Mã ASIN": asin,
            "Định dạng": fmt,
            "Tên sản phẩm / Tóm tắt review": desc[:44],
            "Bậc": int(row["degree"]),
            "Degree Cent.": round(float(row["degree_centrality"]), 4),
            "Betweenness": round(float(row["betweenness_centrality"]), 4),
            "PageRank": round(float(row["pagerank"]), 5),
        })
    st.dataframe(pd.DataFrame(kp_rows), hide_index=True, width="stretch")

    f1, f2 = st.columns(2, gap="medium")
    if (FIG_DIR / "fig_sna_degree_time.png").exists():
        f1.image(str(FIG_DIR / "fig_sna_degree_time.png"), caption="Hình SNA-1: Phân phối bậc Power-Law (Log-Log) và tương tác theo năm")
    if (FIG_DIR / "fig_sna_centrality_community.png").exists():
        f2.image(str(FIG_DIR / "fig_sna_centrality_community.png"), caption="Hình SNA-2: Centrality của Top-6 Key Players và 12 cộng đồng Louvain lớn nhất")

with tab3:
    st.subheader("Đối chứng Mô hình (Ablation Study) & Hiệu quả Nén TFLite")
    m_a, m_b, m_c, m_d = st.columns(4)
    m_a.metric("Cấu hình tối ưu (1-hop INT8)", "NDCG@10 = 0,3431", "Recall@10 = 0,5337")
    m_b.metric("Vượt Cloud LightGCN", "+15,64% NDCG@10", "+7,04% Recall@10")
    emb_kb_str = f"{sz['item_emb_int8_kb']:,.2f}".replace(",", "_").replace(".", ",").replace("_", ".")
    sav_str = f"{sz['saving_int8_pct']:.2f}".replace(".", ",")
    m_c.metric("Nén Embedding Cloud (INT8)", f"{emb_kb_str} KB", f"Tiết kiệm {sav_str}%")
    m_d.metric("Gói mô hình TFLite INT8", "21,67 KB", "Độ trễ ~0,0653 ms")

    st.markdown("#### Bảng so sánh 10 cấu hình thực nghiệm (5.269 truy vấn kiểm thử)")
    st.caption(
        "Đánh giá đồng bộ trên giao thức 1-vs-99 (seed = 42) và bộ suy luận thực tế tf.lite.Interpreter."
    )
    abl_disp = ablation.copy()
    for col in ["Recall@5", "NDCG@5", "Recall@10", "NDCG@10"]:
        abl_disp[col] = abl_disp[col].map(lambda x: f"{float(x):.4f}")
    abl_disp["Size_KB"] = abl_disp["Size_KB"].map(lambda x: "—" if str(x).strip() == "-" else f"{float(x):.2f}")
    abl_disp["Latency_ms"] = abl_disp["Latency_ms"].map(lambda x: "—" if str(x).strip() == "-" else f"{float(x):.4f}")
    abl_disp = abl_disp.rename(columns={
        "Model": "Mô hình / Cấu hình",
        "Size_KB": "Dung lượng (KB)",
        "Latency_ms": "Độ trễ (ms)",
    })
    st.dataframe(abl_disp, hide_index=True, width="stretch")

    c_a, c_b = st.columns(2, gap="medium")
    if (FIG_DIR / "fig3_ablation_metrics.png").exists():
        c_a.image(str(FIG_DIR / "fig3_ablation_metrics.png"), caption="Hình KQ-1: So sánh Recall@10 và NDCG@10 giữa các mô hình")
    if (FIG_DIR / "fig4_quantization_tradeoff.png").exists():
        c_b.image(str(FIG_DIR / "fig4_quantization_tradeoff.png"), caption="Hình KQ-2: Đánh đổi kích thước nén TFLite FP32 / FP16 / INT8")
