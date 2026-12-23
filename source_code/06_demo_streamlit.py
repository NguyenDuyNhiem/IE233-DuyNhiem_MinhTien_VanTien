"""
06_demo_streamlit.py
Ung dung Demo tuong tac truc tiep cho do an cuoi ky IE233 (chay lenh: streamlit run source_code/06_demo_streamlit.py).
Giao dien Stepper 3 buoc dong bo voi Bao cao Muc 4.7 va Slide 18:
  1. Mo phong Suy luan Tren Thiet bi (On-Device TFLite INT8 & Local Subgraph 1-hop/2-hop)
  2. Phan tich Dac trung Mang Xa Hoi (SNA: Power-Law, Key Players, Louvain & Hub 2-hop)
  3. Doi chung Mo hinh & Nen Bang thong (Ablation 10 cau hinh, Tuning, Phan khuc gamma_u & INT8)
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import tensorflow as tf

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from demo_ui import (  # noqa: E402
    AMBER_COLOR,
    BLUE_COLOR,
    CORAL_COLOR,
    MUTED_COLOR,
    PLOTLY_CONFIG,
    PRIMARY_COLOR,
    TEAL_COLOR,
    VIEW_OPTIONS,
    fmt_vn,
    inject_stepper_css,
    render_pipeline_stepper,
    render_side_code_drawer,
    render_step_footer,
    render_step_guide,
    reveal_code_popup,
    style_plotly,
    toggle_code_popup,
)

DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
MODELS_DIR = OUT_DIR / "models"
FIG_DIR = OUT_DIR / "figures"

REQUIRED_ARTIFACTS: tuple[Path, ...] = (
    DATA_DIR / "processed_data.npz",
    DATA_DIR / "id_mappings.json",
    DATA_DIR / "meta_stats.json",
    DATA_DIR / "item_communities.npy",
    OUT_DIR / "sna_stats.json",
    OUT_DIR / "size_comparison.json",
    OUT_DIR / "case_study.json",
    OUT_DIR / "cloud_train_history.json",
    OUT_DIR / "hyperparam_tuning.json",
    OUT_DIR / "segment_gamma_stats.json",
    OUT_DIR / "sna_graph_ablation.json",
    OUT_DIR / "tflite_model_sizes.json",
    OUT_DIR / "ablation_results.csv",
    MODELS_DIR / "cloud_user_emb_fp32.npy",
    MODELS_DIR / "cloud_item_emb_fp32.npy",
    MODELS_DIR / "cloud_item_emb_int8.npz",
    MODELS_DIR / "device_1hop_int8.tflite",
    MODELS_DIR / "device_2hop_int8.tflite",
)

ABLATION_SHORT_LABELS: dict[str, str] = {
    "Popularity (Baseline)": "Popularity",
    "Cloud-Only (PyG GraphSAGE)": "Cloud GraphSAGE",
    "Cloud-Only (PyG LightGCN)": "Cloud LightGCN",
    "Device-Only (Local Content)": "Device-Only",
    "Device-Cloud (1-hop, FP32)": "DC 1h FP32",
    "Device-Cloud (1-hop, FP16)": "DC 1h FP16",
    "Device-Cloud (1-hop, INT8)": "DC 1h INT8",
    "Device-Cloud (2-hop, FP32)": "DC 2h FP32",
    "Device-Cloud (2-hop, FP16)": "DC 2h FP16",
    "Device-Cloud (2-hop, INT8)": "DC 2h INT8",
}


def _short_abl_label(m: str) -> str:
    if m.startswith("Fixed γ="):
        return m.split(" (")[0] + " (0p)"
    return ABLATION_SHORT_LABELS.get(m, m)

st.set_page_config(
    page_title="Device–Cloud GNN · Gợi ý Cá nhân hóa Trên Thiết bị (IE233)",
    page_icon=":material/hub:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

_missing_files = [str(p.relative_to(BASE_DIR)) for p in REQUIRED_ARTIFACTS if not p.is_file()]
if _missing_files:
    st.error(
        "Chưa có đầy đủ tệp dữ liệu / mô hình cần thiết. Hãy chạy `python run_pipeline.py` (01 → 05) trước khi mở Demo.\n\n"
        + "\n".join(f"- `{m}`" for m in _missing_files)
    )
    st.stop()


def _read_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource(show_spinner="Đang nạp mô hình TFLite INT8 và đồ thị mạng xã hội...")
def load_all() -> dict[str, Any]:
    with np.load(DATA_DIR / "processed_data.npz") as npz_data:
        data = {
            "cloud_edges": npz_data["cloud_edges"],
            "item_neighbors": npz_data["item_neighbors"],
            "item_cloud_pop": npz_data["item_cloud_pop"],
            "test_h1_ids": npz_data["test_h1_ids"],
            "test_h1_age": npz_data["test_h1_age"] if "test_h1_age" in npz_data else None,
            "test_h1_dt": npz_data["test_h1_dt"] if "test_h1_dt" in npz_data else None,
            "test_cands": npz_data["test_cands"],
        }
    item_comm = np.load(DATA_DIR / "item_communities.npy")
    mappings = _read_json(DATA_DIR / "id_mappings.json")
    meta = _read_json(DATA_DIR / "meta_stats.json")
    sna = _read_json(OUT_DIR / "sna_stats.json")
    sz = _read_json(OUT_DIR / "size_comparison.json")
    cs = _read_json(OUT_DIR / "case_study.json")
    train_hist = _read_json(OUT_DIR / "cloud_train_history.json")
    tuning = _read_json(OUT_DIR / "hyperparam_tuning.json")
    seg_gamma = _read_json(OUT_DIR / "segment_gamma_stats.json")
    sna_ablation = _read_json(OUT_DIR / "sna_graph_ablation.json")
    tfl_sizes = _read_json(OUT_DIR / "tflite_model_sizes.json")
    dev_hist = _read_json(OUT_DIR / "device_train_history.json") if (OUT_DIR / "device_train_history.json").exists() else {}
    transparency = _read_json(OUT_DIR / "transparency_stats.json") if (OUT_DIR / "transparency_stats.json").exists() else {}
    lat_bench = _read_json(OUT_DIR / "latency_benchmark.json") if (OUT_DIR / "latency_benchmark.json").exists() else {}
    ablation = pd.read_csv(OUT_DIR / "ablation_results.csv")

    u_emb = np.load(MODELS_DIR / "cloud_user_emb_fp32.npy")
    i_emb_fp32 = np.load(MODELS_DIR / "cloud_item_emb_fp32.npy")
    with np.load(MODELS_DIR / "cloud_item_emb_int8.npz") as q_data:
        i_emb_int8 = q_data["q"].astype(np.float32) * q_data["scale"].astype(np.float32)

    interp_1h = tf.lite.Interpreter(model_content=(MODELS_DIR / "device_1hop_int8.tflite").read_bytes())
    interp_1h.allocate_tensors()
    interp_2h = tf.lite.Interpreter(model_content=(MODELS_DIR / "device_2hop_int8.tflite").read_bytes())
    interp_2h.allocate_tensors()

    cloud_edges = data["cloud_edges"]
    cloud_hist: dict[int, list[int]] = {}
    for u_idx, i_idx in cloud_edges:
        cloud_hist.setdefault(int(u_idx), []).append(int(i_idx))

    # Tinh bac cua do thi vo huong Item-Item va nguong Hub P90 (dong bo 05_evaluate_and_plot.py)
    item_neighbors = data["item_neighbors"]
    n_items = len(mappings["id2item_full"])
    adj_sets: list[set[int]] = [set() for _ in range(n_items)]
    for ii in range(n_items):
        for nb in item_neighbors[ii]:
            if nb != -1 and int(nb) != ii:
                adj_sets[ii].add(int(nb))
                adj_sets[int(nb)].add(ii)
    deg_ii = np.array([len(s) for s in adj_sets], dtype=np.float32)
    nz_deg = deg_ii[deg_ii > 0]
    med_deg_ii = float(np.median(nz_deg)) if len(nz_deg) > 0 else 6.0
    hub_thr_deg = float(np.quantile(nz_deg, 0.90)) if len(nz_deg) > 0 else 14.0

    u_norms = np.linalg.norm(u_emb, axis=1, keepdims=True) + 1e-8
    i_norms = np.linalg.norm(i_emb_int8, axis=1, keepdims=True) + 1e-8

    return {
        "data": data,
        "item_comm": item_comm,
        "mappings": mappings,
        "meta": meta,
        "sna": sna,
        "sz": sz,
        "cs": cs,
        "train_hist": train_hist,
        "tuning": tuning,
        "seg_gamma": seg_gamma,
        "sna_ablation": sna_ablation,
        "tfl_sizes": tfl_sizes,
        "dev_hist": dev_hist,
        "transparency": transparency,
        "lat_bench": lat_bench,
        "ablation": ablation,
        "u_emb": u_emb,
        "i_emb_fp32": i_emb_fp32,
        "i_emb": i_emb_int8,
        "u_emb_norm": u_emb / u_norms,
        "i_emb_norm": i_emb_int8 / i_norms,
        "interp_1h": interp_1h,
        "interp_2h": interp_2h,
        "cloud_hist": cloud_hist,
        "deg_ii": deg_ii,
        "med_deg_ii": med_deg_ii,
        "hub_thr_deg": hub_thr_deg,
    }


BUNDLE = load_all()
DATA = BUNDLE["data"]
MAPPINGS = BUNDLE["mappings"]
ITEM_COMM = BUNDLE["item_comm"]
ID2USER = MAPPINGS["id2user_full"]
ID2ITEM = MAPPINGS["id2item_full"]
ITEM_LABELS = MAPPINGS["item_labels"]
ITEM_FORMATS = MAPPINGS.get("item_formats", ["Digital Music"] * len(ID2ITEM))
ITEM_NEIGHBORS = DATA["item_neighbors"]
DEG_II = BUNDLE["deg_ii"]
HUB_THR_DEG = BUNDLE["hub_thr_deg"]
MED_DEG_II = BUNDLE["med_deg_ii"]

REAL_ALBUM_IDS = [
    idx for idx, (asin, lbl) in enumerate(zip(ID2ITEM, ITEM_LABELS))
    if not lbl.startswith(f"{asin} [")
]
POP_TOP_IDS = np.argsort(-DATA["item_cloud_pop"])[:180].tolist()
SUPER_HUB_IDX = int(BUNDLE["sna"]["key_players_top8"][0]["item_idx"])


def parse_item_info(idx: int) -> tuple[str, str, str]:
    """Tach ma ASIN, dinh dang va phan biet ten album that voi tom tat danh gia."""
    asin = ID2ITEM[idx]
    fmt = ITEM_FORMATS[idx] if idx < len(ITEM_FORMATS) else "Digital Music"
    raw = ITEM_LABELS[idx]
    prefix = f"{asin} ["
    if raw.startswith(prefix) and " — " in raw:
        review_txt = raw.split(" — ", 1)[1].strip()
        return asin, fmt, f"Review: {review_txt}"
    return asin, fmt, f"Album: {raw}"


def comm_tag(idx: int) -> str:
    """Tra nhan cum cong dong Louvain that (C1..C21) tu item_communities.npy."""
    if 0 <= idx < len(ITEM_COMM) and int(ITEM_COMM[idx]) >= 0:
        return f"C{int(ITEM_COMM[idx]) + 1}"
    return "C?"


def format_option_label(idx: int) -> str:
    asin, fmt, desc = parse_item_info(idx)
    return f"[{idx}] {asin} [{comm_tag(idx)}] ({fmt}) — {desc[:48]}"


def run_tflite_for_candidates(
    interp: tf.lite.Interpreter,
    uid: int,
    local_embs: np.ndarray,
    h_w: np.ndarray,
    cand_indices: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Chay suy luan TFLite theo lo 100 ung vien, ho tro ca 100 SP test lan toan bo danh muc."""
    in_det = {d["name"].split(":")[0]: d["index"] for d in interp.get_input_details()}

    def gidx(kw: str) -> int:
        return [v for k, v in in_det.items() if kw in k][0]

    out_list = interp.get_output_details()
    idx_sc = [d["index"] for d in out_list if d["shape"][-1] == 100][0]
    idx_g = [d["index"] for d in out_list if d["shape"][-1] == 1][0]

    u_vec = BUNDLE["u_emb"][uid : uid + 1].astype(np.float32)
    loc_e = local_embs.astype(np.float32)
    loc_w = h_w[None, :, None].astype(np.float32)

    n_total = len(cand_indices)
    n_batches = math.ceil(n_total / 100)
    all_scores = []
    gamma_val = 0.0

    t0 = time.perf_counter()
    for b in range(n_batches):
        chunk = cand_indices[b * 100 : (b + 1) * 100]
        actual_len = len(chunk)
        if actual_len < 100:
            pad_c = np.zeros(100 - actual_len, dtype=np.int32)
            chunk_padded = np.concatenate([chunk, pad_c])
        else:
            chunk_padded = chunk

        interp.set_tensor(gidx("user_global"), u_vec)
        interp.set_tensor(gidx("local_items"), loc_e)
        interp.set_tensor(gidx("local_weights"), loc_w)
        interp.set_tensor(gidx("cand_items"), BUNDLE["i_emb"][chunk_padded][None, :, :].astype(np.float32))
        interp.invoke()
        sc = interp.get_tensor(idx_sc)[0][:actual_len]
        all_scores.append(sc)
        if b == 0:
            gamma_val = float(interp.get_tensor(idx_g)[0, 0])
    lat_ms = (time.perf_counter() - t0) * 1000.0
    return np.concatenate(all_scores), gamma_val, lat_ms


def describe_gamma_behavior(gamma_val: float, has_local: bool = True) -> tuple[str, str]:
    """Dien giai co che thich nghi gamma_u theo ngon ngu mua sam."""
    if not has_local:
        return (
            "info",
            f"**Phiên thiết bị đang trống (`γ_u = {fmt_vn(0.0, 4)}`):** Chưa có sản phẩm vừa xem tại máy — "
            "hệ thống bỏ qua nhánh biên và giữ nguyên **100%** xếp hạng dài hạn từ Cloud.",
        )
    pct_local = gamma_val * 100.0
    if gamma_val >= 0.85:
        return (
            "warning",
            f"**Ưu tiên mạnh hành vi tức thời (`γ_u = {fmt_vn(gamma_val, 4)}`):** Thiết bị ưu tiên **{fmt_vn(pct_local, 1)}%** tín hiệu vừa xem "
            "ngay tại máy để bắt kịp thay đổi sở thích, giảm phụ thuộc lịch sử cũ trên Cloud.",
        )
    if gamma_val >= 0.55:
        return (
            "info",
            f"**Kết hợp thiên về Thiết bị (`γ_u = {fmt_vn(gamma_val, 4)}`):** Dùng **{fmt_vn(pct_local, 1)}%** ngữ cảnh phiên gần đây tại máy "
            f"hòa trộn cùng **{fmt_vn(100.0 - pct_local, 1)}%** biểu diễn dài hạn từ Cloud.",
        )
    return (
        "info",
        f"**Giữ tri thức Cloud làm chủ đạo (`γ_u = {fmt_vn(gamma_val, 4)}`):** Hành vi hiện tại ổn định — "
        f"hệ thống ưu tiên **{fmt_vn(100.0 - pct_local, 1)}%** tri thức toàn cục từ Cloud.",
    )


def _default_recent_for(uid: int) -> list[int]:
    return [int(i) for i in DATA["test_h1_ids"][uid] if i >= 0]


def _set_active_user(uid: int, manual: bool = False) -> None:
    uid = int(uid)
    recent = _default_recent_for(uid)
    st.session_state["active_uid"] = uid
    st.session_state["manual_uid_num"] = uid
    st.session_state["use_manual_uid"] = manual
    st.session_state["recent_clicked"] = list(recent)
    st.session_state["recent_multiselect"] = list(recent)


def _sync_recent_multiselect() -> None:
    st.session_state["recent_clicked"] = list(st.session_state.get("recent_multiselect", []))


def _sync_2hop() -> None:
    st.session_state["opt_use_2hop"] = bool(st.session_state.get("chk_use_2hop", False))


def _sync_sna_penalty() -> None:
    st.session_state["opt_sna_penalty"] = bool(st.session_state.get("chk_sna_penalty", False))


def _sync_rec_scope() -> None:
    st.session_state["opt_rec_scope"] = st.session_state.get("rec_scope_mode", "")


def _on_manual_uid_change() -> None:
    _set_active_user(int(st.session_state["manual_uid_num"]), manual=True)


def _append_sim_item(iid: int) -> None:
    cur = list(st.session_state.get("recent_clicked", []))
    if iid not in cur:
        cur.append(int(iid))
    st.session_state["recent_clicked"] = cur
    st.session_state["recent_multiselect"] = list(cur)


def _find_contrasting_album(uid: int, exclude_ids: set[int]) -> int:
    """Chon 1 album that khac gu nhat voi Cloud embedding cua user de minh hoa doi gu tuc thoi."""
    u_vec = BUNDLE["u_emb_norm"][uid]
    candidates = [iid for iid in REAL_ALBUM_IDS if iid not in exclude_ids] or [
        iid for iid in POP_TOP_IDS if iid not in exclude_ids
    ]
    if not candidates:
        return SUPER_HUB_IDX
    sims = BUNDLE["i_emb_norm"][candidates] @ u_vec
    return int(candidates[int(np.argmin(sims))])


def build_local_subgraph_figure(
    uid: int,
    hop1_items: list[tuple[int, float]],
    hop2_edges: list[tuple[int, int, float]],
) -> go.Figure:
    """Ve do thi con cuc bo 3 tang (User -> 1-hop -> 2-hop) tuong tac bang Plotly."""
    pos: dict[str, tuple[float, float]] = {"USER": (0.0, 0.0)}
    h1_angles: dict[int, float] = {}
    n_h1 = max(len(hop1_items), 1)
    for k, (iid, _) in enumerate(hop1_items):
        ang = (math.pi / 2.0) + (2.0 * math.pi * k / n_h1)
        h1_angles[iid] = ang
        pos[f"I{iid}"] = (1.05 * math.cos(ang), 1.05 * math.sin(ang))

    children_by_parent: dict[int, list[tuple[int, float]]] = {}
    for p_id, n_id, w2 in hop2_edges:
        children_by_parent.setdefault(p_id, []).append((n_id, w2))

    for p_id, kids in children_by_parent.items():
        base_ang = h1_angles.get(p_id, 0.0)
        spread = min(0.85, 0.28 * max(len(kids) - 1, 1))
        for j, (n_id, _) in enumerate(kids):
            off = 0.0 if len(kids) == 1 else (-spread / 2.0 + spread * j / (len(kids) - 1))
            ang = base_ang + off
            pos[f"N{n_id}"] = (2.05 * math.cos(ang), 2.05 * math.sin(ang))

    fig = go.Figure()

    for iid, w1 in hop1_items:
        x0, y0 = pos["USER"]
        x1, y1 = pos[f"I{iid}"]
        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line=dict(color=TEAL_COLOR, width=1.6 + 2.4 * float(w1)),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    for p_id, n_id, w2 in hop2_edges:
        x0, y0 = pos[f"I{p_id}"]
        x1, y1 = pos[f"N{n_id}"]
        is_hub = float(DEG_II[n_id]) >= HUB_THR_DEG
        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line=dict(
                    color=AMBER_COLOR if is_hub else "#94A3B8",
                    width=1.3 + 2.0 * float(w2),
                    dash="dot",
                ),
                hoverinfo="skip",
                showlegend=False,
            )
        )

    fig.add_trace(
        go.Scatter(
            x=[0.0],
            y=[0.0],
            mode="markers+text",
            text=[f"#{uid}"],
            textposition="middle center",
            textfont=dict(color="#FFFFFF", size=11, family="sans-serif"),
            marker=dict(size=36, color=CORAL_COLOR, line=dict(color="#7F1D1D", width=2)),
            name="Thiết bị",
            hovertemplate=(
                f"<b>Thiết bị #{uid} ({ID2USER[uid]})</b><br>"
                f"Tương tác Cloud cũ: {len(BUNDLE['cloud_hist'].get(uid, []))} SP<br>"
                f"Tương tác phiên tại máy: {len(hop1_items)} SP (1-hop)<extra></extra>"
            ),
        )
    )

    def _add_item_trace(
        nodes_info: list[tuple[int, float]],
        prefix: str,
        name: str,
        color: str,
        border: str,
        size: int,
        symbol: str = "circle",
    ) -> None:
        if not nodes_info:
            return
        xs, ys, labels, hovers = [], [], [], []
        for iid, w_val in nodes_info:
            x, y = pos[f"{prefix}{iid}"]
            asin, fmt, desc = parse_item_info(iid)
            deg_val = int(DEG_II[iid])
            comm_id = int(ITEM_COMM[iid])
            comm_txt = f"C{comm_id + 1}" if comm_id >= 0 else "Chưa gán"
            hub_tag = " [HUB P90+]" if deg_val >= HUB_THR_DEG else ""
            xs.append(x)
            ys.append(y)
            labels.append(asin[-4:])
            hovers.append(
                f"<b>{asin}</b>{hub_tag}<br>"
                f"{desc[:70]}<br>"
                f"Định dạng: {fmt} · Cộng đồng: {comm_txt}<br>"
                f"Trọng số suy giảm w = {w_val:.3f} · Bậc Item–Item k = {deg_val}"
            )
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="markers+text",
                text=labels,
                textposition="top center",
                textfont=dict(size=10, color="#0F172A"),
                marker=dict(size=size, color=color, symbol=symbol, line=dict(color=border, width=1.6)),
                name=name,
                hovertemplate="%{customdata}<extra></extra>",
                customdata=hovers,
            )
        )

    _add_item_trace(hop1_items, "I", "1-hop (Tại máy)", TEAL_COLOR, "#115E59", 22, "circle")
    h2_regular = [(n_id, w2) for _, n_id, w2 in hop2_edges if float(DEG_II[n_id]) < HUB_THR_DEG]
    h2_hubs = [(n_id, w2) for _, n_id, w2 in hop2_edges if float(DEG_II[n_id]) >= HUB_THR_DEG]
    _add_item_trace(h2_regular, "N", "2-hop (Thường)", BLUE_COLOR, "#1E40AF", 17, "circle")
    _add_item_trace(h2_hubs, "N", f"2-hop Hub (k≥{int(HUB_THR_DEG)})", AMBER_COLOR, "#92400E", 20, "diamond")

    fig.update_layout(
        height=320,
        margin=dict(l=8, r=8, t=26, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#F8FAFC",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="center", x=0.5, font=dict(size=11)),
        xaxis=dict(visible=False, range=[-2.55, 2.55]),
        yaxis=dict(visible=False, range=[-2.45, 2.55], scaleanchor="x", scaleratio=1),
    )
    return fig


@st.cache_resource(show_spinner=False)
def get_sna_charts() -> dict[str, go.Figure]:
    figs: dict[str, go.Figure] = {}
    sna = BUNDLE["sna"]
    meta = BUNDLE["meta"]
    sna_ab = BUNDLE["sna_ablation"]
    cloud_edges = DATA["cloud_edges"]

    # 1. Power-Law Log-Log Distribution
    u_degs = np.bincount(cloud_edges[:, 0], minlength=len(ID2USER))
    i_degs = np.bincount(cloud_edges[:, 1], minlength=len(ID2ITEM))

    def _deg_xy(degs: np.ndarray):
        vals, cnts = np.unique(degs[degs > 0], return_counts=True)
        probs = cnts / cnts.sum()
        mask = vals >= 2 if np.sum(vals >= 2) >= 3 else vals >= 1
        slope, intercept = np.polyfit(np.log10(vals[mask]), np.log10(probs[mask]), 1)
        x_line = np.geomspace(float(vals[mask].min()), float(vals[mask].max()), 60)
        y_line = 10 ** (slope * np.log10(x_line) + intercept)
        return vals, probs, x_line, y_line

    uv, up, uxl, uyl = _deg_xy(u_degs)
    iv, ip, ixl, iyl = _deg_xy(i_degs)
    bg = sna["bipartite_graph"]
    csn_u = bg.get("power_law_csn_user")
    csn_i = bg.get("power_law_csn_item")
    u_lbl = (
        f"User CSN (α={csn_u['alpha']:.2f}, x_min={csn_u['xmin']}, D={csn_u['ks_d']:.3f}, p={csn_u['p_value_gof']:.2f})"
        if csn_u else f"User (α={bg['power_law_user_alpha']:.2f}, R²={bg['power_law_user_r2']:.3f})"
    )
    i_lbl = (
        f"Item CSN (α={csn_i['alpha']:.2f}, x_min={csn_i['xmin']}, D={csn_i['ks_d']:.3f}, p={csn_i['p_value_gof']:.2f})"
        if csn_i else f"Item (α={bg['power_law_item_alpha']:.2f}, R²={bg['power_law_item_r2']:.3f})"
    )
    fig_pl = go.Figure()
    fig_pl.add_trace(go.Scatter(
        x=uv, y=up, mode="markers",
        name=u_lbl,
        marker=dict(color=BLUE_COLOR, size=6, opacity=0.75),
        hovertemplate="Bậc k = %{x}<br>P(k) = %{y:.4f}<extra>User</extra>",
    ))
    fig_pl.add_trace(go.Scatter(x=uxl, y=uyl, mode="lines", line=dict(color="#1E3A8A", dash="dash", width=1.8), showlegend=False, hoverinfo="skip"))
    fig_pl.add_trace(go.Scatter(
        x=iv, y=ip, mode="markers",
        name=i_lbl,
        marker=dict(color=AMBER_COLOR, size=6, symbol="square", opacity=0.75),
        hovertemplate="Bậc k = %{x}<br>P(k) = %{y:.4f}<extra>Item</extra>",
    ))
    fig_pl.add_trace(go.Scatter(x=ixl, y=iyl, mode="lines", line=dict(color="#92400E", dash="dot", width=1.8), showlegend=False, hoverinfo="skip"))
    fig_pl.update_xaxes(type="log", title_text="Bậc nút k (thang log)")
    fig_pl.update_yaxes(type="log", title_text="Xác suất P(k) (thang log)")
    figs["power_law"] = style_plotly(fig_pl, height=345, legend_bottom=True)

    # 2. Interaction Timeline (1998-2018)
    yr_dict = (meta.get("raw_stats") or {}).get("year_distribution", {})
    if yr_dict:
        df_yr = pd.DataFrame([{"Năm": int(k), "Số đánh giá": v} for k, v in yr_dict.items()]).sort_values("Năm")
        fig_yr = px.bar(df_yr, x="Năm", y="Số đánh giá", color="Số đánh giá", color_continuous_scale=["#93C5FD", PRIMARY_COLOR])
        fig_yr.update_coloraxes(showscale=False)
        fig_yr.update_xaxes(dtick=2)
        figs["years"] = style_plotly(fig_yr, height=345)

    # 3. Key Players Normalized Centrality
    kps = sna["key_players_top8"][:6]
    if kps:
        df_kp = pd.DataFrame(kps)
        df_kp["DegNorm"] = df_kp["degree_centrality"] / (df_kp["degree_centrality"].max() + 1e-9)
        df_kp["BtwNorm"] = df_kp["betweenness_centrality"] / (df_kp["betweenness_centrality"].max() + 1e-9)
        df_kp["PrNorm"] = df_kp["pagerank"] / (df_kp["pagerank"].max() + 1e-9)
        fig_kp = go.Figure()
        for col_n, raw_n, lbl, clr in [
            ("DegNorm", "degree_centrality", "Degree Cent.", PRIMARY_COLOR),
            ("BtwNorm", "betweenness_centrality", "Betweenness", AMBER_COLOR),
            ("PrNorm", "pagerank", "PageRank", TEAL_COLOR),
        ]:
            fig_kp.add_trace(
                go.Bar(
                    x=df_kp["asin"],
                    y=df_kp[col_n],
                    name=lbl,
                    marker_color=clr,
                    customdata=df_kp[raw_n],
                    hovertemplate="%{x}<br>" + lbl + " = %{customdata:.5f}<extra></extra>",
                )
            )
        fig_kp.update_layout(barmode="group")
        fig_kp.update_xaxes(tickangle=-35, tickfont=dict(size=10.5))
        fig_kp.update_yaxes(title_text="Giá trị chuẩn hóa (so với đỉnh)", range=[0, 1.15])
        figs["key_players"] = style_plotly(fig_kp, height=355, legend_bottom=False, margin_b=74)

    # 4. Louvain Communities (Top 12)
    valid_c = ITEM_COMM[ITEM_COMM >= 0]
    if len(valid_c) > 0:
        c_ids, c_cnts = np.unique(valid_c, return_counts=True)
        order = np.argsort(-c_cnts)[:12]
        df_cm = pd.DataFrame({
            "Cộng đồng": [f"C{int(c_ids[i]) + 1}" for i in order],
            "Số sản phẩm": [int(c_cnts[i]) for i in order],
        })
        fig_cm = px.bar(
            df_cm,
            x="Cộng đồng",
            y="Số sản phẩm",
            text="Số sản phẩm",
            color_discrete_sequence=[PRIMARY_COLOR],
        )
        fig_cm.update_traces(textposition="outside", cliponaxis=False)
        fig_cm.update_yaxes(range=[0, float(df_cm["Số sản phẩm"].max()) * 1.16])
        figs["louvain"] = style_plotly(fig_cm, height=355)

    # 5. SNA 2-Hop Hub Ablation
    if sna_ab:
        hub_u = sna_ab["hub_exposed_users"]
        non_u = sna_ab["non_hub_users"]
        ov_u = sna_ab["overall"]
        rows_s = [
            {"Phân nhóm & Chỉ số": f"Chạm Hub ({fmt_vn(sna_ab['users_hitting_hub_pct'], 2)}%)<br>[NDCG@10]", "Cấu hình": "1-hop INT8", "Giá trị": hub_u["dc_1hop_int8"]["NDCG@10"]},
            {"Phân nhóm & Chỉ số": f"Chạm Hub ({fmt_vn(sna_ab['users_hitting_hub_pct'], 2)}%)<br>[NDCG@10]", "Cấu hình": "2-hop Chuẩn", "Giá trị": hub_u["dc_2hop_int8_standard"]["NDCG@10"]},
            {"Phân nhóm & Chỉ số": f"Chạm Hub ({fmt_vn(sna_ab['users_hitting_hub_pct'], 2)}%)<br>[NDCG@10]", "Cấu hình": "2-hop Phạt bậc SNA", "Giá trị": hub_u["dc_2hop_int8_sna_deg_penalty"]["NDCG@10"]},
            {"Phân nhóm & Chỉ số": f"Không chạm Hub ({fmt_vn(non_u['count'], 0)})<br>[NDCG@10]", "Cấu hình": "1-hop INT8", "Giá trị": non_u["dc_1hop_int8"]["NDCG@10"]},
            {"Phân nhóm & Chỉ số": f"Không chạm Hub ({fmt_vn(non_u['count'], 0)})<br>[NDCG@10]", "Cấu hình": "2-hop Chuẩn", "Giá trị": non_u["dc_2hop_int8_standard"]["NDCG@10"]},
            *(
                [{"Phân nhóm & Chỉ số": f"Không chạm Hub ({fmt_vn(non_u['count'], 0)})<br>[NDCG@10]", "Cấu hình": "2-hop Phạt bậc SNA", "Giá trị": non_u["dc_2hop_int8_sna_deg_penalty"]["NDCG@10"]}]
                if "dc_2hop_int8_sna_deg_penalty" in non_u else []
            ),
            {"Phân nhóm & Chỉ số": "Toàn bộ Test<br>[Recall@10]", "Cấu hình": "2-hop Chuẩn", "Giá trị": ov_u["dc_2hop_int8_standard"]["Recall@10"]},
            {"Phân nhóm & Chỉ số": "Toàn bộ Test<br>[Recall@10]", "Cấu hình": "2-hop Phạt bậc SNA", "Giá trị": ov_u["dc_2hop_int8_sna_deg_penalty"]["Recall@10"]},
        ]
        df_sa = pd.DataFrame(rows_s)
        fig_sa = px.bar(
            df_sa,
            x="Phân nhóm & Chỉ số",
            y="Giá trị",
            color="Cấu hình",
            barmode="group",
            text=df_sa["Giá trị"].map(lambda v: f"{v:.4f}"),
            color_discrete_map={
                "1-hop INT8": TEAL_COLOR,
                "2-hop Chuẩn": CORAL_COLOR,
                "2-hop Phạt bậc SNA": PRIMARY_COLOR,
            },
        )
        fig_sa.update_traces(textposition="outside", cliponaxis=False)
        fig_sa.update_xaxes(tickangle=0, tickfont=dict(size=11))
        fig_sa.update_yaxes(title_text="Giá trị chỉ số", range=[0, float(df_sa["Giá trị"].max()) * 1.18])
        figs["sna_2hop"] = style_plotly(fig_sa, height=360, legend_bottom=False, margin_b=58)

    return figs


@st.cache_resource(show_spinner=False)
def get_eval_charts() -> dict[str, go.Figure]:
    figs: dict[str, go.Figure] = {}
    ablation = BUNDLE["ablation"]
    sz = BUNDLE["sz"]
    tfl = BUNDLE["tfl_sizes"]
    th = BUNDLE["train_hist"]
    tuning = BUNDLE["tuning"]
    seg = BUNDLE["seg_gamma"]

    # 1. Ablation Study (thanh ngang tranh de chu truc X + hover ten day du)
    df_ab = ablation.copy()
    df_ab["ShortModel"] = df_ab["Model"].map(_short_abl_label)
    fig_ab = go.Figure()
    fig_ab.add_trace(
        go.Bar(
            y=df_ab["ShortModel"],
            x=df_ab["Recall@10"],
            name="Recall@10",
            orientation="h",
            marker_color=BLUE_COLOR,
            text=df_ab["Recall@10"].map(lambda v: f"{float(v):.4f}"),
            textposition="outside",
            cliponaxis=False,
            customdata=df_ab["Model"],
            hovertemplate="<b>%{customdata}</b><br>Recall@10 = %{x:.4f}<extra></extra>",
        )
    )
    fig_ab.add_trace(
        go.Bar(
            y=df_ab["ShortModel"],
            x=df_ab["NDCG@10"],
            name="NDCG@10",
            orientation="h",
            marker_color=TEAL_COLOR,
            text=df_ab["NDCG@10"].map(lambda v: f"{float(v):.4f}"),
            textposition="outside",
            cliponaxis=False,
            customdata=df_ab["Model"],
            hovertemplate="<b>%{customdata}</b><br>NDCG@10 = %{x:.4f}<extra></extra>",
        )
    )
    fig_ab.update_layout(barmode="group", bargap=0.22)
    fig_ab.update_yaxes(autorange="reversed", title_text="", tickfont=dict(size=11))
    fig_ab.update_xaxes(title_text="Điểm đánh giá (Test 1-vs-99)", range=[0, float(df_ab["Recall@10"].max()) * 1.24])
    figs["ablation"] = style_plotly(fig_ab, height=445, margin_l=118, legend_bottom=False, margin_b=44)

    # 2. Bandwidth & TFLite Quantization (apples-to-apples: Raw, Gzip, Binary 12B, Emb, total pkg)
    bw_rows = [
        {"Dạng dữ liệu": "Raw JSON", "Dung lượng (KB)": float(sz["raw_data_kb"]), "Nhóm": "Dữ liệu gốc"},
    ]
    if sz.get("raw_gz_kept_kb"):
        bw_rows.append({"Dạng dữ liệu": "Gzip JSON", "Dung lượng (KB)": float(sz["raw_gz_kept_kb"]), "Nhóm": "Dữ liệu gốc"})
    if sz.get("binary_tuple_kept_12b_kb"):
        bw_rows.append({"Dạng dữ liệu": "Binary 12B", "Dung lượng (KB)": float(sz["binary_tuple_kept_12b_kb"]), "Nhóm": "Dữ liệu gốc"})
    bw_rows.extend([
        {"Dạng dữ liệu": "Emb FP32", "Dung lượng (KB)": float(sz["item_emb_fp32_kb"]), "Nhóm": "Embedding Cloud"},
        {"Dạng dữ liệu": "Emb FP16", "Dung lượng (KB)": float(sz["item_emb_fp16_kb"]), "Nhóm": "Embedding Cloud"},
        {"Dạng dữ liệu": "Emb INT8", "Dung lượng (KB)": float(sz["item_emb_int8_kb"]), "Nhóm": "Embedding Cloud"},
        {"Dạng dữ liệu": "TFLite INT8", "Dung lượng (KB)": float(tfl["1hop_int8_kb"]), "Nhóm": "Gói TFLite"},
    ])
    df_bw = pd.DataFrame(bw_rows)
    fig_bw = px.bar(
        df_bw,
        y="Dạng dữ liệu",
        x="Dung lượng (KB)",
        color="Nhóm",
        orientation="h",
        text=df_bw["Dung lượng (KB)"].map(lambda v: f"{v:,.1f} KB"),
        color_discrete_map={"Dữ liệu gốc": MUTED_COLOR, "Embedding Cloud": PRIMARY_COLOR, "Gói TFLite": TEAL_COLOR},
    )
    fig_bw.update_traces(textposition="outside", cliponaxis=False)
    fig_bw.update_yaxes(autorange="reversed", title_text="", tickfont=dict(size=11))
    fig_bw.update_xaxes(type="log", title_text="Dung lượng (KB · thang log)", range=[1, 5.45])
    figs["bandwidth"] = style_plotly(fig_bw, height=445, margin_l=88, legend_bottom=True, legend_y=-0.18, margin_b=84)

    # 3. Cloud Training Curves (LightGCN vs GraphSAGE)
    if th.get("lightgcn") and th.get("graphsage"):
        lg, sg = th["lightgcn"], th["graphsage"]
        fig_tr = go.Figure()
        fig_tr.add_trace(go.Scatter(
            x=lg["epoch"], y=lg["val_ndcg10"], mode="lines+markers",
            name=f"LightGCN (Best Ep {lg['best_epoch']}: {lg['best_val_ndcg10']:.4f})",
            line=dict(color=PRIMARY_COLOR, width=2.8),
        ))
        fig_tr.add_trace(go.Scatter(
            x=sg["epoch"], y=sg["val_ndcg10"], mode="lines+markers",
            name=f"GraphSAGE (Best Ep {sg['best_epoch']}: {sg['best_val_ndcg10']:.4f})",
            line=dict(color=AMBER_COLOR, width=2.4, dash="dash"),
        ))
        fig_tr.add_vline(x=lg["best_epoch"], line_dash="dot", line_color=PRIMARY_COLOR)
        fig_tr.update_xaxes(title_text="Epoch huấn luyện")
        fig_tr.update_yaxes(title_text="Validation NDCG@10")
        figs["train_curve"] = style_plotly(fig_tr, height=340, legend_bottom=True)

    # 4. Optimizer & Grid Search Study
    if tuning.get("optimizer_study"):
        fig_opt = go.Figure()
        palette = [PRIMARY_COLOR, TEAL_COLOR, BLUE_COLOR, CORAL_COLOR]
        for idx_o, item in enumerate(tuning["optimizer_study"]):
            fig_opt.add_trace(go.Scatter(
                x=item["epoch"],
                y=item["val_ndcg10"],
                mode="lines+markers",
                name=f"{item['name']} ({item['best_val_ndcg10']:.4f})",
                line=dict(color=palette[idx_o % len(palette)], width=2.3),
            ))
        fig_opt.update_xaxes(title_text="Epoch (30 epochs)")
        fig_opt.update_yaxes(title_text="Validation NDCG@10")
        figs["opt_study"] = style_plotly(fig_opt, height=340, legend_bottom=True)

    if tuning.get("grid_study"):
        df_gr = pd.DataFrame([
            {
                "Cấu hình": g["name"],
                "Val NDCG@10": g["best_val_ndcg10"],
                "INT8 (KB)": g["item_emb_int8_kb"],
                "Thời gian (s)": g["train_sec"],
            }
            for g in tuning["grid_study"]
        ])
        fig_gr = px.scatter(
            df_gr,
            x="INT8 (KB)",
            y="Val NDCG@10",
            text="Cấu hình",
            size="Thời gian (s)",
            color="Val NDCG@10",
            color_continuous_scale=["#93C5FD", PRIMARY_COLOR],
            hover_data={"Thời gian (s)": ":.2f"},
        )
        fig_gr.update_traces(textposition="top center")
        fig_gr.update_coloraxes(showscale=False)
        fig_gr.update_yaxes(range=[df_gr["Val NDCG@10"].min() - 0.012, df_gr["Val NDCG@10"].max() + 0.015])
        fig_gr.update_xaxes(range=[180, df_gr["INT8 (KB)"].max() + 180])
        figs["grid_study"] = style_plotly(fig_gr, height=340)

    # 5. Gamma_u Segment Adaptation
    if seg.get("high_drift") and seg.get("stable"):
        hd, sb = seg["high_drift"], seg["stable"]
        df_seg = pd.DataFrame([
            {"Phân khúc": f"Biến động mạnh<br>({fmt_vn(hd['pct'], 1)}% · γ={fmt_vn(hd['gamma_mean'], 4)})", "Mô hình": "Device-Only", "NDCG@10": hd["dev_n10"]},
            {"Phân khúc": f"Biến động mạnh<br>({fmt_vn(hd['pct'], 1)}% · γ={fmt_vn(hd['gamma_mean'], 4)})", "Mô hình": "Cloud-Only LightGCN", "NDCG@10": hd["cloud_n10"]},
            {"Phân khúc": f"Biến động mạnh<br>({fmt_vn(hd['pct'], 1)}% · γ={fmt_vn(hd['gamma_mean'], 4)})", "Mô hình": "Device–Cloud 1-hop INT8", "NDCG@10": hd["dc_primary_n10"]},
            {"Phân khúc": f"Gu ổn định<br>({fmt_vn(sb['pct'], 1)}% · γ={fmt_vn(sb['gamma_mean'], 4)})", "Mô hình": "Device-Only", "NDCG@10": sb["dev_n10"]},
            {"Phân khúc": f"Gu ổn định<br>({fmt_vn(sb['pct'], 1)}% · γ={fmt_vn(sb['gamma_mean'], 4)})", "Mô hình": "Cloud-Only LightGCN", "NDCG@10": sb["cloud_n10"]},
            {"Phân khúc": f"Gu ổn định<br>({fmt_vn(sb['pct'], 1)}% · γ={fmt_vn(sb['gamma_mean'], 4)})", "Mô hình": "Device–Cloud 1-hop INT8", "NDCG@10": sb["dc_primary_n10"]},
        ])
        fig_seg = px.bar(
            df_seg,
            x="Phân khúc",
            y="NDCG@10",
            color="Mô hình",
            barmode="group",
            text=df_seg["NDCG@10"].map(lambda v: f"{v:.4f}"),
            color_discrete_map={
                "Device-Only": MUTED_COLOR,
                "Cloud-Only LightGCN": AMBER_COLOR,
                "Device–Cloud 1-hop INT8": TEAL_COLOR,
            },
        )
        fig_seg.update_traces(textposition="outside", cliponaxis=False)
        fig_seg.update_yaxes(range=[0, float(df_seg["NDCG@10"].max()) * 1.18])
        figs["gamma_seg"] = style_plotly(fig_seg, height=355, legend_bottom=False, margin_b=56)

    return figs


def render_step_device() -> None:
    cs = BUNDLE["cs"]
    sz = BUNDLE["sz"]
    ablation = BUNDLE["ablation"]
    default_cs_uid = int(cs.get("user_index", 232))

    scope_options = [
        "Kiểm chứng Tập Test (100 ứng viên 1-vs-99)",
        f"Khám phá Toàn Gian hàng ({fmt_vn(len(ID2ITEM), 0)} sản phẩm)",
    ]

    if "active_uid" not in st.session_state:
        _set_active_user(default_cs_uid, manual=False)
    st.session_state.setdefault("opt_use_2hop", False)
    st.session_state.setdefault("opt_sna_penalty", False)
    st.session_state.setdefault("opt_rec_scope", scope_options[0])

    # Khoi phuc cac khoa widget neu bi Streamlit don khi chuyen sang Buoc 2/3 roi quay lai
    if "recent_multiselect" not in st.session_state:
        st.session_state["recent_multiselect"] = list(st.session_state["recent_clicked"])
    if "manual_uid_num" not in st.session_state:
        st.session_state["manual_uid_num"] = int(st.session_state["active_uid"])
    if "chk_use_2hop" not in st.session_state:
        st.session_state["chk_use_2hop"] = bool(st.session_state["opt_use_2hop"])
    if "chk_sna_penalty" not in st.session_state:
        st.session_state["chk_sna_penalty"] = bool(st.session_state["opt_sna_penalty"])
    if "rec_scope_mode" not in st.session_state or st.session_state["rec_scope_mode"] not in scope_options:
        saved_scope = st.session_state["opt_rec_scope"]
        st.session_state["rec_scope_mode"] = saved_scope if saved_scope in scope_options else scope_options[0]

    p_col1, p_col2 = st.columns([1.35, 0.95], gap="large")
    with p_col1:
        st.markdown("**Hồ sơ trải nghiệm nhanh (1-click):**")
        b1, b2, b3 = st.columns(3, gap="small")
        cur_uid = int(st.session_state["active_uid"])
        b1.button(
            f"#{default_cs_uid} · Đổi gu đột ngột",
            key="preset_drift_cs",
            type="primary" if (cur_uid == default_cs_uid and not st.session_state.get("use_manual_uid")) else "secondary",
            on_click=_set_active_user,
            args=(default_cs_uid, False),
            width="stretch",
            help=f"Đổi gu mạnh (cos = {fmt_vn(cs.get('cosine_sim_cloud_vs_recent', 0.0), 4)})",
        )
        b2.button(
            "#3806 · Đổi gu vừa",
            key="preset_rock_3806",
            type="primary" if (cur_uid == 3806 and not st.session_state.get("use_manual_uid")) else "secondary",
            on_click=_set_active_user,
            args=(3806, False),
            width="stretch",
            help="3 album có metadata thật (Prince, Led Zeppelin, Bruno Mars)",
        )
        b3.button(
            "#3746 · Gu ổn định",
            key="preset_stable_3746",
            type="primary" if (cur_uid == 3746 and not st.session_state.get("use_manual_uid")) else "secondary",
            on_click=_set_active_user,
            args=(3746, False),
            width="stretch",
            help="Hành vi ổn định (Baroque / Classical, cos > 0,97)",
        )

    with p_col2:
        rec_mode = st.radio(
            "Phạm vi xếp hạng gợi ý:",
            options=scope_options,
            key="rec_scope_mode",
            on_change=_sync_rec_scope,
            horizontal=True,
        )
    is_full_catalog = rec_mode.startswith("Khám phá Toàn Gian hàng")

    col_l, col_r = st.columns([1.02, 1.18], gap="large")
    with col_l:
        with st.container(border=True):
            st.subheader(":material/smartphone: 1. Thiết bị Biên & Ngữ cảnh Phiên")
            with st.expander(f"Chọn thủ công mã thiết bị bất kỳ (hiện tại: #{cur_uid} · {ID2USER[cur_uid]})"):
                st.number_input(
                    f"Nhập chỉ số thiết bị (0 – {fmt_vn(len(ID2USER) - 1, 0)})",
                    min_value=0,
                    max_value=len(ID2USER) - 1,
                    step=1,
                    key="manual_uid_num",
                    on_change=_on_manual_uid_change,
                )

            uid = int(st.session_state["active_uid"])
            u_cloud_items = BUNDLE["cloud_hist"].get(uid, [])
            max_show = 6
            chips_html = "".join(
                f'<span class="cloud-chip"><b>{ID2ITEM[i]}</b><span class="comm-badge">{comm_tag(i)}</span> · {parse_item_info(i)[2][:30]}</span>'
                for i in u_cloud_items[:max_show]
            )
            extra_n = len(u_cloud_items) - max_show
            hdr_note = f" — đang hiện {max_show}" if extra_n > 0 else ""
            st.markdown(f"**Sở thích dài hạn lưu trên Cloud ({len(u_cloud_items)} SP đã mua trước đó{hdr_note}):**")
            st.html(chips_html or '<span class="cloud-chip">Chưa có lịch sử trên Cloud</span>')
            if extra_n > 0:
                with st.expander(f"Xem thêm {extra_n} SP khác trên Cloud"):
                    df_extra = pd.DataFrame([
                        {
                            "Mã ASIN": ID2ITEM[i],
                            "Cụm": comm_tag(i),
                            "Mô tả": parse_item_info(i)[2][:60],
                        }
                        for i in u_cloud_items[max_show:]
                    ])
                    st.dataframe(df_extra, hide_index=True, width="stretch", height=min(240, 38 + 35 * len(df_extra)))
            st.caption("**C1–C21:** cụm cộng đồng Louvain trên đồ thị Item–Item.")

            st.divider()
            c_opt1, c_opt2 = st.columns(2)
            use_2hop = c_opt1.checkbox(
                "Mở rộng láng giềng 2-hop",
                key="chk_use_2hop",
                on_change=_sync_2hop,
            )
            raw_sna_penalty = c_opt2.checkbox(
                "Phạt bậc Hub SNA",
                disabled=not use_2hop,
                key="chk_sna_penalty",
                on_change=_sync_sna_penalty,
                help="Nhân trọng số 2-hop với √(k_med / k_i) theo kiểm chứng SNA để giảm nhiễu Super-Hub.",
            )
            use_sna_penalty = bool(use_2hop and raw_sna_penalty)
            _ndcg_1h_int8 = float(ablation.loc[ablation["Model"] == "Device-Cloud (1-hop, INT8)", "NDCG@10"].iloc[0])
            st.caption(
                f"Mặc định bật **1-hop INT8** (NDCG@10 = `{fmt_vn(_ndcg_1h_int8, 4)}`). "
                "Khi bật **2-hop**, có thể bật thêm **Phạt bậc Hub SNA** để quan sát thay đổi điểm trên nút Hub."
            )

            default_recent = _default_recent_for(uid)
            cur_clicked = [int(i) for i in st.session_state.get("recent_clicked", default_recent)]
            options_pool = sorted(set(default_recent) | set(cur_clicked) | set(REAL_ALBUM_IDS) | set(POP_TOP_IDS) | {SUPER_HUB_IDX})

            st.multiselect(
                "Sản phẩm vừa xem / mua gần đây ngay trên điện thoại:",
                options=options_pool,
                key="recent_multiselect",
                format_func=format_option_label,
                on_change=_sync_recent_multiselect,
                placeholder="Chọn hoặc dùng nút giả lập bên dưới",
            )

            sim1, sim2, sim3 = st.columns(3, gap="small")
            contrast_iid = _find_contrasting_album(uid, set(cur_clicked) | set(u_cloud_items))
            sim1.button(
                "+ Thêm Album khác gu",
                key="btn_sim_contrast",
                on_click=_append_sim_item,
                args=(contrast_iid,),
                width="stretch",
                help=f"Thêm {ID2ITEM[contrast_iid]} (tương đồng thấp với Cloud) để thử kích hoạt cổng γ_u.",
            )
            sim2.button(
                f"+ Thêm Hub {ID2ITEM[SUPER_HUB_IDX]}",
                key="btn_sim_hub",
                on_click=_append_sim_item,
                args=(SUPER_HUB_IDX,),
                width="stretch",
                help=f"Thêm Super-Hub bậc {int(DEG_II[SUPER_HUB_IDX])} để quan sát hiệu ứng khi mở rộng 2-hop.",
            )
            sim3.button(
                "↺ Khôi phục gốc",
                key="btn_sim_reset",
                on_click=_set_active_user,
                args=(uid, bool(st.session_state.get("use_manual_uid", False))),
                width="stretch",
            )

            active_model_name = "device_2hop_int8.tflite" if use_2hop else "device_1hop_int8.tflite"
            interp = BUNDLE["interp_2h"] if use_2hop else BUNDLE["interp_1h"]
            tfl_kb = os.path.getsize(MODELS_DIR / active_model_name) / 1024.0
            st.caption(
                f"Thiết bị `{ID2USER[uid]}` · `{active_model_name}` (`{fmt_vn(tfl_kb, 2)} KB`) · "
                f"Embedding INT8 đệm RAM `{fmt_vn(sz['item_emb_int8_kb'], 2)} KB` (giảm `{fmt_vn(sz['saving_int8_pct'], 2)}%`)."
            )

    # Xay dung Local Subgraph dong (Time-Aware: rank_age + real log1p(dt_days) tu unixReviewTime khi khop lich su Test)
    clicked = [int(i) for i in st.session_state.get("recent_clicked", [])]
    dev_cfg = (BUNDLE.get("dev_hist") or {}).get("2hop" if use_2hop else "1hop", {}).get("chosen_config", {})
    alpha_r = float(dev_cfg.get("alpha_rank", 0.25))
    alpha_t = float(dev_cfg.get("alpha_time", 0.25))

    # Map item -> real dt_days for unmodified test items of this user (synthetic live clicks default to dt=0)
    orig_dt_map: dict[int, float] = {}
    if DATA.get("test_h1_dt") is not None:
        for i_orig, dt_orig in zip(DATA["test_h1_ids"][uid], DATA["test_h1_dt"][uid]):
            if int(i_orig) >= 0:
                orig_dt_map[int(i_orig)] = max(0.0, float(dt_orig))

    max_len = 12 if use_2hop else 5
    h_ids = np.full(max_len, -1, dtype=np.int32)
    h_w = np.zeros(max_len, dtype=np.float32)
    seen: set[int] = set()
    ptr = 0
    recent_5 = clicked[-5:]
    n_r = len(recent_5)
    hop1_items: list[tuple[int, float]] = []
    for idx_r, iid in enumerate(recent_5):
        age = (n_r - 1) - idx_r
        dt_d = orig_dt_map.get(iid, 0.0) if recent_5 == _default_recent_for(uid)[-5:] else 0.0
        w1 = float(np.exp(-alpha_r * age - alpha_t * math.log1p(dt_d)))
        h_ids[ptr] = iid
        h_w[ptr] = w1
        seen.add(iid)
        hop1_items.append((iid, w1))
        ptr += 1

    hop2_edges: list[tuple[int, int, float]] = []
    if use_2hop and hop1_items:
        for idx_p in range(ptr - 1, -1, -1):
            iid, wp = int(h_ids[idx_p]), float(h_w[idx_p])
            for nbr in ITEM_NEIGHBORS[iid]:
                if nbr != -1 and int(nbr) not in seen and ptr < max_len:
                    nbr_i = int(nbr)
                    w2 = 0.55 * wp
                    if use_sna_penalty:
                        d_val = max(float(DEG_II[nbr_i]), 1.0)
                        w2 *= min(1.0, float(math.sqrt(MED_DEG_II / d_val)))
                    h_ids[ptr] = nbr_i
                    h_w[ptr] = w2
                    seen.add(nbr_i)
                    hop2_edges.append((iid, nbr_i, w2))
                    ptr += 1

    i_emb = BUNDLE["i_emb"]
    u_emb = BUNDLE["u_emb"]
    pad_row = np.zeros((1, i_emb.shape[1]), dtype=np.float32)
    padded = np.vstack([i_emb, pad_row])
    safe_ids = np.where(h_ids < 0, i_emb.shape[0], h_ids)
    local_embs = padded[safe_ids][None, :, :]

    if is_full_catalog:
        excluded = set(u_cloud_items) | set(clicked)
        cands = np.array([i for i in range(len(ID2ITEM)) if i not in excluded], dtype=np.int32)
    else:
        cands = DATA["test_cands"][uid].astype(np.int32)

    cloud_scores = np.sum(u_emb[uid : uid + 1] * BUNDLE["i_emb_fp32"][cands], axis=-1)
    cloud_q_dots = np.sum(u_emb[uid : uid + 1] * i_emb[cands], axis=-1)

    has_local = bool(hop1_items)
    if has_local:
        dc_scores, gamma_val, lat_ms = run_tflite_for_candidates(interp, uid, local_embs, h_w, cands)
        rec_mean = np.mean(BUNDLE["i_emb_fp32"][recent_5[-2:]], axis=0)
        cos_drift = float(
            np.dot(u_emb[uid], rec_mean)
            / ((np.linalg.norm(u_emb[uid]) * np.linalg.norm(rec_mean)) + 1e-8)
        )
    else:
        # Phien rong: bo qua TFLite de khong kich hoat bias b_proj thanh gamma_u ao
        dc_scores = cloud_scores.copy()
        gamma_val = 0.0
        lat_ms = 0.0
        cos_drift = 1.0

    gt_iid = int(DATA["test_cands"][uid][0])
    rank_cloud = int(np.sum(cloud_scores > cloud_scores[0]) + 1) if not is_full_catalog else None
    rank_dc = int(np.sum(dc_scores > dc_scores[0]) + 1) if not is_full_catalog else None

    with col_r:
        st.subheader(":material/bolt: 2. Kết quả Suy luận & Đồ thị con Tại máy")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Cổng γ_u",
            fmt_vn(gamma_val, 4),
            f"cos = {fmt_vn(cos_drift, 3)}" if has_local else "Phiên trống",
            border=True,
        )
        m2.metric(
            "Độ trễ TFLite",
            f"{fmt_vn(lat_ms, 2)} ms" if has_local else "0,00 ms",
            ("2-hop INT8" if use_2hop else "1-hop INT8") if has_local else "Giữ Cloud",
            border=True,
        )
        if is_full_catalog:
            m3.metric("SP đã quét", fmt_vn(len(cands), 0), "Toàn gian hàng", border=True)
            overlap_top5 = len(
                set(cands[np.argsort(-cloud_scores)[:5]].tolist())
                & set(cands[np.argsort(-dc_scores)[:5]].tolist())
            )
            m4.metric("Mới ở Top-5", f"{5 - overlap_top5}/5", "So với Cloud", border=True)
        else:
            m3.metric("Hạng Cloud", f"#{rank_cloud}/100", "Chỉ lịch sử cũ", border=True)
            m4.metric("Device–Cloud", f"#{rank_dc}/100", delta=f"{rank_cloud - rank_dc:+d} bậc", border=True)

        level, msg = describe_gamma_behavior(gamma_val, has_local=has_local)
        getattr(st, level)(msg)

        if not is_full_catalog:
            gt_asin, gt_fmt, gt_desc = parse_item_info(gt_iid)
            st.success(f"**Sản phẩm khách thực sự mua tiếp theo (Ground Truth):** `{gt_asin}` · **`{comm_tag(gt_iid)}`** ({gt_fmt}) — {gt_desc}")

        if hop1_items:
            st.plotly_chart(
                build_local_subgraph_figure(uid, hop1_items, hop2_edges),
                width="stretch",
                config=PLOTLY_CONFIG,
            )
            st.caption(
                f"Đồ thị con trên thiết bị ({ptr} nút: Đỏ = Thiết bị, Xanh ngọc = 1-hop, Xanh dương = 2-hop, Vàng = Hub k≥{int(HUB_THR_DEG)}). "
                "Rê chuột vào nút để xem ASIN, tên sản phẩm, trọng số và bậc SNA."
            )
        else:
            st.info("Phiên thiết bị đang trống — hãy chọn sản phẩm hoặc bấm nút **Khôi phục gốc** ở cột trái.")

    st.divider()
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("#### Top-5 Gợi ý theo Cloud-Only (Gu dài hạn cũ)")
        rows_c = []
        for r_i, idx_c in enumerate(np.argsort(-cloud_scores)[:5], 1):
            iid = int(cands[idx_c])
            asin, fmt, desc = parse_item_info(iid)
            is_gt = not is_full_catalog and iid == gt_iid
            rows_c.append({
                "Hạng": f"#{r_i}",
                "Mã ASIN": f"{asin} [Đích]" if is_gt else asin,
                "Cụm": comm_tag(iid),
                "Định dạng": fmt,
                "Tên sản phẩm / Tóm tắt review": desc[:42],
                "Điểm": round(float(cloud_scores[idx_c]), 3),
            })
        st.dataframe(pd.DataFrame(rows_c), hide_index=True, width="stretch")

    with c2:
        st.markdown("#### Top-5 Gợi ý Device–Cloud (Giải thích đóng góp từng nhánh)")
        top5_dc_idx = np.argsort(-dc_scores)[:5]
        s_min = float(np.min(dc_scores))
        s_max = float(np.max(dc_scores))
        denom = (s_max - s_min) if (s_max - s_min) > 1e-6 else 1.0

        for r_i, idx_c in enumerate(top5_dc_idx, 1):
            iid = int(cands[idx_c])
            asin, fmt, desc = parse_item_info(iid)
            sc_tot = float(dc_scores[idx_c])
            if has_local:
                cloud_part = (1.0 - gamma_val) * float(cloud_q_dots[idx_c])
                local_part = sc_tot - cloud_part
            else:
                cloud_part = sc_tot
                local_part = 0.0
            is_gt = not is_full_catalog and iid == gt_iid

            with st.container(border=True):
                h_col, b_col = st.columns([0.62, 0.38], vertical_alignment="center")
                h_col.markdown(f"**#{r_i}. `{asin}` · `{comm_tag(iid)}` ({fmt})**")
                with b_col:
                    if is_gt:
                        st.badge("Đích thực tế", icon=":material/check_circle:", color="green")
                    elif not has_local:
                        st.badge("Giữ gốc Cloud", icon=":material/cloud_done:", color="gray")
                    elif local_part > abs(cloud_part):
                        st.badge("Kéo bởi Thiết bị", icon=":material/smartphone:", color="blue")
                    else:
                        st.badge("Đồng thuận Cloud+Biên", icon=":material/hub:", color="gray")
                st.caption(desc[:95])
                st.progress(
                    min(1.0, max(0.0, (sc_tot - s_min) / denom)),
                    text=f"Điểm tổng hợp: {sc_tot:.3f} (Cloud: {cloud_part:+.3f} · Thiết bị: {local_part:+.3f})",
                )
                if recent_5:
                    sims_1h = BUNDLE["i_emb_norm"][recent_5] @ BUNDLE["i_emb_norm"][iid]
                    best_k = int(np.argmax(sims_1h))
                    best_1h = recent_5[best_k]
                    b_asin, _, b_desc = parse_item_info(best_1h)
                    st.caption(
                        f"Gần nhất với phiên tại máy: `{b_asin}` · **`{comm_tag(best_1h)}`** ({b_desc[:32]}) · cos = `{fmt_vn(float(sims_1h[best_k]), 3)}`"
                    )


def render_step_sna() -> None:
    sna = BUNDLE["sna"]
    meta = BUNDLE["meta"]
    sna_ab = BUNDLE["sna_ablation"]
    bg = sna["bipartite_graph"]
    ig = sna["item_item_graph"]
    raw_s = meta["raw_stats"]
    st.caption(
        f"**Bộ dữ liệu:** Amazon Digital Music 5-core (UCSD 2018) · "
        f"Nguồn: [nijianmo.github.io/amazon](https://nijianmo.github.io/amazon/index.html) · "
        f"Gốc {fmt_vn(raw_s['total_records'], 0)} bản ghi → sau lọc {fmt_vn(meta['num_users'], 0)} thiết bị, "
        f"{fmt_vn(meta['num_items'], 0)} sản phẩm, {fmt_vn(meta['total_kept_interactions'], 0)} tương tác."
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Nút Global Graph", fmt_vn(bg["num_nodes"], 0), f"{fmt_vn(bg['num_edges'], 0)} cạnh", border=True)
    k2.metric("Phân cụm (Item–Item)", fmt_vn(ig["avg_clustering"], 4), f"Transitivity: {fmt_vn(ig['transitivity'], 4)}", border=True)
    k3.metric("Cộng đồng Louvain", str(ig["num_communities_louvain"]), f"Modularity Q = {fmt_vn(ig['modularity_q'], 4)}", border=True)
    k4.metric("Đường đi ngắn nhất", fmt_vn(ig["est_avg_shortest_path"], 2), f"GCC: {fmt_vn(ig['gcc_ratio_pct'], 1)}%", border=True)

    sna_figs = get_sna_charts()
    r1_l, r1_r = st.columns(2, gap="large")
    with r1_l:
        st.markdown("**1. Phân phối bậc Power-Law (Log-Log) trên Global Graph**")
        st.plotly_chart(sna_figs["power_law"], width="stretch", config=PLOTLY_CONFIG)
        csn_u_s = bg.get("power_law_csn_user")
        csn_i_s = bg.get("power_law_csn_item")
        if csn_u_s and csn_i_s:
            st.caption(
                f"CSN MLE + KS: User (α = {fmt_vn(csn_u_s['alpha'], 2)}, x_min = {csn_u_s['xmin']}, D = {fmt_vn(csn_u_s['ks_d'], 3)}, p = {fmt_vn(csn_u_s['p_value_gof'], 2)}) · "
                f"Item (α = {fmt_vn(csn_i_s['alpha'], 2)}, x_min = {csn_i_s['xmin']}, D = {fmt_vn(csn_i_s['ks_d'], 3)}, p = {fmt_vn(csn_i_s['p_value_gof'], 2)} — bác bỏ PL thuần)."
            )
        else:
            st.caption(
                f"Cả nhánh User (α = {fmt_vn(bg['power_law_user_alpha'], 3)}) và Item (α = {fmt_vn(bg['power_law_item_alpha'], 3)}) đều có phân phối đuôi dài."
            )
    with r1_r:
        if "years" in sna_figs:
            st.markdown("**2. Phân bố tương tác thực tế theo năm (1998–2018)**")
            st.plotly_chart(sna_figs["years"], width="stretch", config=PLOTLY_CONFIG)
            raw_s = meta["raw_stats"]
            st.caption(
                f"Tổng bản ghi gốc: {fmt_vn(raw_s['total_records'], 0)} đánh giá ({fmt_vn(raw_s['raw_uncompressed_mb'], 2)} MB) → "
                f"lọc còn {fmt_vn(meta['total_kept_interactions'], 0)} tương tác."
            )

    r2_l, r2_r = st.columns(2, gap="large")
    with r2_l:
        if "key_players" in sna_figs:
            st.markdown("**3. Top-6 Key Players (Degree / Betweenness / PageRank)**")
            st.plotly_chart(sna_figs["key_players"], width="stretch", config=PLOTLY_CONFIG)
    with r2_r:
        if "louvain" in sna_figs:
            st.markdown(f"**4. 12 cộng đồng Louvain lớn nhất (Q = {fmt_vn(ig['modularity_q'], 4)})**")
            st.plotly_chart(sna_figs["louvain"], width="stretch", config=PLOTLY_CONFIG)

    st.markdown("#### Bảng Top-8 Nút Trung tâm (đủ 5 độ đo Centrality trên đồ thị Item–Item)")
    kp_rows = []
    for rank_i, row in enumerate(sna["key_players_top8"], 1):
        idx_item = int(row["item_idx"])
        asin, fmt, desc = parse_item_info(idx_item)
        kp_rows.append({
            "Hạng": f"#{rank_i}",
            "Mã ASIN": asin,
            "Định dạng": fmt,
            "Sản phẩm / Review": desc[:40],
            "Bậc": int(row["degree"]),
            "Degree": round(float(row["degree_centrality"]), 4),
            "Betweenness": round(float(row["betweenness_centrality"]), 4),
            "Closeness": round(float(row["closeness_centrality"]), 4),
            "Eigenvector": round(float(row["eigenvector_centrality"]), 4),
            "PageRank": round(float(row["pagerank"]), 5),
        })
    st.dataframe(pd.DataFrame(kp_rows), hide_index=True, width="stretch")

    if "sna_2hop" in sna_figs and sna_ab:
        st.markdown("#### 5. Kiểm chứng cấu trúc SNA: Vì sao 2-hop nhiễu vì Hub & cách khắc phục")
        c_sa_l, c_sa_r = st.columns([1.45, 0.95], gap="large")
        with c_sa_l:
            st.plotly_chart(sna_figs["sna_2hop"], width="stretch", config=PLOTLY_CONFIG)
        with c_sa_r:
            with st.container(border=True):
                st.markdown("**Phát hiện từ cấu trúc đồ thị:**")
                st.write(
                    f"- **{fmt_vn(sna_ab['users_hitting_hub_pct'], 2)}%** (`{fmt_vn(sna_ab['users_hitting_hub_in_2hop'], 0)}/{fmt_vn(len(ID2USER), 0)}`) "
                    f"người dùng chạm nút Hub (`bậc ≥ {int(sna_ab['hub_degree_threshold_p90'])}`) khi mở rộng 2-hop."
                )
                non_h = sna_ab["non_hub_users"]
                st.write(
                    f"- Trên **{non_h['count']} người dùng không chạm Hub** ({fmt_vn(100.0 - sna_ab['users_hitting_hub_pct'], 2)}%), "
                    f"`2-hop` đạt Recall@5 = **{fmt_vn(non_h['dc_2hop_int8_standard']['Recall@5'], 4)}** vs `1-hop` (**{fmt_vn(non_h['dc_1hop_int8']['Recall@5'], 4)}**), "
                    f"còn chênh lệch NDCG@10 (**{fmt_vn(non_h['dc_2hop_int8_standard']['NDCG@10'], 4)}** vs **{fmt_vn(non_h['dc_1hop_int8']['NDCG@10'], 4)}**) **chưa có ý nghĩa thống kê** (p = 0,2586 / 0,4065)."
                )
                ov = sna_ab["overall"]
                st.write(
                    f"- Phạt bậc nghịch đảo SNA `min(1, √(k_med / k_i))` khôi phục `Recall@10` của 2-hop từ "
                    f"**{fmt_vn(ov['dc_2hop_int8_standard']['Recall@10'], 4)} → {fmt_vn(ov['dc_2hop_int8_sna_deg_penalty']['Recall@10'], 4)}** "
                    f"và `NDCG@10` từ **{fmt_vn(ov['dc_2hop_int8_standard']['NDCG@10'], 4)} → {fmt_vn(ov['dc_2hop_int8_sna_deg_penalty']['NDCG@10'], 4)}** (p_W = 0,0041)."
                )

    with st.expander("Xem các biểu đồ SNA 300 DPI trích xuất trực tiếp cho Báo cáo & Slide"):
        f1, f2 = st.columns(2, gap="medium")
        if (FIG_DIR / "fig_sna_degree_time.png").exists():
            f1.image(str(FIG_DIR / "fig_sna_degree_time.png"), caption="Hình SNA-1: Power-Law Log-Log & tương tác theo năm")
        if (FIG_DIR / "fig_sna_centrality_community.png").exists():
            f2.image(str(FIG_DIR / "fig_sna_centrality_community.png"), caption="Hình SNA-2: Centrality Top-6 & Louvain")
        if (FIG_DIR / "fig_sna_real_graph.png").exists():
            st.image(str(FIG_DIR / "fig_sna_real_graph.png"), caption="Hình SNA-3: Đồ thị hai phía User–Item & Ego-Network quanh Super-Hub")


def render_step_eval() -> None:
    ablation = BUNDLE["ablation"]
    sz = BUNDLE["sz"]
    meta = BUNDLE["meta"]
    seg = BUNDLE["seg_gamma"]
    sna = BUNDLE["sna"]
    th = BUNDLE["train_hist"]
    tuning = BUNDLE["tuning"]
    eval_figs = get_eval_charts()

    row_lgcn = ablation.loc[ablation["Model"] == "Cloud-Only (PyG LightGCN)"].iloc[0]
    row_1h8 = ablation.loc[ablation["Model"] == "Device-Cloud (1-hop, INT8)"].iloc[0]
    gain_n10 = 100.0 * (float(row_1h8["NDCG@10"]) - float(row_lgcn["NDCG@10"])) / float(row_lgcn["NDCG@10"])
    gain_r10 = 100.0 * (float(row_1h8["Recall@10"]) - float(row_lgcn["Recall@10"])) / float(row_lgcn["Recall@10"])

    m_a, m_b, m_c, m_d = st.columns(4)
    m_a.metric(
        "NDCG@10 (1-hop)",
        fmt_vn(float(row_1h8["NDCG@10"]), 4),
        f"Recall@10: {fmt_vn(float(row_1h8['Recall@10']), 4)}",
        border=True,
    )
    m_b.metric(
        "Vượt LightGCN",
        f"+{fmt_vn(gain_n10, 2)}%",
        f"+{fmt_vn(gain_r10, 2)}% R@10",
        border=True,
    )
    m_c.metric(
        "Emb INT8 (Cloud)",
        f"{fmt_vn(float(sz['item_emb_int8_kb']), 2)} KB",
        f"Giảm {fmt_vn(float(sz['saving_int8_pct']), 2)}%",
        border=True,
    )
    m_d.metric(
        "Gói TFLite INT8",
        f"{fmt_vn(float(row_1h8['Size_KB']), 2)} KB",
        f"~{fmt_vn(float(row_1h8['Latency_ms']), 4)} ms",
        border=True,
    )

    st.subheader("Kiến trúc tổng thể & Luồng xử lý dữ liệu")
    ig_s = sna["item_item_graph"]
    bg_s = sna["bipartite_graph"]
    arch_cards = [
        ("1 · Dữ liệu Amazon", f"{fmt_vn(meta['num_users'], 0)} thiết bị · {fmt_vn(meta['num_items'], 0)} SP · lọc Warm-Item {meta['warm_filter_rounds']} vòng."),
        ("2 · Phân tích SNA", f"Global Graph ({fmt_vn(bg_s['gcc_ratio_pct'], 0)}% GCC), Power-Law, 5 Centralities & {ig_s['num_communities_louvain']} cộng đồng Louvain."),
        ("3 · Cloud PyG", f"Huấn luyện LightGCN (3 lớp LGConv) vs GraphSAGE, nén INT8 còn {fmt_vn(float(sz['item_emb_int8_kb']), 2)} KB."),
        ("4 · Device TFLite", f"Time-Aware Attention 1-hop/2-hop + cổng thích nghi γ_u ({fmt_vn(float(row_1h8['Size_KB']), 2)} KB INT8)."),
        ("5 · Kiểm chứng Test", f"{fmt_vn(meta['num_test_queries'], 0)} truy vấn 1-vs-99 trên tf.lite.Interpreter thực tế (seed = 42)."),
    ]
    for col, (t_head, t_desc) in zip(st.columns(5), arch_cards):
        with col.container(border=True, height="stretch"):
            st.markdown(f"**{t_head}**")
            st.caption(t_desc)

    c_top_l, c_top_r = st.columns([1.22, 1.0], gap="large")
    with c_top_l:
        st.markdown(f"**1. Đối chứng {len(ablation)} cấu hình thực nghiệm (Recall@10 & NDCG@10)**")
        st.plotly_chart(eval_figs["ablation"], width="stretch", config=PLOTLY_CONFIG)
    with c_top_r:
        st.markdown("**2. Hiệu quả nén băng thông & Lượng tử hóa TFLite**")
        st.plotly_chart(eval_figs["bandwidth"], width="stretch", config=PLOTLY_CONFIG)

    tab_tr, tab_opt, tab_grid, tab_seg = st.tabs([
        "Đường cong Huấn luyện Cloud",
        "Khảo sát Optimizer",
        "Grid Search (L, d) vs INT8",
        "Phân khúc cổng γ_u (High-Drift vs Stable)",
    ])
    with tab_tr:
        if "train_curve" in eval_figs and th.get("lightgcn") and th.get("graphsage"):
            lg_h, sg_h = th["lightgcn"], th["graphsage"]
            rel_gain = 100.0 * (lg_h["best_val_ndcg10"] - sg_h["best_val_ndcg10"]) / sg_h["best_val_ndcg10"]
            st.plotly_chart(eval_figs["train_curve"], width="stretch", config=PLOTLY_CONFIG)
            st.caption(
                f"LightGCN đạt đỉnh Validation NDCG@10 = {fmt_vn(lg_h['best_val_ndcg10'], 4)} tại Epoch {lg_h['best_epoch']}, "
                f"vượt GraphSAGE ({fmt_vn(sg_h['best_val_ndcg10'], 4)} tại Epoch {sg_h['best_epoch']}) tới +{fmt_vn(rel_gain, 2)}%."
            )
    with tab_opt:
        if "opt_study" in eval_figs and tuning.get("optimizer_study"):
            opts = tuning["optimizer_study"]
            best_opt = max(opts, key=lambda x: x["best_val_ndcg10"])
            sgd_opt = min(opts, key=lambda x: x["best_val_ndcg10"])
            st.plotly_chart(eval_figs["opt_study"], width="stretch", config=PLOTLY_CONFIG)
            st.caption(
                f"{best_opt['name']} hội tụ đạt {fmt_vn(best_opt['best_val_ndcg10'], 4)}; "
                f"trong khi {sgd_opt['name']} chỉ đạt {fmt_vn(sgd_opt['best_val_ndcg10'], 4)} trong {tuning['epochs']} epoch."
            )
    with tab_grid:
        if "grid_study" in eval_figs and tuning.get("grid_study"):
            grids = tuning["grid_study"]
            std_g = next((g for g in grids if g["layers"] == 3 and g["emb_dim"] == 64), grids[0])
            l4_g = next((g for g in grids if g["layers"] == 4 and g["emb_dim"] == 64), None)
            big_g = max(grids, key=lambda x: x["item_emb_int8_kb"])
            l4_note = (
                f" Lưu ý trung thực: (L=4, d=64) đạt Val NDCG@10 cao hơn ({fmt_vn(l4_g['best_val_ndcg10'], 4)}) cùng kích thước INT8 {fmt_vn(l4_g['item_emb_int8_kb'], 2)} KB, "
                "nhưng (L=3, d=64) được chọn làm chuẩn LightGCN-3 [8] để giảm chi phí lan truyền trên đồ thị thưa."
                if l4_g else ""
            )
            st.plotly_chart(eval_figs["grid_study"], width="stretch", config=PLOTLY_CONFIG)
            st.caption(
                f"Cấu hình (L={std_g['layers']}, d={std_g['emb_dim']}) đạt {fmt_vn(std_g['best_val_ndcg10'], 4)} ở {fmt_vn(std_g['item_emb_int8_kb'], 2)} KB INT8 "
                f"(so với {fmt_vn(big_g['item_emb_int8_kb'], 2)} KB của d={big_g['emb_dim']}).{l4_note}"
            )
    with tab_seg:
        if "gamma_seg" in eval_figs and seg:
            st.plotly_chart(eval_figs["gamma_seg"], width="stretch", config=PLOTLY_CONFIG)
            hd, sb = seg["high_drift"], seg["stable"]
            hd_gain = 100.0 * (hd["dc_primary_n10"] - hd["cloud_n10"]) / hd["cloud_n10"]
            sb_gain = 100.0 * (sb["dc_primary_n10"] - sb["cloud_n10"]) / sb["cloud_n10"]
            st.caption(
                f"Nhóm Biến động mạnh ({fmt_vn(hd['pct'], 1)}% = {fmt_vn(hd['count'], 0)} users, cos ≤ {fmt_vn(seg['cosine_threshold_35pct'], 4)}): "
                f"γ_u tăng lên {fmt_vn(hd['gamma_mean'], 4)}, nâng NDCG@10 +{fmt_vn(hd_gain, 2)}% ({fmt_vn(hd['cloud_n10'], 4)} → {fmt_vn(hd['dc_primary_n10'], 4)}). "
                f"Nhóm Gu ổn định ({fmt_vn(sb['pct'], 1)}%): γ_u = {fmt_vn(sb['gamma_mean'], 4)} (+{fmt_vn(sb_gain, 2)}%)."
            )

    st.markdown(f"#### Bảng tổng hợp {len(ablation)} cấu hình thực nghiệm ({fmt_vn(meta['num_test_queries'], 0)} truy vấn kiểm thử)")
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

    with st.expander("Xem các hình vẽ & biểu đồ 300 DPI trích xuất cho Báo cáo (t-SNE, Kiến trúc, Lượng tử hóa)"):
        g1, g2 = st.columns(2, gap="medium")
        if (FIG_DIR / "fig_arch_system.png").exists():
            g1.image(str(FIG_DIR / "fig_arch_system.png"), caption="Sơ đồ kiến trúc 2 tầng Device–Cloud")
        if (FIG_DIR / "fig6_tsne_embeddings.png").exists():
            sil_info = (BUNDLE.get("transparency") or {}).get("tsne_silhouette", {})
            sil_note = (
                f" (Silhouette: 64d Cos = {fmt_vn(sil_info['silhouette_64d_cosine'], 4)}, "
                f"2d t-SNE = {fmt_vn(sil_info['silhouette_2d_tsne'], 4)})"
                if sil_info else ""
            )
            g2.image(str(FIG_DIR / "fig6_tsne_embeddings.png"), caption=f"Hình KQ: Trực quan hóa t-SNE không gian nhúng theo cộng đồng Louvain{sil_note}")
        g3, g4 = st.columns(2, gap="medium")
        if (FIG_DIR / "fig3_ablation_metrics.png").exists():
            g3.image(str(FIG_DIR / "fig3_ablation_metrics.png"), caption="Hình KQ-1: So sánh Recall@10 và NDCG@10")
        if (FIG_DIR / "fig4_quantization_tradeoff.png").exists():
            g4.image(str(FIG_DIR / "fig4_quantization_tradeoff.png"), caption="Hình KQ-2: Đánh đổi kích thước nén TFLite FP32 / FP16 / INT8")


def main() -> None:
    st.session_state.setdefault("step_view", VIEW_OPTIONS[0])
    st.session_state.setdefault("show_code_qa", False)

    with st.sidebar:
        st.header(":material/hub: Device–Cloud GNN")
        st.caption("IE233 · Phân tích và Mô hình Mạng xã hội · Amazon Digital Music 5-core")
        view = st.radio("Điều hướng màn hình", VIEW_OPTIONS, key="step_view")
        st.divider()
        st.toggle(
            "Hiển thị mã nguồn đối chiếu",
            key="show_code_qa",
            help="Mặc định ẩn khi trình bày; bật khi cần mở mã nguồn đối chiếu.",
        )
        st.divider()
        st.caption("Nhóm SV thực hiện (CN1.K2024.2)\n\nNguyễn Duy Nhiệm · 24730129\n\nLê Minh Tiến · 24730145\n\nLa Văn Tiến · 24730144")
        st.caption("GVHD: ThS. Hà Lê Hoài Trung")

    cur_idx = VIEW_OPTIONS.index(view) + 1 if view in VIEW_OPTIONS else 1
    meta = BUNDLE["meta"]
    sna = BUNDLE["sna"]
    sz = BUNDLE["sz"]
    ablation = BUNDLE["ablation"]
    row_1h8 = ablation.loc[ablation["Model"] == "Device-Cloud (1-hop, INT8)"].iloc[0]

    ssot_ctx = {
        "emb_int8_kb": fmt_vn(float(sz["item_emb_int8_kb"]), 2),
        "tfl_int8_kb": fmt_vn(float(row_1h8["Size_KB"]), 2),
        "global_nodes": fmt_vn(sna["bipartite_graph"]["num_nodes"], 0),
        "louvain_n": sna["item_item_graph"]["num_communities_louvain"],
        "n_models": len(ablation),
        "num_users": fmt_vn(meta["num_users"], 0),
        "saving_pct": fmt_vn(float(sz["saving_int8_pct"]), 2),
    }

    step_subs = [
        f"{ssot_ctx['global_nodes']} nút · {ssot_ctx['louvain_n']} cộng đồng",
        f"{ssot_ctx['n_models']} cấu hình · −{ssot_ctx['saving_pct']}% băng thông",
        f"{ssot_ctx['num_users']} thiết bị · {ssot_ctx['tfl_int8_kb']} KB INT8",
    ]

    inject_stepper_css(cur_idx, bool(st.session_state.get("show_code_qa", False)))
    st.caption(
        "IE233 – PHÂN TÍCH VÀ MÔ HÌNH MẠNG XÃ HỘI · AMAZON DIGITAL MUSIC 5-CORE · CLOUD: PYTORCH GEOMETRIC · DEVICE: TENSORFLOW LITE"
    )
    render_pipeline_stepper(cur_idx, step_subs)
    hdr_title, hdr_code = st.columns([0.82, 0.18], vertical_alignment="center")
    with hdr_title:
        st.title("Gợi ý Sản phẩm Âm nhạc Mua/Đánh giá Tiếp theo (Device–Cloud GNN)")
    with hdr_code:
        is_code_open = bool(st.session_state.get("show_code_qa", False))
        st.button(
            "Ẩn mã nguồn" if is_code_open else "Xem mã nguồn",
            icon=":material/code_off:" if is_code_open else ":material/code:",
            key="btn_toggle_code_hdr",
            type="secondary",
            on_click=toggle_code_popup,
            width="stretch",
            help="Bật/tắt cửa sổ mã nguồn Python tương ứng bước hiện tại",
        )
    render_step_guide(cur_idx, ssot_ctx)
    render_side_code_drawer(BASE_DIR, cur_idx)

    with st.container(key=f"step_panel_{cur_idx}"):
        if cur_idx == 1:
            render_step_sna()
        elif cur_idx == 2:
            render_step_eval()
        else:
            render_step_device()

    render_step_footer(cur_idx)


if __name__ == "__main__":
    main()
