"""
demo_ui.py
Thanh dieu huong Stepper 3 buoc, bang mau hoc thuat, Plotly styling va cua so ma nguon doi chieu.
"""
from __future__ import annotations

import ast
import html
import re
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import streamlit as st

PRIMARY_COLOR = "#0F5E9C"
TEAL_COLOR = "#0D9488"
BLUE_COLOR = "#2563EB"
AMBER_COLOR = "#D97706"
CORAL_COLOR = "#C44E52"
MUTED_COLOR = "#64748B"
GRID_COLOR = "#E2E8F0"
TEXT_COLOR = "#0F172A"
PLOTLY_CONFIG = {"displayModeBar": False}

STEP_DEFS: list[dict[str, str]] = [
    {
        "view": "1. Phân tích Mạng xã hội (SNA & Cộng đồng)",
        "short": "Mạng xã hội & SNA",
        "tag": "BƯỚC 1 / 3 · PHÂN TÍCH ĐẶC TRƯNG MẠNG XÃ HỘI & TÁC ĐỘNG NÚT HUB",
        "summary": (
            "Khảo sát quy luật Power-Law trên đồ thị User–Item (<code>{global_nodes}</code> nút), 5 độ đo trung tâm "
            "và <code>{louvain_n}</code> cộng đồng Louvain trên đồ thị Item–Item, cùng thí nghiệm phạt bậc Hub SNA cho 2-hop."
        ),
        "io": "Đồ thị Amazon Digital Music 5-core → NetworkX SNA & Louvain → Key Players & Hub 2-hop",
    },
    {
        "view": "2. Đối chứng Mô hình & Nén Băng thông",
        "short": "Đối chứng & Nén",
        "tag": "BƯỚC 2 / 3 · ĐỐI CHỨNG THỰC NGHIỆM, TỐI ƯU HÓA & NÉN BĂNG THÔNG",
        "summary": (
            "Tổng hợp {n_models} cấu hình trên <code>{num_users}</code> truy vấn kiểm thử, đường cong huấn luyện PyG, "
            "Grid Search siêu tham số, phân khúc cổng <code>γ_u</code> (High-Drift vs Stable) và lượng tử hóa INT8."
        ),
        "io": "PyTorch Geometric (Cloud) + TFLite FP32/FP16/INT8 (Device) → Ablation & Tiết kiệm {saving_pct}%",
    },
    {
        "view": "3. Suy luận Trên Thiết bị (TFLite INT8)",
        "short": "Thiết bị Biên (TFLite)",
        "tag": "BƯỚC 3 / 3 · MÔ PHỎNG SUY LUẬN TỨC THỜI TRÊN THIẾT BỊ (TFLITE INT8)",
        "summary": (
            "Đồng bộ bảng embedding nén INT8 từ Cloud (<code>{emb_int8_kb} KB</code>) về điện thoại, xây dựng "
            "đồ thị con cục bộ <code>1-hop / 2-hop</code> và chạy thực tế <code>tf.lite.Interpreter</code> "
            "với cổng thích nghi <code>γ_u</code> để xếp hạng tức thời."
        ),
        "io": "Hồ sơ Cloud + Tương tác vừa xem tại máy → DeviceEncoder INT8 ({tfl_int8_kb} KB) → Top-5 Gợi ý & γ_u",
    },
]

VIEW_OPTIONS = [s["view"] for s in STEP_DEFS]

STEP_CODE_SCENES: dict[int, list[dict[str, Any]]] = {
    1: [
        {
            "id": "power_law",
            "label": "Power-Law CSN",
            "file": "02_sna_analysis.py",
            "func": "fit_power_law_csn",
            "slice_rel": (0, 44),
            "hl_rel": (18, 44),
            "explain": "Ước lượng Power-Law rời rạc chuẩn Clauset–Shalizi–Newman (2009): tìm (x_min, α) cực tiểu hóa KS D kèm bootstrap p-value.",
        },
        {
            "id": "centrality_louvain",
            "label": "Centrality & Louvain",
            "file": "02_sna_analysis.py",
            "lines": (300, 355),
            "hl_abs": (302, 345),
            "explain": "Tính đủ 5 độ đo trung tâm (Degree, PageRank, Eigenvector, Betweenness k=300, Closeness top-15) và cộng đồng Louvain.",
        },
        {
            "id": "sna_penalty",
            "label": "Phạt bậc Hub SNA",
            "file": "05_evaluate_and_plot.py",
            "lines": (795, 822),
            "hl_abs": (805, 820),
            "explain": "Giảm trọng số láng giềng 2-hop có bậc đồ thị cao bằng min(1,0, √(k_med / k_i)) — không khuếch đại nút bậc thấp.",
        },
    ],
    2: [
        {
            "id": "lightgcn_int8",
            "label": "LightGCN (PyG)",
            "file": "03_cloud_pyg_models.py",
            "lines": (27, 44),
            "hl_abs": (36, 43),
            "explain": "Truyền thông điệp 3 lớp LGConv trên đồ thị hai phía Cloud để tạo biểu diễn dài hạn người dùng và sản phẩm.",
        },
        {
            "id": "export_tflite",
            "label": "Nén TFLite INT8",
            "file": "04_device_tflite.py",
            "func": "export_tflite_modes",
            "slice_rel": (0, 25),
            "hl_rel": (11, 24),
            "explain": "Đóng gói DeviceEncoder thành 6 tệp .tflite (1-hop & 2-hop ở 3 mức FP32, FP16, INT8).",
        },
        {
            "id": "drift_segments",
            "label": "Phân khúc γ_u",
            "file": "05_evaluate_and_plot.py",
            "lines": (680, 725),
            "hl_ranges": [(681, 690), (710, 725)],
            "explain": "Đo cosine giữa sở thích dài hạn Cloud và 2 tương tác gần nhất để tách nhóm High-Drift (35%) và Stable (65%).",
        },
        {
            "id": "metrics",
            "label": "Metrics Test",
            "file": "05_evaluate_and_plot.py",
            "func": "compute_metrics",
            "slice_rel": (0, 9),
            "hl_rel": (2, 9),
            "explain": "Tính Recall@K và NDCG@K với giao thức 1-vs-99 (cột 0 là sản phẩm đích thực tế).",
        },
    ],
    3: [
        {
            "id": "device_gate",
            "label": "DeviceEncoder",
            "file": "04_device_tflite.py",
            "func": "__call__",
            "slice_rel": (0, 32),
            "hl_rel": (9, 32),
            "explain": (
                "Cơ chế Time-Aware Attention (kèm Dropout & phạt L2/gate khi huấn luyện) tổng hợp ngữ cảnh cục bộ tại máy, "
                "rồi dùng cổng γ_u cân bằng động giữa biểu diễn dài hạn Cloud và sở thích tức thời trên thiết bị."
            ),
        },
        {
            "id": "tflite_run",
            "label": "Suy luận TFLite",
            "file": "06_demo_streamlit.py",
            "func": "run_tflite_for_candidates",
            "slice_rel": (0, 46),
            "hl_rel": (27, 46),
            "explain": (
                "Chạy suy luận trực tiếp bằng tf.lite.Interpreter theo từng lô 100 ứng viên, "
                "hỗ trợ cả chế độ 1-vs-99 lẫn quét toàn danh mục sản phẩm."
            ),
        },
        {
            "id": "local_subgraph",
            "label": "1-hop / 2-hop",
            "file": "01_prepare_data.py",
            "func": "build_local_subgraphs",
            "slice_rel": (0, 45),
            "hl_rel": (10, 45),
            "explain": (
                "Tạo tập láng giềng 1-hop (tối đa 5 món gần nhất với trọng số kết hợp rank_age và log1p(Δt_days) thực từ unixReviewTime) "
                "và mở rộng 2-hop (tối đa 12 nút với chiết khấu hằng số 0.55)."
            ),
        },
        {
            "id": "warm_split",
            "label": "Warm-Item",
            "file": "01_prepare_data.py",
            "lines": (330, 434),
            "hl_ranges": [(331, 351), (410, 429)],
            "explain": (
                "Lọc điểm bất động Warm-Item (8 vòng hội tụ, sắp xếp tất định khi Δt = 0, mọi SP xuất hiện ≥ 2 lần trên Cloud) "
                "và chia Temporal Split [:-3] Cloud / [-2] Val / [-1] Test."
            ),
        },
    ],
}

_BASE_CSS = """
[data-testid="stMetricValue"] { font-size: 1.45rem !important; line-height: 1.25 !important; }
[data-testid="stMetricLabel"] p { font-size: 0.85rem !important; font-weight: 600 !important; }
[class*="st-key-top_step_"] button {
    padding: 8px 12px !important;
    min-height: 54px !important;
    border-radius: 10px !important;
    line-height: 1.3 !important;
    text-align: left !important;
    justify-content: flex-start !important;
}
[class*="st-key-top_step_"] button p { margin: 0 !important; font-size: 0.86rem !important; }
.step-guide-card {
    background: #F4F8FC;
    border: 1px solid #CFE0F2;
    border-left: 5px solid #0F5E9C;
    border-radius: 10px;
    padding: 11px 16px;
    margin: 4px 0 14px 0;
}
.step-guide-tag { color: #0F5E9C; font-weight: 800; font-size: 0.80rem; letter-spacing: 0.3px; margin-bottom: 4px; }
.step-guide-body { color: #0F172A; font-size: 0.92rem; line-height: 1.48; margin-bottom: 6px; }
.step-guide-meta { display: flex; flex-wrap: wrap; gap: 8px; font-size: 0.80rem; color: #334155; }
.step-guide-pill { background: #FFFFFF; border: 1px solid #D8E2EC; border-radius: 6px; padding: 3px 9px; }
.step-guide-card code { background: #E6F0FA; color: #0B4A7D; padding: 1px 5px; border-radius: 4px; font-size: 0.84em; }
.cloud-chip {
    display: inline-block;
    background: #F1F5F9;
    border: 1px solid #CBD5E1;
    border-radius: 6px;
    padding: 3px 8px;
    margin: 2px 4px 2px 0;
    font-size: 0.80rem;
    color: #1E293B;
}
.cloud-chip b { color: #0F5E9C; }
.comm-badge {
    display: inline-block;
    background: #E6F6F4;
    border: 1px solid #99D5CE;
    color: #0D6E6E;
    border-radius: 4px;
    padding: 0 5px;
    margin-left: 4px;
    font-size: 0.72rem;
    font-weight: 700;
}
@keyframes slideInPopup { from { opacity: 0; } to { opacity: 1; } }
@keyframes fadeTab { from { opacity: 0; } to { opacity: 1; } }
[data-testid="stLayoutWrapper"]:has(> .st-key-floating_code_drawer) {
    position: fixed !important;
    top: 4.0rem !important;
    right: clamp(0.75rem, 1.4vw, 1.5rem) !important;
    width: min(clamp(380px, 32vw, 520px), calc(100vw - 2rem)) !important;
    max-height: calc(100vh - 4.6rem) !important;
    z-index: 999990 !important;
    overflow: visible !important;
}
.st-key-floating_code_drawer {
    animation: slideInPopup 0.12s ease-out;
    background: #181818;
    border: 1px solid #3C3C3C;
    border-radius: 10px;
    padding: 10px 12px 12px 12px;
    box-shadow: 0 24px 64px rgba(0, 0, 0, 0.45), 0 0 0 1px rgba(255, 255, 255, 0.08);
    max-height: calc(100vh - 4.6rem);
    overflow: hidden;
    color: #CCCCCC;
    font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, sans-serif;
}
.st-key-floating_code_drawer > [data-testid="stVerticalBlock"] { gap: 0.35rem !important; }
.vsc-titlebar { display: flex; align-items: center; gap: 10px; padding: 2px 2px 4px 2px; }
.vsc-dots { display: inline-flex; align-items: center; gap: 6px; }
.vsc-dot { width: 11px; height: 11px; border-radius: 50%; display: inline-block; }
.vsc-dot-r { background: #FF5F56; }
.vsc-dot-y { background: #FFBD2E; }
.vsc-dot-g { background: #27C93F; }
.vsc-title-txt { color: #CCCCCC; font-size: 0.80rem; font-weight: 600; }
.st-key-close_code_popup button {
    background: transparent !important; color: #9CA3AF !important; border: 1px solid transparent !important;
    border-radius: 6px !important; min-height: 28px !important; padding: 2px 8px !important; font-size: 0.85rem !important;
}
.st-key-close_code_popup button:hover { background: #E81123 !important; color: #FFFFFF !important; }
.st-key-floating_code_drawer [data-testid="stTabs"] [role="tablist"] {
    display: flex !important;
    flex-wrap: wrap !important;
    gap: 4px !important;
    background: #181818 !important;
    border-bottom: 1px solid #2B2B2B !important;
    padding: 2px 0 0 0 !important;
    margin-bottom: 0 !important;
}
.st-key-floating_code_drawer [data-testid="stTabs"] [role="tab"] {
    background-color: #2D2D2D !important; color: #CBD5E1 !important; border: 1px solid #3C3C3C !important;
    border-bottom: none !important; border-radius: 6px 6px 0 0 !important; padding: 5px 9px !important;
    height: auto !important; cursor: pointer !important;
    transition: background-color 0.14s ease, color 0.14s ease;
}
.st-key-floating_code_drawer [data-testid="stTabs"] [role="tab"]:hover { background-color: #38383C !important; }
.st-key-floating_code_drawer [data-testid="stTabs"] [role="tab"][aria-disabled="true"] { display: none !important; }
.st-key-floating_code_drawer [data-testid="stTabs"] [role="tab"] p {
    margin: 0 !important; color: #CBD5E1 !important; font-size: 0.73rem !important; white-space: nowrap !important;
}
.st-key-floating_code_drawer [data-testid="stTabs"] [role="tab"]:hover p { color: #F8FAFC !important; }
.st-key-floating_code_drawer [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
    background-color: #1E1E1E !important; border-top: 2px solid #007ACC !important;
}
.st-key-floating_code_drawer [data-testid="stTabs"] [role="tab"][aria-selected="true"] p { color: #FFFFFF !important; font-weight: 600 !important; }
.st-key-floating_code_drawer [data-testid="stTabs"] .react-aria-SelectionIndicator { display: none !important; }
.st-key-floating_code_drawer [data-testid="stTabs"] [role="tabpanel"] { padding: 0 !important; animation: fadeTab 0.14s ease-out; }
.code-drawer-panel { background: #1E1E1E; border: 1px solid #2B2B2B; border-radius: 0 0 8px 8px; overflow: hidden; }
.vsc-pathbar { padding: 6px 10px; background: #252526; border-bottom: 1px solid #333333; }
.vsc-path-chip {
    display: flex; align-items: center; justify-content: space-between; gap: 10px; width: 100%; box-sizing: border-box;
    background: #141417; border: 1px solid #3F3F46; border-radius: 6px; padding: 4px 10px;
}
.vsc-path-text { font-family: 'Cascadia Mono', Consolas, 'Courier New', monospace; font-size: 0.74rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.vsc-path-dir { color: #94A3B8; }
.vsc-path-file { color: #FFFFFF; font-weight: 600; }
.vsc-lang-pill { font-weight: 800; font-size: 0.64rem; padding: 1px 5px; border-radius: 3px; background: #3572A5; color: #FFFFFF; flex-shrink: 0; }
.code-drawer-explain {
    color: #D4D4D4; background: #1F2428; border-left: 3px solid #007ACC; padding: 6px 10px;
    font-size: 0.78rem; line-height: 1.4; border-bottom: 1px solid #2B2B2B;
}
.code-viewer-box {
    background: #1E1E1E; color: #D4D4D4; padding: 8px 0; min-height: 190px;
    height: clamp(200px, calc(100vh - 23.5rem), 520px); max-height: calc(100vh - 23.5rem);
    overflow-y: auto; overflow-x: auto; scrollbar-width: thin; scrollbar-color: #424242 #1E1E1E;
    font-family: 'Cascadia Mono', 'Cascadia Code', Consolas, 'Courier New', monospace;
    font-variant-ligatures: none; font-size: 11.8px; line-height: 1.48;
}
.cd-line { display: flex; white-space: pre; min-width: 100%; width: max-content; box-sizing: border-box; padding: 0 14px 0 8px; border-left: 3px solid transparent; }
.cd-hl { background: rgba(38, 79, 120, 0.44); border-left: 3px solid #007ACC; }
.cd-num { width: 38px; flex-shrink: 0; color: #858585; text-align: right; padding-right: 12px; user-select: none; }
.cd-hl .cd-num { color: #E2E8F0; font-weight: 600; }
.cd-txt { white-space: pre; }
.vsc-ctl { color: #C586C0; } .vsc-kw { color: #569CD6; } .vsc-fn { color: #DCDCAA; }
.vsc-str { color: #CE9178; } .vsc-cmt { color: #6A9955; font-style: italic; }
.vsc-num { color: #B5CEA8; } .vsc-typ { color: #4EC9B0; }
.vsc-statusbar {
    display: flex; justify-content: space-between; align-items: center; background: #007ACC;
    color: #FFFFFF; padding: 3px 10px; font-size: 11px; font-weight: 500;
}
@media (max-width: 1179.98px) {
    [data-testid="stLayoutWrapper"]:has(> .st-key-floating_code_drawer) {
        position: static !important;
        top: auto !important;
        right: auto !important;
        width: 100% !important;
        max-height: none !important;
        margin: 0.4rem 0 1rem 0 !important;
    }
    .st-key-floating_code_drawer {
        max-height: none !important;
        overflow: visible !important;
    }
    .code-viewer-box {
        height: 300px !important;
        max-height: 340px !important;
        min-height: 200px !important;
    }
}
"""

CONTROL_WORDS = {
    "if", "elif", "else", "for", "in", "not", "and", "or",
    "return", "import", "from", "as", "try", "except",
    "raise", "while", "with", "continue", "break", "pass",
}
PY_KEYWORDS = {"def", "class", "None", "True", "False", "lambda", "is", "self"}
TYPE_NAMES = {"np", "pd", "tf", "torch", "nx", "int", "float", "str", "list", "dict", "bool", "set", "tuple", "Path"}
TOKEN_PATTERN = re.compile(
    r'(?P<cmt>#[^\n]*)'
    r'|(?P<str>f?(?:"""(?:\\.|[^\\])*?"""|\'\'\'(?:\\.|[^\\])*?\'\'\'|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'))'
    r'|(?P<num>\b\d+(?:\.\d+)?\b)'
    r'|(?P<id>\b[A-Za-z_][A-Za-z0-9_]*\b)'
)


def fmt_vn(val: float | int, decimals: int = 2) -> str:
    """Dinh dang so kieu Viet Nam (dau phay thap phan, dau cham hang nghin)."""
    if isinstance(val, int) or decimals == 0:
        return f"{int(round(val)):,}".replace(",", ".")
    s = f"{float(val):,.{decimals}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def style_plotly(
    fig: go.Figure,
    height: int = 315,
    margin_l: int = 16,
    legend_bottom: bool = False,
    margin_b: int | None = None,
    legend_y: float = -0.28,
) -> go.Figure:
    """Chuan hoa giao dien bieu do Plotly dong bo bang mau IE233."""
    legend_cfg = (
        dict(orientation="h", yanchor="top", y=legend_y, xanchor="center", x=0.5)
        if legend_bottom
        else dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0)
    )
    bottom_pad = margin_b if margin_b is not None else (76 if legend_bottom else 28)
    top_pad = 22 if legend_bottom else 36
    fig.update_layout(
        title=None,
        height=height,
        margin=dict(l=margin_l, r=18, t=top_pad, b=bottom_pad),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT_COLOR, size=12.5),
        legend=legend_cfg,
    )
    fig.update_xaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    fig.update_yaxes(gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR)
    return fig


def go_to_view(target_view: str) -> None:
    st.session_state["step_view"] = target_view


def reveal_code_popup() -> None:
    st.session_state["show_code_qa"] = False


def toggle_code_popup() -> None:
    st.session_state["show_code_qa"] = not bool(st.session_state.get("show_code_qa", False))


def close_code_drawer() -> None:
    st.session_state["show_code_qa"] = False


def inject_stepper_css(cur_idx: int, show_code: bool) -> None:
    step_rules: list[str] = []
    for idx in range(1, len(STEP_DEFS) + 1):
        sel = f".st-key-top_step_{idx} button"
        if idx < cur_idx:
            step_rules.append(
                f"{sel} {{ background: #EFF6FF !important; border: 1px solid #93C5FD !important; color: #0F5E9C !important; }}\n"
                f"{sel}:hover {{ background: #DBEAFE !important; border-color: #0F5E9C !important; }}"
            )
        elif idx == cur_idx:
            step_rules.append(
                f"{sel} {{ background: #0F5E9C !important; border: 2px solid #0B4A7D !important; "
                f"color: #FFFFFF !important; box-shadow: 0 3px 12px rgba(15, 94, 156, 0.18); }}\n"
                f"{sel}:hover {{ background: #0B4A7D !important; }}"
            )
        else:
            step_rules.append(
                f"{sel} {{ background: #F8FAFC !important; border: 1px solid #D8E2EC !important; color: #334155 !important; }}\n"
                f"{sel}:hover {{ background: #EFF6FF !important; border-color: #93C5FD !important; }}"
            )

    if show_code:
        container_css = (
            '[data-testid="stMainBlockContainer"] {\n'
            "    box-sizing: border-box !important;\n"
            "    padding: 4.0rem 1.25rem 2rem 1.25rem !important;\n"
            "    max-width: 100% !important;\n"
            "    margin: 0 auto !important;\n"
            "}\n"
            "@media (min-width: 1180px) {\n"
            '    [data-testid="stMainBlockContainer"] {\n'
            "        max-width: min(1800px, 100%) !important;\n"
            "        padding: 4.0rem calc(clamp(380px, 32vw, 520px) + clamp(1.8rem, 2.4vw, 2.8rem)) 2rem 1.5rem !important;\n"
            "        margin: 0 auto !important;\n"
            "    }\n"
            "}\n"
        )
        post_override_css = (
            "\n@media (min-width: 1180px) {\n"
            '    [data-testid="stMetricValue"] { font-size: 1.18rem !important; }\n'
            "}\n"
        )
    else:
        container_css = (
            '[data-testid="stMainBlockContainer"] {\n'
            "    box-sizing: border-box !important;\n"
            "    padding: 4.0rem 1.5rem 2rem 1.5rem !important;\n"
            "    max-width: min(1320px, 100%) !important;\n"
            "    margin: 0 auto !important;\n"
            "}\n"
        )
        post_override_css = ""

    st.html(f"<style>\n{container_css}\n" + "\n".join(step_rules) + _BASE_CSS + post_override_css + "\n</style>")


def render_pipeline_stepper(cur_idx: int, step_subs: list[str]) -> None:
    nav_cols = st.columns(len(STEP_DEFS), gap="small")
    for idx, (col, meta, sub) in enumerate(zip(nav_cols, STEP_DEFS, step_subs), start=1):
        prefix = "✓ " if idx < cur_idx else ("▶ " if idx == cur_idx else "")
        col.button(
            f"{prefix}**{idx}. {meta['short']}**  \n{sub}",
            key=f"top_step_{idx}",
            type="primary" if idx == cur_idx else "secondary",
            on_click=go_to_view,
            args=(meta["view"],),
            width="stretch",
        )


def render_step_guide(cur_idx: int, ssot_ctx: dict[str, Any] | None = None) -> None:
    meta = STEP_DEFS[cur_idx - 1]
    ctx = ssot_ctx or {}
    summary = meta["summary"].format(**ctx) if ctx else meta["summary"]
    io_txt = meta["io"].format(**ctx) if ctx else meta["io"]
    st.html(
        f'<div class="step-guide-card">'
        f'<div class="step-guide-tag">{meta["tag"]}</div>'
        f'<div class="step-guide-body">{summary}</div>'
        f'<div class="step-guide-meta"><span class="step-guide-pill"><b>Luồng xử lý:</b> {io_txt}</span></div>'
        f"</div>"
    )


def render_step_footer(cur_idx: int) -> None:
    st.divider()
    c_prev, c_mid, c_next = st.columns([1.2, 1.6, 1.2], vertical_alignment="center")
    if cur_idx > 1:
        prev_meta = STEP_DEFS[cur_idx - 2]
        c_prev.button(
            f"← Bước {cur_idx - 1}: {prev_meta['short']}",
            key=f"footer_prev_{cur_idx}",
            on_click=go_to_view,
            args=(prev_meta["view"],),
            width="stretch",
        )
    c_mid.markdown(
        f"<div style='text-align:center;color:#475569;font-size:0.88rem;'>"
        f"Tiến trình Seminar: <b>Bước {cur_idx} / {len(STEP_DEFS)}</b> · {STEP_DEFS[cur_idx - 1]['short']}"
        f"</div>",
        unsafe_allow_html=True,
    )
    if cur_idx < len(STEP_DEFS):
        next_meta = STEP_DEFS[cur_idx]
        c_next.button(
            f"Bước tiếp theo ({cur_idx + 1}/{len(STEP_DEFS)}): {next_meta['short']} →",
            key=f"footer_next_{cur_idx}",
            type="primary",
            on_click=go_to_view,
            args=(next_meta["view"],),
            width="stretch",
        )
    else:
        c_next.button(
            "↺ Quay về Bước 1: Mạng xã hội & SNA",
            key="footer_restart_1",
            type="secondary",
            on_click=go_to_view,
            args=(STEP_DEFS[0]["view"],),
            width="stretch",
        )


def _colorize_line(line: str, in_doc_quote: str | None = None) -> tuple[str, str | None]:
    """To mau cu phap Python dong thoi giu nguyen trang thai chuoi docstring da dong."""
    if in_doc_quote is not None:
        end_idx = line.find(in_doc_quote)
        if end_idx == -1:
            return f'<span class="vsc-str">{html.escape(line) or " "}</span>', in_doc_quote
        head = line[: end_idx + 3]
        tail = line[end_idx + 3 :]
        rest_html, next_quote = _colorize_line(tail, None) if tail else ("", None)
        return f'<span class="vsc-str">{html.escape(head)}</span>{rest_html}', next_quote

    if not line:
        return " ", None

    parts: list[str] = []
    pos = 0
    while pos < len(line):
        # Kiem tra bat dau docstring da dong (""" hoac ''') chua dong tren cung dong
        triple_pos = -1
        triple_tok = None
        for q_tok in ('"""', "'''"):
            idx_q = line.find(q_tok, pos)
            if idx_q != -1 and (triple_pos == -1 or idx_q < triple_pos):
                triple_pos = idx_q
                triple_tok = q_tok

        match = TOKEN_PATTERN.search(line, pos)
        if triple_tok and (match is None or triple_pos <= match.start()):
            # Neu la chuoi 3 nhay dong tren cung 1 dong thi regex se bat tron o nhanh str
            close_same = line.find(triple_tok, triple_pos + 3)
            if close_same == -1:
                if triple_pos > pos:
                    parts.append(html.escape(line[pos:triple_pos]))
                parts.append(f'<span class="vsc-str">{html.escape(line[triple_pos:])}</span>')
                return "".join(parts) or " ", triple_tok

        if match is None:
            parts.append(html.escape(line[pos:]))
            break

        if match.start() > pos:
            parts.append(html.escape(line[pos : match.start()]))
        token = match.group(0)
        kind = match.lastgroup
        if kind == "cmt":
            parts.append(f'<span class="vsc-cmt">{html.escape(token)}</span>')
        elif kind == "str":
            parts.append(f'<span class="vsc-str">{html.escape(token)}</span>')
        elif kind == "num":
            parts.append(f'<span class="vsc-num">{html.escape(token)}</span>')
        else:
            next_char = line[match.end() : match.end() + 1]
            if token in CONTROL_WORDS:
                cls = "vsc-ctl"
            elif token in PY_KEYWORDS:
                cls = "vsc-kw"
            elif next_char == "(":
                cls = "vsc-fn"
            elif token in TYPE_NAMES:
                cls = "vsc-typ"
            else:
                cls = ""
            safe_tok = html.escape(token)
            parts.append(f'<span class="{cls}">{safe_tok}</span>' if cls else safe_tok)
        pos = match.end()

    return ("".join(parts) or " "), None


def _find_func_lines(source_text: str, func_name: str) -> tuple[int, int]:
    tree = ast.parse(source_text)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == func_name:
            return node.lineno, node.end_lineno or node.lineno
    raise ValueError(f"Không tìm thấy hàm '{func_name}'")


@st.cache_data(max_entries=16, show_spinner=False)
def _render_code_panel_cached(base_dir_str: str, step_idx: int, scene_id: str, file_mtime: float) -> str:
    del file_mtime  # Khoa cache theo thoi gian sua doi file nguon
    scene = next(s for s in STEP_CODE_SCENES[step_idx] if s["id"] == scene_id)
    rel_path = scene["file"]
    raw_lines = (Path(base_dir_str) / rel_path).read_text(encoding="utf-8").splitlines()

    if "func" in scene:
        fn_start, fn_end = _find_func_lines("\n".join(raw_lines), scene["func"])
        s_off, e_off = scene.get("slice_rel", (0, fn_end - fn_start))
        abs_start = max(1, fn_start + s_off)
        abs_end = min(len(raw_lines), fn_start + e_off)
        hl_ranges = [
            (fn_start + a, fn_start + b)
            for a, b in (scene.get("hl_ranges_rel") or [scene.get("hl_rel", (0, min(10, e_off - s_off)))])
        ]
    else:
        abs_start, abs_end = scene["lines"]
        abs_end = min(len(raw_lines), abs_end)
        hl_ranges = scene.get("hl_ranges") or [scene.get("hl_abs", (abs_start, abs_start))]

    in_doc_quote: str | None = None
    for pre_ln in range(1, abs_start):
        _, in_doc_quote = _colorize_line(raw_lines[pre_ln - 1], in_doc_quote)

    rows_html = []
    for ln in range(abs_start, abs_end + 1):
        is_hl = any(a <= ln <= b for a, b in hl_ranges)
        cls = "cd-line cd-hl" if is_hl else "cd-line"
        colored, in_doc_quote = _colorize_line(raw_lines[ln - 1], in_doc_quote)
        rows_html.append(
            f'<div class="{cls}"><span class="cd-num">{ln:>4}</span><span class="cd-txt">{colored}</span></div>'
        )

    hl_summary = ", ".join(f"{a}–{b}" for a, b in hl_ranges)
    return (
        '<div class="code-drawer-panel">'
        '<div class="vsc-pathbar">'
        '<div class="vsc-path-chip">'
        '<span class="vsc-path-text">'
        '<span class="vsc-path-dir">source_code/</span>'
        f'<span class="vsc-path-file">{html.escape(rel_path)}</span>'
        "</span>"
        '<span class="vsc-lang-pill">PY</span>'
        "</div>"
        "</div>"
        f'<div class="code-drawer-explain">{html.escape(scene["explain"])}</div>'
        f'<div class="code-viewer-box">{"".join(rows_html)}</div>'
        '<div class="vsc-statusbar">'
        "<span>IE233-Device-Cloud-GNN</span>"
        f"<span>Ln {hl_summary} &nbsp;&nbsp; UTF-8 &nbsp;&nbsp; Python</span>"
        "</div>"
        "</div>"
    )


def load_code_panel_html(base_dir_str: str, step_idx: int, scene_id: str) -> str:
    scene = next(s for s in STEP_CODE_SCENES[step_idx] if s["id"] == scene_id)
    src_path = Path(base_dir_str) / scene["file"]
    return _render_code_panel_cached(base_dir_str, step_idx, scene_id, src_path.stat().st_mtime)


def render_side_code_drawer(base_dir: Path, cur_idx: int) -> None:
    if not st.session_state.get("show_code_qa", False):
        return
    scenes = STEP_CODE_SCENES.get(cur_idx, [])
    if not scenes:
        return
    with st.container(key="floating_code_drawer"):
        hdr_col, close_col = st.columns([0.85, 0.15], vertical_alignment="center")
        with hdr_col:
            st.html(
                '<div class="vsc-titlebar">'
                '<span class="vsc-dots">'
                '<span class="vsc-dot vsc-dot-r"></span>'
                '<span class="vsc-dot vsc-dot-y"></span>'
                '<span class="vsc-dot vsc-dot-g"></span>'
                "</span>"
                f'<span class="vsc-title-txt">Mã nguồn đối chiếu · Bước {cur_idx}</span>'
                "</div>"
            )
        close_col.button(
            "✕",
            key="close_code_popup",
            type="secondary",
            on_click=close_code_drawer,
            width="stretch",
            help="Đóng khung mã nguồn",
        )
        with st.container(key=f"code_tabs_step_{cur_idx}"):
            tabs = st.tabs([sc["label"] for sc in scenes])
            for tab, sc in zip(tabs, scenes):
                with tab:
                    st.html(load_code_panel_html(str(base_dir), cur_idx, sc["id"]))
