"""
02_sna_analysis.py
Phan tich dac trung mang xa hoi (Social Network Analysis - SNA) truc tiep tren do thi thuc te
Amazon Digital Music 5-core theo giao trinh IE233 (Chuong 2, 3, 4, 5):
- Phan phoi bac (Degree Distribution & kiem dinh Power-Law tren thang do log-log)
- Thanh phan lien thong (Connected Components) va He so phan cum (Clustering Coefficient)
- 5 do do trung tam (Degree, Betweenness, Closeness, Eigenvector, PageRank) & tim Key Players
- Phat hien cong dong (Community Detection - Louvain / Greedy Modularity) va do do Modularity Q
"""
import os
import json
from pathlib import Path
import numpy as np
import networkx as nx
from networkx.algorithms import community as nx_comm
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25


def fit_power_law_loglog(degrees):
    """Uoc luong he so mu alpha cua luat luy thua P(k) ~ k^(-alpha) tren phan duoi log-log."""
    vals, cnts = np.unique(degrees[degrees > 0], return_counts=True)
    probs = cnts / cnts.sum()
    mask = vals >= 2
    if mask.sum() < 3:
        mask = vals >= 1
    log_x = np.log10(vals[mask])
    log_y = np.log10(probs[mask])
    slope, intercept = np.polyfit(log_x, log_y, 1)
    y_pred = slope * log_x + intercept
    ss_res = np.sum((log_y - y_pred) ** 2)
    ss_tot = np.sum((log_y - np.mean(log_y)) ** 2) + 1e-12
    r2 = 1.0 - ss_res / ss_tot
    return float(-slope), float(r2), vals, probs, float(slope), float(intercept), vals[mask]


def main():
    print("[STEP 2] Phan tich dac trung mang xa hoi (SNA) bang NetworkX...")
    data = np.load(DATA_DIR / "processed_data.npz")
    with open(DATA_DIR / "meta_stats.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(DATA_DIR / "id_mappings.json", "r", encoding="utf-8") as f:
        mappings = json.load(f)

    cloud_edges = data["cloud_edges"]
    item_neighbors = data["item_neighbors"]
    num_users = meta["num_users"]
    num_items = meta["num_items"]
    id2item = mappings["id2item_full"]
    item_labels = mappings["item_labels"]

    # 1. Xay dung do thi hai phia Global Bipartite Graph (User-Item)
    B = nx.Graph()
    for u in range(num_users):
        B.add_node(f"U_{u}", bipartite=0)
    for i in range(num_items):
        B.add_node(f"I_{i}", bipartite=1)
    B.add_edges_from([(f"U_{u}", f"I_{i}") for u, i in cloud_edges])

    u_degs = np.array([B.degree(f"U_{u}") for u in range(num_users)])
    i_degs = np.array([B.degree(f"I_{i}") for i in range(num_items)])
    all_degs = np.concatenate([u_degs, i_degs])

    b_ccs = list(nx.connected_components(B))
    b_gcc = max(b_ccs, key=len)
    b_avg_deg = 2.0 * B.number_of_edges() / B.number_of_nodes()

    alpha_u, r2_u, u_vals, u_probs, slope_u, int_u, u_fit_vals = fit_power_law_loglog(u_degs)
    alpha_i, r2_i, i_vals, i_probs, slope_i, int_i, i_fit_vals = fit_power_law_loglog(i_degs)

    print(f"  Global Bipartite Graph: |V|={B.number_of_nodes():,}, |E|={B.number_of_edges():,}, "
          f"<k>={b_avg_deg:.2f}, CCs={len(b_ccs)}, GCC={len(b_gcc):,} ({100*len(b_gcc)/B.number_of_nodes():.2f}%)")
    print(f"  Power-law fit: User alpha={alpha_u:.2f} (R2={r2_u:.3f}) | Item alpha={alpha_i:.2f} (R2={r2_i:.3f})")

    # 2. Xay dung do thi chieu Item-Item (Global Knowledge Graph dung cho mo rong 2-hop)
    G_ii = nx.Graph()
    for i in range(num_items):
        G_ii.add_node(i)
    for i in range(num_items):
        for nbr in item_neighbors[i]:
            if nbr != -1 and i != int(nbr):
                G_ii.add_edge(i, int(nbr))

    ii_ccs = list(nx.connected_components(G_ii))
    ii_gcc_nodes = max(ii_ccs, key=len)
    G_gcc = G_ii.subgraph(ii_gcc_nodes).copy()

    ii_avg_deg = 2.0 * G_ii.number_of_edges() / G_ii.number_of_nodes()
    ii_avg_clust = nx.average_clustering(G_ii)
    ii_transitivity = nx.transitivity(G_ii)
    print(f"  Item-Item Graph: |V|={G_ii.number_of_nodes():,}, |E|={G_ii.number_of_edges():,}, "
          f"<k>={ii_avg_deg:.2f}, Avg Clustering={ii_avg_clust:.4f}, Transitivity={ii_transitivity:.4f}, "
          f"GCC={len(ii_gcc_nodes):,} ({100*len(ii_gcc_nodes)/G_ii.number_of_nodes():.2f}%)")

    # 3. Tinh 5 do do Centrality tren thanh phan lien thong lon nhat cua Item-Item Graph (tim Key Players)
    # Betweenness & Closeness tinh tren mau k=300 nut nguon (exact sampling chuan Brandes) de nhanh & chinh xac
    deg_cent = nx.degree_centrality(G_gcc)
    pr_cent = nx.pagerank(G_gcc, alpha=0.85)
    eig_cent = nx.eigenvector_centrality(G_gcc, max_iter=500, tol=1e-5)
    btw_cent = nx.betweenness_centrality(G_gcc, k=min(300, G_gcc.number_of_nodes()), seed=42)

    # Closeness tren top-500 nut bac cao nhat + uoc luong trung binh tren 200 nut mau
    rng = np.random.default_rng(42)
    sample_nodes = rng.choice(list(G_gcc.nodes()), size=min(250, G_gcc.number_of_nodes()), replace=False)
    path_lengths = []
    for sn in sample_nodes:
        sp = nx.single_source_shortest_path_length(G_gcc, int(sn))
        path_lengths.extend([d for d in sp.values() if d > 0])
    est_avg_path = float(np.mean(path_lengths))

    # Tinh Closeness chinh xac cho Top-15 nut theo PageRank (Key Player candidates)
    top_pr_nodes = [n for n, _ in sorted(pr_cent.items(), key=lambda x: -x[1])[:15]]
    cls_top = {}
    for nd in top_pr_nodes:
        sp = nx.single_source_shortest_path_length(G_gcc, nd)
        tot_d = sum(sp.values())
        cls_top[nd] = (len(sp) - 1) / tot_d if tot_d > 0 else 0.0

    # Tong hop Top-8 Key Players (Item Hubs)
    key_players = []
    for nd in top_pr_nodes[:8]:
        key_players.append({
            "item_idx": int(nd),
            "asin": id2item[nd],
            "label": item_labels[nd],
            "degree": int(G_gcc.degree(nd)),
            "degree_centrality": round(float(deg_cent[nd]), 5),
            "betweenness_centrality": round(float(btw_cent[nd]), 5),
            "closeness_centrality": round(float(cls_top[nd]), 5),
            "eigenvector_centrality": round(float(eig_cent[nd]), 5),
            "pagerank": round(float(pr_cent[nd]), 5),
            "clustering_coeff": round(float(nx.clustering(G_gcc, nd)), 4)
        })

    # 4. Phat hien cong dong (Community Detection - Louvain) tren G_gcc
    louvain_comms = nx_comm.louvain_communities(G_gcc, seed=42, resolution=1.0)
    modularity_q = float(nx_comm.modularity(G_gcc, louvain_comms))
    comm_sizes = sorted([len(c) for c in louvain_comms], reverse=True)
    print(f"  Community Detection (Louvain): {len(louvain_comms)} cong dong | Modularity Q = {modularity_q:.4f} | "
          f"Top-5 kich thuoc: {comm_sizes[:5]}")

    # Luu nhan cong dong cua tung item de phuc vu truc quan hoa t-SNE
    item_community = np.full(num_items, -1, dtype=np.int32)
    sorted_comms = sorted(louvain_comms, key=len, reverse=True)
    for c_idx, c_nodes in enumerate(sorted_comms):
        for nd in c_nodes:
            item_community[int(nd)] = c_idx
    np.save(DATA_DIR / "item_communities.npy", item_community)

    sna_stats = {
        "bipartite_graph": {
            "num_nodes": B.number_of_nodes(),
            "num_edges": B.number_of_edges(),
            "avg_degree": round(b_avg_deg, 3),
            "user_deg_mean": round(float(np.mean(u_degs)), 2),
            "user_deg_median": float(np.median(u_degs)),
            "user_deg_max": int(np.max(u_degs)),
            "item_deg_mean": round(float(np.mean(i_degs)), 2),
            "item_deg_median": float(np.median(i_degs)),
            "item_deg_max": int(np.max(i_degs)),
            "num_connected_components": len(b_ccs),
            "gcc_size": len(b_gcc),
            "gcc_ratio_pct": round(100.0 * len(b_gcc) / B.number_of_nodes(), 2),
            "power_law_user_alpha": round(alpha_u, 3),
            "power_law_user_r2": round(r2_u, 4),
            "power_law_item_alpha": round(alpha_i, 3),
            "power_law_item_r2": round(r2_i, 4),
        },
        "item_item_graph": {
            "num_nodes": G_ii.number_of_nodes(),
            "num_edges": G_ii.number_of_edges(),
            "avg_degree": round(ii_avg_deg, 3),
            "avg_clustering": round(ii_avg_clust, 4),
            "transitivity": round(ii_transitivity, 4),
            "num_connected_components": len(ii_ccs),
            "gcc_size": len(ii_gcc_nodes),
            "gcc_ratio_pct": round(100.0 * len(ii_gcc_nodes) / G_ii.number_of_nodes(), 2),
            "est_avg_shortest_path": round(est_avg_path, 3),
            "num_communities_louvain": len(louvain_comms),
            "modularity_q": round(modularity_q, 4),
            "top5_community_sizes": comm_sizes[:5],
        },
        "centrality_summary_gcc": {
            "degree_mean": round(float(np.mean(list(deg_cent.values()))), 5),
            "degree_max": round(float(np.max(list(deg_cent.values()))), 5),
            "betweenness_mean": round(float(np.mean(list(btw_cent.values()))), 5),
            "betweenness_max": round(float(np.max(list(btw_cent.values()))), 5),
            "eigenvector_max": round(float(np.max(list(eig_cent.values()))), 5),
            "pagerank_max": round(float(np.max(list(pr_cent.values()))), 5),
        },
        "key_players_top8": key_players
    }

    with open(OUT_DIR / "sna_stats.json", "w", encoding="utf-8") as f:
        json.dump(sna_stats, f, indent=2, ensure_ascii=False)

    # ==================== VE BIEU DO SNA (300 DPI) ====================
    # Hinh SNA 1: Phan phoi bac (Log-Log Power Law + duong hoi quy) & Phan bo tuong tac theo nam
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.5))
    ax1.loglog(u_vals, u_probs, "o", ms=4.2, alpha=0.75, color="#2B6CB0",
               label=f"Nút Người dùng ($\\alpha={alpha_u:.2f}, R^2={r2_u:.3f}$)")
    u_line_x = np.geomspace(float(u_fit_vals.min()), float(u_fit_vals.max()), 80)
    ax1.loglog(u_line_x, 10 ** (slope_u * np.log10(u_line_x) + int_u), "--", lw=1.6, color="#1A365D")
    ax1.loglog(i_vals, i_probs, "s", ms=4.0, alpha=0.72, color="#DD6B20",
               label=f"Nút Sản phẩm ($\\alpha={alpha_i:.2f}, R^2={r2_i:.3f}$)")
    i_line_x = np.geomspace(float(i_fit_vals.min()), float(i_fit_vals.max()), 80)
    ax1.loglog(i_line_x, 10 ** (slope_i * np.log10(i_line_x) + int_i), "-.", lw=1.6, color="#9C4221")
    ax1.set_xlabel("Bậc nút $k$ (thang log)")
    ax1.set_ylabel("Xác suất $P(k)$ (thang log)")
    ax1.set_title("Phân phối bậc trên Global Graph (Log-Log)", fontweight="bold")
    ax1.legend(fontsize=8.2, frameon=True)

    yr_dict = meta["raw_stats"]["year_distribution"]
    yrs = [int(y) for y in yr_dict.keys()]
    ycnts = [yr_dict[str(y)] for y in yrs]
    ax2.bar(yrs, ycnts, color="#3B6998", edgecolor="#1E3A5F", lw=0.5, width=0.75)
    ax2.set_xlabel("Năm tương tác")
    ax2.set_ylabel("Số lượt đánh giá")
    ax2.set_title("Phân bố tương tác theo thời gian (1998–2018)", fontweight="bold")
    ax2.tick_params(axis="x", rotation=45)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_sna_degree_time.png", dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close()

    # Hinh SNA 2: So sanh Centrality (Top-6 Key Players) & Phan bo kich thuoc cong dong (Louvain)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.5))
    top6 = key_players[:6]
    kp_labels = [kp["asin"] for kp in top6]
    x = np.arange(len(top6))
    pr_vals = np.array([kp["pagerank"] for kp in top6])
    btw_vals = np.array([kp["betweenness_centrality"] for kp in top6])
    deg_vals = np.array([kp["degree_centrality"] for kp in top6])

    # Chuan hoa min-max ve [0, 1] theo tung chi so de so sanh truc quan tren cung bieu do
    w = 0.26
    ax1.bar(x - w, deg_vals / (deg_vals.max() + 1e-9), w, label="Degree (chuẩn hóa)", color="#4C72B0")
    ax1.bar(x, btw_vals / (btw_vals.max() + 1e-9), w, label="Betweenness (chuẩn hóa)", color="#DD8452")
    ax1.bar(x + w, pr_vals / (pr_vals.max() + 1e-9), w, label="PageRank (chuẩn hóa)", color="#55A868")
    ax1.set_xticks(x)
    ax1.set_xticklabels(kp_labels, rotation=22, fontsize=8.5)
    ax1.set_ylabel("Giá trị tương đối (so với đỉnh lớn nhất)")
    ax1.set_ylim(0, 1.18)
    ax1.set_title("Độ đo trung tâm của Top-6 Key Players (Item–Item)", fontweight="bold")
    ax1.legend(fontsize=8.0, loc="upper right", frameon=True)

    top_c = comm_sizes[:12]
    ax2.bar([f"C{i+1}" for i in range(len(top_c))], top_c, color="#3182CE", edgecolor="#1A365D", lw=0.6)
    ax2.set_xlabel("Cộng đồng lớn nhất (Louvain)")
    ax2.set_ylabel("Số lượng nút sản phẩm")
    ax2.set_title(f"Phân bố 12 cộng đồng lớn nhất ($Q = {modularity_q:.4f}$)", fontweight="bold")
    for idx_c, sz in enumerate(top_c):
        ax2.text(idx_c, sz + max(top_c) * 0.015, str(sz), ha="center", va="bottom", fontsize=7.8)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_sna_centrality_community.png", dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close()

    print("[DONE] Da luu outputs/sna_stats.json va 2 bieu do SNA 300 DPI!")


if __name__ == "__main__":
    main()
