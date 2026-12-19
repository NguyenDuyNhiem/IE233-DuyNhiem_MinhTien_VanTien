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
from scipy import optimize, special, stats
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
    """Uoc luong phu (diagnostic): hoi quy tuyen tinh OLS tren phan duoi log-log (k >= 2)."""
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


def _discrete_pl_mle_ks(data_sorted, xmin):
    """Fit discrete power-law MLE (Clauset-Shalizi-Newman 2009) at fixed xmin and return (alpha, D, n_tail)."""
    tail = data_sorted[data_sorted >= xmin]
    n = tail.size
    if n < 20:
        return None
    sum_log = float(np.sum(np.log(tail)))

    def neg_ll(alpha):
        z = float(special.zeta(alpha, xmin))
        if not np.isfinite(z) or z <= 0.0:
            return 1e30
        return n * np.log(z) + alpha * sum_log

    res = optimize.minimize_scalar(neg_ll, bounds=(1.05, 6.0), method="bounded", options={"xatol": 1e-4})
    alpha = float(res.x)
    z0 = float(special.zeta(alpha, xmin))
    if not np.isfinite(z0) or z0 <= 0.0:
        return None

    u_vals, cnts = np.unique(tail, return_counts=True)
    emp_cdf = np.cumsum(cnts) / float(n)
    # Discrete CDF P(X <= x) = 1 - zeta(alpha, x + 1) / zeta(alpha, xmin)
    theo_cdf = 1.0 - special.zeta(alpha, u_vals + 1.0) / z0
    ks_d = float(np.max(np.abs(emp_cdf - theo_cdf)))
    return alpha, ks_d, int(n)


def _sample_discrete_pl(rng, alpha, xmin, size, k_max_table=20000):
    """Sample from discrete power-law P(k) ~ k^(-alpha), k >= xmin (truncated lookup + continuous tail)."""
    ks = np.arange(xmin, k_max_table + 1, dtype=np.float64)
    z0 = float(special.zeta(alpha, xmin))
    probs = (ks ** (-alpha)) / z0
    cdf = np.cumsum(probs)
    u = rng.random(size)
    idx = np.searchsorted(cdf, u, side="left")
    out = np.empty(size, dtype=np.int64)
    in_tbl = idx < len(ks)
    out[in_tbl] = ks[idx[in_tbl]].astype(np.int64)
    if not np.all(in_tbl):
        # Continuous inverse-CDF fallback beyond k_max_table
        tail_u = np.clip(1.0 - u[~in_tbl], 1e-12, 1.0)
        p_rem = max(1.0 - float(cdf[-1]), 1e-12)
        scaled = np.clip(tail_u / p_rem, 1e-12, 1.0)
        out[~in_tbl] = np.floor((k_max_table + 0.5) * (scaled ** (-1.0 / (alpha - 1.0)))).astype(np.int64)
    return out


def _compare_pl_vs_lognormal(tail, alpha, xmin):
    """Normalized Vuong log-likelihood ratio vs left-truncated discrete Log-Normal MLE:
    R > 0 favors Power-Law, R < 0 favors Log-Normal.
    """
    if len(tail) < 30:
        return 0.0, 1.0
    log_x = np.log(tail.astype(np.float64))
    z0 = float(special.zeta(alpha, xmin))
    ll_pl = -alpha * log_x - np.log(z0)

    # Exact left-truncated Log-Normal MLE over (mu, log_sigma) on x >= xmin - 0.5
    x_cut = max(xmin - 0.5, 1e-6)
    log_cut = np.log(x_cut)

    def neg_ll_ln(params):
        mu, log_sig = params
        sig = float(np.exp(log_sig))
        if sig < 0.05 or sig > 10.0:
            return 1e30
        a_lo = (log_cut - mu) / sig
        lc = float(stats.norm.logsf(a_lo))
        if not np.isfinite(lc):
            return 1e30
        return float(-np.sum(stats.norm.logpdf(log_x, loc=mu, scale=sig) - log_x - lc))

    res = optimize.minimize(
        neg_ll_ln,
        x0=[float(np.mean(log_x)) - 1.0, float(np.log(max(np.std(log_x) * 1.5, 0.3)))],
        method="Nelder-Mead",
        options={"maxiter": 2000, "xatol": 1e-4, "fatol": 1e-4},
    )
    mu, sigma = float(res.x[0]), float(np.exp(res.x[1]))
    if not np.isfinite(mu) or sigma <= 1e-6:
        return 0.0, 1.0

    a_lo = (log_cut - mu) / sigma
    norm_c = max(float(stats.norm.sf(a_lo)), 1e-300)
    z_hi = (np.log(tail + 0.5) - mu) / sigma
    z_lo = (np.log(np.maximum(tail - 0.5, 1e-6)) - mu) / sigma
    p_ln = np.maximum((stats.norm.cdf(z_hi) - stats.norm.cdf(z_lo)) / norm_c, 1e-300)
    ll_ln = np.log(p_ln)

    diff = ll_pl - ll_ln
    s = float(np.std(diff, ddof=1))
    if s <= 1e-12:
        return 0.0, 1.0
    r_sum = float(np.sum(diff))
    r_norm = r_sum / (np.sqrt(len(tail)) * s)
    p_val = float(2.0 * stats.norm.sf(abs(r_norm)))
    return r_norm, p_val


def fit_power_law_csn(degrees, min_tail=50, max_candidates=40, n_boot=100, seed=42):
    """
    Clauset-Shalizi-Newman (2009) discrete power-law MLE + KS minimization +
    semi-parametric bootstrap goodness-of-fit p-value + LLR vs truncated discrete Log-Normal.
    """
    pos = np.sort(np.asarray(degrees, dtype=np.int64))
    pos = pos[pos > 0]
    n_total = len(pos)
    if n_total < 30:
        return {"error": "insufficient_samples", "n_total": int(n_total)}

    uniq = np.unique(pos)
    eff_min_tail = min(min_tail, max(20, n_total // 4))
    valid_xmins = [int(x) for x in uniq if int(np.sum(pos >= x)) >= eff_min_tail]
    if not valid_xmins:
        valid_xmins = [int(uniq[0])]
    if len(valid_xmins) > max_candidates:
        pick_idx = np.unique(np.linspace(0, len(valid_xmins) - 1, max_candidates, dtype=int))
        valid_xmins = [valid_xmins[i] for i in pick_idx]

    best = None
    for xm in valid_xmins:
        out = _discrete_pl_mle_ks(pos, xm)
        if out is None:
            continue
        alpha_c, ks_c, n_tail_c = out
        if best is None or ks_c < best["ks_d"]:
            best = {"xmin": int(xm), "alpha": alpha_c, "ks_d": ks_c, "n_tail": int(n_tail_c)}

    if best is None:
        return {"error": "fit_failed", "n_total": int(n_total)}

    xmin = best["xmin"]
    alpha = best["alpha"]
    ks_obs = best["ks_d"]
    n_tail = best["n_tail"]
    tail = pos[pos >= xmin]

    # Standard error estimate (CSN Eq. 3.2): sigma ~ (alpha - 1) / sqrt(n_tail)
    alpha_se = (alpha - 1.0) / np.sqrt(max(n_tail, 1))
    llr_r, llr_p = _compare_pl_vs_lognormal(tail, alpha, xmin)

    # Semi-parametric bootstrap p-value (CSN Section 4.1)
    p_boot = None
    if n_boot > 0:
        rng = np.random.default_rng(seed)
        lower_pool = pos[pos < xmin]
        p_tail = n_tail / float(n_total)
        # Keep bootstrap fast by testing subset of candidate xmins covering range
        boot_xmins = valid_xmins if len(valid_xmins) <= 20 else [
            valid_xmins[i] for i in np.unique(np.linspace(0, len(valid_xmins) - 1, 20, dtype=int))
        ]
        ge_count = 0
        for _ in range(n_boot):
            is_tail = rng.random(n_total) < p_tail
            k_t = int(np.sum(is_tail))
            k_l = n_total - k_t
            parts = [_sample_discrete_pl(rng, alpha, xmin, k_t)]
            if k_l > 0 and len(lower_pool) > 0:
                parts.append(rng.choice(lower_pool, size=k_l, replace=True))
            sim = np.sort(np.concatenate(parts))
            best_d_b = None
            for xm_b in boot_xmins:
                out_b = _discrete_pl_mle_ks(sim, xm_b)
                if out_b is not None and (best_d_b is None or out_b[1] < best_d_b):
                    best_d_b = out_b[1]
            if best_d_b is not None and best_d_b >= ks_obs:
                ge_count += 1
        p_boot = float(ge_count) / float(n_boot)

    return {
        "method": "Clauset-Shalizi-Newman (2009) discrete MLE + KS",
        "xmin": int(xmin),
        "alpha": round(float(alpha), 4),
        "alpha_se": round(float(alpha_se), 4),
        "ks_d": round(float(ks_obs), 4),
        "n_tail": int(n_tail),
        "n_total": int(n_total),
        "tail_pct": round(100.0 * n_tail / max(n_total, 1), 2),
        "n_boot": int(n_boot),
        "p_value_gof": round(float(p_boot), 4) if p_boot is not None else None,
        "llr_vs_lognormal_R": round(float(llr_r), 4),
        "llr_vs_lognormal_p": round(float(llr_p), 4),
        "favors": "power_law" if llr_r > 0 and llr_p < 0.05 else ("lognormal" if llr_r < 0 and llr_p < 0.05 else "inconclusive"),
    }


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

    print("  Dang kiem dinh Clauset-Shalizi-Newman (2009) discrete MLE + KS (B=100 bootstrap)...", flush=True)
    csn_u = fit_power_law_csn(u_degs, min_tail=50, max_candidates=40, n_boot=100, seed=42)
    csn_i = fit_power_law_csn(i_degs, min_tail=50, max_candidates=40, n_boot=100, seed=42)

    print(f"  Global Bipartite Graph: |V|={B.number_of_nodes():,}, |E|={B.number_of_edges():,}, "
          f"<k>={b_avg_deg:.2f}, CCs={len(b_ccs)}, GCC={len(b_gcc):,} ({100*len(b_gcc)/B.number_of_nodes():.2f}%)")
    print(f"  CSN MLE User: xmin={csn_u['xmin']}, alpha={csn_u['alpha']:.4f}±{csn_u['alpha_se']:.4f}, "
          f"KS D={csn_u['ks_d']:.4f}, p_gof={csn_u['p_value_gof']:.4f}, LLR vs LN R={csn_u['llr_vs_lognormal_R']:.3f} (p={csn_u['llr_vs_lognormal_p']:.4f})")
    print(f"  CSN MLE Item: xmin={csn_i['xmin']}, alpha={csn_i['alpha']:.4f}±{csn_i['alpha_se']:.4f}, "
          f"KS D={csn_i['ks_d']:.4f}, p_gof={csn_i['p_value_gof']:.4f}, LLR vs LN R={csn_i['llr_vs_lognormal_R']:.3f} (p={csn_i['llr_vs_lognormal_p']:.4f})")
    print(f"  OLS diagnostic (k>=2): User alpha={alpha_u:.3f} (R2={r2_u:.4f}) | Item alpha={alpha_i:.3f} (R2={r2_i:.4f})")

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
            "power_law_user_alpha": csn_u["alpha"],
            "power_law_user_r2": round(r2_u, 4),
            "power_law_item_alpha": csn_i["alpha"],
            "power_law_item_r2": round(r2_i, 4),
            "power_law_csn_user": csn_u,
            "power_law_csn_item": csn_i,
            "power_law_ols_diagnostic": {
                "user_alpha_k_ge_2": round(alpha_u, 3),
                "user_r2": round(r2_u, 4),
                "item_alpha_k_ge_2": round(alpha_i, 3),
                "item_r2": round(r2_i, 4),
                "note": "Secondary diagnostic OLS on log-log histogram (k >= 2); primary fit uses CSN (2009) discrete MLE + KS.",
            },
        },
        "sampling_notes": {
            "betweenness_k_pivots": int(min(300, G_gcc.number_of_nodes())),
            "betweenness_method": "NetworkX Brandes pivot sampling (seed=42)",
            "avg_shortest_path_sample_nodes": int(min(250, G_gcc.number_of_nodes())),
            "closeness_exact_for_top_n_pagerank": 15,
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
    # Hinh SNA 1: Phan phoi bac (Log-Log CSN Power-Law MLE + KS) & Phan bo tuong tac theo nam
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.6))
    ax1.loglog(u_vals, u_probs, "o", ms=4.0, alpha=0.72, color="#2B6CB0",
               label=(f"Người dùng: CSN $\\alpha={csn_u['alpha']:.2f}$, $x_{{\\min}}={csn_u['xmin']}$, "
                      f"$D={csn_u['ks_d']:.3f}$, $p={csn_u['p_value_gof']:.2f}$"))
    u_tail_x = np.arange(csn_u["xmin"], int(u_vals.max()) + 1, dtype=np.float64)
    u_p_tail = float(csn_u["n_tail"]) / float(csn_u["n_total"])
    u_z0 = float(special.zeta(csn_u["alpha"], csn_u["xmin"]))
    ax1.loglog(u_tail_x, u_p_tail * (u_tail_x ** (-csn_u["alpha"])) / u_z0, "--", lw=1.8, color="#1A365D")

    ax1.loglog(i_vals, i_probs, "s", ms=3.8, alpha=0.70, color="#DD6B20",
               label=(f"Sản phẩm: CSN $\\alpha={csn_i['alpha']:.2f}$, $x_{{\\min}}={csn_i['xmin']}$, "
                      f"$D={csn_i['ks_d']:.3f}$, $p={csn_i['p_value_gof']:.2f}$"))
    i_tail_x = np.arange(csn_i["xmin"], int(i_vals.max()) + 1, dtype=np.float64)
    i_p_tail = float(csn_i["n_tail"]) / float(csn_i["n_total"])
    i_z0 = float(special.zeta(csn_i["alpha"], csn_i["xmin"]))
    ax1.loglog(i_tail_x, i_p_tail * (i_tail_x ** (-csn_i["alpha"])) / i_z0, "-.", lw=1.8, color="#9C4221")

    ax1.axvline(csn_u["xmin"], color="#1A365D", ls=":", lw=1.0, alpha=0.55)
    ax1.axvline(csn_i["xmin"], color="#9C4221", ls=":", lw=1.0, alpha=0.55)
    ax1.set_xlabel("Bậc nút $k$ (thang log)")
    ax1.set_ylabel("Xác suất $P(k)$ (thang log)")
    ax1.set_title("Phân phối bậc & kiểm định Power-Law CSN MLE (Log-Log)", fontweight="bold", fontsize=10.1)
    ax1.legend(fontsize=7.3, frameon=True, loc="lower left")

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

    # Hinh SNA 3: Truc quan hoa do thi mau thuc te tu tap Amazon Digital Music 5-core (300 DPI)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.9))

    # Trai: Do thi hai phia thuc te (Top-12 User x Top-24 Item theo bac tren tap Cloud, loc nut bac 0)
    top_u_nodes = [f"U_{u}" for u in np.argsort(-u_degs)[:12]]
    top_i_nodes = [f"I_{i}" for i in np.argsort(-i_degs)[:24]]
    B_sub = B.subgraph(top_u_nodes + top_i_nodes).copy()
    dropped_deg0 = sum(1 for _, d in B_sub.degree() if d == 0)
    B_sub.remove_nodes_from([n for n, d in list(B_sub.degree()) if d == 0])
    u_sub = sorted([n for n in B_sub.nodes() if n.startswith("U_")])
    i_sub = sorted([n for n in B_sub.nodes() if n.startswith("I_")])
    pos_b = {}
    for idx_u, un in enumerate(u_sub):
        pos_b[un] = (0.0, 1.0 - idx_u / max(len(u_sub) - 1, 1))
    for idx_i, in_ in enumerate(i_sub):
        pos_b[in_] = (1.0, 1.0 - idx_i / max(len(i_sub) - 1, 1))

    nx.draw_networkx_edges(B_sub, pos_b, ax=ax1, edge_color="#94A3B8", alpha=0.55, width=0.9)
    nx.draw_networkx_nodes(B_sub, pos_b, nodelist=u_sub, ax=ax1, node_color="#2563EB",
                           node_size=145, edgecolors="#1E3A8A", linewidths=0.8, label=f"Thiết bị/User ({len(u_sub)})")
    nx.draw_networkx_nodes(B_sub, pos_b, nodelist=i_sub, ax=ax1, node_color="#EA580C",
                           node_size=115, edgecolors="#7C2D12", linewidths=0.8, label=f"Sản phẩm ASIN ({len(i_sub)})")
    ax1.set_title(
        f"Đồ thị hai phía User–Item ({B_sub.number_of_nodes()} nút, {B_sub.number_of_edges()} cạnh;\n"
        f"từ Top-12U × Top-24I, đã lọc {dropped_deg0} nút bậc 0)",
        fontweight="bold", fontsize=9.3
    )
    ax1.legend(fontsize=7.8, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, frameon=True)
    ax1.set_xlim(-0.18, 1.18)
    ax1.set_ylim(-0.08, 1.08)
    ax1.axis("off")

    # Phai: Ego-Network thuc te quanh Super-Hub (top-35 lang gieng bac cao nhat + to mau Louvain, khong de nhan)
    hub_idx = int(key_players[0]["item_idx"])
    hub_nbrs = sorted(G_ii.neighbors(hub_idx), key=lambda n: -G_ii.degree(n))[:35]
    ego_nodes = [hub_idx] + hub_nbrs
    G_ego = G_ii.subgraph(ego_nodes).copy()
    pos_e = nx.spring_layout(G_ego, seed=42, k=0.78, iterations=120)
    # Center the layout around Super-Hub
    hx, hy = pos_e[hub_idx]
    pos_e = {n: (xy[0] - hx, xy[1] - hy) for n, xy in pos_e.items()}
    max_r = max((np.hypot(xy[0], xy[1]) for xy in pos_e.values()), default=1.0)
    pos_e = {n: (xy[0] / (max_r + 1e-9), xy[1] / (max_r + 1e-9)) for n, xy in pos_e.items()}

    comm_palette = ["#0D9488", "#2563EB", "#D97706", "#7C3AED", "#DB2777", "#059669"]
    present_comms = sorted({max(0, int(item_community[int(n)])) for n in hub_nbrs})
    ego_cols = [
        "#DC2626" if n == hub_idx else comm_palette[max(0, int(item_community[int(n)])) % len(comm_palette)]
        for n in G_ego.nodes()
    ]
    ego_sizes = [330 if n == hub_idx else max(65, min(190, G_ii.degree(n) * 0.42)) for n in G_ego.nodes()]

    nx.draw_networkx_edges(G_ego, pos_e, ax=ax2, edge_color="#CBD5E1", alpha=0.60, width=0.8)
    nx.draw_networkx_nodes(G_ego, pos_e, ax=ax2, node_color=ego_cols, node_size=ego_sizes,
                           edgecolors="#1E293B", linewidths=0.7)

    # Place labels cleanly OUTSIDE the node cloud with leader arrows so zero node/label overlap
    label_targets = [
        (hub_idx, f"{key_players[0]['asin']} (Hub)", (0.0, 1.30), "#DC2626"),
    ]
    outer_slots = [(-1.26, 0.92), (1.26, 0.92), (-1.28, -0.92), (1.28, -0.92)]
    used_slots = set()
    for n in hub_nbrs[:4]:
        px, py = pos_e[n]
        # Pick nearest unused outer corner slot to minimize crossing arrows
        best_s = min(
            [si for si in range(len(outer_slots)) if si not in used_slots],
            key=lambda si: (outer_slots[si][0] - px) ** 2 + (outer_slots[si][1] - py) ** 2,
        )
        used_slots.add(best_s)
        label_targets.append((n, id2item[n], outer_slots[best_s], "#1E293B"))

    for nd, txt_lbl, (lx, ly), ec_col in label_targets:
        px, py = pos_e[nd]
        ax2.annotate(
            txt_lbl,
            xy=(px, py),
            xytext=(lx, ly),
            ha="center",
            va="center",
            fontsize=6.9,
            fontweight="bold",
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.20", fc="white", ec=ec_col, lw=0.8, alpha=0.95),
            arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.8, shrinkA=3, shrinkB=5),
            zorder=10,
        )

    ax2.set_xlim(-1.68, 1.68)
    ax2.set_ylim(-1.24, 1.54)
    ax2.set_title(
        f"Ego-Network quanh Super-Hub {key_players[0]['asin']}\n({G_ego.number_of_nodes()} nút: Hub + Top-35 láng giềng bậc cao)",
        fontweight="bold", fontsize=9.3
    )
    ax2.scatter([], [], c="#DC2626", s=85, edgecolors="#1E293B", label="Super-Hub")
    for cid in present_comms:
        col_c = comm_palette[cid % len(comm_palette)]
        ax2.scatter([], [], c=col_c, s=62, edgecolors="#1E293B", label=f"Louvain C{cid + 1}")
    ax2.legend(fontsize=7.3, loc="upper center", bbox_to_anchor=(0.5, -0.02),
               ncol=min(4, 1 + len(present_comms)), frameon=True)
    ax2.axis("off")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig_sna_real_graph.png", dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close()

    print("[DONE] Da luu outputs/sna_stats.json va 3 bieu do SNA 300 DPI!")


if __name__ == "__main__":
    main()
