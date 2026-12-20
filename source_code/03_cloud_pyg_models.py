"""
03_cloud_pyg_models.py
Tang Cloud (PyTorch Geometric):
1. Huan luyen mo hinh chinh CloudLightGCN (3 lop LGConv, BPR Loss + L2 Regularization)
2. Huan luyen mo hinh GNN doi chung CloudGraphSAGE (2 lop SAGEConv, BPR Loss) de so sanh
   truc tiep giua 2 kien truc GNN theo yeu cau co so ly thuyet & thuc nghiem.
3. Xuat bang Global Item Embeddings cua LightGCN o 3 dinh dang nen: FP32, FP16, INT8 + Scale
   va do luong ti le tiet kiem bang thong so voi du lieu JSON tho.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import LGConv, SAGEConv

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
MODELS_DIR = OUT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


class CloudLightGCN(nn.Module):
    def __init__(self, num_users, num_items, emb_dim=64, num_layers=3):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.emb_dim = emb_dim
        self.embedding = nn.Embedding(num_users + num_items, emb_dim)
        nn.init.normal_(self.embedding.weight, std=0.1)
        self.convs = nn.ModuleList([LGConv() for _ in range(num_layers)])

    def get_all_embeddings(self, edge_index):
        x = self.embedding.weight
        embs = [x]
        for conv in self.convs:
            x = conv(x, edge_index)
            embs.append(x)
        out = torch.stack(embs, dim=1).mean(dim=1)
        return out[:self.num_users], out[self.num_users:]


class CloudGraphSAGE(nn.Module):
    def __init__(self, num_users, num_items, emb_dim=64):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.emb_dim = emb_dim
        self.embedding = nn.Embedding(num_users + num_items, emb_dim)
        nn.init.normal_(self.embedding.weight, std=0.1)
        self.conv1 = SAGEConv(emb_dim, emb_dim, aggr="mean")
        self.conv2 = SAGEConv(emb_dim, emb_dim, aggr="mean")

    def get_all_embeddings(self, edge_index):
        x0 = self.embedding.weight
        x1 = F.relu(self.conv1(x0, edge_index))
        x2 = self.conv2(x1, edge_index)
        out = (x0 + x1 + x2) / 3.0
        return out[:self.num_users], out[self.num_users:]


def evaluate_ranking(user_emb, item_emb, cands, k=10):
    scores = np.sum(user_emb[:, None, :] * item_emb[cands], axis=-1)
    ranks = np.sum(scores > scores[:, 0:1], axis=1) + 1
    recall = float(np.mean(ranks <= k))
    ndcg = float(np.mean(np.where(ranks <= k, 1.0 / np.log2(ranks + 1.0), 0.0)))
    return recall, ndcg


def quantize_int8(arr):
    max_abs = np.max(np.abs(arr), axis=1, keepdims=True) + 1e-8
    scale = max_abs / 127.0
    q_arr = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
    return q_arr, scale.astype(np.float16)


def train_cloud_gnn(model, model_name, edge_index, cloud_edges, user_pos_set,
                    num_users, num_items, val_cands, epochs=60, batch_size=16384,
                    lr=2e-2, reg_weight=1e-4, conv_reg_weight=0.0, device="cpu",
                    record_epoch_sec=30):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {"epoch": [], "bpr_loss": [], "val_recall10": [], "val_ndcg10": [], "elapsed_sec": []}
    n_edges = len(cloud_edges)
    t0 = time.time()

    best_ndcg = -1.0
    best_r10 = 0.0
    best_epoch = 0
    best_u, best_i = None, None
    elapsed_at_ref = None

    conv_params = [
        p for n, p in model.named_parameters()
        if "embedding" not in n and "bias" not in n and p.requires_grad
    ]

    for epoch in range(1, epochs + 1):
        model.train()
        perm = np.random.permutation(n_edges)
        total_loss, n_batches = 0.0, 0

        for start in range(0, n_edges, batch_size):
            idx = perm[start:start + batch_size]
            batch_u = cloud_edges[idx, 0]
            batch_pos = cloud_edges[idx, 1]
            batch_neg = np.random.randint(0, num_items, size=len(idx))
            # Fast collision repair (only ~0.15% collisions due to sparsity)
            for k_idx, u_val in enumerate(batch_u):
                if batch_neg[k_idx] in user_pos_set[u_val]:
                    while batch_neg[k_idx] in user_pos_set[u_val]:
                        batch_neg[k_idx] = np.random.randint(0, num_items)

            u_t = torch.tensor(batch_u, dtype=torch.long, device=device)
            pos_t = torch.tensor(batch_pos, dtype=torch.long, device=device)
            neg_t = torch.tensor(batch_neg, dtype=torch.long, device=device)

            optimizer.zero_grad()
            u_emb_all, i_emb_all = model.get_all_embeddings(edge_index)
            pos_scores = (u_emb_all[u_t] * i_emb_all[pos_t]).sum(dim=-1)
            neg_scores = (u_emb_all[u_t] * i_emb_all[neg_t]).sum(dim=-1)
            bpr_loss = -F.logsigmoid(pos_scores - neg_scores).mean()

            reg_loss = reg_weight * (
                model.embedding.weight[u_t].norm(2).pow(2) +
                model.embedding.weight[pos_t + num_users].norm(2).pow(2) +
                model.embedding.weight[neg_t + num_users].norm(2).pow(2)
            ) / len(idx)

            if conv_reg_weight > 0.0 and conv_params:
                conv_l2 = sum(p.pow(2).sum() for p in conv_params)
                reg_loss = reg_loss + conv_reg_weight * conv_l2

            (bpr_loss + reg_loss).backward()
            optimizer.step()
            total_loss += float(bpr_loss.item())
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
        if epoch == record_epoch_sec:
            elapsed_at_ref = round(time.time() - t0, 2)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                u_np, i_np = model.get_all_embeddings(edge_index)
                u_np = u_np.cpu().numpy().astype(np.float32)
                i_np = i_np.cpu().numpy().astype(np.float32)
            r10, n10 = evaluate_ranking(u_np, i_np, val_cands, k=10)
            history["epoch"].append(epoch)
            history["bpr_loss"].append(round(avg_loss, 5))
            history["val_recall10"].append(round(r10, 4))
            history["val_ndcg10"].append(round(n10, 4))
            history["elapsed_sec"].append(round(time.time() - t0, 2))
            print(f"  [{model_name}] Epoch {epoch:02d}/{epochs} | BPR Loss: {avg_loss:.4f} | "
                  f"Val R@10: {r10:.4f} | Val NDCG@10: {n10:.4f}", flush=True)
            if n10 > best_ndcg:
                best_ndcg = n10
                best_r10 = r10
                best_epoch = epoch
                best_u, best_i = u_np.copy(), i_np.copy()

    train_sec = round(time.time() - t0, 2)
    history["best_epoch"] = int(best_epoch)
    history["best_val_recall10"] = round(float(best_r10), 4)
    history["best_val_ndcg10"] = round(float(best_ndcg), 4)
    history["train_sec"] = train_sec
    history["lr"] = float(lr)
    history["epochs"] = int(epochs)
    history["emb_reg_weight"] = float(reg_weight)
    history["conv_reg_weight"] = float(conv_reg_weight)
    if elapsed_at_ref is not None:
        history[f"elapsed_at_ep{record_epoch_sec}_sec"] = elapsed_at_ref
    return best_u, best_i, history, train_sec


def run_hyperparam_and_optimizer_study(edge_index, cloud_edges, user_pos_set, num_users, num_items,
                                     val_cands, hist_lgcn_ref, sec_lgcn_ref, device="cpu"):
    """
    Khao sat bo toi uu (Adam / AdamW decoupled / SGD+Momentum) va Grid Search sieu tham so
    (so lop L, chieu d) cho LightGCN tang Cloud voi cung seed=42 (30 epoch), khong ghi de model chinh.
    Luu y:
      - best_val_recall10 duoc lay DUNG TAI best_epoch (= argmax val_ndcg10), khong lay max toan duong cong.
      - train_sec cua duong cong chuan 30 epoch duoc do truc tiep (khong uoc luong ti le tu 60 epoch).
      - AdamW tat manual reg_loss (reg_weight=0.0) de tranh double regularization voi decoupled weight_decay.
    """
    print("\n--- Khao sat bo toi uu & Grid Search sieu tham so Cloud LightGCN (30 epochs) ---", flush=True)
    eval_epochs = [e for e in hist_lgcn_ref["epoch"] if e <= 30]
    n_pts = len(eval_epochs)
    best_ep_idx = int(np.argmax(hist_lgcn_ref["val_ndcg10"][:n_pts]))
    measured_ep30_sec = hist_lgcn_ref.get("elapsed_at_ep30_sec")
    if measured_ep30_sec is None:
        ep_secs = hist_lgcn_ref.get("elapsed_sec", [])
        measured_ep30_sec = float(ep_secs[n_pts - 1]) if len(ep_secs) >= n_pts else float(sec_lgcn_ref)
    ref_curve = {
        "name": "Adam (lr=0.02, chuan)",
        "optimizer": "Adam",
        "lr": 0.02,
        "reg_mode": "manual_L2=1e-4",
        "layers": 3,
        "emb_dim": 64,
        "epoch": eval_epochs,
        "bpr_loss": hist_lgcn_ref["bpr_loss"][:n_pts],
        "val_recall10": hist_lgcn_ref["val_recall10"][:n_pts],
        "val_ndcg10": hist_lgcn_ref["val_ndcg10"][:n_pts],
        "best_epoch": int(eval_epochs[best_ep_idx]),
        "best_val_recall10": float(hist_lgcn_ref["val_recall10"][best_ep_idx]),
        "best_val_ndcg10": float(hist_lgcn_ref["val_ndcg10"][best_ep_idx]),
        "train_sec": round(float(measured_ep30_sec), 2),
        "item_emb_int8_kb": round((num_items * 64 + num_items * 2) / 1024.0, 2),
    }

    def run_variant(name, opt_name, lr, layers, emb_dim, epochs=30, batch_size=16384,
                    reg_weight=1e-4, weight_decay=0.0):
        torch.manual_seed(42)
        np.random.seed(42)
        model = CloudLightGCN(num_users, num_items, emb_dim=emb_dim, num_layers=layers).to(device)
        if opt_name == "Adam":
            optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)
            eff_reg = reg_weight
            reg_mode = f"manual_L2={reg_weight:g}"
        elif opt_name == "AdamW":
            # Decoupled weight decay ONLY (manual reg_loss disabled to avoid double regularization)
            wd = weight_decay if weight_decay > 0.0 else 1e-2
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
            eff_reg = 0.0
            reg_mode = f"decoupled_wd={wd:g} (no manual L2)"
        elif opt_name == "SGD":
            optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
            eff_reg = reg_weight
            reg_mode = f"manual_L2={reg_weight:g}"
        else:
            raise ValueError(f"Unsupported optimizer: {opt_name}")

        hist = {"epoch": [], "bpr_loss": [], "val_recall10": [], "val_ndcg10": []}
        n_edges = len(cloud_edges)
        t0 = time.time()
        best_n10, best_r10, best_ep = -1.0, 0.0, 0
        for epoch in range(1, epochs + 1):
            model.train()
            perm = np.random.permutation(n_edges)
            total_loss, n_batches = 0.0, 0
            for start in range(0, n_edges, batch_size):
                idx = perm[start:start + batch_size]
                batch_u = cloud_edges[idx, 0]
                batch_pos = cloud_edges[idx, 1]
                batch_neg = np.random.randint(0, num_items, size=len(idx))
                for k_idx, u_val in enumerate(batch_u):
                    if batch_neg[k_idx] in user_pos_set[u_val]:
                        while batch_neg[k_idx] in user_pos_set[u_val]:
                            batch_neg[k_idx] = np.random.randint(0, num_items)
                u_t = torch.tensor(batch_u, dtype=torch.long, device=device)
                pos_t = torch.tensor(batch_pos, dtype=torch.long, device=device)
                neg_t = torch.tensor(batch_neg, dtype=torch.long, device=device)
                optimizer.zero_grad()
                u_emb_all, i_emb_all = model.get_all_embeddings(edge_index)
                pos_scores = (u_emb_all[u_t] * i_emb_all[pos_t]).sum(dim=-1)
                neg_scores = (u_emb_all[u_t] * i_emb_all[neg_t]).sum(dim=-1)
                bpr_loss = -F.logsigmoid(pos_scores - neg_scores).mean()
                if eff_reg > 0.0:
                    reg_loss = eff_reg * (
                        model.embedding.weight[u_t].norm(2).pow(2) +
                        model.embedding.weight[pos_t + num_users].norm(2).pow(2) +
                        model.embedding.weight[neg_t + num_users].norm(2).pow(2)
                    ) / len(idx)
                    (bpr_loss + reg_loss).backward()
                else:
                    bpr_loss.backward()
                optimizer.step()
                total_loss += float(bpr_loss.item())
                n_batches += 1

            avg_loss = total_loss / max(n_batches, 1)
            if epoch == 1 or epoch % 5 == 0:
                model.eval()
                with torch.no_grad():
                    u_np, i_np = model.get_all_embeddings(edge_index)
                    u_np = u_np.cpu().numpy().astype(np.float32)
                    i_np = i_np.cpu().numpy().astype(np.float32)
                r10, n10 = evaluate_ranking(u_np, i_np, val_cands, k=10)
                hist["epoch"].append(epoch)
                hist["bpr_loss"].append(round(avg_loss, 5))
                hist["val_recall10"].append(round(r10, 4))
                hist["val_ndcg10"].append(round(n10, 4))
                if n10 > best_n10:
                    best_n10, best_r10, best_ep = n10, r10, epoch

        sec = round(time.time() - t0, 2)
        int8_kb = round((num_items * emb_dim + num_items * 2) / 1024.0, 2)
        print(f"  [Study: {name}] best_ep={best_ep:02d} | Val R@10={best_r10:.4f} | Val NDCG@10={best_n10:.4f} | {sec:.1f}s", flush=True)
        return {
            "name": name,
            "optimizer": opt_name,
            "lr": lr,
            "reg_mode": reg_mode,
            "layers": layers,
            "emb_dim": emb_dim,
            "epoch": hist["epoch"],
            "bpr_loss": hist["bpr_loss"],
            "val_recall10": hist["val_recall10"],
            "val_ndcg10": hist["val_ndcg10"],
            "best_epoch": int(best_ep),
            "best_val_recall10": round(float(best_r10), 4),
            "best_val_ndcg10": round(float(best_n10), 4),
            "train_sec": sec,
            "item_emb_int8_kb": int8_kb,
        }

    optimizer_study = [
        ref_curve,
        run_variant("Adam (lr=0.005)", "Adam", 0.005, 3, 64),
        run_variant("AdamW (lr=0.02, wd=1e-2, decoupled)", "AdamW", 0.02, 3, 64, weight_decay=1e-2),
        run_variant("SGD+Mom (lr=0.5)", "SGD", 0.5, 3, 64),
    ]
    grid_study = [
        run_variant("L=1, d=64", "Adam", 0.02, 1, 64),
        run_variant("L=2, d=64", "Adam", 0.02, 2, 64),
        {**ref_curve, "name": "L=3, d=64 (Chuan)"},
        run_variant("L=4, d=64", "Adam", 0.02, 4, 64),
        run_variant("L=3, d=32", "Adam", 0.02, 3, 32),
        run_variant("L=3, d=128", "Adam", 0.02, 3, 128),
    ]
    tuning = {
        "epochs": 30,
        "adam_params": "betas=(0.9, 0.999), eps=1e-8, L2_reg=1e-4, batch_size=16384",
        "adamw_note": "Decoupled weight_decay=1e-2 ONLY (manual BPR reg_loss disabled to avoid double regularization).",
        "best_recall_note": "best_val_recall10 is strictly recorded AT best_epoch (= argmax val_ndcg10).",
        "optimizer_study": optimizer_study,
        "grid_study": grid_study,
    }
    with open(OUT_DIR / "hyperparam_tuning.json", "w", encoding="utf-8") as f:
        json.dump(tuning, f, indent=2, ensure_ascii=False)
    print("[DONE] Da luu outputs/hyperparam_tuning.json!")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-study", action="store_true")
    parser.add_argument("--sage-lr-grid", action="store_true", default=True)
    args = parser.parse_args()

    seed = args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[STEP 3 - Cloud PyG] Thiet bi huan luyen: {device} | seed={seed}")

    data = np.load(DATA_DIR / "processed_data.npz")
    with open(DATA_DIR / "meta_stats.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    num_users = meta["num_users"]
    num_items = meta["num_items"]
    cloud_edges = data["cloud_edges"]
    val_cands = data["val_cands"]
    item_neighbors = data["item_neighbors"]

    src_u = torch.tensor(cloud_edges[:, 0], dtype=torch.long)
    dst_i = torch.tensor(cloud_edges[:, 1] + num_users, dtype=torch.long)
    edge_index = torch.stack([
        torch.cat([src_u, dst_i]),
        torch.cat([dst_i, src_u])
    ], dim=0).to(device)

    user_pos_set = [set() for _ in range(num_users)]
    for u, i in cloud_edges:
        user_pos_set[u].add(int(i))

    EMB_DIM = 64
    EPOCHS = 60

    # 1. Huan luyen LightGCN (Mo hinh Cloud chinh)
    print(f"\n--- Huan luyen Cloud LightGCN (PyTorch Geometric LGConv, 3 lop, {EPOCHS} epochs) ---", flush=True)
    lgcn = CloudLightGCN(num_users, num_items, emb_dim=EMB_DIM, num_layers=3).to(device)
    u_lgcn, i_lgcn, hist_lgcn, sec_lgcn = train_cloud_gnn(
        lgcn, "LightGCN", edge_index, cloud_edges, user_pos_set,
        num_users, num_items, val_cands, epochs=EPOCHS, batch_size=16384,
        lr=2e-2, reg_weight=1e-4, conv_reg_weight=0.0, device=device, record_epoch_sec=30
    )

    # 2. Huan luyen GraphSAGE cong bang (cung 60 epochs, L2 reg cho ca SAGEConv weights, tinh chinh lr tren Val)
    print(f"\n--- Huan luyen Cloud GraphSAGE cong bang (SAGEConv 2 lop, {EPOCHS} epochs, emb+conv L2) ---", flush=True)
    sage_lr_trials = []
    best_sage_pack = None
    candidate_lrs = [5e-3, 1e-2, 2e-2] if args.sage_lr_grid else [1e-2]
    for lr_cand in candidate_lrs:
        torch.manual_seed(seed)
        np.random.seed(seed)
        sage_c = CloudGraphSAGE(num_users, num_items, emb_dim=EMB_DIM).to(device)
        u_c, i_c, h_c, sec_c = train_cloud_gnn(
            sage_c, f"GraphSAGE(lr={lr_cand:g})", edge_index, cloud_edges, user_pos_set,
            num_users, num_items, val_cands, epochs=EPOCHS, batch_size=16384,
            lr=lr_cand, reg_weight=1e-4, conv_reg_weight=1e-4, device=device, record_epoch_sec=30
        )
        sage_lr_trials.append({
            "lr": lr_cand,
            "best_epoch": h_c["best_epoch"],
            "best_val_recall10": h_c["best_val_recall10"],
            "best_val_ndcg10": h_c["best_val_ndcg10"],
            "train_sec": sec_c,
        })
        if best_sage_pack is None or h_c["best_val_ndcg10"] > best_sage_pack[2]["best_val_ndcg10"]:
            best_sage_pack = (u_c, i_c, h_c, sec_c)

    u_sage, i_sage, hist_sage, sec_sage = best_sage_pack
    hist_sage["lr_tuning_trials"] = sage_lr_trials
    print(f"  [GraphSAGE selected] lr={hist_sage['lr']} | best_ep={hist_sage['best_epoch']} | "
          f"Val R@10={hist_sage['best_val_recall10']:.4f} | Val NDCG@10={hist_sage['best_val_ndcg10']:.4f}", flush=True)

    # Luu Global Embeddings
    i_fp16 = i_lgcn.astype(np.float16)
    i_int8, i_scale = quantize_int8(i_lgcn)

    np.save(MODELS_DIR / "cloud_user_emb_fp32.npy", u_lgcn)
    np.save(MODELS_DIR / "cloud_item_emb_fp32.npy", i_lgcn)
    np.save(MODELS_DIR / "cloud_item_emb_fp16.npy", i_fp16)
    np.savez_compressed(MODELS_DIR / "cloud_item_emb_int8.npz", q=i_int8, scale=i_scale)

    np.save(MODELS_DIR / "cloud_sage_user_emb_fp32.npy", u_sage)
    np.save(MODELS_DIR / "cloud_sage_item_emb_fp32.npy", i_sage)

    # So sanh dung luong apples-to-apples (Raw JSON, .json.gz, Binary 12B, Item Emb FP32/16/INT8, item_neighbors)
    raw_bytes = meta["raw_data_bytes_kept"]
    fp32_bytes = int(i_lgcn.nbytes)
    fp16_bytes = int(i_fp16.nbytes)
    int8_bytes = int(i_int8.nbytes + i_scale.nbytes)
    nbr_int32_bytes = int(item_neighbors.astype(np.int32).nbytes)
    nbr_int16_bytes = int(item_neighbors.astype(np.int16).nbytes) if num_items < 32767 else nbr_int32_bytes
    nbr_npz_path = MODELS_DIR / "item_neighbors_compact.npz"
    np.savez_compressed(nbr_npz_path, neighbors=item_neighbors.astype(np.int16 if num_items < 32767 else np.int32))
    nbr_npz_bytes = int(nbr_npz_path.stat().st_size)

    size_stats = {
        "emb_dim": EMB_DIM,
        "num_items": num_items,
        "lgcn_train_sec": sec_lgcn,
        "sage_train_sec": sec_sage,
        "sage_selected_lr": hist_sage["lr"],
        "raw_data_kb": round(raw_bytes / 1024, 2),
        "raw_data_mb": round(raw_bytes / (1024 * 1024), 2),
        "raw_gz_kept_kb": meta.get("raw_gz_kb_kept"),
        "raw_gz_full_kb": round(meta.get("raw_gz_bytes_full", 0) / 1024, 2),
        "binary_tuple_kept_12b_kb": meta.get("binary_tuple_kb_kept_12b"),
        "binary_tuple_cloud_12b_kb": meta.get("binary_tuple_kb_cloud_12b"),
        "item_emb_fp32_kb": round(fp32_bytes / 1024, 2),
        "item_emb_fp16_kb": round(fp16_bytes / 1024, 2),
        "item_emb_int8_kb": round(int8_bytes / 1024, 2),
        "item_neighbors_int32_kb": round(nbr_int32_bytes / 1024, 2),
        "item_neighbors_int16_kb": round(nbr_int16_bytes / 1024, 2),
        "item_neighbors_npz_kb": round(nbr_npz_bytes / 1024, 2),
        "saving_fp32_pct": round(100.0 * (1.0 - fp32_bytes / raw_bytes), 2),
        "saving_fp16_pct": round(100.0 * (1.0 - fp16_bytes / raw_bytes), 2),
        "saving_int8_pct": round(100.0 * (1.0 - int8_bytes / raw_bytes), 2),
    }

    with open(OUT_DIR / "cloud_train_history.json", "w", encoding="utf-8") as f:
        json.dump({"seed": seed, "lightgcn": hist_lgcn, "graphsage": hist_sage}, f, indent=2)
    with open(OUT_DIR / "size_comparison.json", "w", encoding="utf-8") as f:
        json.dump(size_stats, f, indent=2)

    if not args.skip_study:
        run_hyperparam_and_optimizer_study(
            edge_index, cloud_edges, user_pos_set, num_users, num_items,
            val_cands, hist_lgcn, sec_lgcn, device=device
        )

    print("\n[DONE] Hoan tat huan luyen Cloud LightGCN & GraphSAGE (PyG)!")
    print(f"       Raw JSON (tap loc): {size_stats['raw_data_kb']:,.2f} KB ({size_stats['raw_data_mb']} MB)")
    if size_stats["raw_gz_kept_kb"] is not None:
        print(f"       Gzip JSON (tap loc): {size_stats['raw_gz_kept_kb']:,.2f} KB | Binary 12B (kept): {size_stats['binary_tuple_kept_12b_kb']:,.2f} KB")
    print(f"       Item Emb FP32     : {size_stats['item_emb_fp32_kb']:,.2f} KB (giam {size_stats['saving_fp32_pct']}%)")
    print(f"       Item Emb FP16     : {size_stats['item_emb_fp16_kb']:,.2f} KB (giam {size_stats['saving_fp16_pct']}%)")
    print(f"       Item Emb INT8     : {size_stats['item_emb_int8_kb']:,.2f} KB (giam {size_stats['saving_int8_pct']}%)")
    print(f"       item_neighbors    : int32={size_stats['item_neighbors_int32_kb']:.2f} KB | int16={size_stats['item_neighbors_int16_kb']:.2f} KB | npz={size_stats['item_neighbors_npz_kb']:.2f} KB")


if __name__ == "__main__":
    main()
