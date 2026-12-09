"""
03_cloud_pyg_models.py
Tang Cloud (PyTorch Geometric):
1. Huan luyen mo hinh chinh CloudLightGCN (3 lop LGConv, BPR Loss + L2 Regularization)
2. Huan luyen mo hinh GNN doi chung CloudGraphSAGE (2 lop SAGEConv, BPR Loss) de so sanh
   truc tiep giua 2 kien truc GNN theo yeu cau co so ly thuyet & thuc nghiem.
3. Xuat bang Global Item Embeddings cua LightGCN o 3 dinh dang nen: FP32, FP16, INT8 + Scale
   va do luong ti le tiet kiem bang thong so voi du lieu JSON tho.
"""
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
                    lr=2e-2, reg_weight=1e-4, device="cpu"):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = {"epoch": [], "bpr_loss": [], "val_recall10": [], "val_ndcg10": []}
    n_edges = len(cloud_edges)
    t0 = time.time()

    best_ndcg = -1.0
    best_r10 = 0.0
    best_epoch = 0
    best_u, best_i = None, None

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

            (bpr_loss + reg_loss).backward()
            optimizer.step()
            total_loss += float(bpr_loss.item())
            n_batches += 1

        avg_loss = total_loss / max(n_batches, 1)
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
    return best_u, best_i, history, train_sec


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[STEP 3 - Cloud PyG] Thiet bi huan luyen: {device}")

    data = np.load(DATA_DIR / "processed_data.npz")
    with open(DATA_DIR / "meta_stats.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    num_users = meta["num_users"]
    num_items = meta["num_items"]
    cloud_edges = data["cloud_edges"]
    val_cands = data["val_cands"]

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

    # 1. Huan luyen LightGCN (Mo hinh Cloud chinh)
    print("\n--- Huan luyen Cloud LightGCN (PyTorch Geometric LGConv, 3 lop) ---", flush=True)
    lgcn = CloudLightGCN(num_users, num_items, emb_dim=EMB_DIM, num_layers=3).to(device)
    u_lgcn, i_lgcn, hist_lgcn, sec_lgcn = train_cloud_gnn(
        lgcn, "LightGCN", edge_index, cloud_edges, user_pos_set,
        num_users, num_items, val_cands, epochs=60, batch_size=16384, lr=2e-2, reg_weight=1e-4, device=device
    )

    # 2. Huan luyen GraphSAGE (Mo hinh GNN doi chung)
    print("\n--- Huan luyen Cloud GraphSAGE (PyTorch Geometric SAGEConv, 2 lop) ---", flush=True)
    torch.manual_seed(42)
    np.random.seed(42)
    sage = CloudGraphSAGE(num_users, num_items, emb_dim=EMB_DIM).to(device)
    u_sage, i_sage, hist_sage, sec_sage = train_cloud_gnn(
        sage, "GraphSAGE", edge_index, cloud_edges, user_pos_set,
        num_users, num_items, val_cands, epochs=45, batch_size=16384, lr=1e-2, reg_weight=1e-4, device=device
    )

    # Luu Global Embeddings
    i_fp16 = i_lgcn.astype(np.float16)
    i_int8, i_scale = quantize_int8(i_lgcn)

    np.save(MODELS_DIR / "cloud_user_emb_fp32.npy", u_lgcn)
    np.save(MODELS_DIR / "cloud_item_emb_fp32.npy", i_lgcn)
    np.save(MODELS_DIR / "cloud_item_emb_fp16.npy", i_fp16)
    np.savez_compressed(MODELS_DIR / "cloud_item_emb_int8.npz", q=i_int8, scale=i_scale)

    np.save(MODELS_DIR / "cloud_sage_user_emb_fp32.npy", u_sage)
    np.save(MODELS_DIR / "cloud_sage_item_emb_fp32.npy", i_sage)

    # So sanh dung luong Raw JSON (tap loc) vs Global Item Embeddings (FP32 / FP16 / INT8)
    raw_bytes = meta["raw_data_bytes_kept"]
    fp32_bytes = int(i_lgcn.nbytes)
    fp16_bytes = int(i_fp16.nbytes)
    int8_bytes = int(i_int8.nbytes + i_scale.nbytes)

    size_stats = {
        "emb_dim": EMB_DIM,
        "num_items": num_items,
        "lgcn_train_sec": sec_lgcn,
        "sage_train_sec": sec_sage,
        "raw_data_kb": round(raw_bytes / 1024, 2),
        "raw_data_mb": round(raw_bytes / (1024 * 1024), 2),
        "item_emb_fp32_kb": round(fp32_bytes / 1024, 2),
        "item_emb_fp16_kb": round(fp16_bytes / 1024, 2),
        "item_emb_int8_kb": round(int8_bytes / 1024, 2),
        "saving_fp32_pct": round(100.0 * (1.0 - fp32_bytes / raw_bytes), 2),
        "saving_fp16_pct": round(100.0 * (1.0 - fp16_bytes / raw_bytes), 2),
        "saving_int8_pct": round(100.0 * (1.0 - int8_bytes / raw_bytes), 2),
    }

    with open(OUT_DIR / "cloud_train_history.json", "w", encoding="utf-8") as f:
        json.dump({"lightgcn": hist_lgcn, "graphsage": hist_sage}, f, indent=2)
    with open(OUT_DIR / "size_comparison.json", "w", encoding="utf-8") as f:
        json.dump(size_stats, f, indent=2)

    print("\n[DONE] Hoan tat huan luyen Cloud LightGCN & GraphSAGE (PyG)!")
    print(f"       Raw JSON (tap loc): {size_stats['raw_data_kb']:,.2f} KB ({size_stats['raw_data_mb']} MB)")
    print(f"       Item Emb FP32     : {size_stats['item_emb_fp32_kb']:,.2f} KB (giam {size_stats['saving_fp32_pct']}%)")
    print(f"       Item Emb FP16     : {size_stats['item_emb_fp16_kb']:,.2f} KB (giam {size_stats['saving_fp16_pct']}%)")
    print(f"       Item Emb INT8     : {size_stats['item_emb_int8_kb']:,.2f} KB (giam {size_stats['saving_int8_pct']}%)")


if __name__ == "__main__":
    main()
