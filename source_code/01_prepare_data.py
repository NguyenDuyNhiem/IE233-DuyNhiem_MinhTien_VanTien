"""
01_prepare_data.py
Tien xu ly du lieu thuc te Amazon Digital Music 5-core (UCSD Amazon Review Data 2018),
ket hop metadata san pham, phan chia theo truc thoi gian (Temporal Split),
xay dung do thi toan cuc (Cloud Global Graph & Item-Item Graph) va do thi con cuc bo
(Device Local Subgraph 1-hop / 2-hop), dong thoi do luong dung luong du lieu tho (Raw JSON).
"""
import os
import gzip
import json
import html
import argparse
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUT_DIR = BASE_DIR / "outputs"
MODELS_DIR = OUT_DIR / "models"
FIG_DIR = OUT_DIR / "figures"

DATA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


def resolve_data_path(raw_path):
    p = Path(raw_path)
    return p if p.is_absolute() or p.exists() else (BASE_DIR / p)


def load_metadata(meta_path):
    """Doc file meta_Digital_Music.json.gz de lay ten san pham va nghe si (brand) khi co."""
    meta_map = {}
    if not os.path.exists(meta_path):
        return meta_map
    with gzip.open(meta_path, "rt", encoding="utf-8") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            asin = rec.get("asin")
            if not asin:
                continue
            title = html.unescape(str(rec.get("title", "")).strip())
            brand = html.unescape(str(rec.get("brand", "")).strip())
            if title and len(title) < 180 and "<" not in title:
                meta_map[asin] = {
                    "title": title,
                    "brand": brand if brand and len(brand) < 80 else ""
                }
    return meta_map


def load_amazon_reviews(filepath):
    """Doc toan bo tap Amazon Digital_Music_5.json.gz va thong ke du lieu goc."""
    user_events = defaultdict(list)
    item_styles = defaultdict(Counter)
    item_summaries = defaultdict(list)
    item_ratings = defaultdict(list)
    style_counts = Counter()
    year_counts = Counter()
    rating_counts = Counter()

    raw_bytes_total = 0
    total_records = 0
    missing_fields = 0
    sample_records = []

    with gzip.open(filepath, "rt", encoding="utf-8") as f:
        for line in f:
            b_len = len(line.encode("utf-8"))
            raw_bytes_total += b_len
            total_records += 1
            rec = json.loads(line)

            uid = rec.get("reviewerID")
            iid = rec.get("asin")
            ts = rec.get("unixReviewTime")
            if not uid or not iid or ts is None:
                missing_fields += 1
                continue

            rating = float(rec.get("overall", 5.0))
            rating_counts[int(round(rating))] += 1
            item_ratings[iid].append(rating)

            st = rec.get("style")
            fmt = "Unknown"
            if isinstance(st, dict) and "Format:" in st:
                fmt = str(st["Format:"]).strip()
            style_counts[fmt] += 1
            item_styles[iid][fmt] += 1

            rt = str(rec.get("reviewTime", ""))
            if "," in rt:
                yr = rt.split(",")[-1].strip()
                if yr.isdigit():
                    year_counts[int(yr)] += 1

            summary = str(rec.get("summary", "")).strip()
            if summary and len(item_summaries[iid]) < 5:
                item_summaries[iid].append(summary)

            review_text = str(rec.get("reviewText", "")).strip()
            user_events[uid].append((int(ts), iid, rating, fmt, b_len))

            if len(sample_records) < 5 and len(review_text) > 25:
                sample_records.append({
                    "reviewerID": uid,
                    "asin": iid,
                    "unixReviewTime": int(ts),
                    "reviewTime": rt,
                    "overall": rating,
                    "format": fmt,
                    "summary": summary[:60],
                    "reviewText": review_text[:85] + ("..." if len(review_text) > 85 else ""),
                    "bytes": b_len
                })

    raw_stats = {
        "total_records": total_records,
        "missing_fields": missing_fields,
        "raw_users": len(user_events),
        "raw_items": len(item_ratings),
        "raw_uncompressed_bytes": raw_bytes_total,
        "raw_uncompressed_mb": round(raw_bytes_total / (1024 * 1024), 2),
        "avg_bytes_per_record": round(raw_bytes_total / max(total_records, 1), 2),
        "style_distribution": dict(style_counts.most_common(6)),
        "rating_distribution": {str(k): int(v) for k, v in sorted(rating_counts.items())},
        "year_distribution": {str(k): int(v) for k, v in sorted(year_counts.items())},
        "sample_records": sample_records
    }
    return user_events, item_styles, item_summaries, item_ratings, raw_stats


def build_item_item_graph(cloud_user_items, num_items, top_k=5):
    """Xay dung Global Item-Item Graph (Cloud Knowledge) tu tan suat dong xuat hien."""
    cooccur = defaultdict(Counter)
    for items in cloud_user_items.values():
        uniq = list(set(items))
        if len(uniq) > 120:
            uniq = uniq[-120:]
        for i in range(len(uniq)):
            a = uniq[i]
            for j in range(i + 1, len(uniq)):
                b = uniq[j]
                cooccur[a][b] += 1
                cooccur[b][a] += 1

    item_neighbors = np.full((num_items, top_k), -1, dtype=np.int32)
    directed_ii_links = 0
    undirected_ii_pairs = set()
    for iid, cnt in cooccur.items():
        top_nbrs = [nbr for nbr, _ in cnt.most_common(top_k)]
        for k, nbr in enumerate(top_nbrs):
            item_neighbors[iid, k] = nbr
            directed_ii_links += 1
            if iid != int(nbr):
                undirected_ii_pairs.add((min(iid, int(nbr)), max(iid, int(nbr))))
    return item_neighbors, len(undirected_ii_pairs), directed_ii_links


def build_local_subgraphs(seq, item_neighbors, max_1hop=5, max_2hop=12):
    """
    Tao Local Subgraph 1-hop (cac san pham vua tuong tac gan nhat) va 2-hop
    (mo rong lang gieng tu Global Item-Item Graph) kem trong so suy giam thoi gian.
    """
    recent = seq[-max_1hop:]
    n = len(recent)

    h1_ids = np.full(max_1hop, -1, dtype=np.int32)
    h1_w = np.zeros(max_1hop, dtype=np.float32)
    for idx, iid in enumerate(recent):
        age = (n - 1) - idx
        h1_ids[idx] = iid
        h1_w[idx] = np.exp(-0.45 * age)

    h2_ids = np.full(max_2hop, -1, dtype=np.int32)
    h2_w = np.zeros(max_2hop, dtype=np.float32)
    seen = set()
    ptr = 0

    for idx in range(n):
        iid = h1_ids[idx]
        if iid != -1 and ptr < max_2hop:
            h2_ids[ptr] = iid
            h2_w[ptr] = h1_w[idx]
            seen.add(int(iid))
            ptr += 1

    for idx in range(n - 1, -1, -1):
        iid = h1_ids[idx]
        w_parent = h1_w[idx]
        for nbr in item_neighbors[iid]:
            if nbr != -1 and int(nbr) not in seen and ptr < max_2hop:
                h2_ids[ptr] = nbr
                h2_w[ptr] = 0.55 * w_parent
                seen.add(int(nbr))
                ptr += 1
            if ptr >= max_2hop:
                break
        if ptr >= max_2hop:
            break

    return h1_ids, h1_w, h2_ids, h2_w


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="data/Digital_Music_5.json.gz")
    parser.add_argument("--meta", type=str, default="data/meta_Digital_Music.json.gz")
    parser.add_argument("--min-inter", type=int, default=8,
                        help="So tuong tac san pham duy nhat toi thieu moi user")
    parser.add_argument("--n-neg", type=int, default=99,
                        help="So mau am moi truy van danh gia Top-K (1 duong + 99 am = 100 ung vien)")
    args = parser.parse_args()

    input_path = resolve_data_path(args.input)
    meta_path = resolve_data_path(args.meta)

    print(f"[STEP 1] Doc du lieu thuc te: {input_path}")
    meta_map = load_metadata(str(meta_path))
    user_events, item_styles, item_summaries, item_ratings, raw_stats = load_amazon_reviews(str(input_path))

    print(f"         Goc: {raw_stats['total_records']:,} reviews | {raw_stats['raw_users']:,} users | "
          f"{raw_stats['raw_items']:,} items | {raw_stats['raw_uncompressed_mb']} MB")

    # Khu trung lap (user, item) giu lan tuong tac dau tien theo thoi gian, loc user >= min_inter
    dedup_users = {}
    dedup_bytes = 0
    duplicate_pairs = 0

    for uid, evs in user_events.items():
        evs_sorted = sorted(evs, key=lambda x: x[0])
        seen = set()
        seq = []
        seq_bytes = 0
        for ts, iid, rating, fmt, b_len in evs_sorted:
            if iid in seen:
                duplicate_pairs += 1
                continue
            seen.add(iid)
            seq.append((ts, iid, rating, fmt, b_len))
            seq_bytes += b_len
        if len(seq) >= args.min_inter:
            dedup_users[uid] = seq
            dedup_bytes += seq_bytes

    # Dam bao cac item trong Val/Test da xuat hien it nhat 1 lan trong tap Cloud (Warm-Item protocol)
    # Chia tam thoi theo thoi gian: [:-2] la Cloud, [-2] la Val, [-1] la Test
    # Nhung de Device-Cloud co lich su cuc bo rieng chua tung co trong Cloud:
    # Cloud = seq[:-3], Device thay seq[:-2] khi du doan Val = seq[-2],
    # Device thay seq[:-1] khi du doan Test = seq[-1].
    # Loc de tat ca item trong seq[-3:] deu thuoc danh muc item co tren Cloud.
    # Loc diem bat dong (fixed-point) de dam bao moi user giu >= min_inter tuong tac
    # VA moi item con lai (ke ca trong Val/Test) deu xuat hien >= 2 lan trong tap Cloud ([:-3]).
    valid_users = dict(dedup_users)
    warm_filter_rounds = 0
    while True:
        warm_filter_rounds += 1
        cloud_item_counts = Counter()
        for seq in valid_users.values():
            for _, iid, _, _, _ in seq[:-3]:
                cloud_item_counts[iid] += 1

        next_users = {}
        for uid, seq in valid_users.items():
            filtered_seq = [e for e in seq if cloud_item_counts[e[1]] >= 2]
            if len(filtered_seq) >= args.min_inter:
                next_users[uid] = filtered_seq

        if (
            len(next_users) == len(valid_users)
            and sum(len(s) for s in next_users.values()) == sum(len(s) for s in valid_users.values())
        ):
            valid_users = next_users
            break
        valid_users = next_users

    user_keys = sorted(valid_users.keys())
    item_set = sorted({e[1] for u in user_keys for e in valid_users[u]})
    user2id = {u: idx for idx, u in enumerate(user_keys)}
    item2id = {i: idx for idx, i in enumerate(item_set)}

    num_users = len(user2id)
    num_items = len(item2id)

    # Tinh dung luong du lieu tho thuc te (exact byte sum) cua dung cac ban ghi duoc giu lai
    kept_interactions = sum(len(valid_users[u]) for u in user_keys)
    kept_raw_bytes = int(sum(e[4] for u in user_keys for e in valid_users[u]))

    # Chi dung rating tu tap Cloud ([:-3]) de tranh ro ri thong tin Val/Test cho baseline Device-Only
    cloud_item_ratings = defaultdict(list)
    for u_str in user_keys:
        for _, asin, rating, _, _ in valid_users[u_str][:-3]:
            cloud_item_ratings[asin].append(rating)

    # Xay dung Temporal Split
    cloud_edges = []
    cloud_user_items = {}
    all_user_items = {}
    val_targets = np.zeros(num_users, dtype=np.int32)
    test_targets = np.zeros(num_users, dtype=np.int32)
    val_recent_seqs = []
    test_recent_seqs = []
    user_cloud_lens = []
    user_total_lens = []

    for u_str in user_keys:
        uid = user2id[u_str]
        seq_ids = [item2id[e[1]] for e in valid_users[u_str]]
        all_user_items[uid] = set(seq_ids)
        user_total_lens.append(len(seq_ids))

        cloud_seq = seq_ids[:-3]
        cloud_user_items[uid] = cloud_seq
        user_cloud_lens.append(len(cloud_seq))
        for iid in cloud_seq:
            cloud_edges.append((uid, iid))

        val_recent_seqs.append(seq_ids[:-2])
        val_targets[uid] = seq_ids[-2]

        test_recent_seqs.append(seq_ids[:-1])
        test_targets[uid] = seq_ids[-1]

    cloud_edges_arr = np.array(cloud_edges, dtype=np.int32)
    cloud_item_deg = np.bincount(cloud_edges_arr[:, 1], minlength=num_items)
    min_cloud_item_deg = int(cloud_item_deg.min())
    assert min_cloud_item_deg >= 2, f"Warm-Item violated: min_cloud_item_deg={min_cloud_item_deg}"
    print(f"         Sau loc diem bat dong ({warm_filter_rounds} vong, min_inter={args.min_inter}, min_cloud_deg={min_cloud_item_deg}): "
          f"{num_users:,} Users (Devices) | {num_items:,} Items | {kept_interactions:,} interactions ({len(cloud_edges_arr):,} Cloud edges)")

    # Xay dung Global Item-Item Graph
    item_neighbors, total_ii_undirected, total_ii_directed = build_item_item_graph(cloud_user_items, num_items, top_k=5)
    print(f"         Global Item-Item Graph: {total_ii_undirected:,} canh vo huong ({total_ii_directed:,} lien ket top-5 co huong)")

    # Xay dung Local Subgraph 1-hop & 2-hop
    MAX_1HOP, MAX_2HOP = 5, 12
    val_h1_ids = np.zeros((num_users, MAX_1HOP), dtype=np.int32)
    val_h1_w = np.zeros((num_users, MAX_1HOP), dtype=np.float32)
    val_h2_ids = np.zeros((num_users, MAX_2HOP), dtype=np.int32)
    val_h2_w = np.zeros((num_users, MAX_2HOP), dtype=np.float32)

    test_h1_ids = np.zeros((num_users, MAX_1HOP), dtype=np.int32)
    test_h1_w = np.zeros((num_users, MAX_1HOP), dtype=np.float32)
    test_h2_ids = np.zeros((num_users, MAX_2HOP), dtype=np.int32)
    test_h2_w = np.zeros((num_users, MAX_2HOP), dtype=np.float32)

    for uid in range(num_users):
        val_h1_ids[uid], val_h1_w[uid], val_h2_ids[uid], val_h2_w[uid] = build_local_subgraphs(
            val_recent_seqs[uid], item_neighbors, MAX_1HOP, MAX_2HOP
        )
        test_h1_ids[uid], test_h1_w[uid], test_h2_ids[uid], test_h2_w[uid] = build_local_subgraphs(
            test_recent_seqs[uid], item_neighbors, MAX_1HOP, MAX_2HOP
        )

    # Lay mau 99 ung vien am co dinh (seed=42) cho Val va Test
    rng = np.random.default_rng(42)
    val_cands = np.zeros((num_users, 1 + args.n_neg), dtype=np.int32)
    test_cands = np.zeros((num_users, 1 + args.n_neg), dtype=np.int32)

    for uid in range(num_users):
        seen = all_user_items[uid]
        val_cands[uid, 0] = val_targets[uid]
        test_cands[uid, 0] = test_targets[uid]

        nv, nt = set(), set()
        while len(nv) < args.n_neg:
            c = int(rng.integers(0, num_items))
            if c not in seen:
                nv.add(c)
        while len(nt) < args.n_neg:
            c = int(rng.integers(0, num_items))
            if c not in seen:
                nt.add(c)
        val_cands[uid, 1:] = list(nv)
        test_cands[uid, 1:] = list(nt)

    # Tao nhan doc duoc (title / format / summary) cho tung item de dung cho Case Study & Demo
    item_labels = []
    item_formats = []
    matched_meta_count = 0
    for asin in item_set:
        fmt = item_styles[asin].most_common(1)[0][0] if item_styles[asin] else "MP3 Music"
        item_formats.append(fmt)
        if asin in meta_map:
            matched_meta_count += 1
            t = meta_map[asin]["title"]
            b = meta_map[asin]["brand"]
            lbl = f"{t} ({b})" if b and b.lower() not in t.lower() else t
        else:
            sums = item_summaries.get(asin, [])
            hint = sums[0][:42] if sums else "Digital Music Track"
            lbl = f"{asin} [{fmt}] — {hint}"
        item_labels.append(lbl[:90])

    # Ma hoa dac trung noi dung don gian cho baseline Device-Only (Format one-hot + avg rating + popularity)
    fmt_vocab = sorted(list(set(item_formats)))
    fmt2idx = {f: i for i, f in enumerate(fmt_vocab)}
    item_content_feat = np.zeros((num_items, len(fmt_vocab) + 2), dtype=np.float32)
    item_cloud_pop = np.bincount(cloud_edges_arr[:, 1], minlength=num_items).astype(np.float32)
    item_cloud_pop_norm = np.log1p(item_cloud_pop) / (np.log1p(item_cloud_pop.max()) + 1e-8)

    for idx, asin in enumerate(item_set):
        item_content_feat[idx, fmt2idx[item_formats[idx]]] = 1.0
        avg_r = float(np.mean(cloud_item_ratings[asin])) / 5.0 if cloud_item_ratings[asin] else 0.8
        item_content_feat[idx, len(fmt_vocab)] = avg_r
        item_content_feat[idx, len(fmt_vocab) + 1] = item_cloud_pop_norm[idx]

    np.savez_compressed(
        str(DATA_DIR / "processed_data.npz"),
        cloud_edges=cloud_edges_arr,
        val_h1_ids=val_h1_ids, val_h1_w=val_h1_w,
        val_h2_ids=val_h2_ids, val_h2_w=val_h2_w,
        test_h1_ids=test_h1_ids, test_h1_w=test_h1_w,
        test_h2_ids=test_h2_ids, test_h2_w=test_h2_w,
        val_cands=val_cands, test_cands=test_cands,
        item_neighbors=item_neighbors,
        item_content_feat=item_content_feat,
        item_cloud_pop=item_cloud_pop
    )

    meta = {
        "data_source": "Amazon Product Data — Digital Music 5-core (UCSD 2018)",
        "raw_stats": raw_stats,
        "duplicate_pairs_removed": duplicate_pairs,
        "min_inter_threshold": args.min_inter,
        "warm_filter_rounds": warm_filter_rounds,
        "min_cloud_item_degree": min_cloud_item_deg,
        "num_users": num_users,
        "num_items": num_items,
        "matched_meta_titles": matched_meta_count,
        "total_kept_interactions": int(kept_interactions),
        "num_cloud_edges": int(len(cloud_edges_arr)),
        "num_val_queries": num_users,
        "num_test_queries": num_users,
        "num_item_item_edges": int(total_ii_undirected),
        "num_item_item_directed_links": int(total_ii_directed),
        "density_pct": round(100.0 * kept_interactions / (num_users * num_items), 4),
        "avg_interactions_per_user": round(float(np.mean(user_total_lens)), 2),
        "median_interactions_per_user": float(np.median(user_total_lens)),
        "avg_cloud_edges_per_user": round(float(np.mean(user_cloud_lens)), 2),
        "raw_data_bytes_kept": kept_raw_bytes,
        "raw_data_kb_kept": round(kept_raw_bytes / 1024, 2),
        "raw_data_mb_kept": round(kept_raw_bytes / (1024 * 1024), 2),
    }
    with open(DATA_DIR / "meta_stats.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    mappings = {
        "id2user_full": user_keys,
        "id2item_full": item_set,
        "item_labels": item_labels,
        "item_formats": item_formats,
    }
    with open(DATA_DIR / "id_mappings.json", "w", encoding="utf-8") as f:
        json.dump(mappings, f, indent=2, ensure_ascii=False)

    print(f"[DONE] Da luu data/processed_data.npz, data/meta_stats.json & data/id_mappings.json")
    print(f"       Raw Data (tap loc): {meta['raw_data_kb_kept']:,.2f} KB ({meta['raw_data_mb_kept']} MB)")
    print(f"       Mat do do thi: {meta['density_pct']}% | TB tuong tac/user: {meta['avg_interactions_per_user']}")


if __name__ == "__main__":
    main()
