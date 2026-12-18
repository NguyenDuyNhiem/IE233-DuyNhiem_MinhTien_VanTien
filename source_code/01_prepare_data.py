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
    """Xay dung Global Item-Item Graph (Cloud Knowledge) tu tan suat dong xuat hien.
    Khu trung lap theo thu tu giu lan xuat hien gan nhat (deterministic) truoc khi lay 120 item cuoi.
    """
    cooccur = defaultdict(Counter)
    for uid in sorted(cloud_user_items.keys()):
        items = cloud_user_items[uid]
        uniq = list(dict.fromkeys(reversed(items)))[::-1]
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
    for iid in sorted(cooccur.keys()):
        cnt = cooccur[iid]
        top_nbrs = [nbr for nbr, _ in sorted(cnt.items(), key=lambda x: (-x[1], x[0]))[:top_k]]
        for k, nbr in enumerate(top_nbrs):
            item_neighbors[iid, k] = nbr
            directed_ii_links += 1
            if iid != int(nbr):
                undirected_ii_pairs.add((min(iid, int(nbr)), max(iid, int(nbr))))
    return item_neighbors, len(undirected_ii_pairs), directed_ii_links


ALPHA_RANK_DEFAULT = 0.25
ALPHA_TIME_DEFAULT = 0.25
HOP2_DISCOUNT_CONST = 0.55


def compute_time_aware_weights(h_ids, h_rank_age, h_dt_days, h_is_hop2=None,
                               alpha_rank=ALPHA_RANK_DEFAULT, alpha_time=ALPHA_TIME_DEFAULT,
                               hop2_discount=HOP2_DISCOUNT_CONST):
    """
    Tinh trong so suy giam thoi gian ket hop:
      w = exp(-alpha_rank * age - alpha_time * log1p(max(dt_days, 0)))
    Nhan voi he so chiet khau hang so hop2_discount (=0.55, KHONG phu thuoc bac nut) cho nut mo rong 2-hop.
    """
    valid = h_ids >= 0
    safe_age = np.maximum(h_rank_age, 0.0).astype(np.float32)
    safe_dt = np.maximum(h_dt_days, 0.0).astype(np.float32)
    w = np.exp(-alpha_rank * safe_age - alpha_time * np.log1p(safe_dt)).astype(np.float32)
    if h_is_hop2 is not None:
        w = np.where(h_is_hop2 > 0, w * np.float32(hop2_discount), w).astype(np.float32)
    return np.where(valid, w, 0.0).astype(np.float32)


def build_local_subgraphs(seq, item_neighbors, max_1hop=5, max_2hop=12, seq_ts=None,
                          alpha_rank=ALPHA_RANK_DEFAULT, alpha_time=ALPHA_TIME_DEFAULT,
                          hop2_discount=HOP2_DISCOUNT_CONST):
    """
    Tao Local Subgraph 1-hop (cac san pham vua tuong tac gan nhat) va 2-hop
    (mo rong lang gieng tu Global Item-Item Graph) kem thong tin tuoi thu tu (rank_age)
    va thoi gian thuc troi qua (dt_days = (last_obs_ts - item_ts) / 86400, strictly causal).
    Luu y: hop2_discount = 0.55 la he so chiet khau hang so theo buoc nhay, KHONG phu thuoc bac nut.
    """
    recent = seq[-max_1hop:]
    n = len(recent)
    if seq_ts is not None:
        recent_ts = seq_ts[-max_1hop:]
        last_ts = int(recent_ts[-1])
    else:
        recent_ts = None
        last_ts = 0

    h1_ids = np.full(max_1hop, -1, dtype=np.int32)
    h1_age = np.full(max_1hop, -1.0, dtype=np.float32)
    h1_dt = np.full(max_1hop, -1.0, dtype=np.float32)
    for idx, iid in enumerate(recent):
        age = float((n - 1) - idx)
        h1_ids[idx] = iid
        h1_age[idx] = age
        h1_dt[idx] = max(0.0, (last_ts - int(recent_ts[idx])) / 86400.0) if recent_ts is not None else 0.0

    # Giu ca trong so thuan thu tu (de kiem chung ablation) va trong so time-aware
    h1_rank_w = np.where(h1_ids >= 0, np.exp(-0.45 * np.maximum(h1_age, 0.0)), 0.0).astype(np.float32)
    h1_w = compute_time_aware_weights(h1_ids, h1_age, h1_dt, None, alpha_rank, alpha_time, hop2_discount)

    h2_ids = np.full(max_2hop, -1, dtype=np.int32)
    h2_age = np.full(max_2hop, -1.0, dtype=np.float32)
    h2_dt = np.full(max_2hop, -1.0, dtype=np.float32)
    h2_is_exp = np.zeros(max_2hop, dtype=np.int8)
    h2_rank_w = np.zeros(max_2hop, dtype=np.float32)
    seen = set()
    ptr = 0

    for idx in range(n):
        iid = h1_ids[idx]
        if iid != -1 and ptr < max_2hop:
            h2_ids[ptr] = iid
            h2_age[ptr] = h1_age[idx]
            h2_dt[ptr] = h1_dt[idx]
            h2_is_exp[ptr] = 0
            h2_rank_w[ptr] = h1_rank_w[idx]
            seen.add(int(iid))
            ptr += 1

    for idx in range(n - 1, -1, -1):
        iid = h1_ids[idx]
        age_parent = h1_age[idx]
        dt_parent = h1_dt[idx]
        w_rank_parent = h1_rank_w[idx]
        for nbr in item_neighbors[iid]:
            if nbr != -1 and int(nbr) not in seen and ptr < max_2hop:
                h2_ids[ptr] = nbr
                h2_age[ptr] = age_parent
                h2_dt[ptr] = dt_parent
                h2_is_exp[ptr] = 1
                h2_rank_w[ptr] = np.float32(hop2_discount) * w_rank_parent
                seen.add(int(nbr))
                ptr += 1
            if ptr >= max_2hop:
                break
        if ptr >= max_2hop:
            break

    h2_w = compute_time_aware_weights(h2_ids, h2_age, h2_dt, h2_is_exp, alpha_rank, alpha_time, hop2_discount)
    return h1_ids, h1_w, h1_age, h1_dt, h1_rank_w, h2_ids, h2_w, h2_age, h2_dt, h2_is_exp, h2_rank_w


def _iter_kept_raw_lines(filepath, kept_record_keys):
    seen_pairs = set()
    with gzip.open(filepath, "rt", encoding="utf-8") as f:
        for line in f:
            b_line = line.encode("utf-8")
            rec = json.loads(line)
            uid, iid, ts = rec.get("reviewerID"), rec.get("asin"), rec.get("unixReviewTime")
            if not uid or not iid or ts is None:
                continue
            key = (uid, iid, int(ts), len(b_line))
            if key in kept_record_keys and (uid, iid) not in seen_pairs:
                seen_pairs.add((uid, iid))
                yield b_line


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

    for uid in sorted(user_events.keys()):
        evs = user_events[uid]
        evs_sorted = sorted(evs, key=lambda x: (x[0], x[1], x[2], x[3], x[4]))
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

    # Tinh dung luong du lieu tho thuc te (exact byte sum) & .json.gz (exact compressed kept JSONL)
    kept_interactions = sum(len(valid_users[u]) for u in user_keys)
    kept_raw_bytes = int(sum(e[4] for u in user_keys for e in valid_users[u]))
    full_gz_bytes = int(os.path.getsize(str(input_path)))
    meta_gz_bytes = int(os.path.getsize(str(meta_path))) if os.path.exists(str(meta_path)) else 0

    # Tinh chinh xac dung luong nen gzip cua dung tap ban ghi duoc giu lai
    kept_record_keys = set()
    for u_str in user_keys:
        for ts, asin, rating, fmt, b_len in valid_users[u_str]:
            kept_record_keys.add((u_str, asin, ts, b_len))
    kept_gz_buf = gzip.compress(
        b"".join(
            line_b for line_b in _iter_kept_raw_lines(str(input_path), kept_record_keys)
        ),
        compresslevel=6,
    )
    kept_gz_bytes = int(len(kept_gz_buf))
    # Giai phong buffer lon
    del kept_gz_buf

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
    val_target_ts = np.zeros(num_users, dtype=np.int64)
    test_target_ts = np.zeros(num_users, dtype=np.int64)
    val_gap_days = np.zeros(num_users, dtype=np.float32)
    test_gap_days = np.zeros(num_users, dtype=np.float32)
    val_recent_seqs = []
    val_recent_ts = []
    test_recent_seqs = []
    test_recent_ts = []
    user_cloud_lens = []
    user_total_lens = []

    for u_str in user_keys:
        uid = user2id[u_str]
        seq_ids = [item2id[e[1]] for e in valid_users[u_str]]
        seq_ts = [int(e[0]) for e in valid_users[u_str]]
        all_user_items[uid] = set(seq_ids)
        user_total_lens.append(len(seq_ids))

        cloud_seq = seq_ids[:-3]
        cloud_user_items[uid] = cloud_seq
        user_cloud_lens.append(len(cloud_seq))
        for iid in cloud_seq:
            cloud_edges.append((uid, iid))

        val_recent_seqs.append(seq_ids[:-2])
        val_recent_ts.append(seq_ts[:-2])
        val_targets[uid] = seq_ids[-2]
        val_target_ts[uid] = seq_ts[-2]
        val_gap_days[uid] = max(0.0, (seq_ts[-2] - seq_ts[-3]) / 86400.0)

        test_recent_seqs.append(seq_ids[:-1])
        test_recent_ts.append(seq_ts[:-1])
        test_targets[uid] = seq_ids[-1]
        test_target_ts[uid] = seq_ts[-1]
        test_gap_days[uid] = max(0.0, (seq_ts[-1] - seq_ts[-2]) / 86400.0)

    users_gt_120 = [ln for ln in user_cloud_lens if ln > 120]
    cloud_edges_arr = np.array(cloud_edges, dtype=np.int32)
    cloud_item_deg = np.bincount(cloud_edges_arr[:, 1], minlength=num_items)
    min_cloud_item_deg = int(cloud_item_deg.min())
    assert min_cloud_item_deg >= 2, f"Warm-Item violated: min_cloud_item_deg={min_cloud_item_deg}"
    print(f"         Sau loc diem bat dong ({warm_filter_rounds} vong, min_inter={args.min_inter}, min_cloud_deg={min_cloud_item_deg}): "
          f"{num_users:,} Users (Devices) | {num_items:,} Items | {kept_interactions:,} interactions ({len(cloud_edges_arr):,} Cloud edges)")
    print(f"         Users co >120 Cloud edges: {len(users_gt_120)} (max={max(users_gt_120) if users_gt_120 else 0})")

    # Xay dung Global Item-Item Graph
    item_neighbors, total_ii_undirected, total_ii_directed = build_item_item_graph(cloud_user_items, num_items, top_k=5)
    print(f"         Global Item-Item Graph: {total_ii_undirected:,} canh vo huong ({total_ii_directed:,} lien ket top-5 co huong)")

    # Xay dung Local Subgraph 1-hop & 2-hop (kem rank_age, dt_days thuc tu unixReviewTime, va h2_is_exp)
    MAX_1HOP, MAX_2HOP = 5, 12
    val_h1_ids = np.zeros((num_users, MAX_1HOP), dtype=np.int32)
    val_h1_w = np.zeros((num_users, MAX_1HOP), dtype=np.float32)
    val_h1_age = np.zeros((num_users, MAX_1HOP), dtype=np.float32)
    val_h1_dt = np.zeros((num_users, MAX_1HOP), dtype=np.float32)
    val_h1_rank_w = np.zeros((num_users, MAX_1HOP), dtype=np.float32)
    val_h2_ids = np.zeros((num_users, MAX_2HOP), dtype=np.int32)
    val_h2_w = np.zeros((num_users, MAX_2HOP), dtype=np.float32)
    val_h2_age = np.zeros((num_users, MAX_2HOP), dtype=np.float32)
    val_h2_dt = np.zeros((num_users, MAX_2HOP), dtype=np.float32)
    val_h2_is_exp = np.zeros((num_users, MAX_2HOP), dtype=np.int8)
    val_h2_rank_w = np.zeros((num_users, MAX_2HOP), dtype=np.float32)

    test_h1_ids = np.zeros((num_users, MAX_1HOP), dtype=np.int32)
    test_h1_w = np.zeros((num_users, MAX_1HOP), dtype=np.float32)
    test_h1_age = np.zeros((num_users, MAX_1HOP), dtype=np.float32)
    test_h1_dt = np.zeros((num_users, MAX_1HOP), dtype=np.float32)
    test_h1_rank_w = np.zeros((num_users, MAX_1HOP), dtype=np.float32)
    test_h2_ids = np.zeros((num_users, MAX_2HOP), dtype=np.int32)
    test_h2_w = np.zeros((num_users, MAX_2HOP), dtype=np.float32)
    test_h2_age = np.zeros((num_users, MAX_2HOP), dtype=np.float32)
    test_h2_dt = np.zeros((num_users, MAX_2HOP), dtype=np.float32)
    test_h2_is_exp = np.zeros((num_users, MAX_2HOP), dtype=np.int8)
    test_h2_rank_w = np.zeros((num_users, MAX_2HOP), dtype=np.float32)

    for uid in range(num_users):
        (val_h1_ids[uid], val_h1_w[uid], val_h1_age[uid], val_h1_dt[uid], val_h1_rank_w[uid],
         val_h2_ids[uid], val_h2_w[uid], val_h2_age[uid], val_h2_dt[uid], val_h2_is_exp[uid], val_h2_rank_w[uid]) = (
            build_local_subgraphs(val_recent_seqs[uid], item_neighbors, MAX_1HOP, MAX_2HOP, seq_ts=val_recent_ts[uid])
        )
        (test_h1_ids[uid], test_h1_w[uid], test_h1_age[uid], test_h1_dt[uid], test_h1_rank_w[uid],
         test_h2_ids[uid], test_h2_w[uid], test_h2_age[uid], test_h2_dt[uid], test_h2_is_exp[uid], test_h2_rank_w[uid]) = (
            build_local_subgraphs(test_recent_seqs[uid], item_neighbors, MAX_1HOP, MAX_2HOP, seq_ts=test_recent_ts[uid])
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
        val_cands[uid, 1:] = sorted(nv)
        test_cands[uid, 1:] = sorted(nt)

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
        val_h1_age=val_h1_age, val_h1_dt=val_h1_dt, val_h1_rank_w=val_h1_rank_w,
        val_h2_ids=val_h2_ids, val_h2_w=val_h2_w,
        val_h2_age=val_h2_age, val_h2_dt=val_h2_dt, val_h2_is_exp=val_h2_is_exp, val_h2_rank_w=val_h2_rank_w,
        test_h1_ids=test_h1_ids, test_h1_w=test_h1_w,
        test_h1_age=test_h1_age, test_h1_dt=test_h1_dt, test_h1_rank_w=test_h1_rank_w,
        test_h2_ids=test_h2_ids, test_h2_w=test_h2_w,
        test_h2_age=test_h2_age, test_h2_dt=test_h2_dt, test_h2_is_exp=test_h2_is_exp, test_h2_rank_w=test_h2_rank_w,
        val_cands=val_cands, test_cands=test_cands,
        val_target_ts=val_target_ts, test_target_ts=test_target_ts,
        val_gap_days=val_gap_days, test_gap_days=test_gap_days,
        item_neighbors=item_neighbors,
        item_content_feat=item_content_feat,
        item_cloud_pop=item_cloud_pop
    )

    def _gap_summary(arr):
        return {
            "dt_eq_0": int(np.sum(arr == 0)),
            "dt_eq_0_pct": round(100.0 * float(np.mean(arr == 0)), 2),
            "dt_gt_0": int(np.sum(arr > 0)),
            "dt_gt_0_pct": round(100.0 * float(np.mean(arr > 0)), 2),
            "dt_gt_30d": int(np.sum(arr > 30.0)),
            "dt_gt_30d_pct": round(100.0 * float(np.mean(arr > 30.0)), 2),
            "dt_gt_365d": int(np.sum(arr > 365.0)),
            "dt_gt_365d_pct": round(100.0 * float(np.mean(arr > 365.0)), 2),
            "median_days": round(float(np.median(arr)), 2),
            "mean_days": round(float(np.mean(arr)), 2),
        }

    meta = {
        "data_source": "Amazon Product Data — Digital Music 5-core (UCSD 2018)",
        "device_id_proxy": "reviewerID (proxy for physical Device_ID)",
        "dedup_sort_key": "(unixReviewTime, asin, overall, format, raw_bytes)",
        "hop2_discount_factor": HOP2_DISCOUNT_CONST,
        "hop2_discount_note": "Constant hop-2 discount factor (0.55), NOT degree-dependent",
        "time_weight_defaults": {
            "formula": "exp(-alpha_rank * age - alpha_time * log1p(max(dt_days, 0)))",
            "alpha_rank": ALPHA_RANK_DEFAULT,
            "alpha_time": ALPHA_TIME_DEFAULT,
            "dt_reference": "causal last observed local interaction timestamp (no query timestamp leakage)",
        },
        "raw_stats": raw_stats,
        "duplicate_pairs_removed": duplicate_pairs,
        "min_inter_threshold": args.min_inter,
        "warm_filter_rounds": warm_filter_rounds,
        "min_cloud_item_degree": min_cloud_item_deg,
        "users_gt_120_cloud_edges": len(users_gt_120),
        "max_cloud_edges_per_user": int(max(user_cloud_lens)),
        "num_users": num_users,
        "num_items": num_items,
        "matched_meta_titles": matched_meta_count,
        "meta_coverage_pct": round(100.0 * matched_meta_count / max(num_items, 1), 2),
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
        "raw_gz_bytes_full": full_gz_bytes,
        "meta_gz_bytes_full": meta_gz_bytes,
        "raw_gz_bytes_kept": kept_gz_bytes,
        "raw_gz_kb_kept": round(kept_gz_bytes / 1024, 2),
        "binary_tuple_bytes_kept_12b": int(kept_interactions * 12),
        "binary_tuple_kb_kept_12b": round((kept_interactions * 12) / 1024, 2),
        "binary_tuple_bytes_cloud_12b": int(len(cloud_edges_arr) * 12),
        "binary_tuple_kb_cloud_12b": round((len(cloud_edges_arr) * 12) / 1024, 2),
        "val_gap_stats": _gap_summary(val_gap_days),
        "test_gap_stats": _gap_summary(test_gap_days),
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
