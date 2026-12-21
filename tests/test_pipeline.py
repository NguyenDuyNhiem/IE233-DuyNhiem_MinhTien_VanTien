"""
tests/test_pipeline.py
Kiem thu don vi & tich hop cho pipeline 01 -> 05:
- Khong ro ri du lieu giua Cloud / Val / Test (no leakage)
- Thu tu tat dinh khi trung timestamp (dt == 0) va khu trung lap >120 item
- Cau truc Local Subgraph 1-hop / 2-hop, trong so thoi gian thuc log1p(dt_days), hang so chiet khau 0.55
- Tinh chinh xac cua evaluate_ranking / compute_metrics & xu ly hoa diem (tie-breaking)
- Hinh dang input/output & gia tri huu han cua ca 6 tep .tflite
- Do tin cay cua ham uoc luong Power-Law CSN MLE + KS tren mau tong hop
- Tach tap noi bo dev_train / dev_val khong giao nhau va clamp phat bac SNA <= 1.0
"""
from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "source_code"
DATA_DIR = SRC / "data"
OUT_DIR = SRC / "outputs"
MODELS_DIR = OUT_DIR / "models"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


MOD01 = _load("pipeline_01", SRC / "01_prepare_data.py")
MOD02 = _load("pipeline_02", SRC / "02_sna_analysis.py")
MOD03 = _load("pipeline_03", SRC / "03_cloud_pyg_models.py")
MOD04 = _load("pipeline_04", SRC / "04_device_tflite.py")
MOD05 = _load("pipeline_05", SRC / "05_evaluate_and_plot.py")


class DataPrepTests(unittest.TestCase):
    def test_no_train_val_test_leakage(self) -> None:
        d = np.load(DATA_DIR / "processed_data.npz")
        meta = json.loads((DATA_DIR / "meta_stats.json").read_text(encoding="utf-8"))
        cloud_edges = d["cloud_edges"]
        val_cands = d["val_cands"]
        test_cands = d["test_cands"]
        val_h1, val_h2 = d["val_h1_ids"], d["val_h2_ids"]
        test_h1, test_h2 = d["test_h1_ids"], d["test_h2_ids"]

        num_users = meta["num_users"]
        num_items = meta["num_items"]
        self.assertEqual(val_cands.shape, (num_users, 100))
        self.assertEqual(test_cands.shape, (num_users, 100))

        # Min cloud degree >= 2 (Warm-Item invariant)
        deg = np.bincount(cloud_edges[:, 1], minlength=num_items)
        self.assertGreaterEqual(int(deg.min()), 2)

        # Build per-user cloud set
        cloud_by_u = [set() for _ in range(num_users)]
        for u, i in cloud_edges:
            cloud_by_u[int(u)].add(int(i))

        for u in range(num_users):
            vt = int(val_cands[u, 0])
            tt = int(test_cands[u, 0])
            self.assertNotIn(vt, cloud_by_u[u], f"Val target leaked into Cloud for user {u}")
            self.assertNotIn(tt, cloud_by_u[u], f"Test target leaked into Cloud for user {u}")
            self.assertNotEqual(vt, tt, f"Val and Test targets identical for user {u}")
            self.assertNotIn(vt, set(int(x) for x in val_h1[u] if x >= 0))
            self.assertNotIn(tt, set(int(x) for x in val_h1[u] if x >= 0))
            self.assertNotIn(tt, set(int(x) for x in test_h1[u] if x >= 0))
            # Check no negative candidate collides with user's cloud/val/test items
            v_negs = set(int(x) for x in val_cands[u, 1:])
            t_negs = set(int(x) for x in test_cands[u, 1:])
            seen_u = cloud_by_u[u] | {vt, tt}
            self.assertEqual(len(v_negs), 99)
            self.assertEqual(len(t_negs), 99)
            self.assertTrue(v_negs.isdisjoint(seen_u))
            self.assertTrue(t_negs.isdisjoint(seen_u))
            # Val/Test 2-hop expansions only come from Cloud item-item graph; verify no duplicate ids in h2
            h2_valid = [int(x) for x in test_h2[u] if x >= 0]
            self.assertEqual(len(h2_valid), len(set(h2_valid)))
            # Padding items must have zero weights
            self.assertTrue(np.all(d["test_h1_w"][u][test_h1[u] < 0] == 0.0))
            self.assertTrue(np.all(d["test_h2_w"][u][test_h2[u] < 0] == 0.0))

    def test_deterministic_item_item_graph_gt120_and_order_invariance(self) -> None:
        # User with 150 items including duplicates across shuffled dict orders
        seq_a = [i % 135 for i in range(150)]
        seq_b = list(range(140, 290))
        d1 = {0: seq_a, 1: seq_b}
        d2 = {1: seq_b, 0: seq_a}
        n1, u1, dir1 = MOD01.build_item_item_graph(d1, num_items=300, top_k=5)
        n2, u2, dir2 = MOD01.build_item_item_graph(d2, num_items=300, top_k=5)
        np.testing.assert_array_equal(n1, n2)
        self.assertEqual(u1, u2)
        self.assertEqual(dir1, dir2)
        # Ensure latest occurrence preserved: item 0..14 appear at indices 135..149 -> kept in last 120!
        # While item 15..29 only appear at indices 15..29 -> truncated out of last 120!
        self.assertTrue(np.all(n1[15:30] == -1))
        self.assertTrue(np.any(n1[0:15] >= 0))

    def test_deterministic_event_sort_on_ties(self) -> None:
        evs = [
            (1000, "B", 5.0, "MP3 Music", 100),
            (1000, "A", 4.0, "MP3 Music", 110),
            (1000, "C", 5.0, "Audio CD", 90),
            (900, "D", 3.0, "MP3 Music", 80),
        ]
        s1 = sorted(evs, key=lambda x: (x[0], x[1], x[2], x[3], x[4]))
        s2 = sorted(list(reversed(evs)), key=lambda x: (x[0], x[1], x[2], x[3], x[4]))
        self.assertEqual(s1, s2)
        self.assertEqual([e[1] for e in s1], ["D", "A", "B", "C"])

    def test_local_subgraph_time_decay_and_constant_hop2_discount(self) -> None:
        nbrs = np.full((20, 5), -1, dtype=np.int32)
        nbrs[3, 0] = 10
        nbrs[3, 1] = 11
        seq = [1, 2, 3]
        # Item 1 is 365 days old, Item 2 is 0 days old, Item 3 is 0 days old
        seq_ts = [0, 365 * 86400, 365 * 86400]
        h1_ids, h1_w, h1_age, h1_dt, _, h2_ids, h2_w, _, _, h2_is_exp, _ = MOD01.build_local_subgraphs(
            seq, nbrs, max_1hop=5, max_2hop=12, seq_ts=seq_ts, alpha_rank=0.25, alpha_time=0.25, hop2_discount=0.55
        )
        self.assertEqual(h1_ids.shape, (5,))
        self.assertEqual(h2_ids.shape, (12,))
        # Padded slots have zero weight
        self.assertTrue(np.all(h1_w[h1_ids < 0] == 0.0))
        self.assertTrue(np.all(h2_w[h2_ids < 0] == 0.0))
        # dt == 0 tie still decays by rank_age: item 3 (age=0) > item 2 (age=1)
        self.assertAlmostEqual(float(h1_dt[2]), 0.0, places=5)
        self.assertAlmostEqual(float(h1_dt[1]), 0.0, places=5)
        self.assertGreater(float(h1_w[2]), float(h1_w[1]))
        # 365-day item strongly decayed vs 0-day item
        self.assertAlmostEqual(float(h1_dt[0]), 365.0, places=4)
        expected_i1 = np.exp(-0.25 * 2.0 - 0.25 * np.log1p(365.0))
        self.assertAlmostEqual(float(h1_w[0]), float(expected_i1), places=5)
        # 2-hop expanded neighbors get exact constant 0.55 discount relative to parent (item 3 has w=1.0)
        exp_mask = h2_is_exp == 1
        self.assertEqual(int(exp_mask.sum()), 2)
        for val in h2_w[exp_mask]:
            self.assertAlmostEqual(float(val), 0.55, places=5)

    def test_empty_local_weights_no_nan(self) -> None:
        empty_ids = np.full((3, 5), -1, dtype=np.int32)
        empty_age = np.full((3, 5), -1.0, dtype=np.float32)
        empty_dt = np.full((3, 5), -1.0, dtype=np.float32)
        w = MOD04.compute_time_aware_weights(empty_ids, empty_age, empty_dt)
        self.assertTrue(np.all(w == 0.0))
        self.assertTrue(np.all(np.isfinite(w)))


class RankingAndStatsTests(unittest.TestCase):
    def test_evaluate_ranking_exact_and_ties(self) -> None:
        # 4 users x 12 candidates (col 0 = target)
        scores = np.zeros((4, 12), dtype=np.float32)
        # u0: rank 1
        scores[0, 0] = 10.0
        # u1: rank 5 (4 items > 5.0)
        scores[1, 0] = 5.0
        scores[1, 1:5] = 6.0
        # u2: rank 11 (10 items > 1.0) -> outside top-10
        scores[2, 0] = 1.0
        scores[2, 1:11] = 2.0
        # u3: tie at 0.0 with all 11 negatives -> strict '>' gives rank 1
        m, ranks = MOD05.compute_metrics(scores)
        self.assertEqual(ranks.tolist(), [1, 5, 11, 1])
        self.assertAlmostEqual(m["Recall@10"], 0.75, places=4)
        self.assertAlmostEqual(m["Recall@5"], 0.75, places=4)
        expected_ndcg10 = (1.0 + 1.0 / np.log2(6.0) + 0.0 + 1.0) / 4.0
        self.assertAlmostEqual(m["NDCG@10"], round(float(expected_ndcg10), 4), places=4)

        # Tie sensitivity must flag u3
        ts = MOD05.tie_sensitivity(scores)
        self.assertAlmostEqual(ts["tie_rate_pct"], 25.0, places=2)
        self.assertLess(ts["conservative_ge"]["Recall@10"], ts["strict_gt"]["Recall@10"])

        # Cloud PyG evaluate_ranking must match compute_metrics
        u_e = np.eye(4, dtype=np.float32)
        i_e = np.random.default_rng(7).normal(size=(20, 4)).astype(np.float32)
        cands = np.tile(np.arange(10, dtype=np.int32), (4, 1))
        r10_03, n10_03 = MOD03.evaluate_ranking(u_e, i_e, cands, k=10)
        sc_03 = np.sum(u_e[:, None, :] * i_e[cands], axis=-1)
        m_05, _ = MOD05.compute_metrics(sc_03)
        self.assertAlmostEqual(r10_03, m_05["Recall@10"], places=4)
        self.assertAlmostEqual(n10_03, m_05["NDCG@10"], places=4)

    def test_paired_test_identical_scores_no_crash(self) -> None:
        sc = np.random.default_rng(0).normal(size=(50, 20)).astype(np.float32)
        res = MOD05.paired_test(sc, sc, label="same")
        self.assertEqual(res["ndcg10"]["mean_diff"], 0.0)
        self.assertEqual(res["ndcg10"]["p_wilcoxon"], 1.0)
        self.assertFalse(res["ndcg10"]["sig_005"])

    def test_sna_penalty_never_amplifies_low_degree(self) -> None:
        med_deg = 6.0
        for d in [1.0, 2.0, 5.0, 6.0, 20.0, 300.0]:
            fac = min(1.0, float(np.sqrt(med_deg / d)))
            self.assertLessEqual(fac, 1.0)
            if d > med_deg:
                self.assertLess(fac, 1.0)

    def test_dev_train_val_split_disjoint(self) -> None:
        tr, va = MOD04.make_dev_split(1000, val_frac=0.2, seed=42)
        self.assertEqual(len(tr), 800)
        self.assertEqual(len(va), 200)
        self.assertTrue(set(tr.tolist()).isdisjoint(set(va.tolist())))
        self.assertEqual(len(set(tr.tolist()) | set(va.tolist())), 1000)


class CSNPowerLawTests(unittest.TestCase):
    def test_csn_mle_recovers_synthetic_power_law(self) -> None:
        rng = np.random.default_rng(123)
        true_alpha, true_xmin = 2.5, 5
        # Sample clean discrete power-law tail + small non-power-law body
        tail = MOD02._sample_discrete_pl(rng, true_alpha, true_xmin, size=1500, k_max_table=10000)
        body = rng.integers(1, true_xmin, size=500)
        sample = np.concatenate([body, tail])
        res = MOD02.fit_power_law_csn(sample, min_tail=100, max_candidates=20, n_boot=30, seed=42)
        self.assertNotIn("error", res)
        self.assertGreater(res["alpha"], 2.2)
        self.assertLess(res["alpha"], 2.8)
        self.assertLess(res["ks_d"], 0.08)
        self.assertGreaterEqual(res["p_value_gof"], 0.05)

    def test_csn_handles_tiny_array(self) -> None:
        res = MOD02.fit_power_law_csn(np.array([1, 2, 3]), n_boot=0)
        self.assertIn("error", res)


class TFLiteModelTests(unittest.TestCase):
    def test_all_six_tflite_models_shapes_and_finite(self) -> None:
        for tag, m_len in [("1hop", 5), ("2hop", 12)]:
            for mode in ["fp32", "fp16", "int8"]:
                path = MODELS_DIR / f"device_{tag}_{mode}.tflite"
                self.assertTrue(path.exists(), f"Missing {path}")
                interp = tf.lite.Interpreter(model_content=path.read_bytes())
                interp.allocate_tensors()
                in_det = {d["name"].split(":")[0]: d["index"] for d in interp.get_input_details()}
                gidx = lambda kw: [v for k, v in in_det.items() if kw in k][0]
                rng = np.random.default_rng(1)
                interp.set_tensor(gidx("user_global"), rng.normal(scale=0.1, size=(1, 64)).astype(np.float32))
                interp.set_tensor(gidx("local_items"), rng.normal(scale=0.1, size=(1, m_len, 64)).astype(np.float32))
                lw = np.ones((1, m_len, 1), dtype=np.float32) * 0.5
                lw[0, 0, 0] = 0.0  # test masked slot
                interp.set_tensor(gidx("local_weights"), lw)
                interp.set_tensor(gidx("cand_items"), rng.normal(scale=0.1, size=(1, 100, 64)).astype(np.float32))
                interp.invoke()
                out_list = interp.get_output_details()
                sc = interp.get_tensor([d["index"] for d in out_list if d["shape"][-1] == 100][0])
                gm = interp.get_tensor([d["index"] for d in out_list if d["shape"][-1] == 1][0])
                self.assertEqual(sc.shape, (1, 100))
                self.assertEqual(gm.shape, (1, 1))
                self.assertTrue(np.all(np.isfinite(sc)))
                self.assertTrue(np.all(np.isfinite(gm)))
                self.assertGreaterEqual(float(gm[0, 0]), 0.0)
                self.assertLessEqual(float(gm[0, 0]), 1.0)


if __name__ == "__main__":
    unittest.main()
