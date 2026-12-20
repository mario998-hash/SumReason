"""Core evaluation, data integrity and reproduction of stored results.   python -m unittest discover -s tests -v"""
import csv
import json
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sumreason import baselines, data, evaluate                      # noqa: E402
from sumreason.stats import paired_wilcoxon, t_interval              # noqa: E402
from sumreason.summary import f1_scores, generate_summary, knapsack  # noqa: E402


def reference_knapsack(W, wt, val, n):
    """The benchmark's original pure-python recursion, for comparison."""
    K = [[0 for _ in range(W + 1)] for _ in range(n + 1)]
    for i in range(n + 1):
        for w in range(W + 1):
            if i == 0 or w == 0:
                K[i][w] = 0
            elif wt[i - 1] <= w:
                K[i][w] = max(val[i - 1] + K[i - 1][w - wt[i - 1]], K[i - 1][w])
            else:
                K[i][w] = K[i - 1][w]
    selected, w = [], W
    for i in range(n, 0, -1):
        if K[i][w] != K[i - 1][w]:
            selected.insert(0, i - 1)
            w -= wt[i - 1]
    return selected


def _plain(text):
    """Query texts differ between files only in typographic quotes (’ vs ')."""
    return text.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')


class TestSummary(unittest.TestCase):
    def test_knapsack_matches_reference_including_ties(self):
        rng = np.random.default_rng(0)
        for t in range(400):
            n, W = int(rng.integers(1, 25)), int(rng.integers(0, 300))
            wt = rng.integers(1, 100, n).tolist()
            val = (rng.integers(0, 5, n) * 0.5).tolist() if t % 2 else rng.random(n).tolist()
            self.assertEqual(knapsack(W, wt, val, n), reference_knapsack(W, wt, val, n))

    def test_budget_and_f1(self):
        cps = np.array([[0, 99], [100, 199], [200, 399], [400, 999]])
        scores = np.concatenate([np.full(100, 5.0), np.full(100, 1.0), np.full(200, 2.0), np.full(600, 0.0)])
        s = generate_summary(cps, scores)
        self.assertEqual(len(s), 1000)
        self.assertLessEqual(int(s.sum()), 150)                     # 15 % of 1000 frames
        self.assertTrue(s[:100].all())                              # the highest-scored shot fits and is taken
        user = np.zeros((2, 1000), dtype=int)
        user[0, :100] = 1
        user[1, 50:150] = 1
        p, r, f = f1_scores(s, user)
        self.assertAlmostEqual(p, 100 * (100 + 50) / (2 * s.sum()), places=6)
        self.assertGreater(f, 0)

    def test_stats(self):
        ci = t_interval([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertAlmostEqual(ci["mean"], 3.0)
        self.assertAlmostEqual(ci["hi"] - ci["mean"], 2.7764451 * np.std([1, 2, 3, 4, 5], ddof=1) / np.sqrt(5), places=5)
        t = paired_wilcoxon([3, 4, 5, 6, 7, 8], [1, 2, 3, 4, 5, 6])
        self.assertEqual((t["wins"], t["losses"], t["ties"]), (6, 0, 0))


class TestData(unittest.TestCase):
    def test_splits_partition(self):
        qf = [k for s in data.load_splits("qf") for k in s["test_keys"]]
        self.assertEqual((len(qf), len(set(qf))), (60, 60))
        for s in data.load_splits("qf"):
            self.assertEqual(len(s["test_keys"]), 12)
            self.assertFalse(set(s["train_keys"]) & set(s["test_keys"]))
        std = [k for s in data.load_splits("standard") for k in s["test_keys"]]
        self.assertEqual((len(std), len(set(std))), (25, 25))

    def test_categories_and_queries_agree(self):
        cmap = data.load_category_map()
        self.assertEqual({c: len(v) for c, v in cmap.items()}, {"DV": 18, "TR": 20, "HLS": 9, "EKR": 13})
        q = data.load_queries()
        self.assertEqual(len(q), 60)
        k2c = data.key_to_category()
        self.assertTrue(all(k2c[r["vidQry"]] == r["category"] for r in q))
        videos = {r["video_id"] for r in q}
        self.assertEqual(len(videos), 37)
        per_cat_videos = {c: len({r["video_id"] for r in q if r["category"] == c}) for c in data.CATEGORIES}
        self.assertEqual(per_cat_videos, {"DV": 15, "TR": 18, "HLS": 7, "EKR": 9})

    def test_h5_contents(self):
        for setting, n in (("qf", 60), ("standard", 25)):
            with data.open_h5(setting) as h5:
                self.assertEqual(len(h5.keys()), n)
                g = h5[next(iter(h5.keys()))]
                for f in ("change_points", "picks", "n_frames", "gtscore", "user_summary", "features", "video_name"):
                    self.assertIn(f, g)
                self.assertEqual(g["user_summary"].shape[0], 10)             # ten annotators

    def test_manifest_matches_annotations(self):
        ann = data.load_annotations()
        man = data.load_video_manifest()
        self.assertEqual({r["video_id"] for r in man}, set(ann))
        for r in man:
            self.assertEqual(int(r["n_frames"]), ann[r["video_id"]]["n_frames"])
            self.assertAlmostEqual(float(r["fps"]), ann[r["video_id"]]["fps"], places=3)
        self.assertEqual(sum(r["availability"] == "unavailable" for r in man), 1)

    def test_annotations_align_with_features(self):
        """The full annotation file, re-keyed with id_mapping.json, reproduces the h5 gtscore exactly for every key."""
        for setting, n in (("qf", 60), ("standard", 25)):
            by_key = data.load_annotations_by_key(setting)
            self.assertEqual(len(by_key), n)
            with data.open_h5(setting) as h5:
                for k, a in by_key.items():
                    picks = np.array(h5[k]["picks"]).astype(int)
                    self.assertEqual(a["video_id"], data.video_id_of(h5, k))
                    self.assertTrue(np.array_equal(a["scores"][:, np.minimum(picks, a["n_frames"] - 1)], np.array(h5[k]["gtscore"])), k)
                    if setting == "qf":
                        self.assertEqual(_plain(a["query"]), _plain(h5[k]["query"][()].decode()))

    def test_vote_file_uses_the_same_query_ids(self):
        texts = {r["vidQry"]: _plain(r["query"]) for r in data.load_queries()}
        votes = {q["id"]: _plain(q["query"]) for v in data.load_query_category_votes().values() for q in v["queries"]}
        self.assertEqual(votes, texts)

    def test_no_annotator_names(self):
        votes = json.dumps(data.load_query_category_votes())
        for name in ("Dana", "Jerry", "Joelle", "Mario", "Rami", "Wassem", "alaa", "amir", "amit", "ariel"):
            self.assertNotIn(name, votes)


class TestReproduction(unittest.TestCase):
    """Numbers that the paper and our earlier analyses rely on."""

    def test_constant_baseline(self):
        s = evaluate.summarize(baselines.constant("qf"), "qf")
        self.assertAlmostEqual(s["pooled"]["mean"], 53.56, places=2)
        self.assertAlmostEqual(s["category"]["DV"]["mean"], 56.17, places=2)
        s = evaluate.summarize(baselines.constant("standard"), "standard")
        self.assertAlmostEqual(s["splits"]["mean"], 54.51, places=2)
        self.assertAlmostEqual(s["splits"]["sd"], 7.20, places=2)

    def test_human_upper_bound(self):
        s = evaluate.summarize(baselines.poh("qf", seeds=100), "qf")
        self.assertAlmostEqual(s["pooled"]["mean"], 64.48, places=2)

    def test_stored_mllm_runs(self):
        root = data.ROOT / "results" / "mllm_scoring" / "scores_cache"
        expected = [("Qwen3-VL-8B-Instruct_kts", "kts", 52.06), ("gpt-5.6-luna_segment", "segment", 57.75),
                    ("Qwen3-VL-8B-Instruct_wholevideo_kts", "kts", 52.06)]
        for folder, gran, f1 in expected:
            frames = evaluate.load_scene_scores(root / folder, "qf", gran)
            s = evaluate.summarize(evaluate.evaluate_frame_scores(frames, "qf"), "qf")
            self.assertAlmostEqual(s["pooled"]["mean"], f1, places=2, msg=folder)

    def test_gemini_2s_needs_explicit_grid_rebuild(self):
        folder = data.ROOT / "results" / "mllm_scoring" / "scores_cache" / "gemini-3.1-pro-preview_wholevideo_segment"
        with self.assertRaises(ValueError):
            evaluate.load_scene_scores(folder, "qf", "segment")
        frames = evaluate.load_scene_scores(folder, "qf", "segment", on_mismatch="infer")
        s = evaluate.summarize(evaluate.evaluate_frame_scores(frames, "qf"), "qf")
        self.assertAlmostEqual(s["pooled"]["mean"], 54.67, places=2)


if __name__ == "__main__":
    unittest.main()
