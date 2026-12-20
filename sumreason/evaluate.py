"""Evaluate any method on SumReason.

A method provides, for every video (standard setting) or video-query pair (query-focused setting), an
importance score per frame.  The benchmark turns it into a 15 % knapsack summary over the KTS shots and
reports precision / recall / F1 against the 10 annotators' summaries, plus Spearman / Kendall correlations.
Scene-level scores (MLLM runs) are expanded to frames first.

    python -m sumreason.evaluate --setting qf --frame-scores my_scores.json
    python -m sumreason.evaluate --setting qf --scene-scores results/mllm_scores/Qwen3-VL-8B-Instruct_kts --granularity kts
"""
import argparse
import json
import math
import warnings
from pathlib import Path

import numpy as np
from scipy import stats as sps

from . import data
from .summary import f1_scores, generate_summary
from .stats import t_interval


def build_units(n_frames, fps, granularity, change_points, segment_seconds=2.0):
    """(start, end) frame ranges (end exclusive) that an MLLM scores: KTS shots or fixed segments."""
    if granularity == "segment":
        seg = max(1, int(round(segment_seconds * fps)))
        return [(i, min(i + seg, n_frames)) for i in range(0, n_frames, seg)]
    return [(int(s), int(e) + 1) for s, e in change_points]


def expand_scene_scores(scores, units, n_frames):
    frame_scores = np.zeros(n_frames)
    for (start, end), s in zip(units, scores):
        frame_scores[int(start): min(int(end), n_frames)] = s
    return frame_scores


def evaluate_frame_scores(frame_scores, setting, keys=None):
    """{key: array([precision, recall, F1])} (percent) for a dict ``key -> per-frame scores``."""
    out = {}
    with data.open_h5(setting) as h5:
        for k in (keys or list(frame_scores)):
            cps = np.array(h5[k]["change_points"])
            summary = generate_summary(cps, np.asarray(frame_scores[k], dtype=float))
            out[k] = f1_scores(summary, np.array(h5[k]["user_summary"]))
    return out


def infer_segment_units(n_frames, n_scores):
    """Segment boundaries recovered from the NUMBER of scores (for runs whose segment count does not match
    the true 2-s grid).  Finds the segment length that yields exactly ``n_scores`` segments, else splits evenly."""
    if n_scores <= 0:
        return []
    guess = max(1, round(n_frames / n_scores))
    for seg in (guess - 2, guess - 1, guess, guess + 1, guess + 2):
        if seg >= 1 and len(range(0, n_frames, seg)) == n_scores:
            return [(i, min(i + seg, n_frames)) for i in range(0, n_frames, seg)]
    b = np.linspace(0, n_frames, n_scores + 1).astype(int)
    return [(int(b[i]), int(b[i + 1])) for i in range(n_scores)]


def load_scene_scores(cache_dir, setting, granularity, keys=None, on_mismatch="error"):
    """Expand a folder of per-query scene-score files (``<vidQry>.json`` = list of 1-5 scores) to frames.

    ``on_mismatch`` decides what happens when a file does not hold one score per scene of the exact grid
    (fps-exact 2-s segments or KTS shots): ``error`` (default), or ``infer`` = rebuild the segment grid from the
    number of scores.  The stored Gemini 2-s run needs ``infer`` (see results/README.md).
    """
    ann = data.load_annotations()
    frames = {}
    with data.open_h5(setting) as h5:
        for k in (keys or sorted(h5.keys(), key=lambda s: int(s.split("_")[-1]))):
            n = int(np.array(h5[k]["n_frames"]))
            cps = np.array(h5[k]["change_points"])
            fps = ann[data.video_id_of(h5, k)]["fps"]
            units = build_units(n, fps, granularity, cps)
            with open(Path(cache_dir) / f"{k}.json") as fh:
                scores = json.load(fh)
            if on_mismatch == "infer" and granularity == "segment" and len(scores) != len(units):
                units = infer_segment_units(n, len(scores))
            elif len(scores) < len(units):
                raise ValueError(f"{k}: {len(scores)} scores for {len(units)} scenes "
                                 f"(re-run with --infer-units for 2-s runs with a different segment count)")
            frames[k] = expand_scene_scores(scores, units, n)
    return frames


def rank_corr(frame_scores, h5_group):
    """Spearman rho / Kendall tau-b between the scores at the sampled steps and each annotator's
    1-5 scores, averaged over annotators (NaN for a constant prediction)."""
    picks = np.array(h5_group["picks"]).astype(int)
    step = np.asarray(frame_scores)[np.minimum(picks, len(frame_scores) - 1)]
    raw = np.array(h5_group["gtscore"], dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rho = [sps.spearmanr(step, row)[0] for row in raw]
        tau = [sps.kendalltau(step, row)[0] for row in raw]
    f = lambda x: float("nan") if np.all(np.isnan(x)) else float(np.nanmean(x))
    return f(rho), f(tau)


def summarize(per_key, setting):
    """Tables-ready summary of per-key [P, R, F1] results.

    * per category (query-focused): mean and sample SD of the per-query F1;
    * pooled: mean and SD over all queries (this is the 'Avg.' of the category tables);
    * per split: mean F1 of every test fold, their mean, SD and 95 % t-interval (n = 5 splits).
    """
    f1 = {k: float(v[2]) for k, v in per_key.items()}
    sd = lambda x: float(np.std(x, ddof=1)) if len(x) > 1 else float("nan")
    out = {"n": len(f1), "pooled": dict(mean=float(np.mean(list(f1.values()))), sd=sd(list(f1.values())),
                                        precision=float(np.mean([v[0] for v in per_key.values()])),
                                        recall=float(np.mean([v[1] for v in per_key.values()])))}
    if setting == "qf":
        cmap = data.load_category_map()
        cats = {c: [f1[k] for k in cmap[c] if k in f1] for c in data.CATEGORIES}
        out["category"] = {c: dict(n=len(v), mean=float(np.mean(v)), sd=sd(v)) for c, v in cats.items() if v}
    split_means = [float(np.mean([f1[k] for k in s["test_keys"] if k in f1])) for s in data.load_splits(setting)]
    out["splits"] = dict(means=split_means, **t_interval(split_means))
    return out


def format_summary(name, s):
    lines = [f"{name}  (n = {s['n']})",
             f"  pooled F1 {s['pooled']['mean']:.2f} +- {s['pooled']['sd']:.2f}  "
             f"(P {s['pooled']['precision']:.2f}, R {s['pooled']['recall']:.2f})"]
    for c, v in s.get("category", {}).items():
        lines.append(f"  {c:4s} (n={v['n']:2d}) F1 {v['mean']:.2f} +- {v['sd']:.2f}")
    sp = s["splits"]
    lines.append("  per-split F1 " + " ".join(f"{x:.2f}" for x in sp["means"]) +
                 f" | mean {sp['mean']:.2f}, SD {sp['sd']:.2f}, 95% t-interval [{sp['lo']:.2f}, {sp['hi']:.2f}]")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setting", choices=list(data.SETTINGS), default="qf")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--frame-scores", help="JSON {key: [score per frame]}")
    g.add_argument("--scene-scores", help="folder with <vidQry>.json = list of per-scene scores (MLLM runs)")
    ap.add_argument("--granularity", choices=["kts", "segment"], default="kts", help="unit of --scene-scores")
    ap.add_argument("--infer-units", action="store_true",
                    help="2-s runs: rebuild the segment grid from the number of scores when it differs from the exact grid")
    ap.add_argument("--out", help="write per-key P/R/F1/rho/tau and the summary to this JSON file")
    a = ap.parse_args()
    if a.frame_scores:
        frames = {k: np.asarray(v) for k, v in json.load(open(a.frame_scores)).items()}
    else:
        frames = load_scene_scores(a.scene_scores, a.setting, a.granularity,
                                   on_mismatch="infer" if a.infer_units else "error")
    per_key = evaluate_frame_scores(frames, a.setting)
    summary = summarize(per_key, a.setting)
    print(format_summary(a.frame_scores or a.scene_scores, summary))
    if a.out:
        with data.open_h5(a.setting) as h5:
            rt = {k: rank_corr(frames[k], h5[k]) for k in per_key}
        json.dump(dict(per_key={k: dict(precision=v[0], recall=v[1], f1=v[2], rho=rt[k][0], tau=rt[k][1])
                                for k, v in per_key.items()}, summary=summary), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
