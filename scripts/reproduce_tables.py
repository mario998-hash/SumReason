"""Recompute the query-focused result rows from the stored outputs (no GPU, no API, no videos).

Evaluates the reference baselines (results/baselines/) and every stored zero-shot MLLM run
(results/mllm_scoring/scores_cache/) with the benchmark pipeline, and writes

    results/summary_qf.json   everything, per query and per split
    results/summary_qf.md     F1 by category, split mean +- SD with 95 % t-interval, rho/tau, paired p vs PoR

    python scripts/reproduce_tables.py

The p-values are two-sided paired Wilcoxon signed-rank tests of the 60 per-query F1 scores against the PoR
reference (random per-frame scores, averaged over 100 seeds); they are unadjusted for multiple comparisons.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sumreason import data                                                      # noqa: E402
from sumreason.evaluate import evaluate_frame_scores, load_scene_scores, rank_corr, summarize   # noqa: E402
from sumreason.stats import paired_wilcoxon                                      # noqa: E402

RES = data.ROOT / "results"
CACHE = RES / "mllm_scoring" / "scores_cache"

# (label, folder, granularity, rebuild the 2-s grid from the number of scores)
MLLM_RUNS = [
    ("Qwen3-VL-8B  per-scene 2s", "Qwen3-VL-8B-Instruct_segment", "segment", False),
    ("InternVL3-8B per-scene 2s", "InternVL3-8B-hf_segment", "segment", False),
    ("GPT-5.6 Luna per-scene 2s", "gpt-5.6-luna_segment", "segment", False),
    ("Qwen3-VL-8B  per-scene KTS", "Qwen3-VL-8B-Instruct_kts", "kts", False),
    ("InternVL3-8B per-scene KTS", "InternVL3-8B-hf_kts", "kts", False),
    ("GPT-5.6 Luna per-scene KTS", "gpt-5.6-luna_kts", "kts", False),
    ("Qwen3-VL-8B  full-video 2s", "Qwen3-VL-8B-Instruct_wholevideo_segment", "segment", False),
    ("InternVL3-8B full-video 2s", "InternVL3-8B-hf_wholevideo_f240_segment", "segment", False),
    ("Gemini 3.1 Pro full-video 2s (*)", "gemini-3.1-pro-preview_wholevideo_segment", "segment", True),
    ("Qwen3-VL-8B  full-video KTS", "Qwen3-VL-8B-Instruct_wholevideo_kts", "kts", False),
    ("InternVL3-8B full-video KTS", "InternVL3-8B-hf_wholevideo_f240_kts", "kts", False),
    ("Gemini 3.1 Pro full-video KTS", "gemini-3.1-pro-preview_wholevideo_kts", "kts", False),
]
BASELINES = [("PoR (frame)", "qf_por_frame.json"), ("PoR-2s", "qf_por_2s.json"), ("PoR-KTS", "qf_por_kts.json"),
             ("PoH (human)", "qf_poh.json"), ("Constant score", "qf_constant.json")]


def rho_tau(frames):
    cmap = data.key_to_category()
    out = {c: ([], []) for c in data.CATEGORIES}
    allr, allt = [], []
    with data.open_h5("qf") as h5:
        for k, fs in frames.items():
            r, t = rank_corr(fs, h5[k])
            out[cmap[k]][0].append(r)
            out[cmap[k]][1].append(t)
            allr.append(r)
            allt.append(t)
    m = lambda x: float(np.nanmean(x)) if np.any(~np.isnan(x)) else float("nan")
    return {c: (m(v[0]), m(v[1])) for c, v in out.items()}, (m(allr), m(allt)), int(np.isnan(allr).sum())


def main():
    por = json.load(open(RES / "baselines" / "qf_por_frame.json"))["per_key"]
    keys = sorted(por, key=lambda k: int(k.split("_")[-1]))
    por_f1 = [por[k]["f1"] for k in keys]
    rows, full = [], {}
    for label, fname in BASELINES:
        d = json.load(open(RES / "baselines" / fname))
        per_key = {k: np.array([v["precision"], v["recall"], v["f1"]]) for k, v in d["per_key"].items()}
        rows.append((label, summarize(per_key, "qf"), None, None, paired_wilcoxon([per_key[k][2] for k in keys], por_f1)))
        full[label] = dict(summary=rows[-1][1], vs_por=rows[-1][4])
    for label, folder, gran, infer in MLLM_RUNS:
        frames = load_scene_scores(CACHE / folder, "qf", gran, on_mismatch="infer" if infer else "error")
        per_key = evaluate_frame_scores(frames, "qf")
        s = summarize(per_key, "qf")
        cat_rt, all_rt, n_undef = rho_tau(frames)
        test = paired_wilcoxon([per_key[k][2] for k in keys], por_f1)
        rows.append((label, s, cat_rt, all_rt, test))
        full[label] = dict(summary=s, rho_tau_by_category=cat_rt, rho_tau_overall=all_rt, n_undefined_corr=n_undef,
                           per_key={k: dict(precision=v[0], recall=v[1], f1=v[2]) for k, v in per_key.items()}, vs_por=test)
        print(f"done: {label}", flush=True)
    json.dump(full, open(RES / "summary_qf.json", "w"), indent=1, default=float)

    L = ["# Query-focused setting: stored results recomputed", "",
         "F1 in %, mean +- sample SD over queries; Avg = pooled over the 60 queries; split mean +- SD over the five test folds "
         "with the 95 % Student-t interval; p = paired two-sided Wilcoxon vs PoR (frame), unadjusted.", "",
         "| Method | DV | TR | HLS | EKR | Avg | split mean +- SD [95% CI] | mean P / R | p vs PoR |", "|---|---|---|---|---|---|---|---|---|"]
    for label, s, _, _, t in rows:
        c, sp, pl = s["category"], s["splits"], s["pooled"]
        L.append(f"| {label} | " + " | ".join(f"{c[x]['mean']:.2f} +- {c[x]['sd']:.2f}" for x in data.CATEGORIES) +
                 f" | {pl['mean']:.2f} +- {pl['sd']:.2f} | {sp['mean']:.2f} +- {sp['sd']:.2f} [{sp['lo']:.2f}, {sp['hi']:.2f}]"
                 f" | {pl['precision']:.2f} / {pl['recall']:.2f} | {t['p']:.4g}{' (below PoR)' if t['mean_model'] < t['mean_reference'] else ''} |")
    L += ["", "(*) the stored Gemini 2-s run returned a different number of segments than the exact 2-s grid for 44 of 60 queries; "
          "its segment grid is rebuilt from the number of scores (see results/README.md).", "",
          "## Rank correlation (Spearman rho / Kendall tau-b)", "",
          "Scores at the sampled steps against each annotator's scores, averaged over annotators; categories average the "
          "queries, Avg averages all 60 (queries with a constant prediction are undefined and skipped).", "",
          "| Method | DV | TR | HLS | EKR | Avg | undefined |", "|---|---|---|---|---|---|---|"]
    for label, s, cat_rt, all_rt, _ in rows:
        if cat_rt is None:
            continue
        L.append(f"| {label} | " + " | ".join(f"{cat_rt[c][0]:.3f}/{cat_rt[c][1]:.3f}" for c in data.CATEGORIES) +
                 f" | {all_rt[0]:.3f}/{all_rt[1]:.3f} | {full[label]['n_undefined_corr']} |")
    (RES / "summary_qf.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
