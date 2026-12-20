"""Reference baselines of the benchmark: PoR (random), PoH (human) and the constant-score baseline.

* PoR (Performance of Random): random importance scores through the same pipeline as every method.
  ``frame`` = one random score per frame (query-focused tables), ``pick`` = one per sampled step,
  ``2s`` / ``kts`` = one per 2-second segment / KTS shot.  Averaged over ``--seeds`` seeds per video.
* PoH (Performance of Human): the summary of one randomly drawn annotator scored against the other nine
  (leave-one-annotator-out), averaged over seeds.  This is the human upper bound.
* constant: all frames get the same score, so the knapsack on ties picks the most shots.

    python -m sumreason.baselines --setting qf --kind por --variant frame --seeds 100
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np

from . import data
from .evaluate import build_units, expand_scene_scores, format_summary, summarize
from .summary import f1_scores, generate_summary


def _load(setting):
    ann = data.load_annotations()
    items = {}
    with data.open_h5(setting) as h5:
        for k in sorted(h5.keys()):                       # string-sorted keys: fixes the order of random draws
            g = h5[k]
            items[k] = dict(cps=np.array(g["change_points"]), picks=np.array(g["picks"]).astype(int),
                            us=np.array(g["user_summary"]), n=int(np.array(g["n_frames"])),
                            fps=ann[data.video_id_of(h5, k)]["fps"])
    return items


def _random_frame_scores(it, variant):
    n = int(it["cps"][-1][1]) + 1
    if variant == "frame":
        return np.random.rand(n)
    if variant == "pick":
        pred = np.random.rand(len(it["picks"]))
        fs, picks = np.zeros(n), it["picks"]
        for i in range(len(picks)):
            fs[picks[i]: picks[i + 1] if i + 1 < len(picks) else n] = pred[i]
        return fs
    units = build_units(it["n"], it["fps"], "segment" if variant == "2s" else "kts", it["cps"])
    return expand_scene_scores(np.random.rand(len(units)), units, it["n"])[:n]


def por(setting, seeds=100, variant="frame"):
    items = _load(setting)
    acc = {k: [] for k in items}
    for seed in range(seeds):
        random.seed(seed)
        np.random.seed(seed)
        for k, it in items.items():
            summary = generate_summary(it["cps"], _random_frame_scores(it, variant))
            acc[k].append(f1_scores(summary, it["us"]))
    return {k: np.mean(v, axis=0) for k, v in acc.items()}


def poh(setting, seeds=100):
    items = _load(setting)
    acc = {k: [] for k in items}
    for seed in range(seeds):
        random.seed(seed)
        np.random.seed(seed)
        for k, it in items.items():
            us = it["us"]
            idx = random.randint(0, us.shape[0] - 1)
            acc[k].append(f1_scores(us[idx], np.delete(us, idx, axis=0)))
    return {k: np.mean(v, axis=0) for k, v in acc.items()}


def constant(setting):
    items = _load(setting)
    return {k: f1_scores(generate_summary(it["cps"], np.ones(int(it["cps"][-1][1]) + 1)), it["us"])
            for k, it in items.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setting", choices=list(data.SETTINGS), default="qf")
    ap.add_argument("--kind", choices=["por", "poh", "constant"], required=True)
    ap.add_argument("--variant", choices=["frame", "pick", "2s", "kts"], default="frame", help="PoR only")
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--out", help="write per-key results and the summary to this JSON file")
    a = ap.parse_args()
    per_key = {"por": lambda: por(a.setting, a.seeds, a.variant), "poh": lambda: poh(a.setting, a.seeds),
               "constant": lambda: constant(a.setting)}[a.kind]()
    summary = summarize(per_key, a.setting)
    name = f"{a.kind}" + (f"-{a.variant}" if a.kind == "por" else "") + f" [{a.setting}]"
    print(format_summary(name, summary))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump(dict(setting=a.setting, kind=a.kind, variant=a.variant, seeds=a.seeds,
                       per_key={k: dict(precision=v[0], recall=v[1], f1=v[2]) for k, v in per_key.items()},
                       summary=summary), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
