"""Summary generation and F1 scoring exactly as in the SumReason benchmark.

A summary is a binary vector over the frames of a video.  It is built by (1) averaging the frame
scores inside every KTS shot, (2) solving a 0/1 knapsack over the shots (shot length = weight, shot
score = value) with a budget of 15 % of the frames, and (3) switching on all frames of the selected
shots.  F1 is computed against every annotator's summary and averaged over annotators.
"""
import numpy as np

BUDGET = 0.15


def knapsack(capacity, weights, values, n):
    """0/1 knapsack, returns the indices of the selected items (ascending).

    Same recursion and tie-breaking as the benchmark's reference implementation (an item is only
    taken when it strictly increases the optimum), but vectorised over the capacity axis.
    """
    capacity = int(capacity)
    K = np.zeros((n + 1, capacity + 1), dtype=np.float64)
    for i in range(1, n + 1):
        wt, val = int(weights[i - 1]), float(values[i - 1])
        K[i] = K[i - 1]
        if wt <= capacity:
            take = val + K[i - 1, : capacity + 1 - wt]
            K[i, wt:] = np.maximum(take, K[i - 1, wt:])
    selected, w = [], capacity
    for i in range(n, 0, -1):
        if K[i, w] != K[i - 1, w]:
            selected.insert(0, i - 1)
            w -= int(weights[i - 1])
    return selected


def generate_summary(shot_bounds, frame_scores, portion=BUDGET):
    """Binary summary of one video.

    shot_bounds : (n_shots, 2) array of [first_frame, last_frame] (inclusive), the KTS change points.
    frame_scores: importance score per frame (length >= last shot end + 1).
    The budget is ``int((last_shot_end + 1) * portion)`` frames.
    """
    shot_bounds = np.asarray(shot_bounds)
    scores = np.asarray(frame_scores, dtype=np.float64)
    lengths = [int(e) - int(s) + 1 for s, e in shot_bounds]
    shot_scores = [float(scores[int(s): int(e) + 1].mean()) for s, e in shot_bounds]
    n_frames = int(shot_bounds[-1][1]) + 1
    selected = knapsack(int(n_frames * portion), lengths, shot_scores, len(lengths))
    summary = np.zeros(n_frames, dtype=np.int8)
    for k in selected:
        summary[int(shot_bounds[k][0]): int(shot_bounds[k][1]) + 1] = 1
    return summary


def prf_per_annotator(summary, user_summary):
    """(n_annotators, 3) array of [precision, recall, F1] in percent, one row per annotator."""
    user_summary = np.asarray(user_summary)
    n = max(len(summary), user_summary.shape[1])
    S = np.zeros(n, dtype=int)
    S[: len(summary)] = summary
    rows = []
    for u in user_summary:
        G = np.zeros(n, dtype=int)
        G[: user_summary.shape[1]] = u
        overlap = int((S & G).sum())
        p = 0.0 if S.sum() == 0 else overlap / S.sum()
        r = 0.0 if G.sum() == 0 else overlap / G.sum()
        f = 0.0 if p + r == 0 else 2 * p * r / (p + r)
        rows.append((100 * p, 100 * r, 100 * f))
    return np.array(rows)


def f1_scores(summary, user_summary):
    """[precision, recall, F1] (percent), each averaged over annotators (the benchmark's 'avg' protocol)."""
    return prf_per_annotator(summary, user_summary).mean(axis=0)
