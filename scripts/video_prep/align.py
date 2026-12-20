"""Find where a reference video (the one that was annotated) starts inside a freshly downloaded original."""
import numpy as np

from common import hamming


def find_start(ref_hashes, ref_fps, raw_hashes, raw_fps, stride=None, guard_s=2.0):
    """Best start of the reference inside the raw video, by minimising the mean Hamming distance between the
    reference hashes and the raw hashes at the corresponding times.

    Returns dict(start_raw_frame, start_s, start_frame (in reference frames), cost, margin).  ``cost`` is the mean
    Hamming distance (0-64) at the best start, ``margin`` the gap to the best start more than ``guard_s`` seconds
    away (a small margin means the alignment is ambiguous, e.g. a static video).
    """
    ref = np.asarray(ref_hashes, dtype=np.uint64)
    raw = np.asarray(raw_hashes, dtype=np.uint64)
    scale = raw_fps / ref_fps
    span = int(np.ceil(len(ref) * scale))
    if len(raw) < span:
        raise ValueError(f"raw video ({len(raw)} frames) is shorter than the reference ({span} raw frames)")
    stride = stride or max(1, int(round(ref_fps / 2)))
    idx = np.arange(0, len(ref), stride)
    offs = np.minimum(np.round(idx * scale).astype(int), len(raw) - 1)
    starts = np.arange(0, len(raw) - span + 1)
    cost = np.empty(len(starts))
    for lo in range(0, len(starts), 512):                     # chunked to bound memory
        s = starts[lo: lo + 512]
        J = np.minimum(s[:, None] + offs[None, :], len(raw) - 1)
        cost[lo: lo + 512] = hamming(ref[idx][None, :], raw[J]).mean(axis=1)
    best = int(np.argmin(cost))
    far = np.abs(starts - best) > guard_s * raw_fps
    margin = float(cost[far].min() - cost[best]) if far.any() else float("inf")
    return dict(start_raw_frame=int(starts[best]), start_s=float(starts[best] / raw_fps),
                start_frame=int(round(starts[best] / raw_fps * ref_fps)), cost=float(cost[best]), margin=margin)
