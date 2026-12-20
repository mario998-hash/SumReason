"""Compute per-frame perceptual hashes of the reference videos (maintainers; run once on the annotated videos).

The release ships these 64-bit hashes (about 1.7 MB for all 37 videos) instead of any frame, so that anyone who
re-creates a video from its source can check that it is frame-aligned with the annotations.

    python scripts/video_prep/make_fingerprints.py --videos /path/to/annotated/videos
"""
import argparse
from multiprocessing import Pool

import numpy as np

from common import FINGERPRINTS, MANIFEST, read_manifest, video_hashes


def _one(args):
    vid, path = args
    h, n, fps, w, hh = video_hashes(path)
    return vid, h, n, fps, w, hh


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", required=True, help="folder with <youtube id>.mp4 of the annotated videos")
    ap.add_argument("--out", default=str(FINGERPRINTS))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    from pathlib import Path
    rows = [r for r in read_manifest() if (Path(a.videos) / f"{r['video_id']}.mp4").exists()]
    with Pool(a.workers) as pool:
        res = pool.map(_one, [(r["video_id"], Path(a.videos) / f"{r['video_id']}.mp4") for r in rows])
    arrays, short = {}, []
    for (vid, h, n, fps, w, hh), r in zip(res, rows):
        declared = int(r["n_frames"])
        assert len(h) == n and n >= 0.9 * declared, f"{vid}: only {n} of {declared} frames could be decoded"
        arrays[vid] = h                                    # hashes of the frames a decoder returns (a prefix of the video)
        if n != declared:
            short.append((vid, declared - n))
        print(f"{vid}: {n} frames decoded of {declared} declared, {fps:.3f} fps, {w}x{hh}")
    if short:
        print(f"\n{len(short)} videos have undecodable frames at the end (declared - decoded): {dict(short)}")
    np.savez_compressed(a.out, **arrays)
    print(f"wrote {a.out} ({len(arrays)} videos)")


if __name__ == "__main__":
    main()
