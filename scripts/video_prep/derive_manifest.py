"""Find where every annotated video starts inside its downloaded original and write it to the manifest.

Maintainer step, run once after download_videos.py (the result is committed as ``start_frame`` in
data/video/video_manifest.csv).  It compares the per-frame hashes shipped in data/video/fingerprints.npz with the
hashes of the downloaded video, so no frame of the annotated videos is needed.

    python scripts/video_prep/derive_manifest.py            # print the alignment of every downloaded video
    python scripts/video_prep/derive_manifest.py --update   # also write start_frame / source_duration_s
"""
import argparse

import numpy as np

from align import find_start
from common import FINGERPRINTS, RAW_DIR, read_manifest, video_hashes, write_manifest

MAX_COST, MIN_MARGIN = 8.0, 3.0      # mean Hamming bits (of 64) accepted as "same footage", and required ambiguity gap


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=str(RAW_DIR))
    ap.add_argument("--update", action="store_true", help="write the result into the manifest")
    a = ap.parse_args()
    fp = np.load(FINGERPRINTS)
    rows = read_manifest()
    from pathlib import Path
    for r in rows:
        vid = r["video_id"]
        files = sorted(Path(a.raw).glob(f"{vid}.*"))
        files = [f for f in files if f.suffix in (".mp4", ".mkv", ".webm", ".mov")]
        if not files:
            continue
        raw, n_raw, raw_fps, w, h = video_hashes(files[0])
        res = find_start(fp[vid], float(r["fps"]), raw, raw_fps)
        ok = res["cost"] <= MAX_COST and res["margin"] >= MIN_MARGIN
        whole = res["start_raw_frame"] == 0 and abs(n_raw / raw_fps - float(r["duration_s"])) < 1.0
        print(f"{vid}: start {res['start_s']:.3f}s (reference frame {res['start_frame']}), cost {res['cost']:.2f}, "
              f"margin {res['margin']:.2f}, source {n_raw / raw_fps:.1f}s {w}x{h} -> "
              f"{'OK' if ok else 'CHECK MANUALLY'}{' (reference is the whole video: no cut needed)' if whole and ok else ''}")
        if a.update and ok:
            r["start_frame"] = str(res["start_frame"])
            r["source_duration_s"] = f"{n_raw / raw_fps:.3f}"
    if a.update:
        write_manifest(rows)
        print("manifest updated")


if __name__ == "__main__":
    main()
