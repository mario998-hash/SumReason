"""Turn the downloaded originals into the benchmark videos: muted, cut to the annotated excerpt, frame-exact.

For every video this re-creates what the annotators saw: conversion to the reference frame rate, scaling to the
reference size, the excerpt [start_frame, start_frame + n_frames), no audio, no metadata.  The result is checked
(frame count, rate, size, perceptual hashes against data/video/fingerprints.npz).

    python scripts/video_prep/prepare_videos.py                  # all videos with a raw download
    python scripts/video_prep/prepare_videos.py --ids 0kfJ7Lu4tvo
    python scripts/video_prep/prepare_videos.py --auto-align     # find start_frame on the fly if the manifest has none

Needs ffmpeg (or FFMPEG=/path/to/ffmpeg).  Output: data/video/videos/<id>.mp4
"""
import argparse
import sys
from pathlib import Path

import numpy as np

from align import find_start
from common import FINGERPRINTS, RAW_DIR, VIDEO_DIR, find_ffmpeg, read_manifest, run, video_hashes
from verify_videos import verify_one


def prepare(row, raw_path, out_path, start_frame, ffmpeg):
    n, w, h = int(row["n_frames"]), int(row["width"]), int(row["height"])
    vf = (f"fps={row['fps_rational']},scale={w}:{h}:flags=bicubic,"
          f"trim=start_frame={start_frame}:end_frame={start_frame + n},setpts=PTS-STARTPTS")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    run([ffmpeg, "-y", "-loglevel", "error", "-i", raw_path, "-an", "-sn", "-dn", "-map_metadata", "-1",
         "-vf", vf, "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p",
         "-r", row["fps_rational"], "-movflags", "+faststart", out_path])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--raw", default=str(RAW_DIR))
    ap.add_argument("--out", default=str(VIDEO_DIR))
    ap.add_argument("--auto-align", action="store_true", help="find the start with the shipped fingerprints when start_frame is empty")
    a = ap.parse_args()
    ffmpeg = find_ffmpeg()
    fp = np.load(FINGERPRINTS)
    results = []
    for r in read_manifest():
        vid = r["video_id"]
        if a.ids and vid not in a.ids:
            continue
        raws = [f for f in sorted(Path(a.raw).glob(f"{vid}.*")) if f.suffix in (".mp4", ".mkv", ".webm", ".mov")]
        if not raws:
            results.append((vid, "no raw download"))
            continue
        start = r["start_frame"]
        if start == "":
            if not a.auto_align:
                results.append((vid, "start_frame unknown: run derive_manifest.py or use --auto-align"))
                continue
            hashes, _, raw_fps, _, _ = video_hashes(raws[0])
            res = find_start(fp[vid], float(r["fps"]), hashes, raw_fps)
            if res["cost"] > 8.0 or res["margin"] < 3.0:
                results.append((vid, f"alignment not reliable (cost {res['cost']:.1f}, margin {res['margin']:.1f})"))
                continue
            start = res["start_frame"]
        out = Path(a.out) / f"{vid}.mp4"
        prepare(r, raws[0], out, int(start), ffmpeg)
        ok, msg = verify_one(r, out, fp[vid])
        results.append((vid, ("OK " if ok else "FAILED ") + msg))
        print(f"{vid}: {results[-1][1]}", flush=True)
    bad = [x for x in results if not x[1].startswith("OK")]
    print(f"\n{len(results) - len(bad)} of {len(results)} videos ready in {a.out}")
    for vid, msg in bad:
        print(f"  {vid}: {msg}")
    sys.exit(1 if any(x[1].startswith("FAILED") for x in results) else 0)


if __name__ == "__main__":
    main()
