"""Check that prepared videos are frame-aligned with the annotations.

For every video in data/video/videos/ (or --videos): frame count, frame rate and size must equal the manifest, and
the perceptual hashes of the frames must match the shipped fingerprints (mean Hamming distance <= 6 bits of 64 and
95th percentile <= 14), and no shift of up to 3 frames may fit clearly better than the unshifted comparison.

    python scripts/video_prep/verify_videos.py [--videos DIR]
"""
import argparse
from pathlib import Path

import numpy as np

from common import FINGERPRINTS, VIDEO_DIR, declared_frames, hamming, read_manifest, video_hashes

MEAN_MAX, P95_MAX, SHIFT_GAIN = 6.0, 14.0, 0.15


def verify_one(row, path, ref_hashes, step=1, max_shift=3):
    """(ok, message) for one prepared video against its manifest row and the reference hashes.

    Checks frame count, frame rate, size, and the hash distance to the reference frames.  It also compares the
    video with the reference shifted by up to ``max_shift`` frames: if a shifted comparison fits clearly better than
    the unshifted one, an offset is reported even when the content is close (slowly changing footage).
    """
    got, n_dec, fps, w, h = video_hashes(path, step=1)
    problems = []
    declared = declared_frames(path)
    expected = int(row["n_frames"])
    reference = np.asarray(ref_hashes, dtype=np.uint64)
    # The reference videos of 14 sources end with a few frames no decoder returns (len(reference) < n_frames); a copy
    # that ends at the same point is accepted.  Any other missing frame is an error.
    if not (len(reference) <= declared <= expected) or n_dec < len(reference):
        problems.append(f"{declared} frames declared / {n_dec} decoded, expected {expected}")
    if abs(fps - float(row["fps"])) > 0.05:
        problems.append(f"{fps:.3f} fps, expected {float(row['fps']):.3f}")
    if (w, h) != (int(row["width"]), int(row["height"])):
        problems.append(f"{w}x{h}, expected {row['width']}x{row['height']}")
    fits = {}
    for sh in range(-max_shift, max_shift + 1):
        i = np.arange(max(0, -sh), min(len(reference), len(got) - sh), step)
        if len(i):
            d = hamming(reference[i], got[i + sh])
            fits[sh] = (float(d.mean()), float(np.percentile(d, 95)))
    mean, p95 = fits.get(0, (float("inf"), float("inf")))
    if mean > MEAN_MAX or p95 > P95_MAX:
        best = min(fits, key=lambda k: fits[k][0])
        hint = f"; fits with a shift of {best:+d} frames (mean {fits[best][0]:.1f})" if best != 0 and fits[best][0] < MEAN_MAX else ""
        problems.append(f"content differs (mean Hamming {mean:.1f}, p95 {p95:.0f}){hint}")
    else:
        best = min(fits, key=lambda k: fits[k][0])
        if best != 0 and fits[best][0] < mean - SHIFT_GAIN:
            problems.append(f"possible offset of {best:+d} frames (hash distance {fits[best][0]:.2f} vs {mean:.2f} unshifted)")
    return (not problems), ("; ".join(problems) if problems else f"{n_dec} frames, {fps:.3f} fps, {w}x{h}, hash distance {mean:.2f} (p95 {p95:.0f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", default=str(VIDEO_DIR))
    a = ap.parse_args()
    fp = np.load(FINGERPRINTS)
    n_ok = n_seen = 0
    for r in read_manifest():
        path = Path(a.videos) / f"{r['video_id']}.mp4"
        if not path.exists():
            continue
        n_seen += 1
        ok, msg = verify_one(r, path, fp[r["video_id"]])
        n_ok += ok
        print(f"{r['video_id']}: {'OK    ' if ok else 'FAILED'} {msg}")
    print(f"\n{n_ok} of {n_seen} videos verified")
    raise SystemExit(0 if n_ok == n_seen and n_seen else 1)


if __name__ == "__main__":
    main()
