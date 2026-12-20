"""Shared helpers for the video-preparation scripts: manifest, ffmpeg lookup, perceptual frame hashes."""
import csv
import os
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(os.environ.get("SUMREASON_ROOT", Path(__file__).resolve().parents[2]))
MANIFEST = ROOT / "data" / "video" / "video_manifest.csv"
FINGERPRINTS = ROOT / "data" / "video" / "fingerprints.npz"
RAW_DIR = ROOT / "data" / "video" / "raw"          # downloaded originals (never committed)
VIDEO_DIR = ROOT / "data" / "video" / "videos"     # prepared, muted, frame-aligned videos (never committed)

_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def find_ffmpeg():
    exe = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if not exe:
        raise SystemExit("ffmpeg not found: install it or set FFMPEG=/path/to/ffmpeg")
    return exe


def find_ffprobe():
    exe = os.environ.get("FFPROBE") or shutil.which("ffprobe")
    if not exe:
        sibling = Path(find_ffmpeg()).with_name("ffprobe")
        exe = str(sibling) if sibling.exists() else None
    if not exe:
        raise SystemExit("ffprobe not found: install ffmpeg or set FFPROBE=/path/to/ffprobe")
    return exe


def nominal_fps(path):
    """The container's nominal (constant) frame rate as a fraction string such as '30000/1001'.  Some videos have a
    slightly irregular *average* rate (variable frame rate); the nominal rate is what a re-encode should target."""
    out = subprocess.run([find_ffprobe(), "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=r_frame_rate", "-of", "csv=p=0", str(path)], check=True, capture_output=True, text=True)
    return out.stdout.strip()


def read_manifest(path=MANIFEST):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_manifest(rows, path=MANIFEST):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def rational_fps(fps, max_den=1001):
    """25 -> '25/1', 29.97003 -> '30000/1001' (exact NTSC rates, so frame counts survive re-encoding)."""
    fr = Fraction(float(fps)).limit_denominator(max_den)
    return f"{fr.numerator}/{fr.denominator}"


def dhash(frame_bgr):
    """64-bit difference hash of a frame: gray, 9x8 area-resize, left-right gradient signs.
    Stable under re-encoding and rescaling; reveals nothing about the content beyond a coarse gradient layout."""
    g = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (small[:, 1:] > small[:, :-1]).astype(np.uint8).ravel()
    return np.packbits(bits).view(">u8")[0].astype(np.uint64)


def hamming(a, b):
    """Hamming distance between uint64 hashes (arrays broadcast)."""
    x = np.bitwise_xor(np.asarray(a, dtype=np.uint64), np.asarray(b, dtype=np.uint64))
    return _POPCOUNT[x.view(np.uint8).reshape(x.shape + (8,))].sum(axis=-1)


def video_hashes(path, step=1):
    """dHash of every ``step``-th frame (decoded sequentially, so frame indices are exact).
    Returns (hashes uint64 array, n_frames_decoded, fps, width, height)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out, i = [], 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            out.append(dhash(frame))
        i += 1
    cap.release()
    return np.array(out, dtype=np.uint64), i, fps, w, h


def declared_frames(path):
    """Frame count stored in the container (this is the ``n_frames`` of the annotations).  The number of frames a decoder
    can actually return may be a few lower: the last frames of some H.264 streams cannot be decoded by OpenCV."""
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def run(cmd, **kw):
    return subprocess.run([str(c) for c in cmd], check=True, **kw)
