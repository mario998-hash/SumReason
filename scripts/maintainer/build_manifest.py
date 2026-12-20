"""How data/video/video_manifest.csv was produced (maintainers; needs the annotated videos).

Reads the technical properties of the annotated videos with OpenCV, the source URL / channel / availability from
the licence audit, and the standard-setting keys from the release data.  ``fps_rational`` is the nominal (ffprobe ``r_frame_rate``) rate; ``video_id`` is the key used by the annotations
(for one video it contains a '&t=89s' suffix, kept as is), ``youtube_id`` the clean id.  ``start_frame`` stays empty until
``scripts/video_prep/derive_manifest.py`` has aligned the videos with fresh downloads.

    python scripts/maintainer/build_manifest.py --videos VIDEOS --audit video_license_audit.csv --probe license_probe.tsv
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "video_prep"))
from common import MANIFEST, nominal_fps     # noqa: E402
from sumreason import data                    # noqa: E402

FIELDS = ["video_id", "youtube_id", "youtube_url", "url_start_s", "source_channel", "license", "availability", "in_standard", "standard_key",
          "n_queries", "n_frames", "fps", "fps_rational", "width", "height", "duration_s", "start_frame", "source_duration_s"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", required=True)
    ap.add_argument("--audit", required=True, help="csv with columns id,url")
    ap.add_argument("--probe", required=True, help="tsv: id, license (NA = no Creative Commons licence) or UNAVAILABLE, channel")
    a = ap.parse_args()
    urls = {r["id"]: r["url"] for r in csv.DictReader(open(a.audit))}
    import re
    def split_url(u):                       # 'watch?v=ID&t=89s' -> clean url, id, start hint in seconds
        m = re.search(r"v=([A-Za-z0-9_-]{11})", u)
        t = re.search(r"[&?]t=(\d+)", u)
        return f"https://www.youtube.com/watch?v={m.group(1)}", m.group(1), t.group(1) if t else ""
    probe = {}
    for line in open(a.probe):
        p = line.rstrip("\n").split("\t")
        probe[p[0]] = dict(status=p[1], channel=p[2] if len(p) > 2 else "")
    std = {}
    with data.open_h5("standard") as h5:
        for k in h5.keys():
            std[data.video_id_of(h5, k)] = k
    nq = {}
    for q in data.load_queries():
        nq[q["video_id"]] = nq.get(q["video_id"], 0) + 1
    rows = []
    for vid in sorted(urls):
        cap = cv2.VideoCapture(str(Path(a.videos) / f"{vid}.mp4"))
        n, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        gone = probe[vid]["status"] == "UNAVAILABLE"
        clean_url, yt_id, t_hint = split_url(urls[vid])
        rows.append(dict(video_id=vid, youtube_id=yt_id, youtube_url=clean_url, url_start_s=t_hint, source_channel=probe[vid]["channel"],
                         license="unavailable at audit time" if gone else "standard YouTube licence (not Creative Commons)",
                         availability="unavailable" if gone else "available", in_standard="yes" if vid in std else "no",
                         standard_key=std.get(vid, ""), n_queries=nq.get(vid, 0), n_frames=n, fps=f"{fps:.8f}",
                         fps_rational=nominal_fps(Path(a.videos) / f"{vid}.mp4"), width=w, height=h, duration_s=f"{n / fps:.3f}",
                         start_frame="", source_duration_s=""))
    with open(MANIFEST, "w", newline="") as f:
        w_ = csv.DictWriter(f, fieldnames=FIELDS)
        w_.writeheader()
        w_.writerows(rows)
    print(f"wrote {MANIFEST} ({len(rows)} videos)")


if __name__ == "__main__":
    main()
