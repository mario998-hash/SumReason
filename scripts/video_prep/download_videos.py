"""Download the original videos from their sources (video stream only, so no audio is ever stored).

    pip install yt-dlp
    python scripts/video_prep/download_videos.py            # all videos of the manifest
    python scripts/video_prep/download_videos.py --ids 0kfJ7Lu4tvo 32Y5sXmGr80

Files go to data/video/raw/<id>.<ext>.  The videos belong to their owners and are NOT redistributed with
SumReason; please respect the terms of the platform and the rights of the owners.  Some sources may have been
removed or made private since the benchmark was built: they are reported at the end, and the corresponding
annotations and features remain usable.  Next step: prepare_videos.py.
"""
import argparse
import csv
import time

from common import RAW_DIR, read_manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", nargs="*", help="only these video ids")
    ap.add_argument("--out", default=str(RAW_DIR))
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--sleep", type=float, default=2.0, help="seconds between videos")
    ap.add_argument("--cookies", help="cookies.txt for videos that need a signed-in session")
    ap.add_argument("--try-unavailable", action="store_true", help="also try videos the manifest marks unavailable")
    a = ap.parse_args()
    try:
        import yt_dlp
    except ImportError:
        raise SystemExit("yt-dlp is required: pip install yt-dlp")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    rows = [r for r in read_manifest() if not a.ids or r["video_id"] in a.ids]
    report = []
    for r in rows:
        vid = r["video_id"]
        if r["availability"] != "available" and not a.try_unavailable:
            report.append((vid, "skipped (marked unavailable)", ""))
            continue
        if list(RAW_DIR.glob(f"{vid}.*")):
            report.append((vid, "exists", ""))
            continue
        opts = {"outtmpl": f"{a.out}/{vid}.%(ext)s",
                "format": "bestvideo[ext=mp4]/bestvideo",      # video stream only: the benchmark videos are muted
                "noplaylist": True, "retries": a.retries, "quiet": True, "no_warnings": True}
        if a.cookies:
            opts["cookiefile"] = a.cookies
        status, err = "ok", ""
        for attempt in range(a.retries):
            try:
                with yt_dlp.YoutubeDL(opts) as ydl:
                    ydl.download([r["youtube_url"]])
                break
            except Exception as e:                           # network errors, removed or private videos
                status, err = "failed", str(e).splitlines()[0][:200]
                time.sleep(2 * (attempt + 1))
        report.append((vid, status, err))
        print(f"{vid}: {status} {err}", flush=True)
        time.sleep(a.sleep)
    with open(RAW_DIR / "download_report.csv", "w", newline="") as f:
        csv.writer(f).writerows([("video_id", "status", "error")] + report)
    bad = [x for x in report if x[1] == "failed"]
    print(f"\n{sum(x[1] in ('ok', 'exists') for x in report)} available locally, {len(bad)} failed:")
    for vid, _, err in bad:
        print(f"  {vid}: {err}")


if __name__ == "__main__":
    main()
