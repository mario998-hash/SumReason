#!/usr/bin/env bash
# Re-create the benchmark videos from their sources: download -> find the cut -> trim + mute -> verify.
#
#   bash scripts/video_prep/run_all.sh                 # all videos
#   bash scripts/video_prep/run_all.sh 0kfJ7Lu4tvo ... # only these video ids
#
# Needs: yt-dlp (pip install yt-dlp), ffmpeg and ffprobe on the PATH (or FFMPEG / FFPROBE set), internet access.
# Output: data/video/videos/<id>.mp4  (video stream only, frame-exact excerpt of the original)
set -euo pipefail
cd "$(dirname "$0")"
IDS=("$@")
ARGS=()
if [ ${#IDS[@]} -gt 0 ]; then ARGS=(--ids "${IDS[@]}"); fi

echo "== 1/4 download (video stream only, no audio)"
python download_videos.py ${ARGS[@]+"${ARGS[@]}"}

echo "== 2/4 find where each annotated excerpt starts inside its original (per-frame hash alignment)"
python derive_manifest.py --update

echo "== 3/4 trim to the excerpt, mute, convert to the reference frame rate and size"
python prepare_videos.py ${ARGS[@]+"${ARGS[@]}"}

echo "== 4/4 verify frame count, frame rate, size, content and frame offset"
python verify_videos.py
