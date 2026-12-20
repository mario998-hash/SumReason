"""End-to-end test of the video pipeline on synthetic videos (needs ffmpeg and OpenCV).  No network."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "video_prep"))
HAVE_FFMPEG = bool(os.environ.get("FFMPEG") or shutil.which("ffmpeg"))
if HAVE_FFMPEG:
    from align import find_start                                   # noqa: E402
    from common import find_ffmpeg, hamming, video_hashes          # noqa: E402
    from prepare_videos import prepare                             # noqa: E402
    from verify_videos import verify_one                           # noqa: E402

ROW = dict(video_id="synthetic", n_frames="200", fps="25.0", fps_rational="25/1", width="240", height="136")


@unittest.skipUnless(HAVE_FFMPEG, "ffmpeg not available")
class TestVideoPrep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        ff = find_ffmpeg()
        run = lambda *a: subprocess.run([ff, "-y", "-loglevel", "error", *a], check=True)
        # an "original" with audio, larger than the annotated excerpt
        run("-f", "lavfi", "-i", "mandelbrot=size=320x180:rate=25", "-f", "lavfi", "-i", "sine=frequency=440",
            "-t", "20", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(cls.tmp / "raw.mp4"))
        # the "annotated" video: frames 150-349 of the original, smaller, re-encoded
        run("-i", str(cls.tmp / "raw.mp4"), "-an", "-vf", "trim=start_frame=150:end_frame=350,setpts=PTS-STARTPTS,scale=240:136",
            "-c:v", "libx264", "-crf", "23", str(cls.tmp / "ref.mp4"))
        cls.ref = video_hashes(cls.tmp / "ref.mp4")[0]
        cls.raw, _, cls.raw_fps, _, _ = video_hashes(cls.tmp / "raw.mp4")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_alignment_finds_the_excerpt(self):
        res = find_start(self.ref, 25.0, self.raw, self.raw_fps)
        self.assertEqual(res["start_frame"], 150)
        self.assertLess(res["cost"], 2.0)
        self.assertGreater(res["margin"], 5.0)

    def test_prepare_and_verify(self):
        out = self.tmp / "prepared.mp4"
        prepare(ROW, self.tmp / "raw.mp4", out, 150, find_ffmpeg())
        ok, msg = verify_one(ROW, out, self.ref)
        self.assertTrue(ok, msg)
        probe = subprocess.run([find_ffmpeg(), "-i", str(out)], capture_output=True, text=True).stderr
        self.assertNotIn("Audio:", probe)                          # muted

    def test_one_frame_offset_is_detected(self):
        out = self.tmp / "shifted.mp4"
        prepare(ROW, self.tmp / "raw.mp4", out, 151, find_ffmpeg())
        ok, msg = verify_one(ROW, out, self.ref)
        self.assertFalse(ok)
        self.assertIn("offset", msg)

    def test_wrong_content_fails(self):
        out = self.tmp / "wrong.mp4"
        prepare(ROW, self.tmp / "raw.mp4", out, 250, find_ffmpeg())    # a different excerpt of the same video
        ok, msg = verify_one(ROW, out, self.ref)
        self.assertFalse(ok)

    def test_hamming(self):
        a = np.array([0, 1, 3], dtype=np.uint64)
        self.assertEqual(hamming(a, np.zeros(3, dtype=np.uint64)).tolist(), [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
