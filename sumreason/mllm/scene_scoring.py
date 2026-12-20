"""Zero-shot MLLM scene scoring on SumReason (query-focused setting).

Each KTS scene (or fixed 2 s segment) is scored 1-5 for its relevance to the query by a video-MLLM, either from
frames sampled inside the scene (per-scene mode) or from the whole video plus the scene timestamps
(--whole_video).  Scores are expanded to frames and evaluated with the benchmark's own knapsack + F1.
No model is trained or fine-tuned.

    python -m sumreason.mllm.scene_scoring --model Qwen/Qwen3-VL-8B-Instruct --granularity kts
    python -m sumreason.mllm.scene_scoring --model Qwen/Qwen3-VL-8B-Instruct --whole_video --video_chunk 10 --granularity segment

Per-scene scores of every run reported in the paper are stored in results/mllm_scoring/scores_cache/, so the
tables can be recomputed without any model: ``python -m sumreason.evaluate --scene-scores <folder> --granularity kts``.
Needs the videos in data/video/videos (scripts/video_prep) and, per model family, torch + transformers
(Qwen3-VL, InternVL3) or the google-genai / openai clients (Gemini, GPT).  API keys come from the
environment (GOOGLE_API_KEY / OPENAI_API_KEY), never from the repository.
"""
import argparse
import os
import json
import sys
import re

# Drop broken SSL_CERT_FILE/DIR (cluster quirk) before any httpx-based client loads.
for _ssl_var in ("SSL_CERT_FILE", "SSL_CERT_DIR"):
    _p = os.environ.get(_ssl_var)
    if _p and not os.path.exists(_p):
        del os.environ[_ssl_var]

import numpy as np
# silence ffmpeg's benign "mmco: unref short failure" decoder warnings from cv2 seeks
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")
import cv2
import h5py
from PIL import Image

# ---------------------------------------------------------------------------
# Direct MLLM scene-scoring on SumReason (query-conditioned).
# For each KTS scene we sample K raw frames and ask a video-MLLM to score the
# scene's relevance to the query (1-5). Scene scores are expanded to frame scores
# and fed through the benchmark's OWN evaluation (KTS + knapsack + F1), so the
# results are directly comparable to the existing baselines.
#
# Local Qwen3-VL / LLaVA via transformers; Gemini would run in an API env.
# ---------------------------------------------------------------------------

from sumreason import data as _data                                        # noqa: E402
from sumreason.summary import generate_summary as _generate_summary        # noqa: E402


def generate_summary(shot_bounds, videos_frame_scores, n_frames):
    """List version used below: one knapsack summary per video (the benchmark's 15 % budget)."""
    return [_generate_summary(sb, fs) for sb, fs in zip(shot_bounds, videos_frame_scores)]


def evaluate_summary_fscore_all(predicted_summary, user_summary, eval_method):
    """Verbatim copy of the benchmark's evaluation_metrics.evaluate_summary_fscore_all."""
    max_len = max(len(predicted_summary), user_summary.shape[1])
    S = np.zeros(max_len, dtype=int)
    G = np.zeros(max_len, dtype=int)
    S[:len(predicted_summary)] = predicted_summary
    results = []
    for user in range(user_summary.shape[0]):
        G[:user_summary.shape[1]] = user_summary[user]
        overlapped = S & G
        precision = 0 if sum(S) == 0 else sum(overlapped) / sum(S)
        recall = 0 if sum(G) == 0 else sum(overlapped) / sum(G)
        if precision + recall == 0:
            results.append((0, 0, 0))
        else:
            results.append([precision * 100, recall * 100,
                            (2 * precision * recall * 100 / (precision + recall))])
    results = np.array(results)
    if eval_method == "max":
        return results[np.argmax([y[2] for y in results])]
    return np.mean(results, axis=0)


def eval_frame_scores(frame_scores, gt_file, keys, metric):
    """Replicates evaluator.evaluate_summaries_all's F1 path (no scipy / no rho-tau)."""
    with h5py.File(gt_file, 'r') as hdf:
        shot_bound, n_frames, user_summaries = [], [], []
        for k in keys:
            shot_bound.append(np.array(hdf[k + '/change_points']))
            n_frames.append(int(np.array(hdf[k + '/n_frames'])))
            user_summaries.append(np.array(hdf[k + '/user_summary']))
    videos_frame_scores = [np.array(frame_scores[k]) for k in keys]
    machine = generate_summary(shot_bound, videos_frame_scores, n_frames)
    eval_method = 'max' if metric == 'summe' else 'avg'
    results = [evaluate_summary_fscore_all(m, u, eval_method)
               for m, u in zip(machine, user_summaries)]
    return np.array(results)   # (n_videos, 3): per-video [precision, recall, F1]

PROMPT_TEMPLATE = """You are an expert video summarization judge specializing in visual temporal reasoning and query-conditioned relevance evaluation.

Task: You are given a natural-language query and a temporal sequence of sampled frames from a single video scene. Judge how relevant this scene is to the query and assign an integer relevance score from 1 to 5.

Relevance Rubric:
- 1 (Irrelevant): No visual elements related to the query; background filler.
- 2 (Marginally Relevant): Minor related visual context, misses the core event.
- 3 (Moderately Relevant): Partially depicts the queried event, lacking key details/actions.
- 4 (Highly Relevant): Clearly depicts the queried event with strong visual evidence.
- 5 (Essential): A primary visual highlight directly satisfying the central query intent.

Exclusion queries: if the query asks to EXCLUDE or AVOID content, score how well the scene AVOIDS it - a scene free of the unwanted content scores 5, a scene containing it scores 1.

Instructions:
1. Analyze the visual content and temporal progression across the frames.
2. Compare the visual evidence against the query.
3. Answer with a single integer from 1 to 5, nothing else.

Query: "{query}"
"""


def _openai_is_reasoning(model_name):
    # o-series and gpt-5 family only accept the default temperature (1)
    return model_name.lower().startswith(("o1", "o3", "o4", "gpt-5"))


def parse_score(text, lo=1, hi=5):
    """Local models can be chatty; take the first integer and clamp to [lo, hi]."""
    m = re.search(r'\d+', text)
    if m is None:
        return lo
    return max(lo, min(hi, int(m.group())))


def get_fps(video_path):
    vc = cv2.VideoCapture(video_path)
    fps = vc.get(cv2.CAP_PROP_FPS) or 25.0
    vc.release()
    return fps


def build_units(n_frames, fps, granularity, change_points, segment_seconds):
    """Return the list of (start, end) frame ranges to score."""
    if granularity == 'segment':
        seg = max(1, int(round(segment_seconds * fps)))
        return [(i, min(i + seg, n_frames)) for i in range(0, n_frames, seg)]
    # KTS scenes (native eval unit); end is exclusive
    return [(int(s), int(e) + 1) for s, e in change_points]


def extract_frames_for_units(video_path, units, sample_fps, cap, fps):
    """Open the video once; per (start,end) unit sample ~sample_fps frames uniformly,
    capped at `cap` (min 1). Returns a list of PIL-frame lists aligned with `units`."""
    vc = cv2.VideoCapture(video_path)
    per_unit_idxs = []
    for (st, en) in units:
        en = max(st + 1, en)
        n = max(1, min(int(round((en - st) / fps * sample_fps)), cap))
        per_unit_idxs.append([int(x) for x in np.linspace(st, en - 1, n)])
    frames_of = {}
    for i in sorted({i for idxs in per_unit_idxs for i in idxs}):
        vc.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, fr = vc.read()
        if ok:
            frames_of[i] = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    vc.release()
    readable = sorted(frames_of)
    out = []
    for idxs in per_unit_idxs:
        fl = [frames_of[i] for i in idxs if i in frames_of]
        # tail segments can land on the video's last (undecodable) frames; if a unit
        # got nothing but the video is readable elsewhere, use the nearest readable frame.
        if not fl and readable:
            mid = idxs[len(idxs) // 2]
            fl = [frames_of[min(readable, key=lambda j: abs(j - mid))]]
        out.append(fl)
    return out


class QwenVLScorer:
    """Local Qwen3-VL (or any AutoModelForImageTextToText) scene scorer."""
    def __init__(self, model, max_new_tokens=8):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.max_new_tokens = max_new_tokens
        self.processor = AutoProcessor.from_pretrained(model)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model, torch_dtype="auto", device_map="auto",
        )

    def score(self, frames, query):
        from qwen_vl_utils import process_vision_info
        prompt = PROMPT_TEMPLATE.format(query=query)
        content = [{"type": "image", "image": f} for f in frames] + [{"type": "text", "text": prompt}]
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(text=[text], images=image_inputs, videos=video_inputs,
                                padding=True, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            gen = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        out = gen[0][inputs.input_ids.shape[1]:]
        txt = self.processor.decode(out, skip_special_tokens=True)
        return parse_score(txt)


class InternVLScorer:
    """InternVL3 scene scorer via transformers' NATIVE InternVL support.

    Use the HF-format checkpoints (the '-hf' suffix, e.g. OpenGVLab/InternVL3-8B-hf).
    The non-hf OpenGVLab repos ship custom modeling code that is incompatible with
    transformers 5.12 (AutoModel loads InternVLChatModel and crashes in finalize).
    """
    def __init__(self, model, max_new_tokens=8):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.max_new_tokens = max_new_tokens
        self.processor = AutoProcessor.from_pretrained(model)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model, torch_dtype="auto", device_map="auto",
        )

    def score(self, frames, query):
        prompt = PROMPT_TEMPLATE.format(query=query)
        # Pre-resize to 448x448 so InternVL's dynamic tiling yields 1 tile/frame
        # (~256 tokens each) instead of ~9 tiles, keeping many frames under the
        # 8192-token context limit.
        frames = [f.convert('RGB').resize((448, 448)) for f in frames]
        content = [{"type": "image", "image": f} for f in frames] + [{"type": "text", "text": prompt}]
        messages = [{"role": "user", "content": content}]
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
        ).to(self.model.device)
        with self.torch.no_grad():
            gen = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        out = gen[0][inputs["input_ids"].shape[1]:]
        txt = self.processor.decode(out, skip_special_tokens=True)
        return parse_score(txt)


def _resize_small(img, size=448):
    return img.convert('RGB').resize((size, size))


class GeminiScorer:
    """Closed-source Gemini via google.generativeai (multimodal). Tracks token usage."""
    def __init__(self, model, max_new_tokens=8, api_key=None):
        import google.generativeai as genai
        genai.configure(api_key=api_key or os.environ.get('GEMINI_API_KEY') or os.environ.get('GOOGLE_API_KEY'))
        self.client = genai.GenerativeModel(model)
        self.max_new_tokens = max_new_tokens
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def score(self, frames, query):
        imgs = [_resize_small(f) for f in frames]
        prompt = PROMPT_TEMPLATE.format(query=query)
        resp = self.client.generate_content(
            imgs + [prompt],
            generation_config={'max_output_tokens': self.max_new_tokens, 'temperature': 0},
        )
        um = getattr(resp, 'usage_metadata', None)
        if um is not None:
            self.prompt_tokens += getattr(um, 'prompt_token_count', 0) or 0
            self.completion_tokens += getattr(um, 'candidates_token_count', 0) or 0
        try:
            return parse_score(resp.text)
        except Exception:
            return 1


class OpenAIScorer:
    """Closed-source OpenAI (GPT-4o/4.1/5) multimodal, low-detail images. Tracks usage."""
    def __init__(self, model, max_new_tokens=8, api_key=None, base_url=None, reasoning_effort='minimal'):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key or os.environ.get('OPENAI_API_KEY'), base_url=base_url)
        self.model = model
        self.max_new_tokens = max_new_tokens
        self.reasoning_effort = reasoning_effort
        self.prompt_tokens = 0
        self.completion_tokens = 0

    def _b64(self, img):
        import base64, io
        buf = io.BytesIO()
        _resize_small(img).save(buf, 'JPEG', quality=85)
        return base64.b64encode(buf.getvalue()).decode()

    def score(self, frames, query):
        prompt = PROMPT_TEMPLATE.format(query=query)
        content = [{'type': 'text', 'text': prompt}] + [
            {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{self._b64(f)}', 'detail': 'low'}}
            for f in frames
        ]
        kwargs = dict(model=self.model, messages=[{'role': 'user', 'content': content}])
        if _openai_is_reasoning(self.model):
            # reasoning models: no temperature; give ample room for hidden reasoning
            # + the answer (reasoning tokens count against this budget).
            kwargs['max_completion_tokens'] = max(self.max_new_tokens, 4096)
            if self.reasoning_effort:
                kwargs['reasoning_effort'] = self.reasoning_effort
        else:
            kwargs['max_completion_tokens'] = self.max_new_tokens
            kwargs['temperature'] = 0
        resp = self.client.chat.completions.create(**kwargs)
        u = getattr(resp, 'usage', None)
        if u is not None:
            self.prompt_tokens += u.prompt_tokens
            self.completion_tokens += u.completion_tokens
        return parse_score(resp.choices[0].message.content or '')


WHOLE_VIDEO_PROMPT = (
    "You are an expert video summarization judge specializing in visual temporal "
    "reasoning and query-conditioned relevance evaluation.\n\n"
    "Task: You are given a full video and a natural-language query. The video is divided "
    "into {n} scenes by the timestamps below. For EACH scene, judge how relevant it is to "
    "the query and assign an integer relevance score from 1 to 5.\n\n"
    "Relevance Rubric:\n"
    "- 1 (Irrelevant): No visual elements related to the query; background filler.\n"
    "- 2 (Marginally Relevant): Minor related visual context, misses the core event.\n"
    "- 3 (Moderately Relevant): Partially depicts the queried event, lacking key details/actions.\n"
    "- 4 (Highly Relevant): Clearly depicts the queried event with strong visual evidence.\n"
    "- 5 (Essential): A primary visual highlight directly satisfying the central query intent.\n\n"
    "Exclusion queries: if the query asks to EXCLUDE or AVOID content, score how well the "
    "scene AVOIDS it - a scene free of the unwanted content scores 5, a scene containing it scores 1.\n\n"
    "Scenes (start-end, in seconds):\n{scene_list}\n\n"
    "Instructions:\n"
    "1. Watch the whole video.\n"
    "2. For each scene, compare its visual content to the query.\n"
    "3. Output exactly {n} integers (1-5), one per scene in order, comma-separated, nothing else.\n\n"
    'Query: "{query}"\n'
)


class GeminiVideoScorer:
    """Whole-video Gemini scorer: ONE call per (video, granularity) scoring every scene,
    given the scene timestamps. Uses the NEW google-genai SDK (the deprecated
    google.generativeai Files API rejects modern 'AQ.' keys). Reuses the upload across
    granularity calls. Visual-only (videos are muted). One validated 1-5 score per scene."""
    def __init__(self, model, api_key=None, low_res=True, max_new_tokens=1024, retries=3):
        from google import genai
        self.client = genai.Client(api_key=api_key or os.environ.get('GEMINI_API_KEY') or os.environ.get('GOOGLE_API_KEY'))
        self.model = model
        self.low_res = low_res
        self.max_new_tokens = max_new_tokens
        self.retries = retries
        self._uploads = {}          # video_path -> uploaded file (reused across granularities)
        self.prompt_tokens = 0
        self.completion_tokens = 0

    @staticmethod
    def _state(vf):
        s = getattr(vf, 'state', None)
        return getattr(s, 'name', str(s))

    def _get_file(self, video_path):
        import time
        vf = self._uploads.get(video_path)
        if vf is not None:
            return vf
        vf = self.client.files.upload(file=video_path)
        while self._state(vf) == 'PROCESSING':
            time.sleep(3)
            vf = self.client.files.get(name=vf.name)
        if self._state(vf) == 'FAILED':
            raise RuntimeError(f"Gemini failed to process video: {video_path}")
        self._uploads[video_path] = vf
        return vf

    def score_units(self, video_path, query, units_seconds):
        from google.genai import types
        vf = self._get_file(video_path)
        n = len(units_seconds)
        scene_list = '\n'.join(f'Scene {i+1}: {a:.1f}-{b:.1f}s' for i, (a, b) in enumerate(units_seconds))
        prompt = WHOLE_VIDEO_PROMPT.format(n=n, scene_list=scene_list, query=query)
        cfg = dict(temperature=0, max_output_tokens=max(self.max_new_tokens, n * 3 + 32))
        if self.low_res:
            cfg['media_resolution'] = types.MediaResolution.MEDIA_RESOLUTION_LOW
        config = types.GenerateContentConfig(**cfg)
        nums = []
        for _ in range(self.retries):
            resp = self.client.models.generate_content(model=self.model, contents=[vf, prompt], config=config)
            um = getattr(resp, 'usage_metadata', None)
            if um is not None:
                self.prompt_tokens += getattr(um, 'prompt_token_count', 0) or 0
                self.completion_tokens += getattr(um, 'candidates_token_count', 0) or 0
            txt = getattr(resp, 'text', '') or ''
            nums = [max(1, min(5, int(x))) for x in re.findall(r'\d+', txt)]
            if len(nums) == n:      # got exactly one score per scene
                return nums
        # after retries the count is still off: pad/truncate (clamped) so eval still runs
        return (nums[:n] if len(nums) >= n else nums + [3] * (n - len(nums)))


# Same prompt as the Gemini whole-video run (same rubric); only the output format differs: one INDEXED line
# per scene ("7: 4") instead of a bare comma-separated list, so a skipped or duplicated scene is detectable.
_QWEN_FORMAT_OLD = "3. Output exactly {n} integers (1-5), one per scene in order, comma-separated, nothing else."
_QWEN_FORMAT_NEW = ("3. Output exactly one line per scene listed above, in the format `<scene number>: <score>` "
                    "(for example `7: 4`), in order, covering all {n} scenes, and nothing else.")
assert _QWEN_FORMAT_OLD in WHOLE_VIDEO_PROMPT
QWEN_WHOLE_VIDEO_PROMPT = WHOLE_VIDEO_PROMPT.replace(_QWEN_FORMAT_OLD, _QWEN_FORMAT_NEW)
_SCENE_LINE = re.compile(r'\s*(?:scene\s*)?(\d+)\s*[:=)\-.]\s*([1-5])\b', re.I)


def parse_indexed_scores(text, wanted):
    """'7: 4' lines -> {0-based scene index: score}, keeping only scenes in `wanted` (0-based indices) and the
    first answer for each scene. Anything that is not a '<number>: <1-5>' line is ignored."""
    out = {}
    for line in text.splitlines():
        m = _SCENE_LINE.match(line)
        if m is None:
            continue
        i = int(m.group(1)) - 1
        if i in wanted and i not in out:
            out[i] = int(m.group(2))
    return out


class QwenVideoScorer:
    """Whole-video Qwen3-VL scorer (local): the video is shown ONCE at `sample_fps` (1 fps in the paper's per-scene runs,
    frames resized to at most `max_pixels`, sides multiples of 32), the prompt lists the scenes with their timestamps and
    the model answers one '<scene>: <score>' line per scene. Qwen3-VL puts a '<t seconds>' timestamp in front of every
    pair of frames, so at 1 fps one visual token group = 2 s. Scenes the model skips are asked AGAIN (only those, up to
    `retries` rounds); scenes still unscored are filled with 3 and COUNTED (last_fallback / n_fallback / n_scenes), so
    the padded-3 problem of the Gemini whole-video run cannot go unnoticed. Visual-only (the videos are muted anyway)."""
    def __init__(self, model, sample_fps=1.0, max_pixels=360 * 640, retries=3, chunk=0):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.sample_fps = sample_fps
        self.max_pixels = max_pixels
        self.retries = retries
        self.chunk = chunk          # scenes asked per call (0 = all scenes in one answer); the video is shown again in every call
        self.processor = AutoProcessor.from_pretrained(model)
        self.model = AutoModelForImageTextToText.from_pretrained(model, torch_dtype="auto", device_map="auto")
        self.last_fallback = 0
        self.n_scenes = 0
        self.n_fallback = 0
        self._cached = (None, None)

    def _load(self, video_path):
        """-> (list of PIL frames at sample_fps, VideoMetadata); even number of frames (temporal patch = 2)."""
        if self._cached[0] == video_path:
            return self._cached[1]
        from transformers.video_utils import VideoMetadata
        vc = cv2.VideoCapture(video_path)
        vfps = vc.get(cv2.CAP_PROP_FPS) or 25.0
        n_total = int(vc.get(cv2.CAP_PROP_FRAME_COUNT))
        n = max(2, int(np.ceil(n_total / vfps * self.sample_fps)))
        frames, last = [], None
        for k in range(n):
            vc.set(cv2.CAP_PROP_POS_FRAMES, min(int(round(k / self.sample_fps * vfps)), n_total - 1))
            ok, fr = vc.read()
            if ok:
                last = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            frames.append(last)               # an unreadable tail frame repeats the last readable one
        vc.release()
        first = next((f for f in frames if f is not None), None)
        if first is None:
            raise RuntimeError(f'no readable frame in {video_path}')
        frames = [first if f is None else f for f in frames]
        w, h = frames[0].size
        s = min(1.0, (self.max_pixels / float(w * h)) ** 0.5)
        w2, h2 = max(32, int(w * s) // 32 * 32), max(32, int(h * s) // 32 * 32)
        frames = [f.resize((w2, h2), Image.BICUBIC) for f in frames]
        if len(frames) % 2:
            frames.append(frames[-1])
        meta = VideoMetadata(total_num_frames=len(frames), fps=self.sample_fps, width=w2, height=h2,
                             duration=len(frames) / self.sample_fps, frames_indices=list(range(len(frames))))
        self._cached = (video_path, (frames, meta))
        return frames, meta

    def _ask(self, frames, meta, query, units_seconds, ask):
        """One generation for the scenes with 0-based indices `ask` -> {index: score} that the model answered."""
        torch = self.torch
        # scenes are numbered 1..len(ask) INSIDE this call (a block of a long video or a retry of skipped scenes), with their
        # real timestamps; numbering them globally made small models renumber from 1 and lose every block after the first
        scene_list = '\n'.join(f'Scene {j + 1}: {units_seconds[i][0]:.1f}-{units_seconds[i][1]:.1f}s' for j, i in enumerate(ask))
        prompt = QWEN_WHOLE_VIDEO_PROMPT.format(n=len(ask), scene_list=scene_list, query=query)
        messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        video = torch.from_numpy(np.stack([np.asarray(f) for f in frames])).permute(0, 3, 1, 2)   # (T, 3, H, W) uint8
        inputs = self.processor(text=[text], videos=[video], video_metadata=[meta], do_sample_frames=False,
                                return_tensors="pt").to(self.model.device)
        import time
        t0 = time.time()
        with torch.no_grad():
            gen = self.model.generate(**inputs, max_new_tokens=len(ask) * 8 + 32, do_sample=False)
        txt = self.processor.decode(gen[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        self.last_prompt_len = int(inputs.input_ids.shape[1])
        peak = f', peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB' if torch.cuda.is_available() else ''
        print(f'    [qwen-video] asked {len(ask)} scene(s): video grid {inputs["video_grid_thw"][0].tolist()}, '
              f'{self.last_prompt_len} prompt tokens, {gen.shape[1] - self.last_prompt_len} generated, {time.time() - t0:.0f}s{peak}', flush=True)
        self.last_text = txt                  # raw answer of the last round, for debugging
        del inputs, gen
        torch.cuda.empty_cache()
        local = parse_indexed_scores(txt, set(range(len(ask))))           # {position in this call: score}
        return {ask[j]: s for j, s in local.items()}                       # -> {scene index in the video: score}

    def score_units(self, video_path, query, units_seconds):
        n = len(units_seconds)
        frames, meta = self._load(video_path)
        scores = {}
        size = self.chunk if self.chunk and self.chunk > 0 else n
        for start in range(0, n, size):                       # consecutive blocks of `size` scenes (one block when chunk = 0)
            block = list(range(start, min(start + size, n)))
            for _ in range(1 + self.retries):
                ask = [i for i in block if i not in scores]
                if not ask:
                    break
                scores.update(self._ask(frames, meta, query, units_seconds, ask))
        self.last_fallback = n - len(scores)
        self.n_scenes += n
        self.n_fallback += self.last_fallback
        return [scores.get(i, 3) for i in range(n)]


class InternVideoScorer(QwenVideoScorer):
    """Whole-video InternVL3 scorer (local, '-hf' checkpoint): the video is shown as a list of frames, each preceded by its
    time in seconds ('[12.0s]'), then the same prompt / indexed answers / blocks of `chunk` scenes / re-asking of skipped
    scenes as QwenVideoScorer (scoring logic inherited). Frames are sampled at `sample_fps` (1 fps in the paper's per-scene
    runs) but AT MOST `max_frames` per video: InternVL3 spends 256 tokens on every frame (no temporal merging) and its
    trained context is 32k tokens (its config stretches it x2 with dynamic rope scaling), so longer videos are sampled
    evenly at less than 1 fps. Each frame is resized to 448x448 (one tile), exactly as in the per-scene InternVL runs."""
    def __init__(self, model, sample_fps=1.0, max_frames=120, retries=3, chunk=0):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.sample_fps = sample_fps
        self.max_frames = max_frames
        self.retries = retries
        self.chunk = chunk
        self.processor = AutoProcessor.from_pretrained(model)
        self.model = AutoModelForImageTextToText.from_pretrained(model, torch_dtype="auto", device_map="auto")
        self.last_fallback = 0
        self.n_scenes = 0
        self.n_fallback = 0
        self._cached = (None, None)
        self.tag_suffix = f'_f{max_frames}'       # the frame cap changes the input, so it is part of the cache name

    def _load(self, video_path):
        """-> (list of 448x448 PIL frames, list of their capture times in seconds)."""
        if self._cached[0] == video_path:
            return self._cached[1]
        vc = cv2.VideoCapture(video_path)
        vfps = vc.get(cv2.CAP_PROP_FPS) or 25.0
        n_total = int(vc.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = n_total / vfps
        n = max(1, int(np.ceil(duration * self.sample_fps)))
        if n <= self.max_frames:
            times = np.arange(n) / self.sample_fps                  # the paper's sampling: one frame per 1/sample_fps s
        else:
            n = self.max_frames                                     # too long for the context: evenly spaced frames
            times = np.arange(n) * duration / n
        frames, last = [], None
        for t in times:
            vc.set(cv2.CAP_PROP_POS_FRAMES, min(int(round(t * vfps)), n_total - 1))
            ok, fr = vc.read()
            if ok:
                last = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)).convert('RGB').resize((448, 448), Image.BICUBIC)
            frames.append(last)                   # an unreadable tail frame repeats the last readable one
        vc.release()
        first = next((f for f in frames if f is not None), None)
        if first is None:
            raise RuntimeError(f'no readable frame in {video_path}')
        out = ([first if f is None else f for f in frames], [float(t) for t in times])
        self._cached = (video_path, out)
        return out

    def _ask(self, frames, times, query, units_seconds, ask):
        """One generation for the scenes with 0-based indices `ask` -> {index: score} that the model answered."""
        import time
        torch = self.torch
        scene_list = '\n'.join(f'Scene {j + 1}: {units_seconds[i][0]:.1f}-{units_seconds[i][1]:.1f}s' for j, i in enumerate(ask))
        prompt = QWEN_WHOLE_VIDEO_PROMPT.format(n=len(ask), scene_list=scene_list, query=query)
        content = [{"type": "text", "text": f"The video is given as {len(frames)} frames sampled over time; each frame is "
                                            f"preceded by its time in seconds.\n"}]
        for f, t in zip(frames, times):
            content.append({"type": "text", "text": f"[{t:.1f}s]"})
            content.append({"type": "image", "image": f})
        content.append({"type": "text", "text": "\n" + prompt})
        messages = [{"role": "user", "content": content}]
        inputs = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True,
                                                    return_dict=True, return_tensors="pt").to(self.model.device)
        t0 = time.time()
        with torch.no_grad():
            gen = self.model.generate(**inputs, max_new_tokens=len(ask) * 8 + 32, do_sample=False)
        n_in = int(inputs["input_ids"].shape[1])
        txt = self.processor.decode(gen[0][n_in:], skip_special_tokens=True)
        self.last_prompt_len = n_in
        self.last_text = txt
        peak = f', peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB' if torch.cuda.is_available() else ''
        print(f'    [intern-video] asked {len(ask)} scene(s): {len(frames)} frames ({times[-1] / max(len(times) - 1, 1):.2f} s apart), '
              f'{n_in} prompt tokens, {gen.shape[1] - n_in} generated, {time.time() - t0:.0f}s{peak}', flush=True)
        del inputs, gen
        torch.cuda.empty_cache()
        local = parse_indexed_scores(txt, set(range(len(ask))))
        return {ask[j]: s for j, s in local.items()}


def build_scorer(model, max_new_tokens, family='auto', api_key=None, base_url=None,
                 reasoning_effort='minimal', whole_video=False, low_res=True,
                 sample_fps=1.0, video_max_pixels=360 * 640, video_retries=3, video_chunk=0, video_max_frames=120):
    if whole_video:
        if family == 'internvl' or (family == 'auto' and 'intern' in model.lower()):
            return InternVideoScorer(model, sample_fps, video_max_frames, video_retries, video_chunk)
        if family == 'qwen' or (family == 'auto' and 'qwen' in model.lower()):
            return QwenVideoScorer(model, sample_fps, video_max_pixels, video_retries, video_chunk)
        return GeminiVideoScorer(model, api_key=api_key, low_res=low_res, max_new_tokens=max_new_tokens)
    name = model.lower()
    if family == 'auto':
        if 'intern' in name:
            family = 'internvl'
        elif 'gemini' in name or 'gemma' in name:
            family = 'gemini'
        elif 'gpt' in name or name.startswith(('o1', 'o3', 'o4')):
            family = 'openai'
        else:
            family = 'qwen'
    if family == 'internvl':
        return InternVLScorer(model, max_new_tokens)
    if family == 'gemini':
        return GeminiScorer(model, max_new_tokens, api_key)
    if family == 'openai':
        return OpenAIScorer(model, max_new_tokens, api_key, base_url, reasoning_effort)
    return QwenVLScorer(model, max_new_tokens)


def score_all(args, scorer):
    """Score every vidQry's KTS scenes (resumable), return {vidQry: per-frame scores}."""
    hdf = h5py.File(args.gt_file, 'r')
    model_tag = os.path.basename(args.model.rstrip('/')).replace('/', '_')
    if getattr(args, 'whole_video', False):
        model_tag += '_wholevideo'   # keep whole-video caches/results separate from frame-based
        model_tag += getattr(scorer, 'tag_suffix', '')   # InternVL: the frame cap is part of the name (Qwen/Gemini: unchanged)
    # granularity is part of the cache key so kts / segment runs don't collide
    cache_dir = os.path.join(args.output_dir, 'scores_cache', f'{model_tag}_{args.granularity}')
    os.makedirs(cache_dir, exist_ok=True)

    frame_scores = {}
    only = set(args.only_qids.split(',')) if getattr(args, 'only_qids', None) else None
    for qid in hdf.keys():
        if only is not None and qid not in only:      # smoke tests: score just these vidQry keys
            continue

        vn = np.array(hdf[qid + '/video_name']).item().decode()
        query = np.array(hdf[qid + '/query']).item().decode()
        n = int(np.array(hdf[qid + '/n_frames']))
        cp = np.array(hdf[qid + '/change_points'])

        video_path = os.path.join(args.videos_dir, vn + '.mp4')
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}  (check --videos_dir)")
        fps = get_fps(video_path)
        units = build_units(n, fps, args.granularity, cp, args.segment_seconds)

        cache_file = os.path.join(cache_dir, qid + '.json')
        # load any existing progress for this vidQry (possibly partial from a crash)
        unit_scores = []
        if os.path.exists(cache_file):
            with open(cache_file) as f:
                unit_scores = json.load(f)
        if len(unit_scores) >= len(units):
            print(f'[cached] {qid} ({vn})')
        elif getattr(args, 'whole_video', False):
            # ONE call: Gemini watches the whole video and scores every scene given the
            # scene timestamps (in seconds). Cached per vidQry (atomic).
            units_sec = [(int(st) / fps, min(int(en), n) / fps) for (st, en) in units]
            unit_scores = scorer.score_units(video_path, query, units_sec)
            with open(cache_file, 'w') as f:
                json.dump(unit_scores, f)
            fb = getattr(scorer, 'last_fallback', None)       # local Qwen whole-video scorer only
            if fb is not None:
                fb_file = os.path.join(args.output_dir, f'fallback_{model_tag}_{args.granularity}.json')
                fb_all = json.load(open(fb_file)) if os.path.exists(fb_file) else {}
                fb_all[qid] = [fb, len(units)]              # [scenes the model never scored (filled with 3), scenes]
                with open(fb_file, 'w') as f:
                    json.dump(fb_all, f)
            hist = '' if fb is None else ', score histogram 1..5 = ' + str([int(np.sum(np.array(unit_scores) == v)) for v in range(1, 6)])
            print(f'[scored-video] {qid} ({vn}, {len(units)} {args.granularity} scenes)'
                  + ('' if fb is None else f', {fb} unscored->3') + hist)
            if fb is not None:
                print(f'    scores: {unit_scores}', flush=True)
        else:
            frames_lists = extract_frames_for_units(video_path, units, args.sample_fps, args.frame_cap, fps)
            if unit_scores:
                print(f'[resume] {qid} ({vn}) from scene {len(unit_scores)}/{len(units)}')
            # score remaining scenes, persisting after EACH one so no paid call is lost
            for i in range(len(unit_scores), len(frames_lists)):
                fl = frames_lists[i]
                if not fl:
                    raise RuntimeError(
                        f"No frames extracted for {qid} ({vn}) unit {i} from {video_path} "
                        f"-- video unreadable? (this used to silently score 1)")
                unit_scores.append(scorer.score(fl, query))
                with open(cache_file, 'w') as f:
                    json.dump(unit_scores, f)
            print(f'[scored] {qid} ({vn}, {len(units)} {args.granularity} units)')

        # expand unit scores to per-frame scores (eval re-segments by KTS change_points)
        fs = np.zeros(n)
        for (st, en), sc in zip(units, unit_scores):
            fs[int(st):min(int(en), n)] = sc
        frame_scores[qid] = fs.tolist()
    hdf.close()
    return frame_scores, model_tag


def run(args, scorer=None):
    if scorer is None:
        scorer = build_scorer(args.model, args.max_new_tokens, args.model_family,
                              api_key=args.api_key, base_url=args.base_url,
                              reasoning_effort=args.reasoning_effort,
                              whole_video=args.whole_video, low_res=args.low_res,
                              sample_fps=args.sample_fps, video_max_pixels=args.video_max_pixels,
                              video_retries=args.video_retries, video_chunk=args.video_chunk,
                              video_max_frames=args.video_max_frames)

    frame_scores, model_tag = score_all(args, scorer)

    # ---- benchmark eval (KTS + knapsack + F1), same aggregation as SumReason_Query_eval ----
    splits = json.load(open(args.splits_file))
    cat_f1_means, all_f1 = [], []
    print(f'\n=== {model_tag} | {args.metric} | granularity={args.granularity} | '
          f'{args.sample_fps} fps, cap {args.frame_cap} ===')
    for cat, keys in splits.items():
        keys = [k for k in keys if k in frame_scores]
        if not keys:
            continue

        res = eval_frame_scores(frame_scores, args.gt_file, keys, args.metric)  # (n_vids, 3)
        f1 = res[:, 2]
        print(f'Category {cat:4s} ({len(f1):2d} vids): F1 = {f1.mean():5.2f} +/- {f1.std(ddof=1):4.2f}')
        cat_f1_means.append(f1.mean())
        all_f1.append(f1)

    cat_f1_means = np.array(cat_f1_means)
    all_f1 = np.concatenate(all_f1)
    print('-' * 48)
    print(f'Overall (macro over categories): F1 = {cat_f1_means.mean():5.2f} +/- {cat_f1_means.std(ddof=1):4.2f}  [std across categories]')
    print(f'Overall (pooled over videos)   : F1 = {all_f1.mean():5.2f} +/- {all_f1.std(ddof=1):4.2f}  [std across videos]')

    if getattr(scorer, 'n_scenes', 0):                    # local Qwen whole-video scorer: how often did it fail to answer a scene?
        print('-' * 48)
        print(f'Whole-video scenes the model never scored (filled with 3): {scorer.n_fallback}/{scorer.n_scenes} '
              f'({100.0 * scorer.n_fallback / scorer.n_scenes:.1f}%)  [new calls this run; per-video counts in fallback_*.json]')

    # ---- API cost (only for calls actually made this run; cached ones are free) ----
    pt = getattr(scorer, 'prompt_tokens', 0)
    ct = getattr(scorer, 'completion_tokens', 0)
    if pt or ct:
        cost = pt / 1e6 * args.price_in + ct / 1e6 * args.price_out
        print('-' * 48)
        print(f'API usage (new calls this run): prompt={pt:,} | completion={ct:,} tokens')
        print(f'Estimated cost: ${cost:.2f}  (at ${args.price_in}/1M in, ${args.price_out}/1M out)')


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument('--gt_file', type=str,
                   default=str(_data.SETTINGS['qf']['h5']))
    p.add_argument('--videos_dir', type=str,
                   default=str(_data.ROOT / 'data' / 'video' / 'videos'),
                   help='folder with <youtube id>.mp4, see scripts/video_prep/')
    p.add_argument('--splits_file', type=str,
                   default=str(_data.DATA / 'splits' / 'query_category_mapping.json'))
    p.add_argument('--output_dir', type=str,
                   default=str(_data.ROOT / 'results' / 'mllm_scoring'))
    p.add_argument('--model', type=str, default='Qwen/Qwen3-VL-8B-Instruct',
                   help='HF repo id or local path of the video-MLLM.')
    p.add_argument('--model_family', type=str, default='auto',
                   choices=['auto', 'qwen', 'internvl', 'gemini', 'openai'],
                   help="Scorer/loader family; 'auto' picks by model name.")
    p.add_argument('--api_key', type=str, default=None,
                   help='API key for closed models (gemini/openai); falls back to env var.')
    p.add_argument('--base_url', type=str, default=None,
                   help='Optional base_url for OpenAI-compatible endpoints.')
    p.add_argument('--reasoning_effort', type=str, default='minimal',
                   choices=['minimal', 'low', 'medium', 'high'],
                   help='OpenAI reasoning models only: how much hidden reasoning to do.')
    p.add_argument('--whole_video', action='store_true',
                   help='Gemini (Files API) or local Qwen3-VL: show the whole video and score all scenes '
                        'using their timestamps, instead of per-scene frames. Qwen samples it at --sample_fps.')
    p.add_argument('--only_qids', type=str, default=None,
                   help='Comma-separated vidQry keys to score (smoke tests), e.g. vidQry_8,vidQry_9. Default: all 60.')
    p.add_argument('--video_max_pixels', type=int, default=360 * 640,
                   help='Whole-video Qwen: at most this many pixels per frame (sides rounded to multiples of 32).')
    p.add_argument('--video_max_frames', type=int, default=120,
                   help='Whole-video InternVL: at most this many frames per video (256 tokens each; trained context 32k). '
                        'Videos longer than max_frames / sample_fps seconds are sampled evenly at a lower rate. Not used by Qwen.')
    p.add_argument('--video_chunk', type=int, default=0,
                   help='Whole-video Qwen: ask for this many consecutive scenes per call (the whole video is shown in every call). '
                        '0 = all scenes in one answer (the smoke test showed this collapses to one repeated score for 173 segments).')
    p.add_argument('--video_retries', type=int, default=3,
                   help='Whole-video Qwen: extra rounds in which only the scenes the model skipped are asked again.')
    p.add_argument('--low_res', action='store_true', default=True,
                   help='Whole-video Gemini: use low media resolution (~1/3 the video tokens).')
    p.add_argument('--price_in', type=float, default=0.0,
                   help='USD per 1M input tokens, for the cost estimate at the end.')
    p.add_argument('--price_out', type=float, default=0.0,
                   help='USD per 1M output tokens, for the cost estimate at the end.')
    p.add_argument('--granularity', type=str, default='kts', choices=['kts', 'segment'],
                   help="'kts' = score each KTS scene; 'segment' = score fixed 2-s segments.")
    p.add_argument('--segment_seconds', type=float, default=2.0,
                   help='Segment length (seconds) when --granularity segment.')
    p.add_argument('--sample_fps', type=float, default=1.0,
                   help='Frame sampling rate per unit (frames per second).')
    p.add_argument('--frame_cap', type=int, default=16,
                   help='Max frames per unit (uniform subsample if the fps rate exceeds it).')
    p.add_argument('--max_new_tokens', type=int, default=8)
    p.add_argument('--metric', type=str, default='tvsum', choices=['summe', 'tvsum'])
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    run(args)
