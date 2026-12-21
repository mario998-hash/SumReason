[![arXiv](https://img.shields.io/badge/arXiv-Paper-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/XXXX.XXXXX)
[![DOI](https://img.shields.io/badge/DOI-Paper-blue)](https://doi.org/10.5281/zenodo.25482054)
[![ICLR 2027](https://img.shields.io/badge/ICLR_2027-Accepted-success)](https://iclr.cc/Conferences/2027)
[![GOATS Lab](https://img.shields.io/badge/GOATS-Lab-008080)](https://cis.haifa.ac.il/staff/alaa-maalouf/)

**SumReason: A Benchmark for Reasoning-Driven Query-Conditioned and Standard Video Summarization**
<p align="center">
  <img src="overview.jpg"
       width="850">
</p>

## Overview
Video summarization benchmarks have largely evolved along two disconnected tracks: standard summarization datasets that assume a single notion of importance, and query/text-conditioned datasets whose queries often reduce to simple object or concept retrieval/matching. As a result, current benchmarks do not adequately test whether models can adapt summaries to user intent or perform the temporal, semantic, and knowledge-based reasoning required in realistic settings. We introduce SumReason, a unified benchmark for both standard and query-conditioned video summarization that explicitly targets this gap of reasoning-intensive video understanding. The dataset contains 37 videos, 60 video-query pairs, and 25 query-independent annotation sets, with 850 total annotations from 10 annotators. Its query hierarchy spans Direct Visual, Temporal Reasoning, High-Level Semantic Understanding, and External Knowledge Reasoning, and is designed to shift focus toward both salient and secondary events. SumReason combines strong annotation reliability with increased task difficulty: it achieves higher inter-annotator agreement than legacy benchmarks in the standard setting, while query-conditioned summaries overlap with standard summaries by only 30--40\% on average, confirming substantial query-induced semantic shifts. Across extensive evaluations of $>15$ video summarization methods and frontier open- and closed-source MLLMs, current systems exhibit substantial limitations on SumReason: standard summarization methods show markedly smaller gains than on established datasets, while MLLMs reveal a persistent reasoning gap in the query-conditioned setting. We position SumReason as a benchmark for studying intent-aware summarization moving beyond surface-level visual matching.


> If you use SumReason, please cite the paper (see [Citation](#citation)).  Annotations and features are released under
> CC BY 4.0, which requires attribution; the code is MIT licensed.

## Contents
This repository contains the annotations, the video features, the evaluation code, the reference baselines
(PoR, PoH, zero-shot multimodal LLMs), the stored outputs behind the reported numbers, and **scripts that
re-create the benchmark videos from their public sources** (the videos themselves are not redistributed).

```
data/
  annotations/   aggregated_annotations_final.json.gz   the full annotation file (all annotators, all frames)
                 query_category_votes.json               every annotator's category vote + hardness rating per query
  features/      sumreason_qf_google_pool5.h5            query-focused setting (60 video-query pairs)   [Git LFS]
                 sumreason_standard_google_pool5.h5      standard setting (25 videos)                   [Git LFS]
  splits/        qf_splits.json, standard_splits.json    5 train/test splits per setting
                 query_category_mapping.json             DV / TR / HLS / EKR -> the 60 query keys
  queries/       queries.csv                             query id, category, video id, query text
  video/         video_manifest.csv                      source URL, size, frame rate, frame count, cut offset
                 fingerprints.npz                        per-frame perceptual hashes (no frames) to verify re-created videos
sumreason/       evaluation package (summary generation, F1/P/R, rank correlation, CIs, tests, baselines, MLLM scoring)
scripts/
  video_prep/    download, mute, cut, verify the videos          scripts/reproduce_tables.py
results/         stored outputs: baselines, zero-shot MLLM scene scores, recomputed summary tables
tests/           unit and end-to-end tests
docs/            DATA_CARD.md (what the data is, limitations, ethics) and DATA_LICENSE.md (CC BY 4.0)
requirements/    optional dependency lists: video.txt (download videos), mllm.txt (run MLLMs), base.txt
```

## Installation

```bash
git lfs install && git clone <this repo> && cd SumReason     # the two .h5 files are stored with Git LFS
pip install -e .                                              # numpy, scipy, h5py, opencv-python-headless
python -m unittest discover -s tests -v                       # about 30 s; the video tests need ffmpeg
```

Optional: `pip install -r requirements/video.txt` (downloading videos), `requirements/mllm.txt` (running MLLMs).

## Evaluating a method

A method outputs one importance score per frame for every key of a setting.  The benchmark averages the scores
inside each KTS shot, selects shots with a 0/1 knapsack under a budget of 15 % of the frames, and compares the
resulting summary with each annotator's summary (precision, recall, F1 averaged over the 10 annotators).

```bash
python -m sumreason.evaluate --setting qf --frame-scores my_scores.json          # {"vidQry_1": [score per frame], ...}
python -m sumreason.evaluate --setting qf --scene-scores results/mllm_scoring/scores_cache/Qwen3-VL-8B-Instruct_kts --granularity kts
```

```python
from sumreason import data, evaluate
per_key = evaluate.evaluate_frame_scores(frame_scores, "qf")   # {key: [precision, recall, F1]} in %
summary = evaluate.summarize(per_key, "qf")                    # per category, pooled, per split, 95 % CI
```

**Aligning annotations with the features.**  The full annotation file numbers queries, videos and annotators
differently from the h5 files and splits; `sumreason.data.load_annotations_by_key("qf")` returns them under the h5 keys
(see `data/annotations/id_mapping.json` and `docs/DATA_CARD.md`).  Use `change_points`, not `n_frame_per_seg`, for shot lengths.

**Reported statistics.**  Category cells are mean +- sample SD of the per-query F1.  *Avg.* is the mean +- SD over
all queries (pooled).  Because the five test folds are disjoint and equal in size (5 x 12 queries), this equals the
mean of the five split means.  Confidence intervals are Student-t intervals over the five split means,
`mean +- t(0.975, 4) * s / sqrt(5)` with `t = 2.776`.  Spearman rho and Kendall tau-b are computed between the
scores at the sampled steps and each annotator's scores, averaged over annotators (undefined for constant scores).
Paired tests are two-sided Wilcoxon signed-rank tests of per-query F1 (`sumreason.stats`).

## Reference baselines and stored results

| Baseline | Meaning |
|---|---|
| **PoR** | random scores through the same pipeline (per frame / per 2 s segment / per KTS shot), averaged over 100 seeds |
| **PoH** | human upper bound: one random annotator's summary scored against the other nine |
| **Constant** | all scores tied; the knapsack on ties selects the most shots |
| **Zero-shot MLLMs** | Qwen3-VL-8B-Instruct, InternVL3-8B, GPT-5.6 Luna, Gemini 3.1 Pro score each KTS shot or 2 s segment 1-5 from frames of the scene (per-scene) or from the whole video (full-video); no training |

```bash
python -m sumreason.baselines --setting qf --kind por --variant frame --seeds 100
python -m sumreason.baselines --setting qf --kind poh --seeds 100
python scripts/reproduce_tables.py          # rebuilds results/summary_qf.{json,md} from the stored outputs
```

`results/summary_qf.md` lists F1 by category, the split mean with its 95 % interval, precision and recall,
rank correlations and the paired p-value against PoR for every row.  See `results/README.md` for how each stored
run was produced and for two caveats about the stored Gemini runs (the full-video Gemini scores are mostly the padding value 3).

Running the MLLMs yourself needs the videos (next section), GPUs for the open models and API keys in the
environment (`GOOGLE_API_KEY`, `OPENAI_API_KEY`) for the closed ones:

```bash
python -m sumreason.mllm.scene_scoring --model Qwen/Qwen3-VL-8B-Instruct --granularity kts
python -m sumreason.mllm.scene_scoring --model Qwen/Qwen3-VL-8B-Instruct --whole_video --video_chunk 10 --granularity segment
```

## Re-creating the videos

The videos are owned by their creators and are **not** part of this repository; `data/video/video_manifest.csv`
lists the public source of each one.  The annotations are indexed by frame, so the videos must be reproduced
frame-exactly: muted, cut to the annotated excerpt, at the original frame rate and size.

```bash
pip install -r requirements/video.txt                           # yt-dlp (and ffmpeg + ffprobe on the PATH)
bash scripts/video_prep/run_all.sh                              # everything below in one go
```

or step by step:

```bash
python scripts/video_prep/download_videos.py                    # video stream only (no audio) -> data/video/raw/
python scripts/video_prep/derive_manifest.py --update           # where does each annotated excerpt start in its original?
python scripts/video_prep/prepare_videos.py                     # trim + mute + rescale + check -> data/video/videos/
python scripts/video_prep/verify_videos.py                      # frame count, rate, size, content and offset check
```

`prepare_videos.py` converts each original to the reference frame rate and size, keeps frames
`[start_frame, start_frame + n_frames)`, drops audio and metadata, and checks the result against the shipped
perceptual hashes (`fingerprints.npz`, 64 bits per frame, not images).  The verifier also reports a suspected offset of
one or more frames.  Notes:

* One of the 37 sources was no longer available when the benchmark was audited; its annotations and features are
  included and usable, only its video cannot be rebuilt.
* A re-download is not pixel-identical to what the annotators saw (platforms re-encode over time).  The check is
  perceptual, and the shipped features remain the reference for every number reported with them.
* The annotated excerpt of each video starts at `start_frame` of `data/video/video_manifest.csv` (in frames of the
  reference frame rate) and has `n_frames` frames.  Where the column is empty, `derive_manifest.py --update` finds the
  start by matching the shipped per-frame hashes against the downloaded original (a start is accepted only if it is
  unambiguous); `prepare_videos.py --auto-align` does the same on the fly.
* A re-created video has the same frames, frame rate and size as the annotated one, but it is re-encoded and therefore
  not byte-identical.  14 of the annotated videos end with a few frames that decoders cannot return; a re-created copy
  that ends at the same frame is accepted by the verifier.

## Licence, ethics, takedown

* Code: MIT (`LICENSE`).  Annotations, splits, queries, features and stored model outputs: CC BY 4.0
  (`docs/DATA_LICENSE.md`).  The source videos and any frames are not covered by these licences and are not distributed.
* The release contains annotations, features and source URLs only.  Annotator identities are not included
  (annotators are numbered; the category-vote file uses unrelated pseudonyms).
* If you are the owner of a source video and want it removed from the manifest and the features, open an issue or
  contact the maintainers (see `docs/DATA_CARD.md`).

## Citation

```bibtex
@inproceedings{sumreason2027,
  title     = {SumReason: A Benchmark for Reasoning-Driven Query-Conditioned and Standard Video Summarization},
  author    = {TODO: author list},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```
