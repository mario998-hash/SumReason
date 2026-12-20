# Stored results

Everything here can be regenerated: `python scripts/reproduce_tables.py` recomputes `summary_qf.{json,md}` from these files.

## baselines/

Per-item precision / recall / F1 and the summary statistics of the reference baselines, written by `python -m sumreason.baselines`
(100 seeds; the order of random draws is fixed by the string-sorted item keys).

| file | baseline |
|---|---|
| `qf_por_frame.json`, `qf_por_2s.json`, `qf_por_kts.json` | random scores per frame / per 2 s segment / per KTS shot (query-focused) |
| `qf_poh.json` | human upper bound (query-focused) |
| `qf_constant.json` | all scores tied |
| `standard_por_frame.json`, `standard_por_pick.json`, `standard_poh.json`, `standard_constant.json` | the same for the standard setting (`pick` = one random score per sampled frame) |

## mllm_scoring/

Zero-shot scores of multimodal LLMs, 1-5 per scene, produced by `sumreason/mllm/scene_scoring.py`.
`scores_cache/<run>/<vidQry>.json` is the list of scores of one query, one per scene; the folder name gives the run:

| run | model | input | scenes |
|---|---|---|---|
| `Qwen3-VL-8B-Instruct_{kts,segment}`, `InternVL3-8B-hf_{kts,segment}`, `gpt-5.6-luna_{kts,segment}` | Qwen3-VL-8B-Instruct, InternVL3-8B, GPT-5.6 Luna | frames sampled inside each scene (<= 16 per scene, 1 fps), one call per scene | KTS shots / 2 s segments |
| `Qwen3-VL-8B-Instruct_wholevideo_*` | Qwen3-VL-8B-Instruct | the whole video at 1 fps plus the scene timestamps, 10 scenes per call | KTS / 2 s |
| `InternVL3-8B-hf_wholevideo_f240_*` | InternVL3-8B | at most 240 frames of the whole video (below 1 fps for videos longer than 240 s), 10 scenes per call | KTS / 2 s |
| `gemini-3.1-pro-preview_wholevideo_*` | Gemini 3.1 Pro | whole video through the Files API, one call per video | KTS / 2 s |

`fallback_*.json` (Qwen3-VL and InternVL3 full-video runs) records, per query, `[scenes the model never scored, scenes]`;
those scenes are filled with the neutral score 3 (Qwen3-VL 2 of 1260 KTS and 16 of 6461 2 s scenes; InternVL3 1 of 1260 and 4 of 6461).

### Read these two caveats before using the Gemini runs

* **The stored Gemini 3.1 Pro full-video runs are degenerate.**  95.2 % (KTS) and 96.2 % (2 s) of their scores equal 3, and 18 of
  60 KTS queries have one identical score for every scene.  In that run the answer was padded with the default score 3
  whenever fewer scores than scenes could be read from it.  Their F1 is therefore close to the constant-score baseline
  (53.56) and their rank correlations are undefined for many queries; they do not measure what the model can do.
  Re-running them with the indexed answer format used for Qwen3-VL and InternVL3 (`--whole_video`) is the intended fix.
* **The stored Gemini 2 s run does not follow the exact 2 s grid:** for 44 of 60 queries it holds a different number of segments than
  `round(2 s * fps)` frames per segment gives.  `sumreason.evaluate` therefore refuses it by default; `--infer-units` rebuilds
  the segment grid from the number of scores (this reproduces the F1 of 54.67 we report for it).

The other runs follow the exact grid (scene scores = KTS shots or `round(2 s * fps)`-frame segments, frame rate from the annotation file).

## summary_qf.md / summary_qf.json

All query-focused rows recomputed from the files above (`scripts/reproduce_tables.py`): F1 by category, split means with the
95 % t-interval, mean precision and recall, rank correlations and the paired Wilcoxon p-value against PoR (unadjusted).
