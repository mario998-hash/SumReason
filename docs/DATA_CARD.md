# SumReason data card

## Summary

SumReason is a benchmark for video summarization with a **15 % frame budget** in two settings:

| | Standard | Query-focused |
|---|---|---|
| Items | 25 videos | 60 video-query pairs on 37 videos |
| Query | none | free-text instruction ("Highlight scenes showing ...", "Exclude scenes that ...") |
| Reasoning categories | - | DV 18, TR 20, HLS 9, EKR 13 (query counts; 15 / 18 / 7 / 9 distinct videos, one video can appear in several) |
| Splits | 5 (20 train / 5 test) | 5 (48 train / 12 test), test folds disjoint |
| Annotators per item | 10 | 10 |

The 37 videos are public videos (61 to 346 s, median 211 s; frame rates 23.98 to 59.94 fps; mostly 720p).  Each
annotator gave every frame an importance score from 1 to 5 and the corresponding binary summary is stored for evaluation.
See the paper (Appendix B) for the annotation protocol, quality control and the definition of the four reasoning categories.

## Files

| File | Content |
|---|---|
| `data/features/sumreason_qf_google_pool5.h5` | one group per video-query pair (`vidQry_1` ... `vidQry_60`) |
| `data/features/sumreason_standard_google_pool5.h5` | one group per video (`video_1` ... `video_25`, keys are not contiguous) |
| `data/annotations/aggregated_annotations_final.json.gz` | the full annotation file: all annotators, all frames, both settings |
| `data/annotations/id_mapping.json` | maps the h5 keys to the ids / annotator numbers of the full annotation file |
| `data/annotations/query_category_votes.json` | each annotator's category vote and hardness rating for every query |
| `data/splits/*.json` | `train_keys` / `test_keys` of the 5 splits, and the query category mapping |
| `data/queries/queries.csv` | `vidQry, category, video_id, query` |
| `data/video/video_manifest.csv` | source URL, channel, licence status, frame count / rate / size, cut offset |
| `data/video/fingerprints.npz` | per-frame 64-bit perceptual hashes of the annotated videos |

**h5 groups** hold: `features` (sampled frames x 1024, GoogLeNet pool5), `picks` (indices of the sampled frames),
`change_points` (KTS shots as inclusive `[first, last]` frame ranges), `n_frames`, `gtscore` (10 x sampled frames,
the annotators' 1-5 scores at the picks), `user_summary` (10 x `n_frames`, the annotators' binary summaries),
`video_name` (YouTube id), and in the query-focused file `query` and `video_id`.

**Full annotation file** (`json.gz`): `{youtube_id: {n_frames, fps, QueryUsed, standard: {id, annotators: {annotatorK: [score per frame]}}, queries: [{id, query, annotators: {annotatorK: {scores: [...]}}}]}}`.
All 37 videos have standard-setting annotations in this file; the benchmark's standard setting uses 25 of them.

## Things to know before combining the files

1. **The full annotation file numbers items and annotators differently from the h5 files.**  Its query ids
   (`vidQry_k`) and standard video ids (`video_k`) are a permutation of the h5 keys (identical for only 3 and 2 of them), and
   the h5 rows 0-9 are the annotators in a per-item order.  `id_mapping.json` gives both, found from the data (for every key
   the h5 `gtscore` equals the annotation scores at `picks` exactly).  Use `sumreason.data.load_annotations_by_key("qf")`
   to get the annotations under the h5 keys; the test suite checks this for all 85 items.
2. **Use `change_points` for shot lengths.**  The h5 field `n_frame_per_seg` does not equal the shot lengths implied by
   `change_points` (for every item); the benchmark evaluation does not use it.
3. **The budget** is `int(0.15 * (last change point + 1))` frames, spent by a 0/1 knapsack over the KTS shots.
4. A few query texts differ between files only in typographic quotes (’ versus ').
5. Annotators are anonymised.  `annotator1` ... `annotator10` of the annotation file are not linked to the people in
   `query_category_votes.json`, which uses its own pseudonyms `rater_A` ... `rater_J`.  Category votes contain a few
   non-standard labels (one annotator's typo and missing votes); the category of a query is the majority vote
   (`data/splits/query_category_mapping.json`).

## Intended use and limits

* Intended for evaluating summarization and video-reasoning models and for studying annotator agreement.
* The benchmark is small (37 videos, 60 pairs, 9 queries in the smallest category), so differences between methods in a
  single category should be read with the reported intervals and tests (`sumreason.stats`) rather than as point estimates.
* Annotations reflect ten annotators' judgements; agreement statistics are in the paper.
* The features are 1024-d GoogLeNet descriptors of sampled frames; models that need pixels must re-create the videos
  (`scripts/video_prep`).

## Licensing and ethics

The videos are third-party content under the platforms' standard terms (none of the 37 sources carries a Creative Commons
licence at the time of the audit).  They are **not distributed**; the repository ships annotations, features, source URLs
and perceptual hashes only.  Annotations and derived data are CC BY 4.0 (`DATA_LICENSE.md`), code is MIT.  One source
video was no longer available when audited; its annotations remain.  Owners who want a source removed from the
manifest and the features can open an issue (TODO: add the maintainers' contact before publishing).
