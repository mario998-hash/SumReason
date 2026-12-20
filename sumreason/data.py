"""Paths and loaders for the SumReason release (annotations, features, splits, queries, video manifest)."""
import csv
import gzip
import json
import os
from pathlib import Path

import h5py

ROOT = Path(os.environ.get("SUMREASON_ROOT", Path(__file__).resolve().parents[1]))
DATA = ROOT / "data"

CATEGORIES = ("DV", "TR", "HLS", "EKR")   # query reasoning categories of the query-focused setting

SETTINGS = {
    # standard setting: 25 videos, no query, one generic importance annotation per annotator
    "standard": dict(h5=DATA / "features" / "sumreason_standard_google_pool5.h5",
                     splits=DATA / "splits" / "standard_splits.json"),
    # query-focused setting: 60 video-query pairs ("vidQry_k") on 37 videos
    "qf": dict(h5=DATA / "features" / "sumreason_qf_google_pool5.h5",
               splits=DATA / "splits" / "qf_splits.json"),
}


def open_h5(setting):
    """Open the feature / annotation file of a setting.  Every key holds: change_points (KTS shots),
    picks (sampled frames), n_frames, gtscore (annotators x steps), user_summary (annotators x frames),
    features (GoogLeNet pool5, one row per pick) and video_name."""
    return h5py.File(SETTINGS[setting]["h5"], "r")


def load_splits(setting):
    """List of 5 dicts with ``train_keys`` and ``test_keys``."""
    with open(SETTINGS[setting]["splits"]) as f:
        return json.load(f)


def load_category_map():
    """{category: [vidQry key, ...]} for the query-focused setting (DV 18, TR 20, HLS 9, EKR 13)."""
    with open(DATA / "splits" / "query_category_mapping.json") as f:
        return json.load(f)


def key_to_category():
    return {k: c for c, keys in load_category_map().items() for k in keys}


def load_queries():
    """The 60 queries: rows with vidQry, category, video_id (YouTube id) and the query text."""
    with open(DATA / "queries" / "queries.csv", newline="") as f:
        return list(csv.DictReader(f))


def load_annotations():
    """Full annotation file, exactly as released: per YouTube id, ``n_frames``, ``fps``, the query-focused annotations
    (``queries`` -> per query the 10 annotators' per-frame 1-5 scores) and the standard-setting annotations
    (``standard``).  NOTE: its item ids and annotator numbers differ from the h5 keys; use ``load_annotations_by_key``
    to align it with the features, splits and queries."""
    with gzip.open(DATA / "annotations" / "aggregated_annotations_final.json.gz", "rt") as f:
        return json.load(f)


def load_id_mapping():
    """Maps every h5 key to the id used in the full annotation file and gives the annotator order (see the file)."""
    with open(DATA / "annotations" / "id_mapping.json") as f:
        return json.load(f)


def load_annotations_by_key(setting):
    """Per-frame annotations of one setting under the SAME keys as the h5 files and the splits.

    ``{key: dict(video_id, n_frames, fps, scores)}`` with ``scores`` a (10, n_frames) float array whose row i belongs to
    row i of the h5 ``gtscore`` / ``user_summary`` (the full annotation file itself numbers items and annotators
    differently, see ``id_mapping.json``).  Query-focused entries also carry ``query``.
    """
    import numpy as np
    ann, mapping = load_annotations(), load_id_mapping()
    out = {}
    with open_h5(setting) as h5:
        for key in h5.keys():
            vid = video_id_of(h5, key)
            m = mapping["query_focused" if setting == "qf" else "standard"][key]
            if setting == "qf":
                q = next(q for q in ann[vid]["queries"] if q["id"] == m["annotation_id"])
                rows = [q["annotators"][f"annotator{a}"]["scores"] for a in m["annotator_order"]]
                extra = dict(query=q["query"])
            else:
                rows = [ann[vid]["standard"]["annotators"][f"annotator{a}"] for a in m["annotator_order"]]
                extra = {}
            out[key] = dict(video_id=vid, n_frames=ann[vid]["n_frames"], fps=ann[vid]["fps"],
                            scores=np.array(rows, dtype=float), **extra)
    return out


def load_query_category_votes():
    """Each annotator's category vote and hardness rating per query (annotator names are pseudonymised)."""
    with open(DATA / "annotations" / "query_category_votes.json") as f:
        return json.load(f)


def load_video_manifest():
    with open(DATA / "video" / "video_manifest.csv", newline="") as f:
        return list(csv.DictReader(f))


def video_id_of(h5, key):
    v = h5[key]["video_name"][()]
    return v.decode() if isinstance(v, bytes) else str(v)
