"""Adapter: stroke-risk splits -> concept-benchmark `ConceptDataset` (github.com/ustunb/concept-benchmark).

Comparability rules this module enforces:
  * Same patients. The ConceptDataset is built from the splits returned by `common.make_splits`
    (the same call every run_cpu / run_gpu run uses), and those splits are installed as-is.
    Upstream `.sample()` is never called, so no patient changes split.
  * Same concept order. Concept columns follow `gen.concept_names()`, the order our own runs use.
  * Checkable. `split_fingerprint` hashes the patient ids of each split; every run stores it, so two
    runs can be checked to be on the same test patients (also against our predictions.json).

Per-row extras (obs_*, y_clean, score) are NOT put in meta. Upstream slices only a fixed set of meta keys
when splitting (`ConceptDatasetSample._PER_ROW_META`), and it reads meta["observed_mask"] as a concept-LOSS
mask, which is not what obs_* means here (obs_* = "fact is written in the note"). Instead we store
`df_indices` (one of the sliced keys) and join extras back with `extras_for`.

Pure-numpy parts (`to_arrays`, `split_fingerprint`) do not import concept_benchmark, so they can be tested
without the upstream environment.
"""

from __future__ import annotations

import hashlib
import os

import numpy as np
import pandas as pd

from common import CLASS_NAMES

SPLITS = ("train", "val", "test")
UPSTREAM_SPLIT = {"train": "train", "val": "validation", "test": "test"}  # our name -> upstream attribute
UPSTREAM_REPO = "https://github.com/ustunb/concept-benchmark"
UPSTREAM_COMMIT = "d094301104f6f46794d11fe3c9a7a563d67a301f"  # commit the adapter was written against


def split_fingerprint(splits: dict) -> dict:
    """sha1 (first 12 hex) of the sorted patient ids of each split, plus split sizes."""
    out = {}
    for s in SPLITS:
        ids = sorted(splits[s].patient_id.astype(str))
        out[f"{s}_ids_sha1"] = hashlib.sha1("\n".join(ids).encode()).hexdigest()[:12]
        out[f"n_{s}"] = len(ids)
    return out


def hardware_info() -> dict:
    """Device and library versions of this run, so runs on different hardware are never compared silently."""
    info = {"torch": None, "cuda": None, "gpu": "cpu"}
    forced = os.environ.get("PYTORCH_DEVICE", "")  # upstream determine_device() honours this override
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        if forced and not forced.startswith("cuda"):
            info["gpu"] = forced
        elif torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            info["gpu"] = "mps"
    except ImportError:
        pass
    try:
        import transformers
        info["transformers"] = transformers.__version__
    except ImportError:
        pass
    return info


def to_arrays(splits: dict, concepts: list[str], inputs: dict | None = None) -> dict:
    """Stack the splits into one table in a fixed order (train, val, test) plus boolean split masks.

    inputs: optional {split: (n_split, d) array} replacing the notes, e.g. frozen note embeddings for the
    CEM-family models; rows must follow the split's own row order. The dataset is then tabular.
    """
    df = pd.concat([splits[s].assign(_split=s) for s in SPLITS], ignore_index=True)
    if df.patient_id.duplicated().any():
        raise ValueError("a patient appears in more than one split")
    missing = [c for c in concepts if f"c_{c}" not in df]
    if missing:
        raise ValueError(f"concept columns missing from splits: {missing}")
    if inputs is not None:
        for s in SPLITS:
            if len(inputs[s]) != len(splits[s]):
                raise ValueError(f"{s}: {len(inputs[s])} input rows for {len(splits[s])} patients")
        X, input_type = np.concatenate([np.asarray(inputs[s], np.float32) for s in SPLITS]), "tabular"
    elif "note" in df:
        X, input_type = df.note.astype(str).to_numpy(dtype=object), "text"
    else:
        X, input_type = df[[f"c_{c}" for c in concepts]].to_numpy(np.float32), "tabular"
    return {
        "inputs": X,
        "input_type": input_type,
        "C": df[[f"c_{c}" for c in concepts]].to_numpy(np.int8),
        "y": df.y.to_numpy(np.int32),
        "masks": {s: (df._split == s).to_numpy() for s in SPLITS},
        "frame": df.drop(columns="_split"),
    }


def to_concept_dataset(splits: dict, concepts: list[str], inputs: dict | None = None):
    """Build an upstream ConceptDataset with our train/val/test installed exactly (no re-splitting)."""
    from concept_benchmark.data import ConceptDataset

    a = to_arrays(splits, concepts, inputs)
    n = len(a["y"])
    meta = {
        "concepts": list(concepts),
        "classes": [0, 1, 2],
        "class_names": list(CLASS_NAMES),
        "data_type": a["input_type"],
        "dataset": "stroke_risk",
        "df_indices": np.arange(n),  # per-row key upstream slices on split -> join extras back
    }
    ds = ConceptDataset(a["inputs"], a["C"], a["y"], meta, input_type=a["input_type"], classes=(0, 1, 2))
    # Same steps as ConceptDataset.sample(), but with our masks instead of a fresh random split.
    for s in SPLITS:
        setattr(ds, UPSTREAM_SPLIT[s], ds._full.filter(a["masks"][s]))
    ds._apply_noise_settings()
    assert ds.__check_rep__()
    _check_round_trip(ds, a)
    ds.frame = a["frame"]  # full stroke-risk table, row i <-> df_indices i
    return ds


def extras_for(ds, split: str) -> pd.DataFrame:
    """Our full rows (patient_id, obs_*, y_clean, score, note, ...) for an upstream split, in its row order."""
    sample = getattr(ds, UPSTREAM_SPLIT.get(split, split))
    return ds.frame.iloc[np.asarray(sample.meta["df_indices"])].reset_index(drop=True)


def _check_round_trip(ds, a):
    """Each upstream split must hold exactly our rows, in order, with identical inputs, C and y."""
    for s in SPLITS:
        smp = getattr(ds, UPSTREAM_SPLIT[s])
        idx = np.flatnonzero(a["masks"][s])
        assert np.array_equal(np.asarray(smp.meta["df_indices"]), idx), f"{s}: row order changed"
        assert np.array_equal(smp.C, a["C"][idx]), f"{s}: concepts changed"
        assert np.array_equal(smp.y, a["y"][idx]), f"{s}: labels changed"
        if a["input_type"] == "text":
            assert list(map(str, smp.X)) == list(map(str, a["inputs"][idx])), f"{s}: inputs changed"
        else:
            assert np.array_equal(np.asarray(smp.X, np.float32), a["inputs"][idx]), f"{s}: inputs changed"
