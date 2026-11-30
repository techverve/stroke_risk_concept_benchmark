"""Checks for the concept-benchmark adapter that do not need the upstream package.
Run: python3 tests/test_adapter.py (or python3 -m pytest -q tests/)."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from common import make_splits  # noqa: E402
from concept_benchmark_adapter import SPLITS, split_fingerprint, to_arrays  # noqa: E402


def test_arrays_match_splits():
    splits, concepts, _ = make_splits("semi_structured", seed=3, n=600)
    a = to_arrays(splits, concepts)
    assert a["input_type"] == "text" and a["C"].shape == (600, len(concepts))
    for s in SPLITS:
        idx = np.flatnonzero(a["masks"][s])
        df = splits[s]
        assert list(a["frame"].patient_id.iloc[idx]) == list(df.patient_id)
        assert np.array_equal(a["C"][idx], df[[f"c_{c}" for c in concepts]].to_numpy())
        assert np.array_equal(a["y"][idx], df.y.to_numpy())
        assert list(a["inputs"][idx]) == list(df.note)
    assert sum(m.sum() for m in a["masks"].values()) == 600  # every patient in exactly one split


def test_fingerprint_is_deterministic_and_seed_sensitive():
    f0 = split_fingerprint(make_splits("hard", seed=0, n=500)[0])
    assert f0 == split_fingerprint(make_splits("hard", seed=0, n=500)[0])
    assert f0["test_ids_sha1"] != split_fingerprint(make_splits("hard", seed=1, n=500)[0])["test_ids_sha1"] or \
        f0["train_ids_sha1"] != split_fingerprint(make_splits("hard", seed=1, n=500)[0])["train_ids_sha1"]


def test_same_test_patients_as_existing_bert_runs():
    """The adapter must see the very test patients our run_gpu results were scored on."""
    checked = 0
    for name, mode, seed in (("template_s0", "template", 0), ("hard_s2", "hard", 2)):
        pred = ROOT / "results" / "bert" / "core" / name / "predictions.json"
        if not pred.exists():
            continue
        ids = sorted(str(r["patient_id"]) for r in json.loads(pred.read_text()))
        ours = split_fingerprint(make_splits(mode, seed=seed, n=5000)[0])
        assert ours["test_ids_sha1"] == hashlib.sha1("\n".join(ids).encode()).hexdigest()[:12], name
        assert ours["n_test"] == len(ids)
        checked += 1
    assert checked, "no results/bert predictions found to check against"


def test_embedding_inputs_keep_row_alignment():
    splits, concepts, _ = make_splits("hard", seed=0, n=300)
    # fake "embeddings" that encode each patient's row so misalignment would show
    emb = {s: np.stack([np.full(4, int(p[1:]), np.float32) for p in splits[s].patient_id]) for s in SPLITS}
    a = to_arrays(splits, concepts, inputs=emb)
    assert a["input_type"] == "tabular" and a["inputs"].shape == (300, 4)
    ids = a["frame"].patient_id.str[1:].astype(int).to_numpy()
    assert np.array_equal(a["inputs"][:, 0].astype(int), ids)
    try:
        to_arrays(splits, concepts, inputs={**emb, "test": emb["test"][:-1]})
    except ValueError:
        pass
    else:
        raise AssertionError("row-count mismatch not caught")


def test_tabular_inputs():
    splits, concepts, _ = make_splits("template", seed=0, n=300, data_type="tabular")
    a = to_arrays(splits, concepts)
    assert a["input_type"] == "tabular" and a["inputs"].dtype == np.float32


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
