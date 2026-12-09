"""Run the upstream concept-benchmark text pipeline (ustunb/concept-benchmark) on stroke-risk notes.

Like-for-like with the Robots text benchmark: the same TextConceptDetector, FrontEndModel (logistic
regression on true concepts), DistilBERT black box, k-flip interventions (perfect and 80%-accurate
"expert" humans) and alignment as scripts/robot_text_pipeline.py, with the paper's default settings.

    to_concept_dataset(...)  stroke-risk splits -> concept_benchmark.data.ConceptDataset (our 60/20/20 split)

Usage (CB_ROOT = clone of ustunb/concept-benchmark, installed with pip install -e):
    python experiments/run_conceptbench.py --cb-root $CB_ROOT --out /shared/dsc291/results [--smoke]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from common import CLASS_NAMES, RULE_CONCEPTS, class_metrics, concept_matrix, concept_metrics, make_splits, save_run


def to_concept_dataset(splits, concepts):
    """Stroke-risk split DataFrames -> ConceptDataset with train/validation/test set to our split."""
    from concept_benchmark.data import ConceptDataset
    df = pd.concat([splits[k] for k in ("train", "val", "test")], ignore_index=True)
    sizes = [len(splits[k]) for k in ("train", "val", "test")]
    ds = ConceptDataset(
        df.note.to_numpy(), concept_matrix(df, concepts), df.y.to_numpy(),
        meta={"classes": list(CLASS_NAMES), "concepts": list(concepts), "data_type": "text",
              "row_index": np.arange(len(df))},
        input_type="text", classes=(0, 1, 2))
    ds.sample(test_size=sizes[2], val_size=sizes[1], stratify=df.y.to_numpy(), seed=0)  # sets internals
    n = len(df)
    masks = [np.zeros(n, bool) for _ in range(3)]
    masks[0][:sizes[0]] = True
    masks[1][sizes[0]:sizes[0] + sizes[1]] = True
    masks[2][sizes[0] + sizes[1]:] = True
    ds.train, ds.validation, ds.test = (ds._full.filter(m) for m in masks)
    assert ds.test.n == sizes[2] and np.array_equal(ds.test.y, splits["test"].y.to_numpy())
    return ds


def run_one(rtp, mode, seed, n, out_root, kw, tag, concept_output="binary"):
    from concept_benchmark.config import RobotBenchmarkConfig
    from experiments.utils import run_alignment
    t0 = time.time()
    splits, concepts, _ = make_splits(mode, seed, n=n, **kw)
    ds = to_concept_dataset(splits, concepts)
    cfg = RobotBenchmarkConfig(data_type="text", seed=seed, intervention_budgets=[1, 3, -1],
                               intervention_regimes=["baseline", "expert"], concept_output_type=concept_output)
    cbm = rtp.train_cbm(cfg, ds)
    te = splits["test"]
    P = cbm.concept_detector.predict_proba(ds.test)
    y_cbm = cbm.predict(ds.test)
    dnn = rtp.train_dnn(cfg, ds)
    interv = rtp.run_interventions(cfg, cbm, ds)
    m = {"suite": "conceptbench", "name": tag, "mode": mode, "seed": seed, "concept_output": concept_output, **kw,
         **concept_metrics(concept_matrix(te, concepts), P, concepts),
         **{f"cb_cbm_{k}": v for k, v in class_metrics(te.y, y_cbm).items()},
         "cb_dnn_acc": dnn["accuracy"], "dnn_model": dnn.get("model")}
    for _, r in interv.iterrows():
        m[f"interv_{r['regime']}_k{int(r['budget'])}"] = float(r["accuracy"])
        m[f"interv_{r['regime']}_k{int(r['budget'])}_n_intervened"] = int(r["predictions_intervened_on"])
    # policy-free ceiling: every concept corrected (front end on true test concepts)
    m["all_concepts_corrected_acc"] = float(np.mean(cbm.label_predictor.predict(ds.test.C) == ds.test.y))
    m["delta_acc_k_max_vs_dnn"] = m.get(f"interv_baseline_k{len(concepts)}", np.nan) - m["cb_dnn_acc"]
    try:
        cons = {c: 1 for c in concepts if c != "female"}  # more risk factors never lower the class
        al = run_alignment(cbm, ds.train, ds.test, monotonicity_constraints=cons)
        m.update(align_original_acc=al["original_accuracy"], align_aligned_acc=al["aligned_accuracy"])
    except Exception as e:  # alignment is defined for the binary robot task
        m["align_error"] = repr(e)[:200]
    m["seconds"] = round(time.time() - t0, 1)
    d = Path(out_root) / tag
    save_run(d, te, concepts, P, y_cbm, m, title=f"concept-benchmark text CBM | {tag} | acc {m['cb_cbm_acc']:.3f}")
    interv.to_csv(d / "interventions.csv", index=False)
    print(f"[conceptbench/{tag}] concept {m['concept_acc']:.3f} cbm {m['cb_cbm_acc']:.3f} dnn {m['cb_dnn_acc']:.3f} "
          f"k=max {m.get(f'interv_baseline_k{len(concepts)}', float('nan')):.3f} ({m['seconds']}s)", flush=True)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cb-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--concept-output", default="binary", choices=["binary", "continuous"],
                    help="upstream concept_output_type; continuous gives the k-flip policy soft probabilities")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    sys.path[:0] = [a.cb_root, str(Path(a.cb_root) / "scripts")]
    import robot_text_pipeline as rtp
    # Upstream's DistilBERT baseline hard-codes num_labels=2 (robots are binary); we have 3 classes.
    import transformers
    _orig = transformers.AutoModelForSequenceClassification.from_pretrained
    transformers.AutoModelForSequenceClassification.from_pretrained = (
        lambda *args, **kw: _orig(*args, **{**kw, "num_labels": len(CLASS_NAMES)}))
    out = Path(a.out) / (("smoke_" if a.smoke else "") + "conceptbench" + ("_soft" if a.concept_output == "continuous" else ""))
    seeds = [0] if a.smoke else [int(s) for s in a.seeds.split(",")]
    n = 500 if a.smoke else a.n
    todo = [(md, s, {}, f"{md}_s{s}") for s in seeds for md in ("template", "semi_structured", "hard")]
    if not a.smoke:
        todo += [("semi_structured", s, {"omit_positive_prob": 0.2}, f"omit0.2_semi_structured_s{s}") for s in seeds]
    rows = [run_one(rtp, md, s, n, out, kw, tag, a.concept_output) for md, s, kw, tag in (todo[:1] if a.smoke else todo)]
    pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (dict, list))} for r in rows]).to_csv(
        out / "summary.csv", index=False)
    (out / "all_metrics.json").write_text(json.dumps(rows, default=float))
    print("all done", flush=True)


if __name__ == "__main__":
    main()
