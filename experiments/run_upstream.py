"""Run the concept-benchmark paper's text pipeline (github.com/ustunb/concept-benchmark) on stroke-risk data.

Reuses the authors' own components: TextConceptDetector, FrontEndModel, ConceptBasedModel, the k-flip
intervention regime (`_run_text_regime`) and constrained-retraining alignment (`retrain_aligned`).
Data comes from `concept_benchmark_adapter.to_concept_dataset`, so every run uses exactly the patients and
splits of the matching run_gpu / run_cpu run (same `make_splits` call, same spec names).

What makes each comparison an apple-to-apple one:
  * vs Robots-text (their paper): variant "paper" keeps every hyperparameter of their robot text pipeline
    (DistilBERT detector, attn pooling, 6 epochs, bs 64, lr 2e-3, max_len 128, Youden thresholds;
    DistilBERT black-box 3 epochs, bs 16, lr 5e-5, max_length 256; k-flip budgets 1 and 3, threshold 0.30,
    human accuracy 1.0). Only the data changes.
  * vs our run_gpu results: variant "clinicalbert" changes ONLY the two model names to Bio_ClinicalBERT (our
    encoder). "paper" vs "clinicalbert" isolates the encoder; "clinicalbert" vs results/bert isolates the
    method (their detector + head vs ours). On top, `ourhead_*` applies our own head (LogisticRegression C=100
    fit on true concepts, i.e. our cbm_ind) to their detector's concepts, separating detector from head.
  * Same scoring: class/concept metrics and the leakage probe are computed with experiments/common.py,
    the functions every other suite uses. Their own numbers (k-flip curve, alignment) are kept as-is.
  * Checkable: each run stores split fingerprints (sha1 of patient ids) and the upstream commit;
    compare_upstream.py refuses to compare runs whose test patients differ.

Unavoidable deviations from their code (all logged in metrics.json under "deviations"):
  * 3 classes. Their black-box hardcodes num_labels=2, so `train_dnn_text` below copies their
    `_train_dnn_text` with num_labels=3 (Platt calibration, binary-only and unused for accuracy, is skipped).
  * Alignment is binary-only upstream (ConstrainedFrontEndModel raises on 3 classes). It is run on the
    collapsed task "recommend (y=2) vs not", with sign +1 on every concept that adds rule points; the
    original frontend for that comparison is refit on the same collapsed task. Not comparable to 3-class
    accuracies, only to itself and to Robots alignment.
  * LF-CBM, CEM, ProbCBM are not in their text pipeline, so they are not run here.

Setup (once):  git clone https://github.com/ustunb/concept-benchmark && cd concept-benchmark &&
               git checkout <UPSTREAM_COMMIT> && uv sync
Usage:         CONCEPT_BENCHMARK_DIR=/path/to/concept-benchmark \
               /path/to/concept-benchmark/.venv/bin/python experiments/run_upstream.py --out results \
               [--variant paper|clinicalbert] [--suites core] [--smoke]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

UPSTREAM_DIR = Path(os.environ.get("CONCEPT_BENCHMARK_DIR", "")).expanduser()
if not (UPSTREAM_DIR / "concept_benchmark").is_dir():
    sys.exit("set CONCEPT_BENCHMARK_DIR to a clone of github.com/ustunb/concept-benchmark")
sys.path.insert(0, str(UPSTREAM_DIR))

from common import (class_metrics, concept_matrix, concept_metrics, hidden_positive_recall,  # noqa: E402
                    make_splits, save_run, write_summary)
from concept_benchmark_adapter import (UPSTREAM_COMMIT, extras_for, hardware_info,  # noqa: E402
                                       split_fingerprint, to_concept_dataset)
from stroke_risk import LABEL_RULES, SUBTYPES  # noqa: E402

import experiments as _up_experiments  # noqa: E402  (upstream package, not this folder)

assert Path(_up_experiments.__file__).resolve().is_relative_to(UPSTREAM_DIR.resolve()), \
    f"`experiments` resolved to {_up_experiments.__file__}, expected the upstream package"

from concept_benchmark.utils import determine_device, set_deterministic_seed  # noqa: E402
from experiments.alignment import retrain_aligned  # noqa: E402
from experiments.models import ConceptBasedModel, FrontEndModel  # noqa: E402
from experiments.text_concept_detector import TextConceptDetector  # noqa: E402
from scripts.robot_text_pipeline import _run_text_regime  # noqa: E402

# Their robot-text defaults (RobotBenchmarkConfig + robot_text_pipeline.train_cbm / train_dnn).
PAPER = dict(
    detector=dict(model_name="distilbert/distilbert-base-uncased", embed_dim=128, hidden_dim=192, epochs=6,
                  batch_size=64, lr=2e-3, use_bigrams=True, dropout=0.1, pos_weight="auto", output_mode="hard",
                  threshold_mode="auto", pooling="attn", group_unknown_threshold=0.50, validate=True),
    dnn=dict(model_id="distilbert-base-uncased", epochs=3, batch_size=16, lr=5e-5, max_length=256),
    intervention=dict(budgets=[1, 3], threshold=0.30, human_accuracy=1.0, strategy="up_to_k"),
)
CLINICAL = "emilyalsentzer/Bio_ClinicalBERT"
VARIANTS = {
    "paper": PAPER,
    "clinicalbert": {**PAPER, "detector": {**PAPER["detector"], "model_name": CLINICAL},
                     "dnn": {**PAPER["dnn"], "model_id": CLINICAL}},
}
DEVIATIONS = [
    "black-box: their _train_dnn_text with num_labels=3 (upstream hardcodes 2); Platt calibration skipped",
    "alignment: binary collapse y==2 vs y<2 (upstream alignment is binary-only)",
]

# Same specs and names as run_gpu.py, so rows join one-to-one with results/bert/summary.csv.
EXTRA_SPECS = [
    dict(suite="missing", name="omit0.2_semi_structured_s0", mode="semi_structured", seed=0,
         kw=dict(omit_positive_prob=0.2)),
    dict(suite="female", name="cha2ds2_vasc_s0", mode="semi_structured", seed=0, kw=dict(label_rule="cha2ds2_vasc")),
    dict(suite="correlation", name="corr2.0_s0", mode="semi_structured", seed=0,
         kw=dict(correlation=2.0, omit_positive_prob=0.2)),
    dict(suite="granularity", name="subtypes_semi_structured_s0", mode="semi_structured", seed=0,
         kw=dict(concept_preset="subtypes")),
    dict(suite="noise", name="noise0.2_s0", mode="semi_structured", seed=0, kw=dict(label_noise=0.2)),
]


def upstream_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(UPSTREAM_DIR), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def train_dnn_text(X_tr, y_tr, X_te, model_id, epochs, batch_size, lr, max_length, device, num_labels=3):
    """Their robot_text_pipeline._train_dnn_text, unchanged except num_labels (2 -> 3) and returning predictions."""
    import torch
    from torch.utils.data import DataLoader
    from scripts.robot_text_pipeline import _TextDS
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=num_labels).to(device)
    dl_tr = DataLoader(_TextDS(X_tr, y_tr, tok, max_length), batch_size=batch_size, shuffle=True)
    dl_te = DataLoader(_TextDS(X_te, np.zeros(len(X_te), int), tok, max_length), batch_size=batch_size)
    optim = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for _ in range(int(epochs)):
        for xb, yb in dl_tr:
            out = model(**{k: v.to(device) for k, v in xb.items()}, labels=yb.to(device))
            optim.zero_grad()
            out.loss.backward()
            optim.step()
    model.eval()
    preds = []
    with torch.no_grad():
        for xb, _ in dl_te:
            preds.append(model(**{k: v.to(device) for k, v in xb.items()}).logits.argmax(-1).cpu().numpy())
    return np.concatenate(preds)


def alignment_constraints(concepts, label_rule):
    """+1 on every concept whose rule concept adds points (subtypes inherit their parent's sign)."""
    parent = {s: p for p, subs in SUBTYPES.items() for s in subs}
    w = LABEL_RULES[label_rule]
    return {c: 1 for c in concepts if w.get(parent.get(c, c), 0) > 0}


def run_dataset(spec, variant, out_root, n, smoke):
    v = VARIANTS[variant]
    t0 = time.time()
    seed = spec["seed"]
    splits, concepts, _ = make_splits(spec["mode"], seed, n=n, **spec["kw"])
    ds = to_concept_dataset(splits, concepts)
    te = extras_for(ds, "test")
    Cte, yte, yte_clean = concept_matrix(te, concepts), te.y.to_numpy(), te.y_clean.to_numpy()
    m = dict(spec, variant=variant, n_concepts=len(concepts), upstream_commit=upstream_commit(),
             detector_model=v["detector"]["model_name"], dnn_model=v["dnn"]["model_id"], deviations=DEVIATIONS,
             **split_fingerprint(splits), **hardware_info())

    # --- their CBM: TextConceptDetector -> thresholded concepts -> FrontEndModel fit on true concepts
    det_kw = dict(v["detector"], epochs=1 if smoke else v["detector"]["epochs"])
    set_deterministic_seed(seed)
    det = TextConceptDetector(**det_kw)
    det.fit(ds.train, ds.validation)
    cbm = ConceptBasedModel(concept_detector=det, label_predictor=FrontEndModel(), should_propagate=False)
    cbm.label_predictor.fit(ds.train.C, ds.train.y)
    y_cbm = cbm.predict(ds.test)
    P_hard = det.predict(ds.test)
    det.output_mode = "soft"
    P_soft = det.predict(ds.test)
    det.output_mode = "hard"

    m["truncated_share"] = float(np.mean([len(det.tokenizer(t)["input_ids"]) > det.max_len for t in te.note]))
    m.update({f"cbm_{k}": val for k, val in class_metrics(yte, y_cbm).items()})
    m["cbm_acc_clean"] = class_metrics(yte_clean, y_cbm)["acc"]
    m["oracle_acc"] = class_metrics(yte, cbm.label_predictor.predict(Cte.astype(np.float32)))["acc"]
    m.update(concept_metrics(Cte, P_soft, concepts))                       # same 0.5 threshold as our suites
    m["concept_acc_hard"] = concept_metrics(Cte, P_hard, concepts)["concept_acc"]  # their Youden thresholds
    m["hidden_pos_recall"], m["n_hidden_pos"] = hidden_positive_recall(te, P_hard, concepts)
    m["upstream_val_alignment"] = det.alignment_  # their cross-AUROC diagnostics on validation

    # --- our independent head (run_gpu: LogisticRegression C=100 on true concepts) on their concepts
    from sklearn.linear_model import LogisticRegression
    h_ind = LogisticRegression(C=100, max_iter=10000).fit(concept_matrix(extras_for(ds, "train"), concepts),
                                                         ds.train.y)
    y_our_soft, y_our_hard = h_ind.predict(P_soft), h_ind.predict(P_hard)
    m["ourhead_ind_acc"] = class_metrics(yte, y_our_soft)["acc"]
    m["ourhead_ind_hard_acc"] = class_metrics(yte, y_our_hard)["acc"]

    # --- their black-box (3-class copy of _train_dnn_text)
    set_deterministic_seed(seed)
    dnn_kw = dict(v["dnn"], epochs=1 if smoke else v["dnn"]["epochs"])
    y_bb = train_dnn_text(ds.train.inputs, ds.train.y, ds.test.inputs, device=determine_device(), **dnn_kw)
    m.update({f"bb_{k}": val for k, val in class_metrics(yte, y_bb).items()})
    m["bb_acc_clean"] = class_metrics(yte_clean, y_bb)["acc"]

    # --- their k-flip interventions, called through their own regime function
    iv = v["intervention"]
    cfg = SimpleNamespace(seed=seed, intervention_accuracy=iv["human_accuracy"],
                          expert_intervention_accuracy=0.80, intervention_strategy=iv["strategy"])
    curve = _run_text_regime(cfg, "baseline", cbm, ds, iv["budgets"], iv["threshold"])
    m["kflip"] = curve.drop(columns="regime").to_dict(orient="records")
    for r in m["kflip"]:
        m[f"kflip_acc_k{int(r['budget'])}"] = float(r["accuracy"])

    # --- their alignment on the binary collapse (recommend vs not)
    ybin_tr, ybin_te = (ds.train.y == 2).astype(int), (ds.test.y == 2).astype(int)
    fe_bin = FrontEndModel()
    fe_bin.fit(ds.train.C.astype(np.float32), ybin_tr)
    al = retrain_aligned(ds.train.C.astype(np.float32), ybin_tr, P_hard.astype(np.float32), ybin_te,
                         list(concepts), fe_bin, alignment_constraints(concepts, spec["kw"].get("label_rule",
                                                                                                  "cha2ds2_va")))
    m.update({f"align_bin_{k}": val for k, val in al.items() if k != "aligned_weights"})
    m["align_bin_weights"] = al["aligned_weights"]

    m["seconds"] = round(time.time() - t0, 1)
    save_run(Path(out_root) / spec["suite"] / spec["name"], te, concepts, P_soft, y_cbm, m,
             extra_preds={"y_pred_bb": y_bb, "y_pred_ourhead_ind": y_our_soft},
             title=f"concept-benchmark CBM ({variant}) | {spec['suite']} / {spec['name']} | acc {m['cbm_acc']:.3f}")
    print(f"[{variant} {spec['suite']}/{spec['name']}] concept {m['concept_acc']:.3f} cbm {m['cbm_acc']:.3f} "
          f"bb {m['bb_acc']:.3f} kflip@1 {m.get('kflip_acc_k1', float('nan')):.3f} "
          f"trunc {m['truncated_share']:.3f} ({m['seconds']}s)", flush=True)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="paper")
    ap.add_argument("--suites", default="core", help="core and/or missing,female,correlation,granularity,noise")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    commit = upstream_commit()
    if commit != UPSTREAM_COMMIT:
        print(f"WARNING: upstream at {commit}, adapter written against {UPSTREAM_COMMIT}", flush=True)
    seeds = [0] if a.smoke else [int(s) for s in a.seeds.split(",")]
    suites = set(a.suites.split(","))
    todo = [dict(suite="core", name=f"{md}_s{s}", mode=md, seed=s, kw={})
            for s in seeds for md in ("template", "semi_structured", "hard")] if "core" in suites else []
    todo += [s for s in EXTRA_SPECS if s["suite"] in suites]
    n = 400 if a.smoke else a.n
    if a.smoke:
        todo = todo[:1]
    out = Path(a.out) / ("smoke_upstream" if a.smoke else "upstream") / a.variant
    rows = [run_dataset(s, a.variant, out, n, a.smoke) for s in todo]
    write_summary(rows, out / "summary.csv")
    (out / "all_metrics.json").write_text(json.dumps(rows, default=float))
    print("all done", flush=True)


if __name__ == "__main__":
    main()
