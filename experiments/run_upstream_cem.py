"""CBM vs CEM vs ProbCBM vs ECBM on stroke-risk notes, with the concept-benchmark paper's own implementations.

Their CEM-family code (experiments/baselines, wrapping the official mateoespinosa/cem models) takes any
ConceptDataset but has no text front end, so notes are first turned into fixed vectors by a frozen encoder
(mean-pooled last layer, max_length 256 as in run_gpu). From there every family gets exactly the same:
    inputs      the same frozen embeddings, same patients and splits (adapter + split fingerprints)
    backbone    their TabularBackbone MLP (hidden 128); for CBM passed to their `train_cbm` as the detector,
                for CEM / ProbCBM / ECBM chosen by their own `_infer_backbone_spec` for tabular input
    config      their RobotBenchmarkConfig(seed=...) object, i.e. their defaults (50 epochs, lr 1e-3,
                patience 10, batch 32, cem_emb_size 16, ...), not copies of them
    interventions their ConceptInterventionRunner + KFlipInterventionStrategy, budgets 1 and 3,
                threshold 0.30, human accuracy 1.0 (as in run_upstream.py); CEM / ProbCBM replay
                interventions through their embeddings (their aligned-replay path)
    scoring     experiments/common.py metrics, on y and y_clean
So within this suite only the family changes. Accuracies here are NOT comparable to fine-tuned models
(run_gpu, run_upstream): the encoder is frozen. Compare across families, and to their Robots CEM results.

Setup: as run_upstream.py, plus the official cem package where their code looks for it:
    git clone https://github.com/mateoespinosa/cem <concept-benchmark>/third_party/cem
    uv pip install --python <concept-benchmark>/.venv/bin/python "pytorch-lightning>=1.6,<2.0" "torchmetrics<1.0"
Usage:
    CONCEPT_BENCHMARK_DIR=<clone> <clone>/.venv/bin/python experiments/run_upstream_cem.py --out results \
        [--families cbm,cem,probcbm,ecbm] [--suites core] [--encoder emilyalsentzer/Bio_ClinicalBERT] [--smoke]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np

import run_upstream as RU  # sets up the upstream path and checks `experiments` is the upstream package
from common import class_metrics, concept_matrix, concept_metrics, hidden_positive_recall, make_splits, write_summary
from concept_benchmark_adapter import UPSTREAM_COMMIT, extras_for, hardware_info, split_fingerprint, to_concept_dataset

from concept_benchmark.config import RobotBenchmarkConfig
from concept_benchmark.utils import determine_device, set_deterministic_seed
from experiments.baselines import train_cem_model, train_ecbm_model, train_probcbm_model
from experiments.baselines._common import TabularBackbone
from experiments.evaluate import train_cbm
from experiments.intervention import ConceptInterventionRunner, InterventionConfig
from experiments.kflip import KFlipInterventionStrategy

FAMILIES = ("cbm", "cem", "probcbm", "ecbm")
TRAINERS = {"cem": train_cem_model, "probcbm": train_probcbm_model, "ecbm": train_ecbm_model}
ENCODER = "emilyalsentzer/Bio_ClinicalBERT"
INTERVENTION = RU.PAPER["intervention"]


def cem_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(RU.UPSTREAM_DIR / "third_party" / "cem"), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def embed(notes, model_id, device, batch_size=64, max_length=256):
    """Frozen encoder, mean-pooled last hidden state (fp32, eval mode, no dropout: deterministic)."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    enc = AutoModel.from_pretrained(model_id).to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(notes), batch_size):
            b = tok(list(notes[i:i + batch_size]), padding=True, truncation=True, max_length=max_length,
                    return_tensors="pt").to(device)
            h = enc(**b).last_hidden_state
            m = b["attention_mask"].unsqueeze(-1).float()
            out.append(((h * m).sum(1) / m.sum(1).clamp(min=1e-6)).cpu().numpy())
    del enc
    return np.concatenate(out).astype(np.float32)


def train_family(family, ds, cfg, seed):
    set_deterministic_seed(seed)
    if family == "cbm":
        d, k = int(np.asarray(ds.train.X).shape[1]), ds.train.n_concepts
        return train_cbm(ds.train, ds.validation, detector=lambda: TabularBackbone(input_dim=d, output_dim=k),
                         epochs=cfg.epochs, lr=cfg.learning_rate, patience=cfg.patience, seed=seed)
    return TRAINERS[family](train_dataset=ds.train, valid_dataset=ds.validation, benchmark="robot", config=cfg,
                            device=determine_device())


def kflip_curve(model, test, seed):
    """Accuracy after k-flip interventions (their runner and strategy), k = 0 plus INTERVENTION budgets."""
    P = model.concept_detector.predict_proba(test)  # also primes the CEM/ProbCBM replay cache
    y = test.y.astype(int)
    rows = [{"budget": 0, "accuracy": float((model.predict(test) == y).mean()), "predictions_intervened_on": 0}]
    runner = ConceptInterventionRunner(model)
    for k in INTERVENTION["budgets"]:
        res = runner.run(strategy=KFlipInterventionStrategy(use_exact_k=INTERVENTION["strategy"] == "exactly_k"),
                         config=InterventionConfig(per_instance_budget=k, random_state=seed,
                                                   score_threshold=INTERVENTION["threshold"],
                                                   intervention_noise_rate=1.0 - INTERVENTION["human_accuracy"]),
                         dataset=test, concept_proba=P, labels=y)
        rows.append({"budget": k, "accuracy": float((res.y_pred_after == y).mean()),
                     "predictions_intervened_on": int(res.mask.any(axis=1).sum())})
    return rows


def run_dataset(spec, families, encoder, out_root, n, smoke):
    t0 = time.time()
    seed = spec["seed"]
    splits, concepts, _ = make_splits(spec["mode"], seed, n=n, **spec["kw"])
    device = determine_device()
    emb = {s: embed(splits[s].note.tolist(), encoder, device) for s in ("train", "val", "test")}
    ds = to_concept_dataset(splits, concepts, inputs=emb)
    te = extras_for(ds, "test")
    Cte, yte, yte_clean = concept_matrix(te, concepts), te.y.to_numpy(), te.y_clean.to_numpy()
    cfg = RobotBenchmarkConfig(seed=seed)
    if smoke:
        cfg.epochs = cfg.cem_max_epochs = cfg.probcbm_max_epochs = cfg.ecbm_max_epochs = 2
    base = dict(spec, encoder=encoder, embedding="frozen mean-pooled, max_length 256", n_concepts=len(concepts),
                upstream_commit=RU.upstream_commit(), cem_commit=cem_commit(), **split_fingerprint(splits),
                **hardware_info(),
                upstream_config={k: getattr(cfg, k) for k in ("epochs", "learning_rate", "patience", "batch_size",
                                                              "cem_emb_size", "cem_training_intervention_prob",
                                                              "probcbm_hidden_dim", "ecbm_hid_size")})
    rows = []
    for fam in families:
        t1 = time.time()
        model = train_family(fam, ds, cfg, seed)
        P = model.concept_detector.predict_proba(ds.test)
        y_pred = model.predict(ds.test)
        m = dict(base, family=fam)
        m.update(class_metrics(yte, y_pred))
        m["acc_clean"] = class_metrics(yte_clean, y_pred)["acc"]
        m.update(concept_metrics(Cte, P, concepts))
        m["hidden_pos_recall"], m["n_hidden_pos"] = hidden_positive_recall(te, P, concepts)
        m["kflip"] = kflip_curve(model, ds.test, seed)
        for r in m["kflip"]:
            m[f"kflip_acc_k{r['budget']}"] = r["accuracy"]
        m["seconds"] = round(time.time() - t1, 1)
        d = Path(out_root) / spec["suite"] / spec["name"] / fam
        d.mkdir(parents=True, exist_ok=True)
        (d / "metrics.json").write_text(json.dumps(m, indent=1, default=float))
        (d / "predictions.json").write_text(json.dumps([
            {"patient_id": te.patient_id.iloc[i], "y": int(yte[i]), "y_clean": int(yte_clean[i]),
             "y_pred": int(y_pred[i]), "concepts_prob": {c: round(float(P[i, j]), 4) for j, c in enumerate(concepts)}}
            for i in range(len(te))]))
        print(f"[{fam} {spec['suite']}/{spec['name']}] concept {m['concept_acc']:.3f} acc {m['acc']:.3f} "
              f"kflip@1 {m.get('kflip_acc_k1', float('nan')):.3f} ({m['seconds']}s)", flush=True)
        rows.append(m)
    print(f"  {spec['name']} total {time.time() - t0:.0f}s", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--suites", default="core")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--encoder", default=ENCODER)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    families = [f for f in a.families.split(",") if f]
    unknown = set(families) - set(FAMILIES)
    if unknown:
        raise SystemExit(f"unknown families {sorted(unknown)}; valid: {FAMILIES}")
    if RU.upstream_commit() != UPSTREAM_COMMIT:
        print(f"WARNING: upstream at {RU.upstream_commit()}, adapter written against {UPSTREAM_COMMIT}", flush=True)
    print(f"cem package commit: {cem_commit()}  hardware: {hardware_info()}", flush=True)
    seeds = [0] if a.smoke else [int(s) for s in a.seeds.split(",")]
    suites = set(a.suites.split(","))
    todo = [dict(suite="core", name=f"{md}_s{s}", mode=md, seed=s, kw={})
            for s in seeds for md in ("template", "semi_structured", "hard")] if "core" in suites else []
    todo += [s for s in RU.EXTRA_SPECS if s["suite"] in suites]
    if a.smoke:
        todo = todo[:1]
    out = Path(a.out) / ("smoke_upstream_cem" if a.smoke else "upstream_cem")
    rows = [r for s in todo for r in run_dataset(s, families, a.encoder, out, 400 if a.smoke else a.n, a.smoke)]
    write_summary(rows, out / "summary.csv")
    (out / "all_metrics.json").write_text(json.dumps(rows, default=float))
    print("all done", flush=True)


if __name__ == "__main__":
    main()
