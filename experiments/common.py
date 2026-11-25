"""Shared helpers for the stroke-risk CBM experiments: data, metrics, saving runs.

Every run writes to <out>/<suite>/<run_name>/:
    metrics.json      scalar metrics (+ intervention curves)
    predictions.json  per-test-patient labels, predictions and concept probabilities
    collage.png       qualitative view: 6 test notes with true vs predicted concepts / class
"""

import json
import re
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stroke_risk import CLASS_NAMES, RULE_CONCEPTS, DatasetGenerator, StrokeRiskConfig  # noqa: E402

TOKEN_PATTERN = r"(?u)\b\w[\w/.%-]*\b"


def make_splits(mode="semi_structured", seed=0, n=5000, preset="balanced", **kw):
    """Returns (splits dict, concept names, generator)."""
    cfg = StrokeRiskConfig.from_preset(preset, n_patients=n, template_complexity=mode, seed=seed, **kw)
    gen = DatasetGenerator(cfg)
    return gen.generate_splits(), gen.concept_names(), gen


def concept_matrix(df, concepts):
    return df[[f"c_{c}" for c in concepts]].to_numpy().astype(int)


def class_metrics(y_true, y_pred):
    from sklearn.metrics import f1_score
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {"acc": float((y_true == y_pred).mean()),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=[0, 1, 2], zero_division=0))}


def concept_metrics(C_true, C_prob, concepts):
    from sklearn.metrics import f1_score
    C_hat = (C_prob >= 0.5).astype(int)
    per = {c: float((C_hat[:, j] == C_true[:, j]).mean()) for j, c in enumerate(concepts)}
    f1 = [f1_score(C_true[:, j], C_hat[:, j], zero_division=0) for j in range(len(concepts))]
    return {"concept_acc": float(np.mean(list(per.values()))), "concept_macro_f1": float(np.mean(f1)),
            "concept_acc_per": per}


def hidden_positive_recall(test, C_prob, concepts):
    """Leakage probe: among concepts that are PRESENT but absent from the note (obs=0),
    the share the detector still calls positive. Only correlated evidence can do this."""
    hits, total = 0, 0
    for j, c in enumerate(concepts):
        m = (test[f"c_{c}"].to_numpy() == 1) & (test[f"obs_{c}"].to_numpy() == 0)
        hits += int((C_prob[m, j] >= 0.5).sum())
        total += int(m.sum())
    return float(hits / total) if total else float("nan"), total


_SEX_SWAP = [(r"\bfemale\b", "male"), (r"\bwoman\b", "man"), (r"\bShe\b", "He"), (r"\bshe\b", "he"),
             (r"\bher\b", "his"), (r"(\d+-year-old )F\b", r"\1M"), (r"(\d+ ?(?:yo|y/o) )F\b", r"\1M")]


def swap_sex(note: str) -> str:
    """Counterfactual note with the patient's sex flipped (female <-> male) via placeholders."""
    pairs = _SEX_SWAP + [(r"\bmale\b", "female"), (r"\bman\b", "woman"), (r"\bHe\b", "She"), (r"\bhe\b", "she"),
                         (r"\bhis\b", "her"), (r"(\d+-year-old )M\b", r"\1F"), (r"(\d+ ?(?:yo|y/o) )M\b", r"\1F")]
    out = note
    for i, (pat, _) in enumerate(pairs):
        out = re.sub(pat, lambda m, i=i: (m.group(1) if m.groups() else "") + f"@@{i}@@", out)
    for i, (_, rep) in enumerate(pairs):
        word = re.sub(r"\\1", "", rep)
        out = out.replace(f"@@{i}@@", word)
    return out


def save_run(out_dir, test, concepts, C_prob, y_pred, metrics, extra_preds=None, title=""):
    """Write metrics.json, predictions.json and collage.png for one run."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    C_true = concept_matrix(test, concepts) if C_prob is not None else None
    recs = []
    for i in range(len(test)):
        r = {"patient_id": test.patient_id.iloc[i], "y": int(test.y.iloc[i]), "y_clean": int(test.y_clean.iloc[i]),
             "y_pred": int(y_pred[i])}
        if C_prob is not None:
            r["concepts_true"] = {c: int(C_true[i, j]) for j, c in enumerate(concepts)}
            r["concepts_prob"] = {c: round(float(C_prob[i, j]), 4) for j, c in enumerate(concepts)}
        for k, v in (extra_preds or {}).items():
            r[k] = int(v[i])
        recs.append(r)
    (out_dir / "predictions.json").write_text(json.dumps(recs))
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    make_collage(out_dir / "collage.png", test, concepts, C_prob, y_pred, title=title)


def make_collage(path, test, concepts, C_prob, y_pred, title="", n=6, seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    y = test.y.to_numpy()
    right, wrong = np.where(y == y_pred)[0], np.where(y != y_pred)[0]
    nw = min(len(wrong), n // 2)
    idx = list(rng.choice(wrong, nw, replace=False)) + list(rng.choice(right, min(len(right), n - nw), replace=False))
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    for ax, i in zip(axes.flat, idx):
        ax.axis("off")
        note = test.note.iloc[i] if "note" in test else "(tabular)"
        lines = textwrap.fill(note[:520] + ("..." if len(note) > 520 else ""), 62)
        ok = y[i] == y_pred[i]
        head = f"{test.patient_id.iloc[i]}  true: {CLASS_NAMES[y[i]]}\npred: {CLASS_NAMES[y_pred[i]]}"
        ax.text(0, 1, head, va="top", fontsize=10, weight="bold", color="green" if ok else "red",
                transform=ax.transAxes)
        ax.text(0, 0.88, lines, va="top", fontsize=8, family="monospace", transform=ax.transAxes)
        if C_prob is not None:
            cl = []
            for j, c in enumerate(concepts):
                t, p = int(test[f"c_{c}"].iloc[i]), C_prob[i, j]
                if t or p >= 0.5:
                    mark = "ok" if t == int(p >= 0.5) else ("MISS" if t else "FP")
                    cl.append(f"{c}: true {t} p={p:.2f} {mark}")
            ax.text(0, 0.30, "\n".join(cl) or "no concepts", va="top", fontsize=8, transform=ax.transAxes)
    for ax in list(axes.flat)[len(idx):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def intervention_curve(head_predict, C_prob, C_true, y_true, order="uncertainty", n_perm=5, seed=0):
    """Accuracy after replacing k predicted concepts with their true values, k = 0..K.
    head_predict: f(concept matrix) -> class predictions."""
    K = C_prob.shape[1]
    rng = np.random.default_rng(seed)
    curves = []
    perms = 1 if order == "uncertainty" else n_perm
    for _ in range(perms):
        if order == "uncertainty":
            ranks = np.argsort(np.abs(C_prob - 0.5), axis=1)
        else:
            ranks = np.argsort(rng.random(C_prob.shape), axis=1)
        accs = []
        for k in range(K + 1):
            C = C_prob.copy()
            if k:
                rows = np.repeat(np.arange(len(C)), k)
                cols = ranks[:, :k].ravel()
                C[rows, cols] = C_true[rows, cols]
            accs.append(float((head_predict(C) == y_true).mean()))
        curves.append(accs)
    return list(np.mean(curves, axis=0))


def write_summary(rows, path):
    df = pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (dict, list))} for r in rows])
    df.to_csv(path, index=False)
    return df
