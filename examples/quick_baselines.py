"""Quick sanity baselines: does note complexity make concept detection harder?

For each text level: TF-IDF + logistic regression
  (a) concept detectors (one per rule concept) -> concept accuracy
  (b) sequential CBM: predicted concepts -> logistic regression -> label
  (c) black-box: TF-IDF -> label
  (d) oracle: true concepts -> label (should be ~100%; the rule is deterministic)
"""

import sys
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stroke_risk import RULE_CONCEPTS, DatasetGenerator, StrokeRiskConfig  # noqa: E402

TEXT_CONCEPTS = [c for c in RULE_CONCEPTS]


def run(level: str, **kw):
    cfg = StrokeRiskConfig.from_preset("balanced", seed=7, n_patients=6000, template_complexity=level, **kw)
    s = DatasetGenerator(cfg).generate_splits()
    tr, te = s["train"], s["test"]
    vec = TfidfVectorizer(ngram_range=(1, 3), min_df=2, token_pattern=r"(?u)\b\w[\w/.%-]*\b")
    Xtr, Xte = vec.fit_transform(tr.note), vec.transform(te.note)

    acc, Ptr, Pte = {}, [], []
    for c in TEXT_CONCEPTS:
        m = LogisticRegression(C=10, max_iter=2000).fit(Xtr, tr[f"c_{c}"])
        acc[c] = (m.predict(Xte) == te[f"c_{c}"]).mean()
        Ptr.append(m.predict_proba(Xtr)[:, 1])
        Pte.append(m.predict_proba(Xte)[:, 1])
    Ptr, Pte = np.column_stack(Ptr), np.column_stack(Pte)

    head = LogisticRegression(C=100, max_iter=5000).fit(Ptr, tr.y)
    cbm = (head.predict(Pte) == te.y).mean()
    bb = (LogisticRegression(C=10, max_iter=3000).fit(Xtr, tr.y).predict(Xte) == te.y).mean()
    C_tr = tr[[f"c_{c}" for c in TEXT_CONCEPTS]].to_numpy()
    C_te = te[[f"c_{c}" for c in TEXT_CONCEPTS]].to_numpy()
    oracle = (LogisticRegression(C=1e4, max_iter=10000).fit(C_tr, tr.y).predict(C_te) == te.y).mean()
    return acc, cbm, bb, oracle


if __name__ == "__main__":
    for level in ("template", "semi_structured", "hard"):
        acc, cbm, bb, oracle = run(level)
        worst = sorted(acc.items(), key=lambda kv: kv[1])[:3]
        print(f"{level:16s} mean concept acc {np.mean(list(acc.values())):.3f} | worst {[(k, round(v, 3)) for k, v in worst]}"
              f" | CBM {cbm:.3f} | black-box {bb:.3f} | oracle {oracle:.3f}")
    acc, cbm, bb, oracle = run("semi_structured", omit_positive_prob=0.2)
    print(f"semi + 20% omitted positives: mean concept acc {np.mean(list(acc.values())):.3f} | CBM {cbm:.3f} | black-box {bb:.3f}")
