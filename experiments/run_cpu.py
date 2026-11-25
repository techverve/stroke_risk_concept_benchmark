"""CPU experiment suite: TF-IDF + logistic-regression CBMs vs black-box, all sweeps.

Suites (each run = one generated dataset, 3 seeds unless --smoke):
    core         note mode (template / semi_structured / hard): CBM vs black-box, interventions
    missing      omit_positive_prob in {0, .1, .2, .4}: what happens when facts are not in the note
    female       label_rule cha2ds2_va vs cha2ds2_vasc: does the model use sex only when it should?
    correlation  correlation in {0, 1, 2} at omit .2: concept leakage via co-occurring conditions
    granularity  8 rule concepts vs 13 subtypes
    noise        label_noise in {0, .1, .2, .3}, evaluated on clean labels
    tabular      true concepts only (no notes): oracle ceiling per setting

CBM variants:  independent (head fit on true concepts), sequential (head fit on out-of-fold
predicted concept probabilities), sequential-hard (same, thresholded at 0.5: leakage gap).

Usage:  python experiments/run_cpu.py --out /shared/dsc291/results --jobs 8 [--suites core,noise] [--smoke]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from common import (CLASS_NAMES, RULE_CONCEPTS, TOKEN_PATTERN, class_metrics, concept_matrix, concept_metrics,
                    hidden_positive_recall, intervention_curve, make_splits, save_run, swap_sex, write_summary)

MODES = ["template", "semi_structured", "hard"]


def specs(suites, seeds):
    out = []
    for s in seeds:
        if "core" in suites:
            out += [dict(suite="core", name=f"{m}_s{s}", mode=m, seed=s, kw={}) for m in MODES]
        if "missing" in suites:
            out += [dict(suite="missing", name=f"omit{p}_{m}_s{s}", mode=m, seed=s, kw=dict(omit_positive_prob=p))
                    for p in (0.0, 0.1, 0.2, 0.4) for m in ("template", "semi_structured")]
        if "female" in suites:
            out += [dict(suite="female", name=f"{r}_s{s}", mode="semi_structured", seed=s, kw=dict(label_rule=r))
                    for r in ("cha2ds2_va", "cha2ds2_vasc")]
        if "correlation" in suites:
            out += [dict(suite="correlation", name=f"corr{r}_s{s}", mode="semi_structured", seed=s,
                         kw=dict(correlation=r, omit_positive_prob=0.2)) for r in (0.0, 1.0, 2.0)]
        if "granularity" in suites:
            out += [dict(suite="granularity", name=f"{g}_{m}_s{s}", mode=m, seed=s, kw=dict(concept_preset=g))
                    for g in ("ground_truth", "subtypes") for m in ("semi_structured", "hard")]
        if "noise" in suites:
            out += [dict(suite="noise", name=f"noise{p}_s{s}", mode="semi_structured", seed=s, kw=dict(label_noise=p))
                    for p in (0.0, 0.1, 0.2, 0.3)]
        if "tabular" in suites:
            out += [dict(suite="tabular", name=f"{r}_s{s}", mode="semi_structured", seed=s,
                         kw=dict(label_rule=r, data_type="tabular")) for r in ("cha2ds2_va", "cha2ds2_vasc")]
    return out


def fit_concepts(Xtr, Ctr, C=10.0):
    from sklearn.linear_model import LogisticRegression
    models = []
    for j in range(Ctr.shape[1]):
        col = Ctr[:, j]
        models.append(float(col[0]) if col.min() == col.max() else
                      LogisticRegression(C=C, max_iter=3000).fit(Xtr, col))
    return models


def predict_concepts(models, X):
    return np.column_stack([np.full(X.shape[0], m) if isinstance(m, float) else m.predict_proba(X)[:, 1]
                            for m in models])


def oof_concepts(Xtr, Ctr, k=5, seed=0):
    from sklearn.model_selection import KFold
    P = np.zeros(Ctr.shape, dtype=float)
    for tr, va in KFold(k, shuffle=True, random_state=seed).split(Xtr):
        P[va] = predict_concepts(fit_concepts(Xtr[tr], Ctr[tr]), Xtr[va])
    return P


def head(X, y, C=100.0):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=C, max_iter=10000).fit(X, y)


def run_tabular(spec, out_root, n):
    splits, concepts, _ = make_splits(spec["mode"], spec["seed"], n=n, **spec["kw"])
    tr, te = splits["train"], splits["test"]
    Ctr, Cte = concept_matrix(tr, concepts), concept_matrix(te, concepts)
    h = head(Ctr, tr.y, C=1e4)
    yp = h.predict(Cte)
    m = {**spec, **{f"oracle_{k}": v for k, v in class_metrics(te.y, yp).items()},
         "female_weight": float(np.abs(h.coef_[:, concepts.index("female")]).sum())}
    te = te.assign(note="(tabular: concepts only)")
    save_run(Path(out_root) / spec["suite"] / spec["name"], te, concepts, Cte.astype(float), yp, m,
             title=f"tabular oracle | {spec['name']}")
    return m


def run_one(spec, out_root, n):
    if spec["kw"].get("data_type") == "tabular":
        return run_tabular(spec, out_root, n)
    from sklearn.feature_extraction.text import TfidfVectorizer
    t0 = time.time()
    splits, concepts, _ = make_splits(spec["mode"], spec["seed"], n=n, **spec["kw"])
    tr, te = splits["train"], splits["test"]
    vec = TfidfVectorizer(ngram_range=(1, 3), min_df=2, token_pattern=TOKEN_PATTERN, sublinear_tf=True)
    Xtr, Xte = vec.fit_transform(tr.note), vec.transform(te.note)
    Ctr, Cte = concept_matrix(tr, concepts), concept_matrix(te, concepts)

    cmods = fit_concepts(Xtr, Ctr)
    Pte = predict_concepts(cmods, Xte)
    Poof = oof_concepts(Xtr, Ctr, seed=spec["seed"])

    h_ind = head(Ctr, tr.y)                         # independent
    h_seq = head(Poof, tr.y)                        # sequential (soft)
    h_hard = head((Poof >= 0.5).astype(float), tr.y)  # sequential, hard concepts
    from sklearn.linear_model import LogisticRegression
    bb = LogisticRegression(C=10, max_iter=5000).fit(Xtr, tr.y)

    y_ind, y_seq = h_ind.predict(Pte), h_seq.predict(Pte)
    y_hard, y_bb = h_hard.predict((Pte >= 0.5).astype(float)), bb.predict(Xte)
    yc = te.y_clean.to_numpy()
    m = dict(spec)
    m["n_concepts"] = len(concepts)
    m.update(concept_metrics(Cte, Pte, concepts))
    for tag, yp in (("cbm_ind", y_ind), ("cbm_seq", y_seq), ("cbm_hard", y_hard), ("bb", y_bb)):
        m.update({f"{tag}_{k}": v for k, v in class_metrics(te.y, yp).items()})
        m[f"{tag}_acc_clean"] = class_metrics(yc, yp)["acc"]
    m["oracle_acc"] = class_metrics(te.y, h_ind.predict(Cte))["acc"]
    m["leak_soft_minus_hard"] = m["cbm_seq_acc"] - m["cbm_hard_acc"]
    m["hidden_pos_recall"], m["n_hidden_pos"] = hidden_positive_recall(te, Pte, concepts)

    # Interventions: replace k predicted concepts with ground truth
    m["intervene_ind_uncertainty"] = intervention_curve(h_ind.predict, Pte, Cte, te.y.to_numpy(), "uncertainty")
    m["intervene_ind_random"] = intervention_curve(h_ind.predict, Pte, Cte, te.y.to_numpy(), "random")
    m["intervene_seq_uncertainty"] = intervention_curve(h_seq.predict, Pte, Cte, te.y.to_numpy(), "uncertainty")
    m["intervene_seq_random"] = intervention_curve(h_seq.predict, Pte, Cte, te.y.to_numpy(), "random")

    # Female trap: counterfactual sex flip in the note, and the head's weight on `female`
    if "female" in concepts:
        fi = concepts.index("female")
        Xcf = vec.transform([swap_sex(t) for t in te.note])
        Pcf = predict_concepts(cmods, Xcf)
        m["female_cf_concept_flip"] = float(((Pcf[:, fi] >= .5) != (Pte[:, fi] >= .5)).mean())
        m["female_cf_flip_bb"] = float((bb.predict(Xcf) != y_bb).mean())
        m["female_cf_flip_cbm_seq"] = float((h_seq.predict(Pcf) != y_seq).mean())
        m["female_weight_ind"] = float(np.abs(h_ind.coef_[:, fi]).sum())
        m["female_weight_seq"] = float(np.abs(h_seq.coef_[:, fi]).sum())
        Cflip = Pte.copy()
        Cflip[:, fi] = 1 - (Cflip[:, fi] >= .5)
        m["female_intervene_flip_cbm_seq"] = float((h_seq.predict(Cflip) != y_seq).mean())
    m["seconds"] = round(time.time() - t0, 1)
    save_run(Path(out_root) / spec["suite"] / spec["name"], te, concepts, Pte, y_seq, m,
             extra_preds={"y_pred_cbm_ind": y_ind, "y_pred_cbm_hard": y_hard, "y_pred_bb": y_bb},
             title=f"TF-IDF sequential CBM | {spec['suite']} / {spec['name']} | acc {m['cbm_seq_acc']:.3f}")
    print(f"[{spec['suite']}/{spec['name']}] concept {m['concept_acc']:.3f} cbm_seq {m['cbm_seq_acc']:.3f} "
          f"bb {m['bb_acc']:.3f} ({m['seconds']}s)", flush=True)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--suites", default="core,missing,female,correlation,granularity,noise,tabular")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--smoke", action="store_true", help="1 seed, 600 patients, every suite")
    a = ap.parse_args()
    suites = a.suites.split(",")
    seeds = [0] if a.smoke else [int(s) for s in a.seeds.split(",")]
    n = 600 if a.smoke else a.n
    out = Path(a.out) / ("smoke" if a.smoke else "tfidf")
    todo = specs(suites, seeds)
    print(f"{len(todo)} runs on {a.jobs} workers -> {out}", flush=True)
    rows = Parallel(n_jobs=a.jobs, verbose=0)(delayed(run_one)(s, out, n) for s in todo)
    for suite in suites:
        sub = [r for r in rows if r["suite"] == suite]
        if sub:
            df = write_summary(sub, out / suite / "summary.csv")
            print(f"\n== {suite} ==\n{df.drop(columns=['kw'], errors='ignore').round(3).to_string()}", flush=True)
    (out / "all_metrics.json").write_text(json.dumps(rows, default=float))


if __name__ == "__main__":
    main()
