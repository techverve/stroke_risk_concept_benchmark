"""Aggregate round-2 results: BERT setting variants over 3 seeds, joint-CBM sweep, LF-CBM seeds, concept-benchmark.

Usage: python experiments/summarize_round2.py --results /shared/dsc291/results
Writes <results>/round2_summary/*.csv and prints the tables.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

KEYS = ["concept_acc", "cbm_seq_acc", "cbm_seq_acc_clean", "cbm_joint_acc", "cbm_joint_acc_clean", "bb_acc",
        "bb_acc_clean", "hidden_pos_recall", "hidden_pos_recall_joint", "female_cf_flip_bb",
        "female_cf_flip_cbm_seq", "female_cf_flip_cbm_joint"]


def load(paths):
    rows = []
    for p in paths:
        m = json.loads(p.read_text())
        rows.append({k: v for k, v in m.items() if not isinstance(v, (dict, list))})
    return pd.DataFrame(rows)


def mean_std(df, by, cols):
    cols = [c for c in cols if c in df]
    g = df.groupby(by)[cols]
    out = g.mean().round(3).astype(str) + " ± " + g.std().round(3).astype(str)
    out["n_seeds"] = g.size()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    r = Path(ap.parse_args().results)
    out = r / "round2_summary"
    out.mkdir(exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)

    # 1. BERT setting variants: seed 0 from bert/, seeds 1-2 from bert_seeds/
    suites = ["missing", "female", "correlation", "granularity", "noise"]
    paths = [p for s in suites for base in ("bert", "bert_seeds") for p in (r / base / s).glob("*/metrics.json")]
    v = load(paths)
    v["setting"] = v["name"].str.replace(r"_s\d+$", "", regex=True)
    t1 = mean_std(v, ["suite", "setting"], KEYS)
    t1.to_csv(out / "bert_variants_3seeds.csv")
    print("== BERT setting variants (mean ± std over seeds) ==\n", t1.to_string(), "\n")

    # 2. Joint-CBM sweep vs the original 4-epoch joint CBM (bert/core)
    j = load(list((r / "bert_seeds" / "joint_sweep").glob("*/metrics.json")))
    core = load(list((r / "bert" / "core").glob("*/metrics.json")))
    core = core.assign(epochs=4, lam=1.0, joint_acc=core["cbm_joint_acc"], joint_concept_acc=core["joint_concept_acc"])
    jj = pd.concat([core[["mode", "seed", "epochs", "lam", "joint_acc", "joint_concept_acc"]],
                    j[["mode", "seed", "epochs", "lam", "joint_acc", "joint_concept_acc"]]])
    t2 = mean_std(jj, ["mode", "epochs", "lam"], ["joint_acc", "joint_concept_acc"])
    rng = jj.groupby(["mode", "epochs", "lam"])["joint_acc"].agg(["min", "max"]).round(3)
    t2 = t2.join(rng)
    seq = core.groupby("mode")[["cbm_seq_acc", "bb_acc"]].mean().round(3)
    t2.to_csv(out / "joint_sweep.csv")
    print("== Joint CBM: epochs x lambda (3 seeds) ==\n", t2.to_string(), "\n-- reference (4 ep) --\n", seq.to_string(),
          "\n")

    # 3. LF-CBM over 3 seeds
    lf = load(list((r / "bert" / "lfcbm").glob("*/metrics.json")) + list((r / "bert_seeds" / "lfcbm").glob("*/metrics.json")))
    t3 = mean_std(lf, ["mode"], ["concept_auc_mean", "lfcbm_acc"])
    t3.to_csv(out / "lfcbm_3seeds.csv")
    print("== LF-CBM-style (3 seeds) ==\n", t3.to_string(), "\n")

    # 4. Upstream concept-benchmark pipeline (binary = upstream default, soft = continuous concept outputs)
    for d in ("conceptbench", "conceptbench_soft"):
        files = list((r / d).glob("*/metrics.json"))
        if not files:
            continue
        cb = load(files)
        cb["setting"] = cb["name"].str.replace(r"_s\d+$", "", regex=True)
        cols = ["concept_acc", "cb_cbm_acc", "cb_dnn_acc", "all_concepts_corrected_acc"] + sorted(
            c for c in cb if c.startswith("interv_") and not c.endswith("n_intervened")) + sorted(
            c for c in cb if c.endswith("n_intervened")) + ["align_original_acc", "align_aligned_acc"]
        t4 = mean_std(cb, ["setting"], cols)
        t4.to_csv(out / f"{d}_3seeds.csv")
        print(f"== Upstream concept-benchmark text pipeline: {d} (3 seeds) ==\n", t4.T.to_string(), "\n")
        if "align_error" in cb:
            print("alignment errors:", cb["align_error"].dropna().unique()[:3])


if __name__ == "__main__":
    main()
