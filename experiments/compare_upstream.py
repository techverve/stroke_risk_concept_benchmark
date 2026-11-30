"""Side-by-side table: concept-benchmark pipeline (results/upstream/<variant>) vs our pipeline (results/bert, tfidf).

A row is only compared when both runs used the same test patients: the upstream run's test_ids_sha1 must
equal the sha1 of the patient ids in our run's predictions.json. Mismatches are reported and dropped.
Columns put like with like (same model role, same metric function, same labels):
    concept_acc      (both: 0.5 threshold, common.concept_metrics)
    cbm_ind_acc      ours: head on true concepts      | up_cbm_acc: theirs, head on true concepts (C=1, Youden)
                     up_ourhead_ind_acc: OUR head on THEIR detector -> isolates detector vs head
    bb_acc           black-box on the same notes
    hidden_pos_recall leakage probe, same definition

Usage: python experiments/compare_upstream.py [--results results] [--variant paper] [--ours bert]
Writes results/upstream/<variant>/comparison_<ours>.csv and prints mean +- sd over seeds per (suite, mode).
"""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

KEEP = ["concept_acc", "cbm_ind_acc", "cbm_seq_acc", "bb_acc", "hidden_pos_recall"]
UP_KEEP = ["concept_acc", "cbm_acc", "ourhead_ind_acc", "bb_acc", "hidden_pos_recall", "oracle_acc",
           "kflip_acc_k1", "kflip_acc_k3", "align_bin_accuracy_change", "truncated_share"]


def gpus_from_logs(results: Path, prefix: str) -> set:
    """GPU names in the nvidia-smi header of our job logs (results/logs/<prefix>-*.log); our metrics predate
    hardware recording, so the logs are the record of where those numbers were produced."""
    names = set()
    for log in (results / "logs").glob(f"{prefix}-*.log"):
        lines = log.read_text(errors="ignore").splitlines()[:3]
        if lines and lines[0].startswith("name, memory.total"):
            names.add(lines[1].split(",")[0].strip())
    return names


def test_sha(pred_path: Path) -> str:
    ids = sorted(str(r["patient_id"]) for r in json.loads(pred_path.read_text()))
    return hashlib.sha1("\n".join(ids).encode()).hexdigest()[:12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--variant", default="paper")
    ap.add_argument("--ours", default="bert", help="bert or tfidf (tfidf summaries live per suite)")
    ap.add_argument("--allow-gpu-mismatch", action="store_true",
                    help="keep rows whose upstream run used a different GPU than ours (flagged, not dropped)")
    a = ap.parse_args()
    R = Path(a.results)
    up = pd.read_csv(R / "upstream" / a.variant / "summary.csv")
    ours_gpus = gpus_from_logs(R, a.ours) if a.ours != "tfidf" else set()
    if a.ours != "tfidf":
        if len(ours_gpus) != 1:
            print(f"WARNING: our {a.ours} logs name GPUs {sorted(ours_gpus) or 'none'}; cannot pin one")
        else:
            print(f"our {a.ours} runs: {next(iter(ours_gpus))}")
    ours_path = R / a.ours / "summary.csv"
    ours = (pd.read_csv(ours_path) if ours_path.exists()
            else pd.concat([pd.read_csv(p) for p in (R / a.ours).glob("*/summary.csv")], ignore_index=True))

    rows, bad = [], []
    for _, u in up.iterrows():
        o = ours[(ours.suite == u.suite) & (ours.name == u["name"])]
        pred = R / a.ours / u.suite / u["name"] / "predictions.json"
        if o.empty or not pred.exists():
            bad.append((u.suite, u["name"], "no matching run of ours"))
            continue
        sha = test_sha(pred)
        if sha != u.test_ids_sha1:
            bad.append((u.suite, u["name"], f"test patients differ ({sha} vs {u.test_ids_sha1})"))
            continue
        same_gpu = a.ours == "tfidf" or (len(ours_gpus) == 1 and u.get("gpu") in ours_gpus)
        if not same_gpu and not a.allow_gpu_mismatch:
            bad.append((u.suite, u["name"], f"different GPU (upstream {u.get('gpu')}, ours {sorted(ours_gpus)})"))
            continue
        o = o.iloc[0]
        r = {"suite": u.suite, "name": u["name"], "mode": u["mode"], "seed": u.seed, "test_ids_sha1": sha,
             "up_gpu": u.get("gpu"), "up_torch": u.get("torch"), "same_gpu": same_gpu}
        r.update({f"ours_{k}": o.get(k) for k in KEEP})
        r.update({f"up_{k}": u.get(k) for k in UP_KEEP})
        rows.append(r)

    for b in bad:
        print("SKIPPED", *b)
    if not rows:
        raise SystemExit("nothing comparable")
    df = pd.DataFrame(rows)
    out = R / "upstream" / a.variant / f"comparison_{a.ours}.csv"
    df.to_csv(out, index=False)
    num = [c for c in df if c.startswith(("ours_", "up_")) and pd.api.types.is_numeric_dtype(df[c])]
    agg = df.groupby(["suite", "mode"])[num].agg(["mean", "std", "count"])
    with pd.option_context("display.width", 200, "display.max_columns", 100, "display.float_format", "{:.3f}".format):
        print(agg)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
