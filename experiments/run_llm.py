"""LLM experiments with a local open model (vLLM, Qwen2.5-7B-Instruct-AWQ, fits one 11 GB 2080 Ti).

1. LLM-as-concept-extractor (zero-shot, no training): note -> JSON facts -> 8 concepts ->
   exact CHA2DS2-VA rule head. Run on the test split of each note mode.
2. LLM-written notes (the paper's third text level): build_llm_prompt(row) -> rewritten note,
   then automatic fact checks:
     a. the same LLM re-extracts facts from the rewritten note; every condition, age band and sex
        must match the ground truth;
     b. a regex screen for forbidden content (risk scores, anticoagulants).
   Notes that pass are saved and used to train/evaluate TF-IDF CBMs vs black-box ("llm" level).

Usage: python experiments/run_llm.py --out /shared/dsc291/results [--smoke]
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from common import (RULE_CONCEPTS, class_metrics, concept_matrix, concept_metrics, make_splits, save_run,
                    write_summary)
from stroke_risk import LABEL_RULES, score_to_class
from stroke_risk.text import build_llm_prompt

MODEL = "Qwen/Qwen2.5-7B-Instruct-AWQ"
CONDITIONS = ["chf", "hypertension", "diabetes", "stroke_tia", "vascular"]
FORBIDDEN = re.compile(r"CHA2?DS|CHADS|VASc|anticoag|apixaban|warfarin|rivaroxaban|dabigatran|edoxaban|DOAC|NOAC",
                       re.I)

EXTRACT = """Read this outpatient clinical note and return ONLY a JSON object with these keys:
"age": integer age in years (the visit year is 2026; compute it from a birth year if needed; null if unknown),
"sex": "F" or "M" (use pronouns if needed; null if unknown),
"chf": heart failure, "hypertension": hypertension, "diabetes": diabetes mellitus,
"stroke_tia": prior stroke, TIA or systemic thromboembolism,
"vascular": vascular disease (prior myocardial infarction, peripheral artery disease or aortic plaque).
Each condition is true only if THIS patient has or had it. A condition that is denied, not mentioned, or only in
family history is false. A medication or a lab/exam value beyond the standard diagnostic cut-off counts as evidence.

Note:
{note}"""


def chat_prompts(tok, texts):
    return [tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False, add_generation_prompt=True)
            for t in texts]


def generate(llm, tok, texts, max_tokens, temperature=0.0):
    from vllm import SamplingParams
    sp = SamplingParams(temperature=temperature, max_tokens=max_tokens, seed=0)
    outs = llm.generate(chat_prompts(tok, texts), sp)
    return [o.outputs[0].text for o in outs]


def parse_facts(text):
    """JSON facts -> dict of the 8 rule concepts (0/1) and a parse-ok flag."""
    m = re.search(r"\{.*\}", text, re.S)
    try:
        d = json.loads(m.group(0)) if m else {}
        ok = bool(m)
    except Exception:
        d, ok = {}, False
    age = d.get("age")
    try:
        age = int(age)
    except Exception:
        age = None
    out = {c: int(bool(d.get(c))) for c in CONDITIONS}
    out["age_ge_75"] = int(age is not None and age >= 75)
    out["age_65_74"] = int(age is not None and 65 <= age <= 74)
    out["female"] = int(str(d.get("sex", "")).upper().startswith("F"))
    return out, ok


def rule_predict(C):
    w = LABEL_RULES["cha2ds2_va"]
    return score_to_class(sum(w[c] * C[:, j] for j, c in enumerate(RULE_CONCEPTS)))


def extract_concepts(llm, tok, notes):
    raw = generate(llm, tok, [EXTRACT.format(note=t) for t in notes], max_tokens=120)
    parsed = [parse_facts(r) for r in raw]
    C = np.array([[p[0][c] for c in RULE_CONCEPTS] for p in parsed], dtype=float)
    return C, float(np.mean([p[1] for p in parsed])), raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--n_rewrite", type=int, default=3000)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    from vllm import LLM
    n, n_rw = (300, 60) if a.smoke else (a.n, a.n_rewrite)
    out = Path(a.out) / ("smoke_llm" if a.smoke else "llm")
    out.mkdir(parents=True, exist_ok=True)
    llm = LLM(MODEL, quantization="awq", dtype="half", max_model_len=2048, gpu_memory_utilization=0.90,
              enforce_eager=False, seed=0)
    tok = llm.get_tokenizer()

    # ---------------- 1. zero-shot LLM concept extractor + exact rule head
    rows = []
    for mode in ("template", "semi_structured", "hard"):
        splits, concepts, _ = make_splits(mode, 0, n=n)
        te = splits["test"]
        C, parse_rate, raw = extract_concepts(llm, tok, list(te.note))
        Cte = concept_matrix(te, concepts)
        yp = rule_predict(C)
        m = {"suite": "llm_extract", "name": f"{mode}_s0", "mode": mode, "model": MODEL, "parse_rate": parse_rate,
             **concept_metrics(Cte, C, concepts), **{f"llm_rule_{k}": v for k, v in class_metrics(te.y, yp).items()},
             "oracle_rule_acc": class_metrics(te.y, rule_predict(Cte.astype(float)))["acc"]}
        save_run(out / "extract" / f"{mode}_s0", te, concepts, C, yp, m,
                 title=f"{MODEL} zero-shot concepts + CHA2DS2-VA rule | {mode} | acc {m['llm_rule_acc']:.3f}")
        (out / "extract" / f"{mode}_s0" / "raw.json").write_text(json.dumps(raw))
        print(f"[extract/{mode}] parse {parse_rate:.3f} concept {m['concept_acc']:.3f} acc {m['llm_rule_acc']:.3f}",
              flush=True)
        rows.append(m)
    write_summary(rows, out / "extract_summary.csv")

    # ---------------- 2. LLM-written notes with automatic fact checks
    cfg_kw = dict(mode="semi_structured", seed=0, n=n_rw)
    splits, concepts, _ = make_splits(**cfg_kw)
    df = pd.concat([s.assign(split=k) for k, s in splits.items()], ignore_index=True)
    notes = generate(llm, tok, [build_llm_prompt(r) for _, r in df.iterrows()], max_tokens=320, temperature=0.7)
    df["note_template"] = df.note
    df["note"] = [t.strip() for t in notes]
    Cchk, _, _ = extract_concepts(llm, tok, list(df.note))
    Ctrue = concept_matrix(df, RULE_CONCEPTS)
    df["fact_match"] = (Cchk == Ctrue).all(1)
    df["forbidden"] = df.note.str.contains(FORBIDDEN)
    df["passed"] = df.fact_match & ~df.forbidden
    per_concept_err = {c: float((Cchk[:, j] != Ctrue[:, j]).mean()) for j, c in enumerate(RULE_CONCEPTS)}
    check = {"n": len(df), "pass_rate": float(df.passed.mean()), "fact_match_rate": float(df.fact_match.mean()),
             "forbidden_rate": float(df.forbidden.mean()), "per_concept_mismatch": per_concept_err}
    print("[rewrite] fact check", json.dumps(check), flush=True)
    (out / "rewrite").mkdir(exist_ok=True)
    (out / "rewrite" / "fact_check.json").write_text(json.dumps(check, indent=1))
    df.drop(columns=["mentions"]).to_csv(out / "rewrite" / "llm_notes.csv", index=False)

    # TF-IDF CBM vs black-box on the passing LLM-written notes
    from run_cpu import fit_concepts, head, oof_concepts, predict_concepts
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from common import TOKEN_PATTERN
    ok = df[df.passed]
    tr, te = ok[ok.split == "train"].reset_index(drop=True), ok[ok.split == "test"].reset_index(drop=True)
    vec = TfidfVectorizer(ngram_range=(1, 3), min_df=2, token_pattern=TOKEN_PATTERN, sublinear_tf=True)
    Xtr, Xte = vec.fit_transform(tr.note), vec.transform(te.note)
    Ctr, Cte = concept_matrix(tr, concepts), concept_matrix(te, concepts)
    Pte = predict_concepts(fit_concepts(Xtr, Ctr), Xte)
    h_seq = head(oof_concepts(Xtr, Ctr), tr.y)
    y_seq = h_seq.predict(Pte)
    y_bb = LogisticRegression(C=10, max_iter=5000).fit(Xtr, tr.y).predict(Xte)
    m = {"suite": "llm_notes", "name": "semi_structured_llm_s0", "n_train": len(tr), "n_test": len(te),
         **concept_metrics(Cte, Pte, concepts), **{f"cbm_seq_{k}": v for k, v in class_metrics(te.y, y_seq).items()},
         **{f"bb_{k}": v for k, v in class_metrics(te.y, y_bb).items()}, "fact_check": check}
    save_run(out / "rewrite" / "tfidf_cbm", te, concepts, Pte, y_seq, m, extra_preds={"y_pred_bb": y_bb},
             title=f"TF-IDF sequential CBM on LLM-written notes | acc {m['cbm_seq_acc']:.3f}")
    print(f"[llm notes] concept {m['concept_acc']:.3f} cbm_seq {m['cbm_seq_acc']:.3f} bb {m['bb_acc']:.3f}",
          flush=True)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
