"""GPU suite: fine-tuned clinical BERT CBMs vs black-box, plus a label-free (LF-CBM-style) CBM.

Per dataset (note mode x seed, plus a few setting variants on seed 0) three models are trained:
    concept   encoder -> K sigmoid concepts (BCE)            -> independent + sequential heads
    joint     encoder -> K concepts -> linear class head      (CE + lambda * BCE, end to end)
    bb        encoder -> 3 classes                             (black-box)
LF-CBM-style (no concept labels): sentence-embedding similarity between note sentences and concept
descriptions (max over sentences) -> L1 logistic head.

Usage: python experiments/run_gpu.py --out /shared/dsc291/results [--smoke]
"""

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from common import (class_metrics, concept_matrix, concept_metrics, hidden_positive_recall, intervention_curve,
                    make_splits, save_run, swap_sex, write_summary)

ENCODER = "emilyalsentzer/Bio_ClinicalBERT"
SENT_ENCODER = "sentence-transformers/all-mpnet-base-v2"
DEV = "cuda"

CONCEPT_TEXT = {
    "chf": ["heart failure", "congestive heart failure", "reduced ejection fraction"],
    "hypertension": ["hypertension", "high blood pressure"],
    "age_ge_75": ["elderly patient over 75 years old"],
    "diabetes": ["diabetes mellitus", "elevated HbA1c"],
    "stroke_tia": ["prior stroke", "transient ischemic attack", "thromboembolism"],
    "vascular": ["myocardial infarction", "peripheral artery disease", "aortic plaque"],
    "age_65_74": ["patient aged 65 to 74 years"],
    "female": ["female patient", "woman"],
}


class Net(nn.Module):
    def __init__(self, kind, k):
        super().__init__()
        self.kind = kind
        self.enc = AutoModel.from_pretrained(ENCODER)
        h = self.enc.config.hidden_size
        self.concepts = nn.Linear(h, k) if kind in ("concept", "joint") else None
        self.cls = nn.Linear(k, 3) if kind == "joint" else (nn.Linear(h, 3) if kind == "bb" else None)

    def forward(self, ids, mask, c_override=None):
        z = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state[:, 0]
        if self.kind == "bb":
            return None, self.cls(z)
        cl = self.concepts(z)
        if self.kind == "concept":
            return cl, None
        c = torch.sigmoid(cl) if c_override is None else c_override
        return cl, self.cls(c)


def batches(enc, idx, bs):
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        ids = [enc[j] for j in b]
        L = max(map(len, ids))
        x = torch.zeros(len(b), L, dtype=torch.long)
        m = torch.zeros(len(b), L, dtype=torch.long)
        for r, t in enumerate(ids):
            x[r, :len(t)] = torch.tensor(t)
            m[r, :len(t)] = 1
        yield b, x.to(DEV), m.to(DEV)


def train(kind, enc_tr, C, y, k, epochs, bs=32, lam=1.0, seed=0):
    torch.manual_seed(seed)
    net = Net(kind, k).to(DEV)
    head_params = [p for n, p in net.named_parameters() if not n.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": net.enc.parameters(), "lr": 3e-5},
                             {"params": head_params, "lr": 1e-3}], weight_decay=0.01)
    steps = epochs * ((len(enc_tr) + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[3e-5, 1e-3], total_steps=steps, pct_start=0.1)
    scaler = torch.cuda.amp.GradScaler()
    Ct, yt = torch.tensor(C, dtype=torch.float32, device=DEV), torch.tensor(y, device=DEV)
    rng = np.random.default_rng(seed)
    net.train()
    for _ in range(epochs):
        for b, x, m in batches(enc_tr, rng.permutation(len(enc_tr)), bs):
            with torch.autocast("cuda", dtype=torch.float16):
                cl, logits = net(x, m)
            loss = 0.0
            if cl is not None:
                loss = loss + (lam if kind == "joint" else 1.0) * nn.functional.binary_cross_entropy_with_logits(
                    cl.float(), Ct[b])
            if logits is not None:
                loss = loss + nn.functional.cross_entropy(logits.float(), yt[b])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
    net.eval()
    return net


@torch.no_grad()
def infer(net, enc, bs=128):
    P, Y = [], []
    for _, x, m in batches(enc, np.arange(len(enc)), bs):
        with torch.autocast("cuda", dtype=torch.float16):
            cl, logits = net(x, m)
        if cl is not None:
            P.append(torch.sigmoid(cl.float()).cpu().numpy())
        if logits is not None:
            Y.append(logits.float().argmax(1).cpu().numpy())
    return (np.concatenate(P) if P else None), (np.concatenate(Y) if Y else None)


def joint_head_predict(net):
    @torch.no_grad()
    def f(C):
        c = torch.tensor(C, dtype=torch.float32, device=DEV)
        return net.cls(c).argmax(1).cpu().numpy()
    return f


def run_dataset(spec, tok, out_root, n, epochs):
    from sklearn.linear_model import LogisticRegression
    t0 = time.time()
    splits, concepts, _ = make_splits(spec["mode"], spec["seed"], n=n, **spec["kw"])
    tr, te = splits["train"], splits["test"]
    enc = lambda notes: tok(list(notes), truncation=True, max_length=256)["input_ids"]  # noqa: E731
    e_tr, e_te = enc(tr.note), enc(te.note)
    e_cf = enc([swap_sex(t) for t in te.note])
    Ctr, Cte = concept_matrix(tr, concepts), concept_matrix(te, concepts)
    ytr, yte = tr.y.to_numpy(), te.y.to_numpy()
    K = len(concepts)
    m = dict(spec, n_concepts=K, encoder=ENCODER)

    cnet = train("concept", e_tr, Ctr, ytr, K, epochs, seed=spec["seed"])
    Ptr, _ = infer(cnet, e_tr)
    Pte, _ = infer(cnet, e_te)
    Pcf, _ = infer(cnet, e_cf)
    del cnet
    h_ind = LogisticRegression(C=100, max_iter=10000).fit(Ctr, ytr)
    h_seq = LogisticRegression(C=100, max_iter=10000).fit(Ptr, ytr)
    y_ind, y_seq = h_ind.predict(Pte), h_seq.predict(Pte)

    jnet = train("joint", e_tr, Ctr, ytr, K, epochs, seed=spec["seed"])
    Pj, y_joint = infer(jnet, e_te)
    Pj_cf, y_joint_cf = infer(jnet, e_cf)
    jhead = joint_head_predict(jnet)

    bnet = train("bb", e_tr, Ctr, ytr, K, epochs, seed=spec["seed"])
    _, y_bb = infer(bnet, e_te)
    _, y_bb_cf = infer(bnet, e_cf)
    del bnet

    m.update(concept_metrics(Cte, Pte, concepts))
    m["joint_concept_acc"] = concept_metrics(Cte, Pj, concepts)["concept_acc"]
    for tag, yp in (("cbm_ind", y_ind), ("cbm_seq", y_seq), ("cbm_joint", y_joint), ("bb", y_bb)):
        m.update({f"{tag}_{k}": v for k, v in class_metrics(yte, yp).items()})
        m[f"{tag}_acc_clean"] = class_metrics(te.y_clean, yp)["acc"]
    m["hidden_pos_recall"], m["n_hidden_pos"] = hidden_positive_recall(te, Pte, concepts)
    m["hidden_pos_recall_joint"], _ = hidden_positive_recall(te, Pj, concepts)
    for tag, f, P in (("ind", h_ind.predict, Pte), ("seq", h_seq.predict, Pte), ("joint", jhead, Pj)):
        for order in ("uncertainty", "random"):
            m[f"intervene_{tag}_{order}"] = intervention_curve(f, P, Cte, yte, order)
    if "female" in concepts:
        fi = concepts.index("female")
        m["female_cf_flip_bb"] = float((y_bb_cf != y_bb).mean())
        m["female_cf_flip_cbm_seq"] = float((h_seq.predict(Pcf) != y_seq).mean())
        m["female_cf_flip_cbm_joint"] = float((y_joint_cf != y_joint).mean())
        m["female_cf_concept_flip"] = float(((Pcf[:, fi] >= .5) != (Pte[:, fi] >= .5)).mean())
        m["female_weight_joint"] = float(jnet.cls.weight[:, fi].abs().sum().item())
    del jnet
    torch.cuda.empty_cache()
    m["seconds"] = round(time.time() - t0, 1)
    save_run(Path(out_root) / spec["suite"] / spec["name"], te, concepts, Pte, y_seq, m,
             extra_preds={"y_pred_cbm_ind": y_ind, "y_pred_cbm_joint": y_joint, "y_pred_bb": y_bb},
             title=f"ClinicalBERT sequential CBM | {spec['suite']} / {spec['name']} | acc {m['cbm_seq_acc']:.3f}")
    print(f"[{spec['suite']}/{spec['name']}] concept {m['concept_acc']:.3f} seq {m['cbm_seq_acc']:.3f} "
          f"joint {m['cbm_joint_acc']:.3f} bb {m['bb_acc']:.3f} ({m['seconds']}s)", flush=True)
    return m


@torch.no_grad()
def embed(texts, tok, model, bs=256):
    out = []
    for i in range(0, len(texts), bs):
        t = tok(texts[i:i + bs], padding=True, truncation=True, max_length=64, return_tensors="pt").to(DEV)
        with torch.autocast("cuda", dtype=torch.float16):
            h = model(**t).last_hidden_state.float()
        h = (h * t["attention_mask"][..., None]).sum(1) / t["attention_mask"].sum(1, keepdim=True)
        out.append(nn.functional.normalize(h, dim=-1).cpu())
    return torch.cat(out)


def lf_scores(notes, tok, model, cvecs, groups):
    sents, owner = [], []
    for i, t in enumerate(notes):
        for s in re.split(r"(?<=[.;])\s+", t):
            if s.strip():
                sents.append(s.strip())
                owner.append(i)
    S = embed(sents, tok, model) @ cvecs.T                       # sentences x concept phrases
    S = torch.stack([S[:, g].max(1).values for g in groups], 1)  # max over each concept's phrases
    owner = torch.tensor(owner)
    out = torch.full((len(notes), len(groups)), -1.0)
    out = out.scatter_reduce(0, owner[:, None].expand_as(S), S, reduce="amax")
    return out.numpy()


def run_lfcbm(spec, out_root, n):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler
    splits, concepts, _ = make_splits(spec["mode"], spec["seed"], n=n, **spec["kw"])
    tr, te = splits["train"], splits["test"]
    tok = AutoTokenizer.from_pretrained(SENT_ENCODER)
    model = AutoModel.from_pretrained(SENT_ENCODER).to(DEV).eval()
    phrases, groups = [], []
    for c in concepts:
        groups.append(list(range(len(phrases), len(phrases) + len(CONCEPT_TEXT[c]))))
        phrases += CONCEPT_TEXT[c]
    cvecs = embed(phrases, tok, model)
    Str, Ste = lf_scores(list(tr.note), tok, model, cvecs, groups), lf_scores(list(te.note), tok, model, cvecs, groups)
    sc = StandardScaler().fit(Str)
    h = LogisticRegression(penalty="l1", solver="saga", C=1.0, max_iter=5000).fit(sc.transform(Str), tr.y)
    yp = h.predict(sc.transform(Ste))
    Cte = concept_matrix(te, concepts)
    aucs = {c: float(roc_auc_score(Cte[:, j], Ste[:, j])) for j, c in enumerate(concepts) if 0 < Cte[:, j].mean() < 1}
    m = dict(spec, model="lfcbm_mpnet", concept_auc_mean=float(np.mean(list(aucs.values()))), concept_auc=aucs,
             **{f"lfcbm_{k}": v for k, v in class_metrics(te.y, yp).items()})
    # min-max to [0,1] only for the collage display
    disp = (Ste - Ste.min(0)) / (Ste.max(0) - Ste.min(0) + 1e-9)
    save_run(Path(out_root) / spec["suite"] / spec["name"], te, concepts, disp, yp, m,
             title=f"LF-CBM-style (mpnet sim, no concept labels) | {spec['name']} | acc {m['lfcbm_acc']:.3f}")
    print(f"[lfcbm/{spec['name']}] concept AUC {m['concept_auc_mean']:.3f} acc {m['lfcbm_acc']:.3f}", flush=True)
    return m


def variants(seed):
    return [dict(suite="missing", name=f"omit0.2_semi_structured_s{seed}", mode="semi_structured", seed=seed,
                 kw=dict(omit_positive_prob=0.2)),
            dict(suite="female", name=f"cha2ds2_vasc_s{seed}", mode="semi_structured", seed=seed,
                 kw=dict(label_rule="cha2ds2_vasc")),
            dict(suite="correlation", name=f"corr2.0_s{seed}", mode="semi_structured", seed=seed,
                 kw=dict(correlation=2.0, omit_positive_prob=0.2)),
            dict(suite="granularity", name=f"subtypes_semi_structured_s{seed}", mode="semi_structured", seed=seed,
                 kw=dict(concept_preset="subtypes")),
            dict(suite="noise", name=f"noise0.2_s{seed}", mode="semi_structured", seed=seed, kw=dict(label_noise=0.2))]


def run_joint_sweep(spec, tok, out_root, n, settings):
    """Joint CBM only, several (epochs, lambda) settings, to check whether its instability is under-training."""
    splits, concepts, _ = make_splits(spec["mode"], spec["seed"], n=n, **spec["kw"])
    tr, te = splits["train"], splits["test"]
    enc = lambda notes: tok(list(notes), truncation=True, max_length=256)["input_ids"]  # noqa: E731
    e_tr, e_te = enc(tr.note), enc(te.note)
    Ctr, Cte = concept_matrix(tr, concepts), concept_matrix(te, concepts)
    rows = []
    for ep, lam in settings:
        t0 = time.time()
        net = train("joint", e_tr, Ctr, tr.y.to_numpy(), len(concepts), ep, lam=lam, seed=spec["seed"])
        P, yp = infer(net, e_te)
        m = dict(spec, epochs=ep, lam=lam, **{f"joint_{k}": v for k, v in class_metrics(te.y, yp).items()},
                 joint_concept_acc=concept_metrics(Cte, P, concepts)["concept_acc"],
                 joint_concept_macro_f1=concept_metrics(Cte, P, concepts)["concept_macro_f1"],
                 seconds=round(time.time() - t0, 1))
        m["intervene_joint_uncertainty"] = intervention_curve(joint_head_predict(net), P, Cte, te.y.to_numpy())
        tag = f"{spec['name']}_ep{ep}_lam{lam:g}"
        save_run(Path(out_root) / "joint_sweep" / tag, te, concepts, P, yp, m,
                 title=f"ClinicalBERT joint CBM | {tag} | acc {m['joint_acc']:.3f}")
        print(f"[joint/{tag}] concept {m['joint_concept_acc']:.3f} acc {m['joint_acc']:.3f} ({m['seconds']}s)",
              flush=True)
        rows.append(m)
        del net
        torch.cuda.empty_cache()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--plan", default="all", choices=["all", "ablate"],
                    help="all: the original suite; ablate: setting variants for --seeds + joint-CBM sweep")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    seeds = [0] if a.smoke else [int(s) for s in a.seeds.split(",")]
    n, epochs = (400, 1) if a.smoke else (a.n, a.epochs)
    print(torch.cuda.get_device_name(0), flush=True)
    tok = AutoTokenizer.from_pretrained(ENCODER)
    if a.plan == "ablate":
        out = Path(a.out) / ("smoke_gpu_ablate" if a.smoke else "bert_seeds")
        todo = [v for s in seeds for v in variants(s)]
        rows = [run_dataset(s, tok, out, n, epochs) for s in (todo[:1] if a.smoke else todo)]
        write_summary(rows, out / "summary.csv")
        settings = [(1, 1.0)] if a.smoke else [(8, 1.0), (8, 5.0)]
        core = [dict(suite="core", name=f"{md}_s{s}", mode=md, seed=s, kw={})
                for s in ([0] if a.smoke else (0, 1, 2)) for md in ("template", "semi_structured", "hard")]
        jrows = [r for c in (core[:1] if a.smoke else core) for r in run_joint_sweep(c, tok, out, n, settings)]
        write_summary(jrows, out / "joint_sweep_summary.csv")
        lf = [run_lfcbm(dict(suite="lfcbm", name=f"{md}_s{s}", mode=md, seed=s, kw={}), out, n)
              for s in ([] if a.smoke else (1, 2)) for md in ("template", "semi_structured", "hard")]
        if lf:
            write_summary(lf, out / "lfcbm_summary.csv")
        (out / "all_metrics.json").write_text(json.dumps(rows + jrows + lf, default=float))
        print("all done", flush=True)
        return
    out = Path(a.out) / ("smoke_gpu" if a.smoke else "bert")
    todo = [dict(suite="core", name=f"{md}_s{s}", mode=md, seed=s, kw={})
            for s in seeds for md in ("template", "semi_structured", "hard")]
    todo += variants(0)
    if a.smoke:
        todo = todo[:1]
    rows = [run_dataset(s, tok, out, n, epochs) for s in todo]
    write_summary(rows, out / "summary.csv")
    lf = [run_lfcbm(dict(suite="lfcbm", name=f"{md}_s0", mode=md, seed=0, kw={}), out, n)
          for md in (("template",) if a.smoke else ("template", "semi_structured", "hard"))]
    write_summary(lf, out / "lfcbm_summary.csv")
    (out / "all_metrics.json").write_text(json.dumps(rows + lf, default=float))
    print("all done", flush=True)


if __name__ == "__main__":
    main()
