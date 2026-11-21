"""Sanity tests for the stroke-risk generator. Run: python3 -m pytest -q tests/ (or python3 tests/test_stroke_risk.py)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stroke_risk import RULE_CONCEPTS, SUBTYPES, DatasetGenerator, StrokeRiskConfig  # noqa: E402
from stroke_risk.text import POSITIVE  # noqa: E402

VA = dict(chf=1, hypertension=1, age_ge_75=2, diabetes=1, stroke_tia=2, vascular=1, age_65_74=1, female=0)


def gen(**kw):
    base = dict(seed=11, n_patients=3000)
    base.update(kw)
    return DatasetGenerator(StrokeRiskConfig(**base)).generate()


def test_rule_va():
    df = gen(data_type="tabular")
    manual = sum(w * df[f"rule_{c}"] for c, w in VA.items())
    assert (manual == df.score).all()
    assert (df.y_clean == np.clip(df.score, 0, 2)).all()
    assert (df.y == df.y_clean).all()  # no noise by default


def test_rule_vasc_counts_female():
    df = gen(data_type="tabular", label_rule="cha2ds2_vasc")
    manual = sum(w * df[f"rule_{c}"] for c, w in VA.items()) + df.rule_female
    assert (manual == df.score).all()


def test_age_concepts_exclusive():
    df = gen(data_type="tabular")
    assert not ((df.rule_age_ge_75 == 1) & (df.rule_age_65_74 == 1)).any()
    assert ((df.age >= 75) == (df.rule_age_ge_75 == 1)).all()


def test_subtypes_or_parent():
    df = gen(data_type="tabular", concept_preset="subtypes")
    for parent, subs in SUBTYPES.items():
        any_sub = df[[f"c_{s}" for s in subs]].max(axis=1)
        assert (any_sub == df[f"rule_{parent}"]).all(), parent
    assert ((df.c_hfref + df.c_hfpef) <= 1).all()


def test_determinism():
    a, b = gen(), gen()
    assert a.drop(columns=["mentions"]).equals(b.drop(columns=["mentions"]))


def test_label_noise_rate():
    df = gen(data_type="tabular", n_patients=20000, label_noise=0.2)
    rate = (df.y != df.y_clean).mean()
    assert 0.18 < rate < 0.22, rate


def test_mentions_consistent_with_concepts():
    for level in ("template", "semi_structured", "hard"):
        df = gen(template_complexity=level, concept_preset="subtypes")
        for _, r in df.iterrows():
            for concept, phrase, pol in r.mentions:
                assert phrase in r.note
                if pol in ("pos", "implicit") and concept in POSITIVE:
                    assert r[f"c_{concept}"] == 1, (level, concept, r.note)
                if pol == "neg":
                    assert r[f"rule_{concept}"] == 0, (level, concept, r.note)
            # every present, observable subtype is mentioned
            mentioned = {c for c, _, pol in r.mentions if pol in ("pos", "implicit")}
            for subs in SUBTYPES.values():
                for s in subs:
                    if r[f"c_{s}"] == 1 and r[f"obs_{s}"] == 1:
                        assert s in mentioned, (level, s, r.note)


def test_omission_controls_observability():
    df = gen(omit_positive_prob=0.3, n_patients=5000)
    for c in ("hypertension", "diabetes", "chf"):
        pos = df[f"c_{c}"] == 1
        frac = 1 - df.loc[pos, f"obs_{c}"].mean()
        assert 0.25 < frac < 0.35, (c, frac)
        assert (df.loc[~pos, f"obs_{c}"] == 1).all()


def test_template_negates_all_absent():
    df = gen(template_complexity="template")
    for _, r in df.head(300).iterrows():
        negs = {c for c, _, pol in r.mentions if pol == "neg"}
        absent = {c for c in ("chf", "hypertension", "diabetes", "stroke_tia", "vascular") if r[f"rule_{c}"] == 0}
        assert negs == absent


def test_stratified_splits():
    g = DatasetGenerator(StrokeRiskConfig(seed=5, n_patients=5000, data_type="tabular"))
    s = g.generate_splits()
    n = sum(len(v) for v in s.values())
    assert n == 5000
    ids = set()
    for v in s.values():
        assert not ids & set(v.patient_id)
        ids |= set(v.patient_id)
    full = np.bincount(g.generate().y, minlength=3) / 5000
    for v in s.values():
        assert np.allclose(np.bincount(v.y, minlength=3) / len(v), full, atol=0.02)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
