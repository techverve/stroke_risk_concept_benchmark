"""Synthetic atrial-fibrillation patients with CHA2DS2-VA(Sc) concepts.

Usage
-----
    from stroke_risk import DatasetGenerator, StrokeRiskConfig
    gen = DatasetGenerator(StrokeRiskConfig(seed=1, n_patients=2000, correlation=1.0))
    df = gen.generate()                 # one DataFrame, every concept
    splits = gen.generate_splits()      # {"train": df, "val": df, "test": df}

Columns
-------
    patient_id, age, sex
    c_<concept>      ground-truth concept (0/1) for the active preset
    obs_<concept>    1 if the concept's value is recoverable from the note (text mode), else 0
    score            rule score computed from ground-truth rule concepts
    y_clean          label from the rule, before noise
    y                label after label noise (use this for training)
    note             clinical note (text mode only)
    mentions         list of (concept, surface form, polarity) actually written into the note
"""

from typing import Dict, List

import numpy as np
import pandas as pd

from .config import (
    AGE_EFFECT, BASE_PREVALENCE, CLASS_NAMES, LATENT_EFFECT, RULE_CONCEPTS,
    SUBTYPE_WEIGHTS, SUBTYPES, StrokeRiskConfig,
)


def _logit(p: float) -> float:
    return float(np.log(p / (1 - p)))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def score_to_class(score: np.ndarray) -> np.ndarray:
    """0 -> no anticoagulation, 1 -> consider, >=2 -> recommend."""
    return np.clip(np.asarray(score), 0, 2).astype(int)


class DatasetGenerator:
    def __init__(self, config: StrokeRiskConfig = None, **overrides):
        config = config or StrokeRiskConfig()
        for k, v in overrides.items():
            if not hasattr(config, k):
                raise AttributeError(f"StrokeRiskConfig has no field {k!r}")
            setattr(config, k, v)
        config.validate()
        self.cfg = config
        self.weights = config.rule_weights()

    # ------------------------------------------------------------------ concepts
    def concept_names(self) -> List[str]:
        """Concepts exposed to models under the active preset."""
        if self.cfg.concept_preset == "ground_truth":
            return list(RULE_CONCEPTS)
        names = []
        for c in RULE_CONCEPTS:
            names.extend(SUBTYPES.get(c, [c]))
        return names

    def _sample_rule_concepts(self, rng: np.random.Generator) -> pd.DataFrame:
        cfg, n = self.cfg, self.cfg.n_patients
        # Age: truncated normal
        age = rng.normal(cfg.age_mean, cfg.age_sd, size=n)
        age = np.clip(np.round(age), cfg.age_min, cfg.age_max).astype(int)
        age_z = (age - cfg.age_mean) / cfg.age_sd
        # Shared cardiometabolic factor induces co-occurrence among comorbidities
        latent = rng.normal(size=n)

        out = {"age": age}
        rho = cfg.correlation
        for c, p in BASE_PREVALENCE.items():
            base = _logit(p)
            if c != "female":
                base += np.log(cfg.prevalence_scale)
            # Scale the intercept so the marginal prevalence stays ~p as `correlation` changes
            # (logistic-normal approximation: E[sigmoid(a + sZ)] ~= sigmoid(a / sqrt(1 + pi s^2 / 8))).
            var = (rho * AGE_EFFECT[c]) ** 2 + (rho * LATENT_EFFECT[c]) ** 2
            eta = base * np.sqrt(1 + np.pi * var / 8) + rho * (AGE_EFFECT[c] * age_z + LATENT_EFFECT[c] * latent)
            out[c] = (rng.random(n) < _sigmoid(eta)).astype(int)

        df = pd.DataFrame(out)
        df["age_ge_75"] = (df["age"] >= 75).astype(int)
        df["age_65_74"] = ((df["age"] >= 65) & (df["age"] <= 74)).astype(int)
        df["sex"] = np.where(df["female"] == 1, "F", "M")
        return df

    def _sample_subtypes(self, df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
        """For each present parent, draw >=1 subtype (one primary, occasionally a second)."""
        for parent, subs in SUBTYPES.items():
            w = np.array(SUBTYPE_WEIGHTS[parent], dtype=float)
            w = w / w.sum()
            mat = np.zeros((len(df), len(subs)), dtype=int)
            present = df[parent].to_numpy() == 1
            idx = np.where(present)[0]
            primary = rng.choice(len(subs), size=len(idx), p=w)
            mat[idx, primary] = 1
            # 15% chance of a second subtype (e.g. stroke AND TIA history);
            # HFrEF and HFpEF are mutually exclusive, so chf gets exactly one.
            if parent != "chf":
                second = rng.random(len(idx)) < 0.15
                alt = rng.choice(len(subs), size=len(idx), p=w)
                mat[idx[second], alt[second]] = 1
            for j, s in enumerate(subs):
                df[s] = mat[:, j]
        return df

    # ------------------------------------------------------------------ labels
    def compute_score(self, df: pd.DataFrame) -> np.ndarray:
        return sum(self.weights[c] * df[c].to_numpy() for c in RULE_CONCEPTS)

    def _apply_label_noise(self, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        y = y.copy()
        if self.cfg.label_noise <= 0:
            return y
        flip = rng.random(len(y)) < self.cfg.label_noise
        k = len(CLASS_NAMES)
        shift = rng.integers(1, k, size=flip.sum())
        y[flip] = (y[flip] + shift) % k
        return y

    # ------------------------------------------------------------------ public API
    def generate(self) -> pd.DataFrame:
        rng = np.random.default_rng(self.cfg.seed)
        df = self._sample_rule_concepts(rng)
        df = self._sample_subtypes(df, rng)

        df["score"] = self.compute_score(df)
        df["y_clean"] = score_to_class(df["score"])
        df["y"] = self._apply_label_noise(df["y_clean"].to_numpy(), rng)

        names = self.concept_names()
        for c in names:
            df[f"c_{c}"] = df[c]
            df[f"obs_{c}"] = 1

        if self.cfg.data_type == "text":
            from .text import NoteRenderer
            renderer = NoteRenderer(self.cfg, rng)
            notes, mentions, observed = renderer.render_all(df)
            df["note"] = notes
            df["mentions"] = mentions
            for c in names:
                df[f"obs_{c}"] = [int(o.get(c, 1)) for o in observed]

        df.insert(0, "patient_id", [f"P{i:06d}" for i in range(len(df))])
        keep = (["patient_id", "age", "sex"]
                + [f"c_{c}" for c in names] + [f"obs_{c}" for c in names]
                + ["score", "y_clean", "y"]
                + (["note", "mentions"] if self.cfg.data_type == "text" else []))
        # Always keep rule-level concepts available for oracle evaluation
        extra = [f"rule_{c}" for c in RULE_CONCEPTS]
        for c in RULE_CONCEPTS:
            df[f"rule_{c}"] = df[c]
        return df[keep + [e for e in extra if e not in keep]].reset_index(drop=True)

    def generate_splits(self) -> Dict[str, pd.DataFrame]:
        """Stratified (by y) train/val/test split."""
        df = self.generate()
        rng = np.random.default_rng(self.cfg.seed + 1)
        f_tr, f_va, _ = self.cfg.split_fractions
        parts = {"train": [], "val": [], "test": []}
        for _, grp in df.groupby("y", sort=True):
            idx = rng.permutation(grp.index.to_numpy())
            n_tr = int(round(f_tr * len(idx)))
            n_va = int(round(f_va * len(idx)))
            parts["train"].append(idx[:n_tr])
            parts["val"].append(idx[n_tr:n_tr + n_va])
            parts["test"].append(idx[n_tr + n_va:])
        return {k: df.loc[np.sort(np.concatenate(v))].reset_index(drop=True) for k, v in parts.items()}

    def metadata(self) -> dict:
        return {
            "concepts": self.concept_names(),
            "rule_concepts": list(RULE_CONCEPTS),
            "weights": self.weights,
            "classes": list(CLASS_NAMES),
            "config": vars(self.cfg),
        }
