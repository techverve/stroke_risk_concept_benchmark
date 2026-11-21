"""Configuration for the stroke-risk (CHA2DS2-VA / CHA2DS2-VASc) concept benchmark.

Clinical rule (2024 ESC AF guidelines use CHA2DS2-VA, i.e. CHA2DS2-VASc without the sex point):

    C   congestive heart failure                       1
    H   hypertension                                   1
    A2  age >= 75                                      2
    D   diabetes mellitus                              1
    S2  prior stroke / TIA / thromboembolism           2
    V   vascular disease (prior MI, PAD, aortic plaque) 1
    A   age 65-74                                      1
    Sc  female sex  (CHA2DS2-VASc only)                1

Label = recommended action from the score, with thresholds 0 / 1 / >=2:
    0 -> no anticoagulation, 1 -> consider, >=2 -> recommend.

    "cha2ds2_va"   (default) follows the 2024 ESC rule; `female` is then a concept that
                   appears in the data but is irrelevant to the label (a concept-relevance knob).
    "cha2ds2_vasc" scores female sex as +1 and applies the same thresholds to the raw score.
                   This is a benchmark variant that makes `female` relevant; it is NOT the
                   clinical sex-specific threshold scheme (men 0/1/>=2, women 1/2/>=3), which
                   would give labels identical to CHA2DS2-VA.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Concepts at the level of the clinical rule ("ground_truth" preset)
# ---------------------------------------------------------------------------
RULE_CONCEPTS: List[str] = [
    "chf",            # C
    "hypertension",   # H
    "age_ge_75",      # A2
    "diabetes",       # D
    "stroke_tia",     # S2
    "vascular",       # V
    "age_65_74",      # A
    "female",         # Sc (only scored under CHA2DS2-VASc)
]

# Points per concept for each label rule
LABEL_RULES: Dict[str, Dict[str, int]] = {
    "cha2ds2_va": {
        "chf": 1, "hypertension": 1, "age_ge_75": 2, "diabetes": 1,
        "stroke_tia": 2, "vascular": 1, "age_65_74": 1, "female": 0,
    },
    "cha2ds2_vasc": {
        "chf": 1, "hypertension": 1, "age_ge_75": 2, "diabetes": 1,
        "stroke_tia": 2, "vascular": 1, "age_65_74": 1, "female": 1,
    },
}

CLASS_NAMES: List[str] = ["no_anticoagulation", "consider_anticoagulation", "recommend_anticoagulation"]

# Fine-grained subtypes ("subtypes" preset). A parent concept is 1 iff any subtype is 1.
SUBTYPES: Dict[str, List[str]] = {
    "stroke_tia": ["prior_stroke", "prior_tia", "prior_thromboembolism"],
    "vascular": ["prior_mi", "pad", "aortic_plaque"],
    "chf": ["hfref", "hfpef"],
}
# Relative frequency of each subtype given the parent is present
SUBTYPE_WEIGHTS: Dict[str, List[float]] = {
    "stroke_tia": [0.55, 0.35, 0.10],
    "vascular": [0.55, 0.30, 0.15],
    "chf": [0.5, 0.5],
}

# Approximate marginal prevalences in an AF-like cohort (illustrative, not calibrated).
BASE_PREVALENCE: Dict[str, float] = {
    "chf": 0.30,
    "hypertension": 0.70,
    "diabetes": 0.25,
    "stroke_tia": 0.15,
    "vascular": 0.20,
    "female": 0.45,
}

# How strongly each comorbidity rises with age and with the shared cardiometabolic factor
# (log-odds per SD); multiplied by the `correlation` knob.
AGE_EFFECT: Dict[str, float] = {
    "chf": 0.6, "hypertension": 0.5, "diabetes": 0.2, "stroke_tia": 0.5, "vascular": 0.5, "female": 0.3,
}
LATENT_EFFECT: Dict[str, float] = {
    "chf": 1.0, "hypertension": 1.0, "diabetes": 1.0, "stroke_tia": 0.6, "vascular": 1.0, "female": 0.0,
}


COHORT_PRESETS: Dict[str, dict] = {
    "af_clinic": dict(age_mean=72.0, age_sd=10.0, prevalence_scale=1.0),
    "balanced": dict(age_mean=55.0, age_sd=12.0, prevalence_scale=0.5),
}


@dataclass
class StrokeRiskConfig:
    """Generator knobs.

    seed:                 RNG seed.
    n_patients:           number of patients.
    data_type:            "tabular" (concepts + raw age/sex only) or "text" (adds a clinical note).
    label_rule:           "cha2ds2_va" (default, 2024 ESC) or "cha2ds2_vasc".
    concept_preset:       "ground_truth" (8 rule-level concepts) or "subtypes"
                          (stroke_tia / vascular / chf replaced by their subtypes).
    correlation:          0 = comorbidities independent of each other and of age;
                          1 = realistic co-occurrence via age and a shared latent factor;
                          >1 exaggerates it.
    age_mean, age_sd:     age distribution (truncated to [age_min, age_max]).
    prevalence_scale:     multiply comorbidity odds (shifts class balance toward 'recommend').
    label_noise:          probability of replacing the label with a uniformly random other class.
    template_complexity:  "template" | "semi_structured" | "hard" (text only; see text.py).
    omit_positive_prob:   P(a present condition is not documented in the note) -> unrecoverable concept.
    omit_negative_prob:   P(an absent condition is not explicitly negated) -> absence is implicit.
    implicit_prob:        P(a documented condition is mentioned only via a medication / finding).
    family_history_prob:  P(adding a family-history distractor, e.g. "mother had a stroke").
    n_distractors:        number of irrelevant conditions / facts per note.
    """

    seed: int = 2026
    n_patients: int = 5000
    data_type: str = "text"
    label_rule: str = "cha2ds2_va"
    concept_preset: str = "ground_truth"
    correlation: float = 1.0
    age_mean: float = 72.0
    age_sd: float = 10.0
    age_min: int = 40
    age_max: int = 95
    prevalence_scale: float = 1.0
    label_noise: float = 0.0
    template_complexity: str = "semi_structured"
    omit_positive_prob: float = 0.0
    omit_negative_prob: float = 0.5
    implicit_prob: float = 0.2
    family_history_prob: float = 0.2
    n_distractors: int = 2
    split_fractions: tuple = (0.6, 0.2, 0.2)
    custom_weights: Optional[Dict[str, int]] = field(default=None)

    @classmethod
    def from_preset(cls, name: str, **overrides) -> "StrokeRiskConfig":
        """Named cohorts. 'af_clinic' is realistic but ~78% 'recommend'; 'balanced' gives ~30/33/38%."""
        if name not in COHORT_PRESETS:
            raise ValueError(f"unknown preset {name!r}; choose from {list(COHORT_PRESETS)}")
        params = {**COHORT_PRESETS[name], **overrides}
        return cls(**params)

    def rule_weights(self) -> Dict[str, int]:
        if self.custom_weights is not None:
            return dict(self.custom_weights)
        if self.label_rule not in LABEL_RULES:
            raise ValueError(f"unknown label_rule {self.label_rule!r}; choose from {list(LABEL_RULES)}")
        return dict(LABEL_RULES[self.label_rule])

    def validate(self) -> None:
        assert self.data_type in ("tabular", "text"), self.data_type
        assert self.concept_preset in ("ground_truth", "subtypes"), self.concept_preset
        assert self.template_complexity in ("template", "semi_structured", "hard"), self.template_complexity
        assert 0 <= self.label_noise < 1
        assert abs(sum(self.split_fractions) - 1.0) < 1e-9
        for p in (self.omit_positive_prob, self.omit_negative_prob, self.implicit_prob, self.family_history_prob):
            assert 0 <= p <= 1
        self.rule_weights()
