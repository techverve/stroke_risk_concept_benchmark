"""Render synthetic clinical notes from patient concept vectors.

Three complexity levels (StrokeRiskConfig.template_complexity):

    "template"         canonical phrases, fixed order, every absent condition explicitly negated,
                       no distractors. Only `omit_positive_prob` applies.
    "semi_structured"  synonyms and abbreviations (HTN, T2DM, CVA...), varied sentence frames,
                       shuffled order, negatives sometimes left implicit, conditions sometimes
                       conveyed only through a medication or finding, family-history and
                       irrelevant-condition distractors.
    "hard"             semi_structured plus: more implicit mentions (lab values, echo findings),
                       age sometimes given only as birth year, sex sometimes only via pronouns.

Observability (closed-world assumption): a condition that is never mentioned is read as absent.
So a concept is unrecoverable from the note (obs_<concept> = 0) only when it is PRESENT but was
omitted (`omit_positive_prob`). Omitted negatives are still recoverable under this assumption.

For LLM-written notes (the paper's third text level), `build_llm_prompt(row)` returns a prompt
that lists exactly the facts to include; run it with any LLM and keep `mentions` for auditing.
"""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .config import RULE_CONCEPTS, SUBTYPES, StrokeRiskConfig

VISIT_YEAR = 2026

# Positive mentions, keyed by the most specific concept (subtype if it has one).
# The first entry is the canonical phrase used by the "template" level.
POSITIVE: Dict[str, List[str]] = {
    "hypertension": ["hypertension", "HTN", "high blood pressure", "essential hypertension"],
    "diabetes": ["type 2 diabetes mellitus", "T2DM", "diabetes", "DM2", "non-insulin-dependent diabetes"],
    "prior_stroke": ["prior ischemic stroke", "history of CVA", "remote stroke", "old left MCA infarct"],
    "prior_tia": ["prior transient ischemic attack", "history of TIA", "TIA"],
    "prior_thromboembolism": ["prior systemic thromboembolism", "history of arterial embolism",
                              "embolic occlusion of the left femoral artery"],
    "prior_mi": ["prior myocardial infarction", "history of MI", "s/p NSTEMI", "old inferior MI"],
    "pad": ["peripheral artery disease", "PAD", "PAD with claudication"],
    "aortic_plaque": ["complex aortic plaque", "aortic atheroma noted on TEE"],
    "hfref": ["heart failure with reduced ejection fraction", "HFrEF", "systolic heart failure"],
    "hfpef": ["heart failure with preserved ejection fraction", "HFpEF", "diastolic heart failure"],
}

# Indirect evidence: a medication or finding that implies the condition.
IMPLICIT: Dict[str, List[str]] = {
    "hypertension": ["takes amlodipine 10 mg daily for blood pressure", "on chlorthalidone and amlodipine for BP control"],
    "diabetes": ["on metformin 1000 mg twice daily", "on insulin glargine nightly"],
    "prior_stroke": ["residual right-sided weakness from a prior cerebral infarct"],
    "prior_tia": ["had transient aphasia last year attributed to cerebral ischemia, MRI without infarction"],
    "prior_mi": ["old Q waves in II, III and aVF consistent with prior infarct"],
    "pad": ["s/p left femoral-popliteal bypass"],
    "hfref": ["on sacubitril/valsartan and carvedilol for reduced EF"],
    "hfpef": ["LVEF 60% with elevated NT-proBNP and congestion requiring furosemide"],
}
# Numeric findings used at the "hard" level are generated with random values (see _finding):
# a model must read the number against a clinical threshold, not just spot a keyword.
FINDING_CONCEPTS = ("hypertension", "diabetes", "hfref", "pad")          # positives
NEGATIVE_FINDING_CONCEPTS = ("hypertension", "diabetes")                 # normal values as negatives

NEGATIVE: Dict[str, List[str]] = {
    "hypertension": ["no hypertension", "denies HTN", "normotensive off medication"],
    "diabetes": ["no diabetes", "not diabetic", "denies DM"],
    "stroke_tia": ["no prior stroke or TIA", "no history of CVA/TIA", "denies prior stroke"],
    "vascular": ["no known vascular disease", "no history of MI or PAD", "no CAD/PAD"],
    "chf": ["no heart failure", "no history of CHF", "no history of heart failure"],
}

FAMILY: List[Tuple[str, str]] = [
    ("stroke_tia", "mother had a stroke at 70"),
    ("diabetes", "father has type 2 diabetes"),
    ("vascular", "brother had an MI at 55"),
    ("hypertension", "both parents with hypertension"),
    ("chf", "father died of heart failure"),
]

DISTRACTORS: List[str] = [
    "GERD", "osteoarthritis of the knee", "hypothyroidism on levothyroxine", "BPH",
    "mild COPD", "hyperlipidemia on atorvastatin", "CKD stage 3a", "obstructive sleep apnea",
    "depression", "gout", "seasonal allergies", "remote appendectomy",
]

OPENERS: List[str] = [
    "Seen in clinic for newly diagnosed atrial fibrillation.",
    "Referred for management of paroxysmal atrial fibrillation.",
    "Follow-up visit for persistent atrial fibrillation.",
    "Presents after AF was detected on a smartwatch ECG.",
]

PARENTS = {sub: parent for parent, subs in SUBTYPES.items() for sub in subs}
COMORBIDITIES = ["chf", "hypertension", "diabetes", "stroke_tia", "vascular"]


class NoteRenderer:
    def __init__(self, cfg: StrokeRiskConfig, rng: np.random.Generator):
        self.cfg = cfg
        self.rng = rng
        self.level = cfg.template_complexity

    def _pick(self, options):
        return options[int(self.rng.integers(len(options)))]

    # ------------------------------------------------------------------ pieces
    def _demographics(self, age: int, female: int) -> Tuple[str, str]:
        """Returns (text, surface form used for age: the age itself or a birth year)."""
        if self.level == "template":
            return f"Patient is a {age}-year-old {'female' if female else 'male'}.", str(age)
        noun = self._pick(["woman", "female", "F"] if female else ["man", "male", "M"])
        if self.level == "hard" and self.rng.random() < 0.3:
            born = str(VISIT_YEAR - age)
            if self.rng.random() < 0.5:  # sex only via pronoun
                return f"{'She' if female else 'He'} was born in {born}.", born
            return f"Patient born {born}, {noun}.", born
        frame = self._pick(["{a}-year-old {n}.", "{a} y/o {n}.", "{a}yo {n}."])
        return frame.format(a=age, n=noun), str(age)

    def _positive_phrase(self, concept: str) -> Tuple[str, str]:
        """Returns (phrase, polarity) where polarity is 'pos' (explicit) or 'implicit'."""
        if self.level == "template":
            return POSITIVE[concept][0], "pos"
        p_imp = self.cfg.implicit_prob if self.level == "semi_structured" else max(self.cfg.implicit_prob, 0.5)
        pool = list(IMPLICIT.get(concept, []))
        if self.level == "hard" and concept in FINDING_CONCEPTS:
            pool += [self._finding(concept, positive=True)] * 2
        if pool and self.rng.random() < p_imp:
            return self._pick(pool), "implicit"
        return self._pick(POSITIVE[concept]), "pos"

    def _finding(self, concept: str, positive: bool) -> str:
        u = lambda a, b, d=0: round(float(self.rng.uniform(a, b)), d) if d else int(self.rng.uniform(a, b))
        if concept == "hypertension":
            sbp, dbp = (u(145, 181), u(92, 106)) if positive else (u(100, 120), u(60, 80))
            tail = ", on two antihypertensives" if positive else ", no antihypertensives"
            return f"BP {sbp}/{dbp} today and at last visit{tail}"
        if concept == "diabetes":
            return f"HbA1c {u(6.6, 10.5, 1)}%" + (" on oral agents" if positive else "")
        if concept == "hfref":
            return f"echo: LVEF {u(20, 41)}%"
        if concept == "pad":
            return f"ankle-brachial index {u(0.40, 0.86, 2)} on the right"
        raise KeyError(concept)

    def _normal_finding(self, concept: str) -> str:
        if concept == "diabetes":
            return f"HbA1c {round(float(self.rng.uniform(4.8, 6.3)), 1)}%"
        return self._finding(concept, positive=False)

    # ------------------------------------------------------------------ one note
    def render(self, row: pd.Series):
        cfg = self.cfg
        mentions = []
        observed: Dict[str, int] = {}
        positives, negatives = [], []

        for parent in COMORBIDITIES:
            present = int(row[parent]) == 1
            subs = SUBTYPES.get(parent, [parent])
            if present:
                omitted = self.rng.random() < cfg.omit_positive_prob
                observed[parent] = 0 if omitted else 1
                for s in subs:
                    observed[s] = 0 if (omitted and int(row[s]) == 1) else 1
                if omitted:
                    continue
                for s in subs:
                    if int(row[s]) == 1:
                        phrase, pol = self._positive_phrase(s)
                        positives.append(phrase)
                        mentions.append((s, phrase, pol))
            else:
                observed[parent] = 1
                for s in subs:
                    observed[s] = 1
                if self.level == "template":
                    phrase = NEGATIVE[parent][0][0].upper() + NEGATIVE[parent][0][1:]
                elif self.rng.random() >= cfg.omit_negative_prob:
                    if (self.level == "hard" and parent in NEGATIVE_FINDING_CONCEPTS
                            and self.rng.random() < 0.5):
                        phrase = self._normal_finding(parent)
                    else:
                        phrase = self._pick(NEGATIVE[parent])
                else:
                    continue
                negatives.append(phrase)
                mentions.append((parent, phrase, "neg"))

        for c in ("age_ge_75", "age_65_74", "female"):
            observed[c] = 1

        demo, age_surface = self._demographics(int(row["age"]), int(row["female"]))
        mentions.append(("age", age_surface, "pos"))

        if self.level == "template":
            lines = [demo, OPENERS[0]]
            lines.append("Past medical history: " + (", ".join(positives) if positives else "none") + ".")
            if negatives:
                lines.append(" ".join(n + "." for n in negatives))
            return " ".join(lines), mentions, observed

        # semi_structured / hard
        self.rng.shuffle(positives)
        self.rng.shuffle(negatives)
        pool = [d for d in DISTRACTORS if not (d == "BPH" and int(row["female"]) == 1)]
        k = min(cfg.n_distractors, len(pool))
        distractors = list(self.rng.choice(pool, size=k, replace=False)) if k else []
        hx_items = positives + distractors
        self.rng.shuffle(hx_items)

        sections = []
        hx_frame = self._pick(["PMH: {}.", "Past medical history notable for {}.", "History includes {}."])
        sections.append(hx_frame.format("; ".join(hx_items) if hx_items else "no significant history"))
        if negatives:
            sections.append(self._pick(["Pertinent negatives: {}.", "ROS/Hx: {}.", "Negatives: {}."]).format(", ".join(negatives)))
        if self.rng.random() < cfg.family_history_prob:
            fam_concept, fam = FAMILY[int(self.rng.integers(len(FAMILY)))]
            sections.append(f"Family history: {fam}.")
            mentions.append((fam_concept, fam, "family"))
        if self.level == "hard":
            self.rng.shuffle(sections)

        text = " ".join([demo, self._pick(OPENERS)] + sections)
        return text, mentions, observed

    def render_all(self, df: pd.DataFrame):
        notes, mentions, observed = [], [], []
        for _, row in df.iterrows():
            t, m, o = self.render(row)
            notes.append(t)
            mentions.append(m)
            observed.append(o)
        return notes, mentions, observed


def build_llm_prompt(row: pd.Series) -> str:
    """Prompt for an LLM to write a realistic note containing exactly these facts.

    `row` is one row of DatasetGenerator.generate(). Uses subtype columns (c_<subtype>) when the
    "subtypes" preset is active, otherwise the rule-level columns (rule_<concept>).
    """
    generic = {"stroke_tia": "prior stroke or TIA", "vascular": "vascular disease (MI, PAD or aortic plaque)",
               "chf": "heart failure", "hypertension": "hypertension", "diabetes": "diabetes"}
    present, absent = [], []
    for parent in COMORBIDITIES:
        if int(row[f"rule_{parent}"]) == 0:
            absent.append(generic[parent])
            continue
        subs = [s for s in SUBTYPES.get(parent, []) if int(row.get(f"c_{s}", 0)) == 1]
        if subs:
            present.extend(POSITIVE[s][0] for s in subs)
        else:
            present.append(generic[parent])
    sex = "female" if row.get("sex") == "F" else "male"
    return (
        "Write a brief, realistic outpatient cardiology note (4-8 sentences) for a patient with "
        f"atrial fibrillation. Patient: {int(row['age'])}-year-old {sex}.\n"
        f"Conditions the patient HAS (mention each, in any wording): {', '.join(present) or 'none'}.\n"
        f"Conditions the patient does NOT have (you may omit or negate them, but never imply them): "
        f"{', '.join(absent) or 'none'}.\n"
        "Do not mention any other cardiovascular risk factor, stroke risk score, or anticoagulation decision."
    )
