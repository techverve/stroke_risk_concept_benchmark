# Stroke-risk notes: a concept benchmark dataset

Synthetic clinical notes for patients with atrial fibrillation, built to test concept bottleneck models (CBMs).
Each row has a note (input), 8 risk-factor concepts (0/1), and an anticoagulation class (0 none, 1 consider, 2 recommend).
Labels come from the clinical CHA2DS2-VA rule (2024 ESC guidelines), so the ground truth is exact and the dataset can be any size.

## Setup

Requires Python 3.9+ with `numpy` and `pandas` (`scikit-learn` only for the example baselines).

```bash
pip install numpy pandas scikit-learn
unzip stroke_risk_benchmark.zip && cd stroke_risk_benchmark
python3 tests/test_stroke_risk.py      # 10 sanity checks, should print "ok" 10 times
```

## Usage

Generate the default CSVs (5,000 patients, one file per note mode):

```bash
python3 generate_csv.py
```

Or from Python:

```python
from stroke_risk import DatasetGenerator, StrokeRiskConfig

cfg = StrokeRiskConfig.from_preset(
    "balanced",                            # or "af_clinic" (realistic, ~78% class 2)
    n_patients=5000,
    template_complexity="semi_structured", # "template" (easy) | "semi_structured" (medium) | "hard"
    seed=0,
)
splits = DatasetGenerator(cfg).generate_splits()   # {"train", "val", "test"} DataFrames, 60/20/20
train = splits["train"]
X, C, y = train.note, train.filter(like="c_"), train.y
```

**Note modes**

| Mode | What changes |
|---|---|
| `template` | fixed wording, every absent condition denied, no distractors |
| `semi_structured` | abbreviations (HTN, T2DM), drug-only mentions, distractors, family-history traps |
| `hard` | adds lab/ECG values to read against cut-offs, birth year instead of age, sex by pronoun |

**Other settings** (pass to `from_preset` or `StrokeRiskConfig`)

| Setting | Values | Effect |
|---|---|---|
| `omit_positive_prob` | 0 to 1 | share of present conditions left out of the note (`obs_*` = 0) |
| `correlation` | 0, 1, 2 | how strongly conditions co-occur |
| `label_noise` | 0 to 1 | share of class labels flipped |
| `concept_preset` | `"ground_truth"` / `"subtypes"` | 8 concepts or 13 subtypes |
| `label_rule` | `"cha2ds2_va"` / `"cha2ds2_vasc"` | female sex worth 0 or +1 point |
| `data_type` | `"text"` / `"tabular"` | with or without notes |

**Main columns:** `note`, `c_*` (concept labels), `obs_*` (fact is in the note), `score`, `y_clean`, `y`, `mentions`.

## Files

| File | Contents |
|---|---|
| `stroke_risk/config.py` | rule, prevalences, settings |
| `stroke_risk/generator.py` | patient sampling, labels, splits |
| `stroke_risk/text.py` | note templates and phrase lists |
| `phrase_sources.csv` | source and verdict for every phrase |
| `generate_csv.py` | makes the 3 CSVs |
| `tests/`, `examples/` | sanity checks, quick baselines |

## Progress

- [x] Generator: CHA2DS2-VA rule, 8 concepts, 3 classes, any N
- [x] 3 note modes (template, semi-structured, hard)
- [x] Settings: missing facts, correlation, label noise, subtypes, female rule, cohort presets
- [x] 10 sanity tests passing
- [x] CSVs generated (5,000 patients per mode)
- [x] Quick TF-IDF baselines and comparison with the Robots text benchmark
- [x] Every phrase checked against public sources (`phrase_sources.csv`); 6 fixed

## Template validation

The note templates were written by hand (with Claude) from standard clinical shorthand. They were not copied from patient records. Each of the 83 phrases, lab ranges and sentence frames was then checked against public sources: CHA2DS2-VASc concept definitions, FDA drug labels (DailyMed), the ADA HbA1c cut-off, ACC/AHA blood pressure and ankle-brachial index cut-offs, the universal heart failure and MI definitions, the AHA/ASA TIA definition, standard abbreviation lists, and NegEx/ConText for negation and family history. 77 were confirmed and 6 were fixed (1 wrong BP range, 5 ambiguous phrases). Real transcribed notes (MTSamples) were spot-checked and use the same wording, for example "history of hypertension" and "status post ... myocardial infarction". Every source and verdict is in `phrase_sources.csv`. No clinician has reviewed the notes yet.

## Next steps

- [ ] Adapter to the concept-benchmark repo (`ConceptDataset`) and a first run of its pipeline
- [ ] Core experiments: CBM vs black-box, interventions, easy vs medium vs hard notes
- [ ] Dataset-specific experiments: missing facts, the female trap, correlation vs leakage
- [ ] Granularity (8 vs 13 concepts), label noise, model families incl. LF-CBM / LLM
- [ ] Later: real AF version from MIMIC-IV (needs PhysioNet credentialing)
- [ ] Optional LLM rewrite of notes with automatic fact checks
- [ ] Write the dataset section of the paper
