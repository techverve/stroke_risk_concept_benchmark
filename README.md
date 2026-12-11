# Stroke-risk notes: a concept benchmark dataset

Synthetic clinical notes for patients with atrial fibrillation, built to test concept bottleneck models (CBMs).
Each row has a note (input), 8 risk-factor concepts (0/1), and an anticoagulation class (0 none, 1 consider, 2 recommend).
Labels come from the clinical CHA2DS2-VA rule (2024 ESC guidelines), so the ground truth is exact and the dataset can be any size.

**Datasets:** the datasets used to run all the experiments are in [`data/`](data/): one CSV per note mode (`stroke_risk_template.csv`, `stroke_risk_semi_structured.csv`, `stroke_risk_hard.csv`; 5,000 patients each, seed 0) and the LLM-written notes (`stroke_risk_llm_written_semi_structured.csv`). The experiment scripts rebuild the same data from the generator for each seed (`make_splits` in `experiments/common.py`), so seeds 1 and 2 and the setting sweeps are generated rather than stored.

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

## Experiments

Code in `experiments/`, NRP job specs in `nrp/jobs.yaml`, outputs in `results/`, datasets in `data/`.

| Script | What | Hardware |
|---|---|---|
| `run_cpu.py` | TF-IDF CBMs (independent / sequential / hard) vs black-box; sweeps over note mode, missing facts, female rule, correlation, 8 vs 13 concepts, label noise, tabular oracle; 3 seeds | CPU |
| `run_gpu.py` | ClinicalBERT sequential / joint CBM vs black-box, interventions, sex-flip counterfactuals; LF-CBM-style model (sentence-embedding concept scores, no concept labels) | 1 GPU, 11 GB |
| `run_llm.py` | Qwen2.5-7B-Instruct-AWQ (vLLM) zero-shot concept extraction + CHA2DS2-VA rule; LLM-written notes with automatic fact checks | 1 GPU, 11 GB |

Every run saves `metrics.json` (incl. intervention curves), `predictions.json` (per test patient) and `collage.png`.
Per-suite tables: `results/tfidf/<suite>/summary.csv`, `results/bert/summary.csv`, `results/llm/extract_summary.csv`.

**Test accuracy (3 classes, 5,000 patients, mean of 3 seeds where available)**

| Model | template | semi_structured | hard |
|---|---|---|---|
| TF-IDF sequential CBM | .997 | .933 | .898 |
| TF-IDF black-box | .992 | .821 | .782 |
| ClinicalBERT sequential CBM | 1.00 | .996 | .954 |
| ClinicalBERT black-box | 1.00 | .984 | .957 |
| ClinicalBERT joint CBM | .93 | .89 | .79 |
| LF-CBM-style (no concept labels) | .893 | .595 | .619 |
| Qwen2.5-7B zero-shot + rule | .999 | .948 | .920 |

Findings so far:
- CBMs beat the black-box with TF-IDF; with ClinicalBERT concepts are near perfect and both tie.
- Missing facts leak in `template` mode: every absent condition is negated, so an unmentioned condition must be present (accuracy stays .997 at 40% omitted). In `semi_structured`, CBM drops .933 -> .677 at 40%.
- Correlation vs leakage: with 20% omitted facts, accuracy rises with correlation (.756 / .784 / .816 at 0 / 1 / 2) because hidden conditions are inferred from co-occurring ones.
- Joint CBM is unstable across seeds (.64-.98); needs more epochs or a tuned concept-loss weight.
- LLM-written notes (`data/stroke_risk_llm_written_semi_structured.csv`, 3,000): 93% match all facts, but 56% mention anticoagulants or risk scores against the prompt; 40% pass both checks (`passed` column).

### Round 2 (3 seeds; `results/round2_summary/`)

- **Joint CBM is fixed by longer training**: 8 epochs, lambda 1 gives .989 / .986 / .957 (template / semi / hard), seed std <= .02 (4 epochs: .93 / .89 / .79). lambda 5 gives perfect concepts but ~.61 accuracy.
- **BERT setting variants** (seq. CBM / black box): 20% missing .845 / .854; correlation 2 .873 / .879; 20% label noise (clean labels) .902 / .975; 13 subtypes .995 / .987. Joint CBM recovers about twice as many hidden positives (.28 vs .13 at correlation 1, .46 vs .30 at correlation 2).
- **Upstream concept-benchmark text pipeline** (TextConceptDetector + logistic front end vs DistilBERT), soft concepts:

| Notes | CBM k=0 | CBM k=1 | CBM k=all | Expert (80%) k=1 | DistilBERT |
|---|---|---|---|---|---|
| template | .862 | .977 | .980 | .897 | 1.00 |
| semi_structured | .735 | .938 | .951 | .851 | .958 |
| hard | .662 | .891 | .918 | .798 | .979 |
| semi + 20% missing | .483 | .770 | .886 | .689 | .858 |

  With upstream's default binary concepts the k-flip policy selects no instances (`results/conceptbench/`). Upstream alignment needs binary labels, so it does not apply to our 3 classes.

## Next steps

- [x] Adapter to the concept-benchmark repo (`ConceptDataset`) and a first run of its pipeline (`experiments/run_conceptbench.py`)
- [x] Core experiments: CBM vs black-box, interventions, easy vs medium vs hard notes
- [x] Dataset-specific experiments: missing facts, the female trap, correlation vs leakage
- [x] Granularity (8 vs 13 concepts), label noise, model families incl. LF-CBM / LLM
- [ ] Later: real AF version from MIMIC-IV (needs PhysioNet credentialing; loader plan in `experiments/mimic_stub.py`)
- [x] Optional LLM rewrite of notes with automatic fact checks
- [x] Write the dataset section of the paper
