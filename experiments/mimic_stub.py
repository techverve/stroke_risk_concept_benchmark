"""Stub: real-AF version of the benchmark from MIMIC-IV (needs PhysioNet credentialing + DUA).

Not runnable until access is granted. Intended pipeline:
  1. Cohort: adult admissions with an AF ICD code (ICD-9 427.31, ICD-10 I48.*) from mimiciv_hosp.diagnoses_icd.
  2. Concepts per admission (same 8 as the synthetic data):
       chf I50* / 428*; hypertension I10-I16 / 401-405; diabetes E08-E13 / 250*;
       stroke_tia I63*, G45*, I74*, Z86.73 / 433-435, 444*, V12.54; vascular I21-I25.2, I70.2*, I73.9 / 410-412, 440.2*, 443.9;
       age bands from anchor_age + (admit year - anchor_year); female from patients.gender.
  3. Notes: MIMIC-IV-Note discharge summaries (mimiciv_note.discharge), joined on hadm_id.
     Strip the "Discharge Diagnosis" section so concepts cannot be copied from the coded list.
  4. Labels: CHA2DS2-VA from the coded concepts (same thresholds); optionally compare with actual
     anticoagulant prescriptions (mimiciv_hosp.prescriptions) as a real-world label.
  5. Output: the same columns as DatasetGenerator.generate() (c_*, score, y_clean, y, note) so every
     experiment script runs unchanged.
"""

from pathlib import Path


def load_mimic_af(mimic_root: Path, note_root: Path):
    raise NotImplementedError("MIMIC-IV access (PhysioNet credentialed) is required; see module docstring.")
