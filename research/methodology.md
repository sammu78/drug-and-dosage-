# MediFusion-X Research Methodology

## 1. Dataset Scope & Eligibility
- **Source**: MIMIC-IV Clinical Database Demo v2.2 (Beth Israel Deaconess Medical Center, PhysioNet ODC Open Database License).
- **Cohort Size**: 100 unique patients, 275 hospital admissions, 140 ICU stays, 107,727 laboratory events, and 18,087 prescription records.
- **No Synthetic Augmentation**: All statistics, distributions, and models are derived strictly from actual MIMIC-IV records without synthetic patients or fabricated dosages.

## 2. Leakage-Free Feature Engineering & Splitting
- **Target Outcomes**:
  1. `prolonged_los`: Binary classification of prolonged hospital stay (`los_days >= 7.0`, 92 positive vs 183 negative).
  2. `icu_admission`: Binary classification of ICU stay during hospitalization (128 positive vs 147 negative).
  3. `los_days`: Continuous hospital length-of-stay regression in days.
- **Predictor Window**: Only demographics (`anchor_age`, `gender_male`), admission context (`ed_visit_flag`, `is_emergency_admit`), and first-24h laboratory measurements (`[-6h, +24h]` from `admittime`) are used. Discharge diagnoses and total stay prescription counts are excluded from outcome predictors to eliminate temporal leakage.
- **Splitting**: `GroupShuffleSplit(test_size=0.25, random_state=42)` grouped by `subject_id` guarantees zero patient overlap between training and evaluation cohorts.

## 3. Historical Medication Analysis Methodology
- Uses `hosp.prescriptions` joined with `hosp.admissions`, `hosp.diagnoses_icd`, `hosp.d_icd_diagnoses`, and `icu.icustays`.
- Non-numeric dose expressions (e.g., sliding-scale ranges) are flagged in data quality reporting rather than coerced or invented.
- Associations between medication counts/routes and prolonged LOS or ICU stay reflect observed inpatient care complexity and must not be interpreted as causal effects or prescribing guidance.
