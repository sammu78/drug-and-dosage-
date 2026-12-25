# MediFusion-X: Data Preprocessing & Exploratory Data Analysis Report

## 1. Cohort Summary (Leakage-Free Early Admission Window)
- **Unique Patients:** 100
- **Total Valid Admissions:** 275
- **Prolonged LOS (>= 7 days):** 92 (33.5%)
- **ICU Admissions:** 128 (46.5%)
- **In-Hospital Mortality:** 15 (5.5%)

## 2. Temporal Leakage Prevention
- Only laboratory measurements recorded within **[-6 hours, +24 hours]** relative to `admittime` are aggregated as baseline predictive features.
- Discharge diagnoses, total prescription counts, and post-24h events are **excluded** from outcome predictors.
- Patient identifiers (`subject_id`, `hadm_id`) are retained strictly internally for patient-disjoint `GroupShuffleSplit` and stripped from frontend APIs.

## 3. Deduplication Audit
```json
{
  "patients_duplicates": 0,
  "admissions_duplicates": 0,
  "diagnoses_duplicates": 0,
  "labevents_duplicates": 189,
  "prescriptions_duplicates": 824,
  "icustays_duplicates": 0
}
```

## 4. Generated EDA Visualizations
- `eda_demographics_outcomes.png`
- `eda_los_distribution.png`
- `eda_top_diagnoses.png`
- `eda_top_medications.png`
- `eda_missing_values.png`