# MediFusion-X: MIMIC-IV Dataset Inspection Report

- **Authorized Dataset Path:** `C:\Users\Sameer\OneDrive\Desktop\final\mimic-iv-clinical-database-demo-2.2`
- **Total Discovered Tables:** 32

## 1. Outcome & Cohort Feasibility Summary

- **Unique Patients (`subject_id`):** 100
- **Total Hospital Admissions (`hadm_id`):** 275
- **Total ICU Stays (`stay_id`):** 140
- **Hospital Mortality (`hospital_expire_flag`):** {'0': 260, '1': 15}
- **Admission Length of Stay (days):** Median = 4.85, Mean = 6.88, P75 = 8.77
- **Prolonged LOS (>= 7 days):** 92 admissions vs 183 (< 7 days)

## 2. Medication Fields Verification (`hosp.prescriptions`)

- **Total Prescription Rows:** 18087
- **Unique Drug Names:** 631
- **`dose_val_rx` non-null:** 18078
- **`dose_unit_rx` non-null:** 18078
- **`route` non-null:** 18081
- **`starttime` / `stoptime` non-null:** 18087 / 18073

## 3. Discovered Tables & Dimensions

| Table | Module | Format | Rows | Columns | Duplicate Rows |
|---|---|---|---:|---:|---:|
| `root.demo_subject_id` | root | csv | 100 | 1 | 0 |
| `hosp.admissions` | hosp | csv.gz | 275 | 16 | 0 |
| `hosp.d_hcpcs` | hosp | csv.gz | 89200 | 4 | 0 |
| `hosp.d_icd_diagnoses` | hosp | csv.gz | 109775 | 3 | 0 |
| `hosp.d_icd_procedures` | hosp | csv.gz | 85257 | 3 | 0 |
| `hosp.d_labitems` | hosp | csv.gz | 1622 | 4 | 0 |
| `hosp.diagnoses_icd` | hosp | csv.gz | 4506 | 5 | 0 |
| `hosp.drgcodes` | hosp | csv.gz | 454 | 7 | 0 |
| `hosp.emar` | hosp | csv.gz | 35835 | 12 | 0 |
| `hosp.emar_detail` | hosp | csv.gz | 72018 | 33 | 0 |
| `hosp.hcpcsevents` | hosp | csv.gz | 61 | 6 | 0 |
| `hosp.labevents` | hosp | csv.gz | 107727 | 16 | 0 |
| `hosp.microbiologyevents` | hosp | csv.gz | 2899 | 25 | 0 |
| `hosp.omr` | hosp | csv.gz | 2964 | 5 | 0 |
| `hosp.patients` | hosp | csv.gz | 100 | 6 | 0 |
| `hosp.pharmacy` | hosp | csv.gz | 15306 | 27 | 0 |
| `hosp.poe` | hosp | csv.gz | 45154 | 12 | 0 |
| `hosp.poe_detail` | hosp | csv.gz | 3795 | 5 | 0 |
| `hosp.prescriptions` | hosp | csv.gz | 18087 | 21 | 0 |
| `hosp.procedures_icd` | hosp | csv.gz | 722 | 6 | 0 |
| `hosp.provider` | hosp | csv.gz | 40508 | 1 | 0 |
| `hosp.services` | hosp | csv.gz | 319 | 5 | 0 |
| `hosp.transfers` | hosp | csv.gz | 1190 | 7 | 0 |
| `icu.caregiver` | icu | csv.gz | 15468 | 1 | 0 |
| `icu.chartevents` | icu | csv.gz | 668862 | 11 | 0 |
| `icu.d_items` | icu | csv.gz | 4014 | 9 | 0 |
| `icu.datetimeevents` | icu | csv.gz | 15280 | 10 | 0 |
| `icu.icustays` | icu | csv.gz | 140 | 8 | 0 |
| `icu.ingredientevents` | icu | csv.gz | 25728 | 17 | 0 |
| `icu.inputevents` | icu | csv.gz | 20404 | 26 | 0 |
| `icu.outputevents` | icu | csv.gz | 9362 | 9 | 0 |
| `icu.procedureevents` | icu | csv.gz | 1468 | 22 | 0 |