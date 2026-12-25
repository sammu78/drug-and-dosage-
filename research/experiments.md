# Experimental Results (Verified on MIMIC-IV Demo v2.2)

## 1. Cohort & Patient-Disjoint Split
- **Source Dataset:** `mimic-iv-clinical-database-demo-2.2` (32 discovered tables)
- **Total Patients:** 100 unique `subject_id`
- **Total Admissions:** 275 (`los_days >= 0`)
- **Train Split:** 75 patients (217 admissions)
- **Test Split:** 25 patients (58 admissions) — **0 overlapping patients**

## 2. Classification Results (Held-Out Test Set, N = 58 Admissions)

### Task A: ICU Admission / Transfer Risk (128 ICU vs. 147 Non-ICU)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7069 | 0.7353 | 0.7576 | 0.7463 | 0.7176 |
| Random Forest | 0.6897 | 0.6829 | 0.8485 | 0.7568 | 0.8230 |
| **XGBoost** | **0.7586** | **0.7714** | 0.8182 | **0.7941** | **0.8255** |
| PyTorch LSTM | 0.6897 | — | — | 0.7273 | 0.7230 |

### Task B: Prolonged Hospital Stay (LOS >= 7 Days; 92 Positive vs. 183 Negative)
| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.5690 | 0.3929 | 0.5789 | 0.4681 | **0.6397** |
| Random Forest | 0.6379 | 0.4375 | 0.3684 | 0.4000 | 0.6316 |
| XGBoost | **0.6724** | **0.5000** | 0.5789 | **0.5366** | 0.6127 |
| PyTorch LSTM | 0.5690 | — | — | 0.4681 | 0.6323 |

## 3. Regression Results: Hospital Length of Stay (`los_days`, Test Set N = 58)
| Model | MAE (Days) | RMSE (Days) | R² |
|---|---:|---:|---:|
| **Ridge Regression** | **4.3117** | **5.4147** | **0.0715** |
| Random Forest Regressor | 4.5851 | 5.5769 | 0.0150 |
| XGBoost Regressor | 4.5082 | 5.6651 | -0.0164 |

## 4. SHAP Additivity Verification & Top Global Features
- **Additivity Error:** `0.0` (Logistic Regression & Random Forest), `7.0e-07` (XGBoost Prolonged LOS), `5.4e-07` (XGBoost ICU Admission).
- **Top 3 Features — ICU Admission (XGBoost Mean |SHAP|):**
  1. `first_chloride` (0.54702)
  2. `is_emergency_admit` (0.36088)
  3. `early_lab_count` (0.34769)
- **Top 3 Features — Prolonged LOS (XGBoost Mean |SHAP|):**
  1. `early_lab_count` (0.28946)
  2. `is_emergency_admit` (0.24572)
  3. `anchor_age` (0.23954)

## 5. Historical Medication Analysis (`hosp.prescriptions`)
- **Total Records:** 18,087 prescription rows across 626 unique drug names and 250 admissions.
- **Data Quality:** 9 missing dose values, 1,001 non-numeric dose strings (excluded from numeric stats), 14 missing stop times; median order duration = 30.0 hours.
- **Top 5 Recorded Drugs:**
  1. Insulin — 915 orders (5.06%, median 20.0 UNIT, IQR 10.0–40.0)
  2. 0.9% Sodium Chloride — 810 orders (4.48%, median 250.0 mL, IQR 100.0–500.0)
  3. Potassium Chloride — 610 orders (3.37%, median 40.0 mEq, IQR 20.0–60.0)
  4. Sodium Chloride 0.9% Flush — 585 orders (3.23%, median 3.0 mL, IQR 3.0–10.0)
  5. Furosemide — 510 orders (2.82%, median 40.0 mg, IQR 20.0–60.0)
- **Outcome Associations (Observational Only):**
  - Prolonged LOS (>=7d): median 45.0 unique drugs (105.5 total orders) vs. 23.0 unique drugs (31.0 total orders) for LOS < 7d.
  - ICU Stay: median 40.0 unique drugs (87.5 orders) vs. 21.0 unique drugs (28.0 orders) for non-ICU admissions.
  - Pearson correlation between unique drugs per admission and LOS days: $r = 0.713$.
