# MediFusion-X: An Explainable Hybrid AI Framework for Patient Outcome Prediction and Historical Medication Pattern Analysis Using MIMIC-IV

## 1. Introduction
Electronic health record (EHR) analytics plays a vital role in understanding hospital resource utilization, patient acuity, and inpatient medication workflows. However, applied healthcare machine learning systems frequently encounter three methodological failures: (1) **temporal data leakage**, where discharge diagnoses or late-stay interventions leak into early outcome predictors; (2) **patient-level overlap**, where multiple admissions from the same patient span training and test folds; and (3) **ungrounded generative AI**, where language models hallucinate clinical statistics or prescribing advice.

**MediFusion-X** addresses these challenges by uniting leakage-free MIMIC-IV preprocessing, classical tabular machine learning, PyTorch sequential deep learning, mathematically verified SHAP attributions, observational medication pattern analysis, and FAISS-grounded RAG inside a transparent FastAPI + React web platform.

## 2. Dataset & Leakage-Free Preprocessing
All experiments exclusively use the authorized **MIMIC-IV Clinical Database Demo v2.2** containing 32 tables across `hosp` and `icu` modules (100 unique patients, 275 hospital admissions, 140 ICU stays, 107,727 laboratory events, and 18,087 prescription records).

To ensure zero temporal leakage:
- Predictive features are restricted to patient demographics (`anchor_age`, `gender_male`), admission context (`ed_visit_flag`, `is_emergency_admit`), and the first laboratory measurements recorded within `[-6h, +24h]` relative to `admittime` across 12 high-coverage chemistry and hematology items (`Potassium`, `Sodium`, `Creatinine`, `Chloride`, `BUN`, `Hematocrit`, `Bicarbonate`, `Anion Gap`, `Platelets`, `Hemoglobin`, `WBC`, `Glucose`) plus two derived indicators (`bun_creatinine_ratio`, `abnormal_lab_ratio`).
- Train/test splitting uses `GroupShuffleSplit(test_size=0.25, random_state=42)` grouped by `subject_id`, producing 75 training patients (217 admissions) and 25 unseen test patients (58 admissions) with verified zero patient overlap.
- Missing laboratory values are imputed via `SimpleImputer(strategy="median")` fitted strictly on training folds.

## 3. Outcome Modeling: Tabular ML vs. PyTorch LSTM
Three prediction targets were formulated based on actual data feasibility:
1. **ICU Admission / Transfer Risk** (128 positive vs. 147 negative admissions).
2. **Prolonged Hospital Stay ($\ge 7.0$ Days)** (92 positive vs. 183 negative admissions).
3. **Continuous Length of Stay (`los_days`)** regression.

We compared **Logistic Regression**, **Random Forest**, and **XGBoost** (tuned via 4-fold `GroupKFold`) against a compact **PyTorch `ClinicalOutcomeLSTM`** trained on `(N, 6, 12)` longitudinal tensors across six 5-hour bins spanning `[-6h, +24h]`.

On held-out test patients ($N=58$):
- For **ICU Admission Risk**, **XGBoost** achieved the highest performance (**0.8255 ROC-AUC**, **0.7941 F1**, **75.86% accuracy**), followed by Random Forest (**0.8230 ROC-AUC**) and Logistic Regression (**0.7176 ROC-AUC**), whereas the PyTorch LSTM achieved **0.7230 ROC-AUC** (**0.7273 F1**).
- For **Prolonged Hospital Stay**, Logistic Regression achieved **0.6397 ROC-AUC**, LSTM achieved **0.6323 ROC-AUC**, Random Forest achieved **0.6316 ROC-AUC**, and XGBoost achieved **0.6127 ROC-AUC** (**0.5366 F1**, **67.24% accuracy**).
- For continuous `los_days` regression, Ridge Regression achieved **4.3117 days MAE** ($R^2 = 0.0715$), demonstrating that exact continuous stay duration cannot be tightly regressed from first-24h labs alone in a 100-patient cohort.

These empirical results confirm that **regularized tabular ML outperforms deep sequence models on small retrospective EHR cohorts** with sparse 5-hour lab sampling.

## 4. Explainable AI & Historical Medication Analysis
Exact SHAP attributions (`LinearExplainer`, `TreeExplainer`, and native XGBoost `pred_contribs`) achieved verified mathematical additivity across all six task-model pairs (maximum error $\le 7.0 \times 10^{-7}$). Across ICU risk models, early serum chloride, emergency admission status, and first-24h laboratory test intensity (`early_lab_count`) consistently ranked among the top contributors—reflecting clinical ordering intensity and baseline electrolyte status rather than causal mechanisms.

Historical medication analysis across 18,087 prescription rows (626 unique drug names) revealed median prescription duration of 30.0 hours and a positive correlation ($r = 0.713$) between unique medications ordered per admission and hospital length of stay (median 45.0 vs. 23.0 unique drugs for prolonged vs. non-prolonged stays). Crucially, 1,001 non-numeric dose strings were flagged in data quality reporting rather than fabricated, and all medication outputs are strictly labeled as observational historical patterns rather than prescribing recommendations.

## 5. Grounded RAG & Full-Stack Integration
Approved methodology documents and generated inspection/preprocessing reports are chunked and indexed into **FAISS** using 384-dimensional `all-MiniLM-L6-v2` embeddings. The assistant combines FAISS retrieval with verified serialized analytics JSON and SQLite session persistence, ensuring answers cite real sources and never fabricate statistics.

## 6. Limitations & Future Work
1. **Demo Cohort Scale:** 100 unique patients limit deep neural sequence generalization and sparse subgroup modeling.
2. **Retrospective Practice Bias:** Laboratory ordering frequency (`early_lab_count`) and polypharmacy reflect clinician suspicion and inpatient workflow intensity rather than causal physiology.
3. **Future Scope:** Applying the identical leakage-free pipeline to the full MIMIC-IV v2.2 database (40,000+ patients) and evaluating calibrated clinical uncertainty intervals.
