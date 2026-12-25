# Base Paper Alignment: Daglarli (IEEE Access, 2026) vs. MediFusion-X

## Reference Paper
- **Title:** *Drug and Dosage Recommendation Based on Explainable Generative AI Using Patient-Specific Modeling*
- **Author:** Evren Daglarli (Senior Member, IEEE)
- **Journal:** IEEE Access, Vol. 14, pp. 14965–14984, January 2026 (DOI: `10.1109/ACCESS.2026.3657398`)

## Architectural Mapping
| Component in Reference Paper | Implementation in MediFusion-X |
|---|---|
| **Hybrid RAG Retrieval (BM25 + Dense Cosine)** | Implemented in `backend/app/rag/retrieval.py` combining `BM25Okapi` lexical scores with `FAISS` 384-d `all-MiniLM-L6-v2` dense vector search ($\alpha = 0.5$). |
| **Patient-Specific Drug & Dosage Recommendation** | Implemented in `backend/app/ml/medication_recommender.py` and `backend/app/medication/indian_formulary.py` (ranking candidate medications + predicting patient-adjusted dosages in mg/day or UNIT). |
| **Counterfactual Digital-Twin Simulation** | Implemented via `/api/medication/simulate`, allowing interactive "What-If" simulation of renal clearance (`CrCl` / `eGFR`), potassium, glucose, weight, and concomitant medications to observe dose and safety shifts. |
| **Explainable AI (SHAP) & Calibration (ECE)** | Exact `TreeSHAP` / `LinearSHAP` attributions with verified mathematical additivity (`error <= 7e-7`) plus Expected Calibration Error (`ECE`) and ROC-AUC reporting. |
| **SHAP-Gated Safety & Contraindication Layer** | Deterministic safety engine (`safety_gate.py`) checks hypoglycemia (`<70`), hyperkalemia (`>5.5`), severe CKD (`eGFR < 30`), thrombocytopenia, allergies, pregnancy, and drug-drug interactions before authorizing numeric doses. |
| **Dataset Scope & Integrity Boundary** | Rather than using synthetic GAN augmentation or synthetic genomic markers, MediFusion-X uses strictly verified real records from **MIMIC-IV Demo v2.2** (100 patients, 275 admissions, 18,087 Rx) paired with **11,825 Indian Commercial Medicines** and **3,029 Clinical Dosing Rules** (`d_dose`, `s_dose`, `r_dose`), ensuring zero fabricated patient metrics. |
