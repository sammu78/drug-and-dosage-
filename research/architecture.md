# MediFusion-X System Architecture

MediFusion-X is an explainable hybrid healthcare AI research framework built on the authorized **MIMIC-IV Clinical Database Demo v2.2**.

## Architectural Layers
1. **Data Inspection & Ingestion (`backend/app/data/`)**: Discovers `.csv` and `.csv.gz` tables across `hosp` and `icu` modules, audits column schemas, duplicates, and missingness, and enforces strict temporal windowing (`[-6h, +24h]` around `admittime`) to prevent data leakage.
2. **Privacy Protection**: Direct patient identifiers (`subject_id`, `hadm_id`, `deathtime`) are never exposed to the frontend UI or stored in application chat logs. Patient IDs are used strictly internally for `GroupShuffleSplit` so no patient appears in both training and test splits.
3. **Machine Learning (`backend/app/ml/`)**: Trains and compares **Logistic Regression**, **Random Forest**, and **XGBoost** on baseline admission and first-24h lab features using `GroupKFold` cross-validation and `SimpleImputer(strategy="median")` fitted inside pipelines.
4. **Deep Learning (`backend/app/dl/`)**: Evaluates a compact PyTorch **LSTM (`ClinicalOutcomeLSTM`)** over 6 sequential 5-hour lab bins (`[-6h, +24h]`) on the exact same patient-disjoint split as tabular ML.
5. **Explainable AI (`backend/app/explainability/`)**: Integrates SHAP (`LinearExplainer` and `TreeExplainer` / native XGBoost TreeSHAP) with mathematical additivity verification. SHAP values quantify model behavior and do not establish clinical causation.
6. **Historical Medication Pattern Analysis (`backend/app/medication/`)**: Audits `hosp.prescriptions` (18,087 rows), recorded numeric doses (`dose_val_rx`, `dose_unit_rx`), routes, durations, diagnosis-group patterns, and polypharmacy associations with hospital outcomes. Strictly observational—never generates prescriptions.
7. **RAG & Generative AI (`backend/app/rag/`, `backend/app/genai/`)**: Indexes verified research documents and reports in FAISS and pairs retrieved context with actual serialized analytics JSON to answer research questions with source citations.
8. **Application Layer (`backend/app/api/`, `frontend/`)**: FastAPI REST backend with Pydantic validation and React + Vite + Tailwind CSS + Recharts frontend.
