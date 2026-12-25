# MediFusion-X

**An Explainable Hybrid AI Framework for Patient Outcome Prediction and Historical Medication Pattern Analysis Using MIMIC-IV**

> ⚠️ **Academic Research Disclaimer:** MediFusion-X is an investigational clinical data analytics prototype built exclusively on the authorized **MIMIC-IV Clinical Database Demo v2.2**. It is **not** a medical device and must **never** be used to prescribe medications, determine patient-specific dosages, or replace licensed healthcare professionals.

---

## 🏗️ System Architecture

```text
MIMIC-IV DATASET (hosp + icu)
        │
        ▼
DATA INSPECTION & PREPROCESSING   ──► 32 tables audited; [-6h, +24h] early lab window
        │
        ├─────────────────────────────────┐
        ▼                                 ▼
MACHINE LEARNING                   DEEP LEARNING (PyTorch)
(LogReg, Random Forest, XGBoost)   (ClinicalOutcomeLSTM on 5h lab bins)
        │                                 │
        └────────────────┬────────────────┘
                         ▼
         MODEL EVALUATION & SHAP XAI
         (Patient-disjoint GroupShuffleSplit)
                         │
        ┌────────────────┴────────────────┐
        ▼                                 ▼
HISTORICAL MEDICATION ANALYSIS     SQLITE METADATA
        │                                 │
        └────────────────┬────────────────┘
                         ▼
         LANGCHAIN + FAISS RAG ASSISTANT
                         │
                         ▼
      FASTAPI BACKEND ──► REACT + TAILWIND UI
```

---

## 📁 Project Structure

- `backend/app/data/` — MIMIC-IV loader, Phase 2 inspection, Phase 3 preprocessing, EDA, and leakage-free feature engineering.
- `backend/app/ml/` — Logistic Regression, Random Forest, and XGBoost training, evaluation, prediction, and model registry.
- `backend/app/dl/` — PyTorch longitudinal lab sequence dataset and `ClinicalOutcomeLSTM` comparison pipeline.
- `backend/app/explainability/` — Global & local SHAP explanations with additivity verification.
- `backend/app/medication/` — Observational analysis of `hosp.prescriptions` dosages, routes, diagnosis groups, and outcome associations.
- `backend/app/rag/` & `backend/app/genai/` — LangChain + FAISS document indexing and grounded research assistant.
- `backend/app/api/` — FastAPI routers for Dashboard, Dataset Explorer, AI Analysis, Medication Analysis, Explainable AI, and Assistant.
- `frontend/` — React 18 + Vite + Tailwind CSS + Recharts 7-page interactive dashboard.
- `research/` — Abstract, methodology, architecture, experimental results, and full research paper.

---

## 📊 Verified Results Summary (MIMIC-IV Demo v2.2)

- **Cohort:** 100 unique patients, 275 admissions (Train: 75 patients / 217 admissions; Test: 25 unseen patients / 58 admissions).
- **ICU Admission Risk (Test ROC-AUC):** XGBoost **0.8255** (F1 = 0.7941) · Random Forest **0.8230** · PyTorch LSTM **0.7230** · Logistic Regression **0.7176**.
- **Prolonged Stay >= 7 Days (Test ROC-AUC):** Logistic Regression **0.6397** · PyTorch LSTM **0.6323** · Random Forest **0.6316** · XGBoost **0.6127** (Acc = 0.6724).
- **SHAP Additivity:** Verified (`max error <= 7.0e-07`) across all classification models.
- **Medication Analysis:** 18,087 prescription orders across 626 drugs; unique drugs vs. LOS correlation $r = 0.713$ (observational care complexity).

---

## ⚡ Setup & Running Locally

### 1. Backend Setup (FastAPI + Python 3.10+)

```powershell
cd backend
pip install -r requirements.txt
copy .env.example .env

# Optional: Re-run full data -> ML -> DL -> SHAP -> Medication pipeline
python -m app.data.inspection
python -m app.data.preprocessing
python -m app.ml.train
python -m app.dl.train
python -m app.explainability.shap_analysis
python -m app.medication.analysis

# Run automated verification suite
python -m pytest tests/test_medifusion.py -v

# Start FastAPI server (http://127.0.0.1:8000)
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 2. Frontend Setup (React + Vite + Tailwind CSS)

```powershell
cd frontend
npm install
npm run dev
```

Open **`http://127.0.0.1:5173/`** in your browser, and Swagger API docs at **`http://127.0.0.1:8000/docs`**.
