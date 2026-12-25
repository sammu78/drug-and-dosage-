import React from 'react';
import ResearchBanner from '../components/ResearchBanner';

export default function About() {
  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">About MediFusion-X</h1>
        <p className="text-sm text-slate-600">
          An Explainable Hybrid AI Framework for Patient Outcome Prediction and Historical Medication Pattern Analysis Using MIMIC-IV
        </p>
      </div>

      <ResearchBanner />

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-3">
          <h3 className="text-base font-bold text-slate-900">Abstract & Problem Statement</h3>
          <p className="text-sm leading-relaxed text-slate-700">
            Hospital electronic health records contain complex relationships between baseline physiology, ICU utilization, length of stay, and medication patterns. Black-box predictive models lack interpretability, while standalone dashboards fail to connect quantitative outcomes with explainable reasoning and literature grounding. MediFusion-X integrates leakage-free clinical preprocessing, classical ML, PyTorch sequence modeling, exact SHAP attributions, observational medication analytics, and FAISS-grounded RAG into one cohesive research platform.
          </p>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-3">
          <h3 className="text-base font-bold text-slate-900">Dataset & Privacy Design</h3>
          <p className="text-sm leading-relaxed text-slate-700">
            All experiments use strictly the authorized <strong>MIMIC-IV Clinical Database Demo v2.2</strong> (100 unique patients, 275 hospital admissions, 140 ICU stays, 107,727 lab events, and 18,087 prescription records). Features are constrained to demographics and first-24h admission laboratory panels ([-6h, +24h] relative to admission), with patient-disjoint <code>GroupShuffleSplit</code> preventing data leakage and no patient identifiers exposed in the UI.
          </p>
        </div>
      </div>

      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-3">
        <h3 className="text-base font-bold text-slate-900">System Architecture</h3>
        <pre className="overflow-x-auto rounded-lg bg-slate-900 p-4 text-xs text-teal-300 leading-relaxed">
{`MIMIC-IV DATASET (hosp + icu)
       │
       ▼
DATA INSPECTION & PREPROCESSING ([-6h, +24h] Window, GroupShuffleSplit)
       │
       ├────────────────────────────────┐
       ▼                                ▼
MACHINE LEARNING (LogReg, RF, XGB)   DEEP LEARNING (PyTorch LSTM)
       │                                │
       └───────────────┬────────────────┘
                       ▼
           MODEL EVALUATION & SHAP EXPLAINABILITY
                       │
       ┌───────────────┴───────────────┐
       ▼                               ▼
HISTORICAL MEDICATION ANALYSIS    SQLITE METADATA
                       │
                       ▼
           LANGCHAIN + FAISS RAG ASSISTANT
                       │
                       ▼
        FASTAPI REST API ──► REACT + TAILWIND UI`}
        </pre>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-2">
          <h3 className="text-base font-bold text-slate-900">Technology Stack</h3>
          <ul className="list-disc pl-5 text-sm text-slate-700 space-y-1">
            <li><strong>Frontend:</strong> React 18, Vite, Tailwind CSS, Recharts, Axios, React Router</li>
            <li><strong>Backend:</strong> Python 3.10, FastAPI, Pydantic, SQLite</li>
            <li><strong>Data & ML/DL:</strong> Pandas, NumPy, Scikit-learn, XGBoost, PyTorch</li>
            <li><strong>XAI & GenAI:</strong> SHAP (TreeExplainer / LinearExplainer), LangChain, FAISS, SentenceTransformers</li>
          </ul>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-2">
          <h3 className="text-base font-bold text-slate-900">Limitations &amp; Future Scope</h3>
          <ul className="list-disc pl-5 text-sm text-slate-700 space-y-1">
            <li><strong>Cohort Size:</strong> MIMIC-IV Demo v2.2 includes 100 patients, limiting deep sequence model capacity relative to tabular ML.</li>
            <li><strong>Observational Bias:</strong> Recorded medication patterns reflect historical inpatient care complexity rather than optimal treatment guidelines.</li>
            <li><strong>Future Scope:</strong> Scaling the exact pipeline to the full 40,000+ patient MIMIC-IV v2.2 cohort and external prospective validation.</li>
          </ul>
        </div>
      </div>

      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-3">
        <h3 className="text-base font-bold text-slate-900">
          Base Reference Paper Alignment (Daglarli, IEEE Access 2026)
        </h3>
        <p className="text-xs text-slate-600">
          Aligned with <em>&ldquo;Drug and Dosage Recommendation Based on Explainable Generative AI Using Patient-Specific Modeling&rdquo;</em> (Evren Daglarli, IEEE Access Vol. 14, 2026), adapted strictly to real verified datasets without synthetic patient fabrication:
        </p>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-600">
              <tr>
                <th className="px-3 py-2 font-semibold">Reference Paper Component</th>
                <th className="px-3 py-2 font-semibold">MediFusion-X Implementation</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              <tr>
                <td className="px-3 py-2 font-medium text-slate-800">Patient-Specific Drug &amp; Dosage Prediction</td>
                <td className="px-3 py-2">Symptom &amp; Patient-Factor Recommender combining 11,825 Indian Medicines, 3,029 age/weight/CrCl dosing rules, and MIMIC-IV XGBoost/RF regressors.</td>
              </tr>
              <tr>
                <td className="px-3 py-2 font-medium text-slate-800">Digital-Twin Counterfactual Simulation</td>
                <td className="px-3 py-2">Interactive &ldquo;What-If&rdquo; simulator perturbing Creatinine/eGFR, Potassium, Glucose, and Weight to track live dosage, safety-gate, and acuity risk deltas.</td>
              </tr>
              <tr>
                <td className="px-3 py-2 font-medium text-slate-800">Hybrid RAG (BM25 + Dense Vector Similarity)</td>
                <td className="px-3 py-2">Convex fusion of BM25Okapi lexical scoring and FAISS 384-d SentenceTransformer embeddings grounded in verified reports.</td>
              </tr>
              <tr>
                <td className="px-3 py-2 font-medium text-slate-800">Explainable AI (SHAP) &amp; Calibration (ECE)</td>
                <td className="px-3 py-2">Exact TreeSHAP / LinearSHAP additivity checks (error &le; 7e-7), ECE probability calibration, and deterministic safety gating.</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
