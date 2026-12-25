import React, { useEffect, useState } from 'react';
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import ResearchBanner from '../components/ResearchBanner';
import { ErrorState, LoadingState } from '../components/StatePanel';
import { explainInstance, fetchShapSummary, getReportImageUrl } from '../services/api';

const SAMPLE_PROFILE = {
  anchor_age: 68,
  gender_male: 1,
  ed_visit_flag: 1,
  is_emergency_admit: 1,
  early_lab_count: 24,
  early_abnormal_lab_count: 7,
  first_creatinine: 1.8,
  first_bun: 34,
  first_glucose: 165,
  first_potassium: 4.8,
  first_sodium: 137,
  first_chloride: 101,
  first_bicarbonate: 21,
  first_anion_gap: 16,
  first_hemoglobin: 10.9,
  first_hematocrit: 33.0,
  first_wbc: 12.4,
  first_platelets: 190,
};

export default function ExplainableAI() {
  const [shapData, setShapData] = useState(null);
  const [taskKey, setTaskKey] = useState('icu_admission');
  const [modelKey, setModelKey] = useState('xgboost');
  const [sampleIdx, setSampleIdx] = useState(0);
  const [interactiveResult, setInteractiveResult] = useState(null);
  const [loadingExplain, setLoadingExplain] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    fetchShapSummary()
      .then(setShapData)
      .catch((err) => setError(err.response?.data?.detail || err.message));
  }, []);

  const runLiveExplain = async () => {
    setLoadingExplain(true);
    try {
      const res = await explainInstance({ task_key: taskKey, model_key: modelKey, ...SAMPLE_PROFILE });
      setInteractiveResult(res);
    } catch (err) {
      setError(err.response?.data?.detail || err.message);
    } finally {
      setLoadingExplain(false);
    }
  };

  if (error) return <ErrorState message={error} />;
  if (!shapData) return <LoadingState />;

  const taskInfo = shapData.tasks?.[taskKey] || {};
  const modelInfo = taskInfo.models?.[modelKey] || {};
  const globalImp = (modelInfo.global_importance || []).slice(0, 12);
  const samples = modelInfo.sample_explanations || [];
  const activeSample = samples[sampleIdx] || samples[0];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Explainable AI (SHAP Analysis)</h1>
        <p className="text-sm text-slate-600">
          Understand global feature importance, individual prediction attributions, and cross-model consistency.
        </p>
      </div>

      <ResearchBanner text={shapData.disclaimer} />

      {/* Controls */}
      <div className="grid grid-cols-1 gap-4 rounded-xl border border-slate-200 bg-white p-4 sm:grid-cols-3">
        <div>
          <label className="block text-xs font-semibold uppercase text-slate-500">Task</label>
          <select
            value={taskKey}
            onChange={(e) => {
              setTaskKey(e.target.value);
              setInteractiveResult(null);
            }}
            className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
          >
            <option value="icu_admission">ICU Admission Risk</option>
            <option value="prolonged_los">Prolonged Hospital Stay (&gt;= 7 Days)</option>
          </select>
        </div>
        <div>
          <label className="block text-xs font-semibold uppercase text-slate-500">Model</label>
          <select
            value={modelKey}
            onChange={(e) => {
              setModelKey(e.target.value);
              setInteractiveResult(null);
            }}
            className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
          >
            <option value="xgboost">XGBoost (TreeSHAP)</option>
            <option value="random_forest">Random Forest (TreeSHAP)</option>
            <option value="logistic_regression">Logistic Regression (LinearSHAP)</option>
          </select>
        </div>
        <div className="flex items-end">
          <div className="w-full rounded-lg bg-teal-50 px-3 py-2 text-xs text-teal-800 border border-teal-200">
            <p className="font-semibold">Mathematical Additivity Check</p>
            <p>
              Verified: <span className="font-bold">{modelInfo.additivity_verified ? 'PASS' : 'FAIL'}</span> (max error:{' '}
              {modelInfo.additivity_max_error})
            </p>
          </div>
        </div>
      </div>

      {/* Global Importance + Beeswarm Image */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="text-sm font-semibold text-slate-800">Global Feature Importance (Mean |SHAP|)</h3>
          <p className="mb-3 text-xs text-slate-500">Average magnitude each feature shifts model output across unseen test patients.</p>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={[...globalImp].reverse()} layout="vertical" margin={{ left: 25 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis type="number" tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="label" width={165} tick={{ fontSize: 10 }} />
                <Tooltip />
                <Bar dataKey="mean_abs_shap" name="Mean |SHAP|" fill="#0284c7" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="text-sm font-semibold text-slate-800">SHAP Summary Plot</h3>
          <p className="mb-3 text-xs text-slate-500">
            {modelKey === 'logistic_regression'
              ? 'LinearSHAP global feature attribution bar chart.'
              : 'Beeswarm distribution showing feature value (color) vs prediction impact (x-axis).'}
          </p>
          <img
            src={getReportImageUrl(
              modelKey === 'logistic_regression'
                ? `shap_global_${taskKey}_${modelKey}.png`
                : `shap_summary_${taskKey}_${modelKey}.png`
            )}
            alt="SHAP Summary Visualization"
            className="w-full rounded-lg border border-slate-100 object-contain max-h-72"
          />
        </div>
      </div>

      {/* Individual Test Patient Explanation */}
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-slate-800">Individual Prediction Explanation (Anonymized Test Admission)</h3>
            <p className="text-xs text-slate-500">
              Positive bars (teal) push predicted probability higher; negative bars (amber) pull it lower.
            </p>
          </div>
          <select
            value={sampleIdx}
            onChange={(e) => setSampleIdx(Number(e.target.value))}
            className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-medium"
          >
            {samples.map((s, idx) => (
              <option key={idx} value={idx}>
                Test Sample #{s.sample_index} (Prob: {(s.predicted_probability * 100).toFixed(1)}%, Actual: {s.actual_outcome})
              </option>
            ))}
          </select>
        </div>

        {activeSample && (
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={activeSample.top_contributions} layout="vertical" margin={{ left: 30 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis type="number" tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="label" width={170} tick={{ fontSize: 10 }} />
                <Tooltip formatter={(val) => [val, 'SHAP Contribution']} />
                <Bar dataKey="shap_value" radius={[4, 4, 4, 4]}>
                  {activeSample.top_contributions.map((entry, idx) => (
                    <Cell key={idx} fill={entry.shap_value >= 0 ? '#0d9488' : '#f59e0b'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}

        {/* Live SHAP explainer demo button */}
        <div className="border-t border-slate-200 pt-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <p className="text-xs text-slate-600">
              Run real-time local SHAP attribution for a sample high-creatinine emergency admission profile:
            </p>
            <button
              onClick={runLiveExplain}
              disabled={loadingExplain}
              className="rounded-lg bg-teal-600 px-4 py-1.5 text-xs font-semibold text-white hover:bg-teal-700 disabled:opacity-60"
            >
              {loadingExplain ? 'Computing SHAP...' : 'Explain Sample Profile Live'}
            </button>
          </div>
          {interactiveResult && (
            <div className="mt-3 rounded-lg bg-slate-50 p-3 text-xs text-slate-800">
              <p className="font-semibold text-sky-800">{interactiveResult.plain_english_explanation}</p>
            </div>
          )}
        </div>
      </div>

      {/* Model Comparison Table */}
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
        <h3 className="text-sm font-semibold text-slate-800">Cross-Model Top Feature Comparison</h3>
        <div className="mt-3 grid grid-cols-1 gap-4 md:grid-cols-3">
          {Object.entries(taskInfo.model_comparison_top_features || {}).map(([mName, feats]) => (
            <div key={mName} className="rounded-lg border border-slate-200 p-3">
              <p className="mb-2 text-xs font-bold uppercase text-sky-700">{mName}</p>
              <ol className="space-y-1 text-xs text-slate-700">
                {feats.map((f, i) => (
                  <li key={f.feature} className="flex justify-between">
                    <span>{i + 1}. {f.label}</span>
                    <span className="font-mono text-slate-500">{f.mean_abs_shap}</span>
                  </li>
                ))}
              </ol>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
