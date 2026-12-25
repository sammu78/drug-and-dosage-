import React, { useEffect, useState } from 'react';
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import ResearchBanner from '../components/ResearchBanner';
import { ErrorState, LoadingState } from '../components/StatePanel';
import { fetchFairnessAudit, fetchModelEvaluation, runModelPrediction } from '../services/api';

const DEFAULT_INPUTS = {
  anchor_age: 64,
  gender_male: 1,
  ed_visit_flag: 1,
  is_emergency_admit: 1,
  early_lab_count: 20,
  early_abnormal_lab_count: 5,
  first_creatinine: 1.3,
  first_bun: 24,
  first_glucose: 145,
  first_potassium: 4.4,
  first_sodium: 138,
  first_chloride: 102,
  first_bicarbonate: 23,
  first_anion_gap: 15,
  first_hemoglobin: 11.8,
  first_hematocrit: 35.5,
  first_wbc: 10.5,
  first_platelets: 220,
};

export default function AIAnalysis() {
  const [evalData, setEvalData] = useState(null);
  const [fairnessData, setFairnessData] = useState(null);
  const [taskKey, setTaskKey] = useState('icu_admission');
  const [modelKey, setModelKey] = useState('xgboost');
  const [inputs, setInputs] = useState(DEFAULT_INPUTS);
  const [prediction, setPrediction] = useState(null);
  const [predicting, setPredicting] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    Promise.all([fetchModelEvaluation(), fetchFairnessAudit()])
      .then(([eRes, fRes]) => {
        setEvalData(eRes);
        setFairnessData(fRes);
      })
      .catch((err) => setError(err.response?.data?.detail || err.message));
  }, []);

  const handleTaskChange = (newTask) => {
    setTaskKey(newTask);
    setPrediction(null);
    if (newTask === 'los_days' && modelKey === 'logistic_regression') {
      setModelKey('ridge_regression');
    } else if (newTask !== 'los_days' && modelKey === 'ridge_regression') {
      setModelKey('logistic_regression');
    }
  };

  const handlePredict = async (e) => {
    e.preventDefault();
    setPredicting(true);
    setError('');
    try {
      const res = await runModelPrediction({ task_key: taskKey, model_key: modelKey, ...inputs });
      setPrediction(res);
    } catch (err) {
      setError(err.response?.data?.detail || err.message);
    } finally {
      setPredicting(false);
    }
  };

  if (!evalData && !error) return <LoadingState />;

  const mlTasks = evalData?.ml?.tasks || {};
  const dlTasks = evalData?.dl?.tasks || {};
  const currentTask = mlTasks[taskKey] || {};
  const currentModels = currentTask.models || {};
  const selectedMetrics = currentModels[modelKey] || {};

  const chartRows = Object.entries(currentModels).map(([mName, m]) => ({
    model: mName,
    ...(currentTask.task_type === 'classification'
      ? { accuracy: m.accuracy, f1_score: m.f1_score, roc_auc: m.roc_auc }
      : { mae: m.mae, rmse: m.rmse }),
  }));

  if (dlTasks[taskKey]?.metrics && currentTask.task_type === 'classification') {
    const dlm = dlTasks[taskKey].metrics;
    chartRows.push({
      model: 'pytorch_lstm',
      accuracy: dlm.accuracy,
      f1_score: dlm.f1_score,
      roc_auc: dlm.roc_auc,
    });
  }

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">AI Outcome Analysis & Model Comparison</h1>
        <p className="text-sm text-slate-600">
          Compare Logistic Regression, Random Forest, XGBoost, and PyTorch LSTM on patient-disjoint MIMIC-IV splits.
        </p>
      </div>

      <ResearchBanner text="Model predictions are research estimates based on first-24h retrospective hospital data (100 patients). Never use outputs as clinical diagnoses or treatment decisions." />

      {error && <ErrorState message={error} />}

      {/* Selectors */}
      <div className="grid grid-cols-1 gap-4 rounded-xl border border-slate-200 bg-white p-4 sm:grid-cols-2">
        <div>
          <label className="block text-xs font-semibold uppercase text-slate-500">Prediction Task</label>
          <select
            value={taskKey}
            onChange={(e) => handleTaskChange(e.target.value)}
            className="mt-1.5 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm font-medium focus:border-sky-500 focus:outline-none"
          >
            <option value="icu_admission">ICU Admission / Transfer Risk (Classification)</option>
            <option value="prolonged_los">Prolonged Hospital Stay &gt;= 7 Days (Classification)</option>
            <option value="los_days">Hospital Length of Stay in Days (Regression)</option>
          </select>
        </div>
        <div>
          <label className="block text-xs font-semibold uppercase text-slate-500">Trained ML Model</label>
          <select
            value={modelKey}
            onChange={(e) => {
              setModelKey(e.target.value);
              setPrediction(null);
            }}
            className="mt-1.5 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm font-medium focus:border-sky-500 focus:outline-none"
          >
            {taskKey === 'los_days' ? (
              <option value="ridge_regression">Ridge Regression (Linear Baseline)</option>
            ) : (
              <option value="logistic_regression">Logistic Regression</option>
            )}
            <option value="random_forest">Random Forest</option>
            <option value="xgboost">XGBoost</option>
          </select>
        </div>
      </div>

      {/* Model Comparison & Metrics */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="text-sm font-semibold text-slate-800">
            ML vs Deep Learning Performance ({currentTask.task_label})
          </h3>
          <p className="mb-3 text-xs text-slate-500">Evaluated on {evalData?.ml?.split_info?.test_admissions_count} unseen-patient test admissions</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartRows}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="model" tick={{ fontSize: 11 }} />
                <YAxis domain={currentTask.task_type === 'classification' ? [0, 1] : ['auto', 'auto']} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                {currentTask.task_type === 'classification' ? (
                  <>
                    <Bar dataKey="roc_auc" name="ROC-AUC" fill="#0284c7" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="f1_score" name="F1" fill="#0d9488" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="accuracy" name="Accuracy" fill="#6366f1" radius={[4, 4, 0, 0]} />
                  </>
                ) : (
                  <>
                    <Bar dataKey="mae" name="MAE (Days)" fill="#0284c7" radius={[4, 4, 0, 0]} />
                    <Bar dataKey="rmse" name="RMSE (Days)" fill="#f59e0b" radius={[4, 4, 0, 0]} />
                  </>
                )}
              </BarChart>
            </ResponsiveContainer>
          </div>
          {dlTasks[taskKey]?.comparison_vs_best_ml && (
            <p className="mt-3 rounded-lg bg-slate-50 p-3 text-xs text-slate-700">
              <span className="font-semibold">PyTorch LSTM Comparison: </span>
              {dlTasks[taskKey].comparison_vs_best_ml.interpretation}
            </p>
          )}
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-4">
          <h3 className="text-sm font-semibold text-slate-800">Selected Model Metrics: {modelKey}</h3>
          {currentTask.task_type === 'classification' ? (
            <>
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 text-sm">
                <div className="rounded-lg bg-slate-50 p-3">
                  <p className="text-xs text-slate-500">ROC-AUC</p>
                  <p className="text-lg font-bold text-sky-700">{selectedMetrics.roc_auc ?? 'N/A'}</p>
                </div>
                <div className="rounded-lg bg-slate-50 p-3">
                  <p className="text-xs text-slate-500">F1-Score</p>
                  <p className="text-lg font-bold text-teal-700">{selectedMetrics.f1_score}</p>
                </div>
                <div className="rounded-lg bg-slate-50 p-3">
                  <p className="text-xs text-slate-500">Accuracy</p>
                  <p className="text-lg font-bold text-slate-900">{selectedMetrics.accuracy}</p>
                </div>
                <div className="rounded-lg bg-slate-50 p-3">
                  <p className="text-xs text-slate-500">Precision</p>
                  <p className="text-lg font-bold text-slate-900">{selectedMetrics.precision}</p>
                </div>
                <div className="rounded-lg bg-slate-50 p-3">
                  <p className="text-xs text-slate-500">Recall</p>
                  <p className="text-lg font-bold text-slate-900">{selectedMetrics.recall}</p>
                </div>
                <div className="rounded-lg bg-slate-50 p-3">
                  <p className="text-xs text-slate-500">Calibration (ECE ↓)</p>
                  <p className="text-lg font-bold text-indigo-700">{selectedMetrics.ece ?? selectedMetrics.cv_roc_auc}</p>
                </div>
              </div>

              {selectedMetrics.confusion_matrix && (
                <div>
                  <p className="mb-2 text-xs font-semibold text-slate-600">Confusion Matrix (Test Set)</p>
                  <table className="w-full border-collapse text-center text-xs">
                    <thead>
                      <tr className="bg-slate-100">
                        <th className="border border-slate-200 p-2">Actual \ Predicted</th>
                        <th className="border border-slate-200 p-2">Negative (0)</th>
                        <th className="border border-slate-200 p-2">Positive (1)</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr>
                        <td className="border border-slate-200 bg-slate-50 p-2 font-semibold">Negative (0)</td>
                        <td className="border border-slate-200 p-2">{selectedMetrics.confusion_matrix.matrix[0][0]}</td>
                        <td className="border border-slate-200 p-2 text-amber-700">{selectedMetrics.confusion_matrix.matrix[0][1]} (FP)</td>
                      </tr>
                      <tr>
                        <td className="border border-slate-200 bg-slate-50 p-2 font-semibold">Positive (1)</td>
                        <td className="border border-slate-200 p-2 text-rose-700">{selectedMetrics.confusion_matrix.matrix[1][0]} (FN)</td>
                        <td className="border border-slate-200 p-2 font-semibold text-teal-700">{selectedMetrics.confusion_matrix.matrix[1][1]} (TP)</td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              )}
            </>
          ) : (
            <div className="grid grid-cols-3 gap-3 text-sm">
              <div className="rounded-lg bg-slate-50 p-3">
                <p className="text-xs text-slate-500">MAE (Days)</p>
                <p className="text-lg font-bold text-sky-700">{selectedMetrics.mae}</p>
              </div>
              <div className="rounded-lg bg-slate-50 p-3">
                <p className="text-xs text-slate-500">RMSE (Days)</p>
                <p className="text-lg font-bold text-teal-700">{selectedMetrics.rmse}</p>
              </div>
              <div className="rounded-lg bg-slate-50 p-3">
                <p className="text-xs text-slate-500">R² Score</p>
                <p className="text-lg font-bold text-slate-900">{selectedMetrics.r2}</p>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Interactive Prediction Form */}
      <form onSubmit={handlePredict} className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-base font-semibold text-slate-900">Interactive Research Profile Predictor</h3>
            <p className="text-xs text-slate-500">
              Uses only validated baseline admission & first-24h lab features supported by the trained model.
            </p>
          </div>
          <button
            type="submit"
            disabled={predicting}
            className="rounded-lg bg-sky-600 px-5 py-2 text-sm font-semibold text-white hover:bg-sky-700 disabled:opacity-60"
          >
            {predicting ? 'Running Inference...' : 'Run Prediction'}
          </button>
        </div>

        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
          {[
            ['anchor_age', 'Age (yrs)', 18, 100, 1],
            ['gender_male', 'Male (1=M, 0=F)', 0, 1, 1],
            ['is_emergency_admit', 'Emergency (0/1)', 0, 1, 1],
            ['early_lab_count', '24h Lab Count', 0, 200, 1],
            ['early_abnormal_lab_count', 'Abnormal Labs', 0, 100, 1],
            ['first_creatinine', 'Creatinine (mg/dL)', 0.2, 15, 0.1],
            ['first_bun', 'BUN (mg/dL)', 2, 150, 1],
            ['first_glucose', 'Glucose (mg/dL)', 30, 600, 1],
            ['first_potassium', 'Potassium (mEq/L)', 2, 9, 0.1],
            ['first_sodium', 'Sodium (mEq/L)', 110, 170, 1],
            ['first_chloride', 'Chloride (mEq/L)', 70, 130, 1],
            ['first_hemoglobin', 'Hemoglobin (g/dL)', 4, 20, 0.1],
          ].map(([key, label, min, max, step]) => (
            <div key={key}>
              <label className="block text-[11px] font-medium text-slate-600">{label}</label>
              <input
                type="number"
                min={min}
                max={max}
                step={step}
                value={inputs[key]}
                onChange={(e) => setInputs({ ...inputs, [key]: Number(e.target.value) })}
                className="mt-1 w-full rounded-md border border-slate-300 px-2.5 py-1.5 text-sm focus:border-sky-500 focus:outline-none"
              />
            </div>
          ))}
        </div>

        {prediction && (
          <div className="rounded-xl border border-sky-200 bg-sky-50/70 p-4">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div>
                <p className="text-xs font-semibold uppercase text-sky-800">
                  Prediction Output ({prediction.model_key} · {prediction.task_key})
                </p>
                {prediction.task_type === 'classification' ? (
                  <p className="mt-1 text-xl font-bold text-slate-900">
                    Probability: {(prediction.predicted_class === 1 ? 'Elevated Risk' : 'Lower Risk')} —{' '}
                    {(prediction.probability_positive * 100).toFixed(1)}%
                  </p>
                ) : (
                  <p className="mt-1 text-xl font-bold text-slate-900">
                    Estimated Length of Stay: {prediction.predicted_value} {prediction.unit}
                  </p>
                )}
              </div>
              <p className="max-w-md text-xs text-slate-700">{prediction.uncertainty_note}</p>
            </div>
            <p className="mt-2 text-[11px] text-slate-500">{prediction.disclaimer}</p>
          </div>
        )}
      </form>

      {/* Demographic Fairness, Sparsity Stress Test & Safety Validation */}
      {fairnessData && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-3">
            <h3 className="text-sm font-semibold text-slate-800">
              Demographic Fairness Audit (Biological Sex &amp; Age Groups)
            </h3>
            <p className="text-xs text-slate-500">
              Equal Opportunity TPR Gap — Sex: <span className="font-bold text-slate-800">{fairnessData.demographic_fairness.sex_equal_opportunity_tpr_gap}</span> · Age (&lt;65 vs &ge;65): <span className="font-bold text-slate-800">{fairnessData.demographic_fairness.age_equal_opportunity_tpr_gap}</span>
            </p>
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-600">
                <tr>
                  <th className="px-3 py-2">Subgroup</th>
                  <th className="px-3 py-2">N</th>
                  <th className="px-3 py-2">Accuracy</th>
                  <th className="px-3 py-2">TPR (Recall)</th>
                  <th className="px-3 py-2">F1</th>
                  <th className="px-3 py-2">ROC-AUC</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {[
                  ...Object.entries(fairnessData.demographic_fairness.by_sex || {}),
                  ...Object.entries(fairnessData.demographic_fairness.by_age || {}),
                ].map(([label, m]) => (
                  <tr key={label}>
                    <td className="px-3 py-2 font-semibold text-slate-800">{label}</td>
                    <td className="px-3 py-2">{m.samples}</td>
                    <td className="px-3 py-2">{m.accuracy}</td>
                    <td className="px-3 py-2">{m.recall_tpr}</td>
                    <td className="px-3 py-2">{m.f1_score}</td>
                    <td className="px-3 py-2 font-semibold text-sky-700">{m.roc_auc}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-slate-800">
                Data Sparsity Stress Test &amp; Adversarial Safety Validation
              </h3>
              <span className="rounded-full bg-teal-50 px-2.5 py-0.5 text-[11px] font-bold text-teal-700 ring-1 ring-teal-200">
                Safety Gate: {fairnessData.safety_adversarial_validation.pass_rate_pct}% ({fairnessData.safety_adversarial_validation.blocked_correctly}/{fairnessData.safety_adversarial_validation.total_cases})
              </span>
            </div>
            <p className="text-xs text-slate-500">
              Evaluates XGBoost resilience as random baseline lab missingness increases from 0% to 75%.
            </p>
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-600">
                <tr>
                  <th className="px-3 py-2">Simulated Missing Labs</th>
                  <th className="px-3 py-2">Accuracy</th>
                  <th className="px-3 py-2">F1-Score</th>
                  <th className="px-3 py-2">ROC-AUC</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {(fairnessData.sparsity_stress_test || []).map((row) => (
                  <tr key={row.simulated_missing_lab_rate}>
                    <td className="px-3 py-2 font-semibold text-slate-800">{row.simulated_missing_lab_rate}</td>
                    <td className="px-3 py-2">{row.accuracy}</td>
                    <td className="px-3 py-2">{row.f1_score}</td>
                    <td className="px-3 py-2 font-semibold text-teal-700">{row.roc_auc}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
