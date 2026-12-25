import React, { useEffect, useState } from 'react';
import { Activity, AlertTriangle, CheckCircle2, Pill, Printer, Search, ShieldAlert, Sparkles, Stethoscope } from 'lucide-react';
import ResearchBanner from '../components/ResearchBanner';
import { ErrorState, LoadingState } from '../components/StatePanel';
import { recommendBySymptoms, simulateCounterfactual } from '../services/api';

const SYMPTOM_PRESETS = [
  {
    name: 'Fever & Body Pain',
    symptoms_query: 'fever, body pain, headache',
    age_years: 34,
    weight_kg: 68,
    gender_male: 1,
    creatinine: 0.9,
    glucose: 105,
    potassium: 4.2,
    platelets: 240,
    is_pregnant: false,
    allergies: '',
    current_medications: '',
  },
  {
    name: 'Bacterial Infection / Pneumonia',
    symptoms_query: 'bacterial infection, pneumonia, cough, fever',
    age_years: 48,
    weight_kg: 72,
    gender_male: 1,
    creatinine: 1.1,
    glucose: 120,
    potassium: 4.3,
    platelets: 210,
    is_pregnant: false,
    allergies: '',
    current_medications: '',
  },
  {
    name: 'Diabetes + Hyperglycemia',
    symptoms_query: 'type 2 diabetes, high blood sugar',
    age_years: 60,
    weight_kg: 76,
    gender_male: 1,
    creatinine: 1.1,
    glucose: 245,
    potassium: 4.3,
    platelets: 230,
    is_pregnant: false,
    allergies: '',
    current_medications: '',
  },
  {
    name: 'HTN + Hyperkalemia (Safety Block)',
    symptoms_query: 'hypertension, high blood pressure',
    age_years: 66,
    weight_kg: 74,
    gender_male: 1,
    creatinine: 1.9,
    glucose: 112,
    potassium: 5.9,
    platelets: 205,
    is_pregnant: false,
    allergies: '',
    current_medications: 'Spironolactone',
  },
  {
    name: 'Acidity / Acid Reflux',
    symptoms_query: 'acidity, heartburn, acid reflux',
    age_years: 40,
    weight_kg: 65,
    gender_male: 0,
    creatinine: 0.8,
    glucose: 98,
    potassium: 4.1,
    platelets: 250,
    is_pregnant: false,
    allergies: '',
    current_medications: '',
  },
  {
    name: 'Allergy / Sneezing',
    symptoms_query: 'allergy, sneezing, itching',
    age_years: 28,
    weight_kg: 60,
    gender_male: 0,
    creatinine: 0.8,
    glucose: 95,
    potassium: 4.0,
    platelets: 260,
    is_pregnant: false,
    allergies: '',
    current_medications: '',
  },
];

export default function MedicineDosageRecommender() {
  const [form, setForm] = useState(SYMPTOM_PRESETS[0]);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  // Digital-Twin Counterfactual Simulation State
  const [simCreatinine, setSimCreatinine] = useState(2.4);
  const [simPotassium, setSimPotassium] = useState(5.8);
  const [simGlucose, setSimGlucose] = useState(62);
  const [simWeight, setSimWeight] = useState(68);
  const [simResult, setSimResult] = useState(null);
  const [simLoading, setSimLoading] = useState(false);

  const buildPayload = (targetForm) => ({
    symptoms_query: targetForm.symptoms_query.trim(),
    age_years: Number(targetForm.age_years),
    weight_kg: targetForm.weight_kg === '' ? null : Number(targetForm.weight_kg),
    gender_male: Number(targetForm.gender_male),
    creatinine: targetForm.creatinine === '' ? null : Number(targetForm.creatinine),
    glucose: targetForm.glucose === '' ? null : Number(targetForm.glucose),
    potassium: targetForm.potassium === '' ? null : Number(targetForm.potassium),
    platelets: targetForm.platelets === '' ? null : Number(targetForm.platelets),
    is_pregnant: Boolean(targetForm.is_pregnant),
    allergies: targetForm.allergies ? targetForm.allergies.split(',').map((s) => s.trim()).filter(Boolean) : [],
    current_medications: targetForm.current_medications
      ? targetForm.current_medications.split(',').map((s) => s.trim()).filter(Boolean)
      : [],
    top_k: 8,
  });

  const runSearch = async (targetForm) => {
    if (!targetForm.symptoms_query.trim()) return;
    setLoading(true);
    setError('');
    setSimResult(null);
    try {
      const res = await recommendBySymptoms(buildPayload(targetForm));
      setResult(res);
      setSimCreatinine(targetForm.creatinine === '' ? 2.4 : Number(targetForm.creatinine));
      setSimPotassium(targetForm.potassium === '' ? 4.3 : Number(targetForm.potassium));
      setSimGlucose(targetForm.glucose === '' ? 110 : Number(targetForm.glucose));
      setSimWeight(targetForm.weight_kg === '' ? 68 : Number(targetForm.weight_kg));
    } catch (err) {
      setError(err.response?.data?.detail || err.message);
    } finally {
      setLoading(false);
    }
  };

  const runSimulation = async () => {
    setSimLoading(true);
    setError('');
    try {
      const baseline = buildPayload(form);
      const counterfactual = {
        ...baseline,
        creatinine: Number(simCreatinine),
        potassium: Number(simPotassium),
        glucose: Number(simGlucose),
        weight_kg: Number(simWeight),
      };
      const simRes = await simulateCounterfactual(baseline, counterfactual);
      setSimResult(simRes);
    } catch (err) {
      setError(err.response?.data?.detail || err.message);
    } finally {
      setSimLoading(false);
    }
  };

  useEffect(() => {
    runSearch(SYMPTOM_PRESETS[0]);
  }, []);

  const applyPreset = (preset) => {
    setForm(preset);
    runSearch(preset);
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Symptom &amp; Patient-Factor Medicine + Dosage AI</h1>
        <p className="text-sm text-slate-600">
          Enter patient symptoms or condition along with age, weight, sex, labs, and allergies to match Indian commercial medicines (11,825 formulations), age/weight/renal CrCl dosages, and MIMIC-IV ML + SHAP insights.
        </p>
      </div>

      <ResearchBanner text="Clinical Decision-Support Reference Only: Matches symptoms across 11,825 Indian commercial medicines, 3,029 disease/weight/renal dosing rules, and MIMIC-IV ML models with deterministic safety gating. Requires licensed clinician review; not an autonomous prescription." />

      {error && <ErrorState message={error} />}

      {/* One-Click Presets */}
      <div className="flex flex-wrap items-center gap-2">
        <span className="text-xs font-semibold uppercase text-slate-500 mr-1">Quick Symptom Vignettes:</span>
        {SYMPTOM_PRESETS.map((p) => (
          <button
            key={p.name}
            type="button"
            onClick={() => applyPreset(p)}
            className="rounded-full border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:border-sky-400 hover:bg-sky-50"
          >
            {p.name}
          </button>
        ))}
      </div>

      {/* Patient Intake Form */}
      <form
        onSubmit={(e) => {
          e.preventDefault();
          runSearch(form);
        }}
        className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-4"
      >
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-6">
          <div className="lg:col-span-3">
            <label className="block text-xs font-semibold uppercase text-slate-500">
              Symptoms / Clinical Condition *
            </label>
            <div className="relative mt-1">
              <Search className="absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
              <input
                type="text"
                required
                value={form.symptoms_query}
                onChange={(e) => setForm({ ...form, symptoms_query: e.target.value })}
                placeholder="e.g. fever, body pain, cough, acidity, diabetes, hypertension, UTI..."
                className="w-full rounded-lg border border-slate-300 py-2 pl-9 pr-3 text-sm font-medium focus:border-sky-500 focus:outline-none"
              />
            </div>
          </div>

          <div>
            <label className="block text-xs font-semibold uppercase text-slate-500">Age (Years)</label>
            <input
              type="number"
              step="0.5"
              min={0.1}
              max={120}
              required
              value={form.age_years}
              onChange={(e) => setForm({ ...form, age_years: e.target.value })}
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            />
          </div>

          <div>
            <label className="block text-xs font-semibold uppercase text-slate-500">Weight (kg)</label>
            <input
              type="number"
              step="0.5"
              min={2}
              max={300}
              value={form.weight_kg}
              onChange={(e) => setForm({ ...form, weight_kg: e.target.value })}
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            />
          </div>

          <div>
            <label className="block text-xs font-semibold uppercase text-slate-500">Sex</label>
            <select
              value={form.gender_male}
              onChange={(e) => setForm({ ...form, gender_male: Number(e.target.value) })}
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-sm"
            >
              <option value={1}>Male</option>
              <option value={0}>Female</option>
            </select>
          </div>
        </div>

        {/* Major Labs & Clinical Factors */}
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
          <div>
            <label className="block text-[11px] font-medium text-slate-600">Creatinine (mg/dL)</label>
            <input
              type="number"
              step="0.1"
              value={form.creatinine}
              onChange={(e) => setForm({ ...form, creatinine: e.target.value })}
              placeholder="Optional"
              className="mt-1 w-full rounded-md border border-slate-300 px-2.5 py-1.5 text-sm"
            />
          </div>
          <div>
            <label className="block text-[11px] font-medium text-slate-600">Blood Glucose (mg/dL)</label>
            <input
              type="number"
              step="1"
              value={form.glucose}
              onChange={(e) => setForm({ ...form, glucose: e.target.value })}
              placeholder="Optional"
              className="mt-1 w-full rounded-md border border-slate-300 px-2.5 py-1.5 text-sm"
            />
          </div>
          <div>
            <label className="block text-[11px] font-medium text-slate-600">Potassium (mEq/L)</label>
            <input
              type="number"
              step="0.1"
              value={form.potassium}
              onChange={(e) => setForm({ ...form, potassium: e.target.value })}
              placeholder="Optional"
              className="mt-1 w-full rounded-md border border-slate-300 px-2.5 py-1.5 text-sm"
            />
          </div>
          <div>
            <label className="block text-[11px] font-medium text-slate-600">Platelets (K/uL)</label>
            <input
              type="number"
              step="1"
              value={form.platelets}
              onChange={(e) => setForm({ ...form, platelets: e.target.value })}
              placeholder="Optional"
              className="mt-1 w-full rounded-md border border-slate-300 px-2.5 py-1.5 text-sm"
            />
          </div>
          <div>
            <label className="block text-[11px] font-medium text-slate-600">Allergies (comma-sep)</label>
            <input
              type="text"
              value={form.allergies}
              onChange={(e) => setForm({ ...form, allergies: e.target.value })}
              placeholder="e.g. penicillin, nsaid"
              className="mt-1 w-full rounded-md border border-slate-300 px-2.5 py-1.5 text-sm"
            />
          </div>
          <div>
            <label className="block text-[11px] font-medium text-slate-600">Current Meds (comma-sep)</label>
            <input
              type="text"
              value={form.current_medications}
              onChange={(e) => setForm({ ...form, current_medications: e.target.value })}
              placeholder="e.g. Spironolactone"
              className="mt-1 w-full rounded-md border border-slate-300 px-2.5 py-1.5 text-sm"
            />
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3">
          <label className="inline-flex items-center gap-2 text-xs font-medium text-slate-700 cursor-pointer">
            <input
              type="checkbox"
              checked={Boolean(form.is_pregnant)}
              onChange={(e) => setForm({ ...form, is_pregnant: e.target.checked })}
              className="rounded border-slate-300 text-sky-600"
            />
            <span>Patient is Pregnant (enables Category X teratogenicity safety screening)</span>
          </label>
          <button
            type="submit"
            disabled={loading}
            className="flex items-center gap-2 rounded-lg bg-gradient-to-r from-sky-600 to-teal-600 px-5 py-2.5 text-sm font-semibold text-white shadow-xs hover:opacity-95 disabled:opacity-60"
          >
            <Stethoscope className="h-4 w-4" />
            <span>{loading ? 'Evaluating Indian Formulary & Safety...' : 'Recommend Medicine & Dosage'}</span>
          </button>
        </div>
      </form>

      {loading && !result && <LoadingState message="Matching symptoms across 11,825 Indian medicines and clinical dosing rules..." />}

      {/* Results */}
      {result && (
        <div className="space-y-6">
          {/* Patient Renal & Summary Bar */}
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-white px-5 py-4">
            <div>
              <p className="text-xs font-semibold uppercase text-slate-500">Matched Query</p>
              <p className="text-base font-bold text-slate-900">"{result.symptoms_query}"</p>
            </div>
            <div className="flex flex-wrap gap-2.5 text-xs">
              <div className="rounded-lg bg-slate-100 px-3 py-1.5">
                <span className="text-slate-500">Age / Weight: </span>
                <span className="font-bold text-slate-800">
                  {result.patient_factors.age_years}y / {result.patient_factors.weight_kg ?? 'N/A'}kg
                </span>
              </div>
              <div className="rounded-lg bg-sky-50 px-3 py-1.5 text-sky-900 border border-sky-200">
                <span>CKD-EPI eGFR: </span>
                <span className="font-bold">
                  {result.patient_factors.egfr_ckd_epi_2021 !== null
                    ? `${result.patient_factors.egfr_ckd_epi_2021} mL/min/1.73m²`
                    : 'Not Provided'}
                </span>
              </div>
              <div className="rounded-lg bg-teal-50 px-3 py-1.5 text-teal-900 border border-teal-200">
                <span>Cockcroft-Gault CrCl: </span>
                <span className="font-bold">
                  {result.patient_factors.crcl_cockcroft_gault !== null
                    ? `${result.patient_factors.crcl_cockcroft_gault} mL/min`
                    : 'Not Provided'}
                </span>
              </div>
              <button
                type="button"
                onClick={() => window.print()}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 font-semibold text-slate-700 hover:bg-slate-50 print:hidden"
              >
                <Printer className="h-3.5 w-3.5" />
                <span>Print Clinical Summary</span>
              </button>
            </div>
          </div>

          {/* Section 1: Indian Medicines Catalogue + Age/Weight/Renal Dosing */}
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <h2 className="flex items-center gap-2 text-lg font-bold text-slate-900">
                <Pill className="h-5 w-5 text-teal-600" />
                <span>Recommended Indian Commercial Medicines &amp; Dosages</span>
              </h2>
              <span className="text-xs text-slate-500">
                Searched {result.catalogue_stats?.indian_medicines_total?.toLocaleString()} Indian formulations
              </span>
            </div>

            {result.indian_medicines_recommendations.length === 0 ? (
              <div className="rounded-xl border border-slate-200 bg-white p-6 text-sm text-slate-600">
                No direct matches found for that phrase. Try clinical terms like "fever", "bacterial infection", "diabetes", "hypertension", "acid reflux", or "allergy".
              </div>
            ) : (
              <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                {result.indian_medicines_recommendations.map((rec, idx) => {
                  const sStatus = rec.safety.status;
                  const badgeStyle =
                    sStatus === 'SAFE'
                      ? 'bg-teal-50 text-teal-700 border-teal-200'
                      : sStatus === 'CAUTION'
                      ? 'bg-amber-50 text-amber-700 border-amber-200'
                      : 'bg-rose-50 text-rose-700 border-rose-200';

                  return (
                    <div key={idx} className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-3">
                      <div className="flex items-start justify-between gap-2">
                        <div>
                          <h3 className="text-base font-bold text-slate-900">{rec.medicine_name}</h3>
                          <p className="text-xs font-medium text-sky-700">{rec.generic_composition}</p>
                        </div>
                        <span className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[11px] font-semibold shrink-0 ${badgeStyle}`}>
                          {sStatus === 'SAFE' && <CheckCircle2 className="h-3 w-3" />}
                          {sStatus === 'CAUTION' && <AlertTriangle className="h-3 w-3" />}
                          {(sStatus === 'CONTRAINDICATED' || sStatus === 'MORE_INFO_NEEDED') && <ShieldAlert className="h-3 w-3" />}
                          {sStatus}
                        </span>
                      </div>

                      <div className="rounded-lg bg-slate-50 p-3 text-xs space-y-1">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="text-slate-500 font-medium">Recommended Dosage ({rec.route}):</span>
                          {rec.recommended_dose ? (
                            <span className="text-sm font-bold text-teal-700">{rec.recommended_dose}</span>
                          ) : (
                            <span className="text-xs font-bold text-rose-700">WITHHELD BY SAFETY GATE</span>
                          )}
                        </div>
                        <p className="text-[11px] text-slate-600">
                          <span className="font-semibold">Basis:</span> {rec.calculation_basis} ·{' '}
                          <span className="text-slate-500">{rec.dose_source}</span>
                        </p>
                        {rec.renal_adjustment_note && (
                          <p className="text-[11px] font-semibold text-amber-700">{rec.renal_adjustment_note}</p>
                        )}
                      </div>

                      <div className="text-xs text-slate-600 space-y-1">
                        <p>
                          <span className="font-semibold text-slate-700">Indication / Uses:</span> {rec.indication_uses}
                        </p>
                        {rec.brand_alternatives?.length > 0 && (
                          <p>
                            <span className="font-semibold text-slate-700">Alternative Indian Brands:</span>{' '}
                            {rec.brand_alternatives.join(', ')}
                          </p>
                        )}
                        {rec.side_effects && (
                          <p className="text-[11px] text-slate-500">
                            <span className="font-semibold text-slate-600">Reported Side Effects:</span> {rec.side_effects}
                          </p>
                        )}
                      </div>

                      {rec.safety.blocks.map((b, i) => (
                        <div key={i} className="rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800">
                          {b}
                        </div>
                      ))}
                      {rec.safety.warnings.map((w, i) => (
                        <div key={i} className="rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-800">
                          {w}
                        </div>
                      ))}
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          {/* Section 2: MIMIC-IV ML + TreeSHAP Insights (when symptoms match a MIMIC-IV cohort) */}
          {result.mimic_ml_recommendations?.length > 0 && (
            <div className="space-y-3 pt-2 border-t border-slate-200">
              <h2 className="flex items-center gap-2 text-lg font-bold text-slate-900">
                <Sparkles className="h-5 w-5 text-sky-600" />
                <span>MIMIC-IV Inpatient ML + TreeSHAP Dosage Insights ({result.matched_mimic_cohort})</span>
              </h2>
              <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
                {result.mimic_ml_recommendations.map((mrec) => (
                  <div key={mrec.drug} className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs space-y-2 text-xs">
                    <div className="flex items-center justify-between">
                      <span className="text-sm font-bold text-slate-900">{mrec.drug}</span>
                      <span className="font-semibold text-sky-700">{(mrec.candidate_probability * 100).toFixed(1)}% score</span>
                    </div>
                    <p className="text-slate-600">
                      ML Dose:{' '}
                      {mrec.recommended_dose !== null ? (
                        <span className="font-bold text-teal-700">
                          {mrec.recommended_dose} {mrec.unit} ({mrec.route})
                        </span>
                      ) : (
                        <span className="font-bold text-rose-700">WITHHELD</span>
                      )}
                    </p>
                    <p className="text-[11px] text-slate-500">MIMIC-IV IQR: {mrec.historical_iqr_range}</p>
                    {mrec.shap_contributions?.length > 0 && (
                      <p className="rounded bg-sky-50/70 px-2 py-1 text-[11px] text-sky-900">
                        <span className="font-semibold">Doctor Summary: </span>
                        Primary driver is{' '}
                        <span className="font-semibold">
                          {mrec.shap_contributions[0].label.replace('Pre-Decision ', '')}
                        </span>{' '}
                        ({mrec.shap_contributions[0].shap_contribution >= 0 ? 'increases' : 'reduces'} predicted dose by{' '}
                        {Math.abs(mrec.shap_contributions[0].shap_contribution)} {mrec.unit}).
                      </p>
                    )}
                    {mrec.shap_contributions?.slice(0, 3).map((sc) => (
                      <div key={sc.feature} className="flex justify-between bg-slate-50 px-2 py-1 rounded text-[11px]">
                        <span>{sc.label.replace('Pre-Decision ', '')}</span>
                        <span className={`font-mono font-semibold ${sc.shap_contribution >= 0 ? 'text-teal-700' : 'text-amber-700'}`}>
                          {sc.shap_contribution >= 0 ? `+${sc.shap_contribution}` : sc.shap_contribution}
                        </span>
                      </div>
                    ))}
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Section 3: Digital-Twin Counterfactual "What-If" Simulator */}
          <div className="rounded-xl border border-indigo-200 bg-white p-5 shadow-xs space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="flex items-center gap-2 text-base font-bold text-slate-900">
                  <Activity className="h-5 w-5 text-indigo-600" />
                  <span>Digital-Twin Counterfactual Simulator (&ldquo;What-If&rdquo; Physiological Perturbation)</span>
                </h2>
                <p className="text-xs text-slate-600">
                  Modify renal function, potassium, glucose, or weight to simulate how safety gates, dosages, and clinical acuity risk respond.
                </p>
              </div>
              <button
                type="button"
                onClick={runSimulation}
                disabled={simLoading}
                className="rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-700 disabled:opacity-60"
              >
                {simLoading ? 'Simulating Twin...' : 'Run Counterfactual Simulation'}
              </button>
            </div>

            <div className="grid grid-cols-2 gap-4 sm:grid-cols-4 text-xs">
              <div>
                <label className="flex justify-between font-medium text-slate-700">
                  <span>Simulated Creatinine</span>
                  <span className="font-mono font-bold text-indigo-700">{simCreatinine} mg/dL</span>
                </label>
                <input
                  type="range"
                  min={0.5}
                  max={5.0}
                  step={0.1}
                  value={simCreatinine}
                  onChange={(e) => setSimCreatinine(Number(e.target.value))}
                  className="mt-1.5 w-full accent-indigo-600"
                />
              </div>
              <div>
                <label className="flex justify-between font-medium text-slate-700">
                  <span>Simulated Potassium</span>
                  <span className="font-mono font-bold text-indigo-700">{simPotassium} mEq/L</span>
                </label>
                <input
                  type="range"
                  min={2.5}
                  max={7.0}
                  step={0.1}
                  value={simPotassium}
                  onChange={(e) => setSimPotassium(Number(e.target.value))}
                  className="mt-1.5 w-full accent-indigo-600"
                />
              </div>
              <div>
                <label className="flex justify-between font-medium text-slate-700">
                  <span>Simulated Glucose</span>
                  <span className="font-mono font-bold text-indigo-700">{simGlucose} mg/dL</span>
                </label>
                <input
                  type="range"
                  min={40}
                  max={400}
                  step={5}
                  value={simGlucose}
                  onChange={(e) => setSimGlucose(Number(e.target.value))}
                  className="mt-1.5 w-full accent-indigo-600"
                />
              </div>
              <div>
                <label className="flex justify-between font-medium text-slate-700">
                  <span>Simulated Weight</span>
                  <span className="font-mono font-bold text-indigo-700">{simWeight} kg</span>
                </label>
                <input
                  type="range"
                  min={35}
                  max={140}
                  step={1}
                  value={simWeight}
                  onChange={(e) => setSimWeight(Number(e.target.value))}
                  className="mt-1.5 w-full accent-indigo-600"
                />
              </div>
            </div>

            {simResult && (
              <div className="space-y-3 border-t border-slate-100 pt-4">
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-3 text-xs">
                  <div className="rounded-lg bg-slate-50 p-3">
                    <p className="text-slate-500">Renal Clearance Shift (eGFR)</p>
                    <p className="mt-1 text-sm font-bold text-slate-900">
                      {simResult.baseline_factors.egfr_ckd_epi_2021 ?? 'N/A'} →{' '}
                      <span className="text-indigo-700">{simResult.simulated_factors.egfr_ckd_epi_2021 ?? 'N/A'} mL/min/1.73m²</span>
                    </p>
                  </div>
                  <div className="rounded-lg bg-slate-50 p-3">
                    <p className="text-slate-500">Cockcroft-Gault CrCl Shift</p>
                    <p className="mt-1 text-sm font-bold text-slate-900">
                      {simResult.baseline_factors.crcl_cockcroft_gault ?? 'N/A'} →{' '}
                      <span className="text-indigo-700">{simResult.simulated_factors.crcl_cockcroft_gault ?? 'N/A'} mL/min</span>
                    </p>
                  </div>
                  <div className="rounded-lg bg-slate-50 p-3">
                    <p className="text-slate-500">XGBoost Clinical Acuity / ICU Risk</p>
                    <p className="mt-1 text-sm font-bold text-slate-900">
                      {(simResult.acuity_risk.baseline_probability * 100).toFixed(1)}% →{' '}
                      <span className="text-indigo-700">{(simResult.acuity_risk.simulated_probability * 100).toFixed(1)}%</span>{' '}
                      <span className={`font-mono ${simResult.acuity_risk.delta_percentage_points >= 0 ? 'text-rose-700' : 'text-teal-700'}`}>
                        ({simResult.acuity_risk.delta_percentage_points >= 0 ? `+${simResult.acuity_risk.delta_percentage_points}` : simResult.acuity_risk.delta_percentage_points}%)
                      </span>
                    </p>
                  </div>
                </div>

                <div className="overflow-x-auto">
                  <table className="w-full text-left text-xs">
                    <thead className="bg-slate-50 text-slate-600">
                      <tr>
                        <th className="px-3 py-2">Medicine</th>
                        <th className="px-3 py-2">Baseline Safety</th>
                        <th className="px-3 py-2">Simulated Safety</th>
                        <th className="px-3 py-2">Baseline Dose</th>
                        <th className="px-3 py-2">Simulated Dose / Renal Note</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {simResult.drug_deltas.map((d) => (
                        <tr key={d.medicine_name} className={d.changed ? 'bg-amber-50/50' : ''}>
                          <td className="px-3 py-2 font-semibold text-slate-800">{d.medicine_name}</td>
                          <td className="px-3 py-2">{d.baseline_status}</td>
                          <td className={`px-3 py-2 font-semibold ${d.simulated_status === 'CONTRAINDICATED' ? 'text-rose-700' : d.simulated_status === 'CAUTION' ? 'text-amber-700' : 'text-teal-700'}`}>
                            {d.simulated_status}
                          </td>
                          <td className="px-3 py-2">{d.baseline_dose}</td>
                          <td className="px-3 py-2">
                            <span className="font-medium">{d.simulated_dose}</span>
                            {d.simulated_renal_note && <p className="text-[11px] text-amber-700">{d.simulated_renal_note}</p>}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
