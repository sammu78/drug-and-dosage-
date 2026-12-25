import React, { useEffect, useState } from 'react';
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import ResearchBanner from '../components/ResearchBanner';
import StatCard from '../components/StatCard';
import { ErrorState, LoadingState } from '../components/StatePanel';
import { fetchMedicationAnalysis } from '../services/api';

export default function MedicationAnalysis() {
  const [data, setData] = useState(null);
  const [diagGroup, setDiagGroup] = useState('Heart Failure');
  const [search, setSearch] = useState('');
  const [error, setError] = useState('');

  const loadMeds = (group, q) => {
    fetchMedicationAnalysis({ diagnosis_group: group, search: q || undefined })
      .then(setData)
      .catch((err) => setError(err.response?.data?.detail || err.message));
  };

  useEffect(() => {
    loadMeds(diagGroup, '');
  }, []);

  if (error) return <ErrorState message={error} />;
  if (!data) return <LoadingState />;

  const dq = data.data_quality || {};
  const diagGroups = Object.keys(data.medications_by_diagnosis_group || {});
  const selectedDiagMeds = (data.medications_by_diagnosis_group || {})[diagGroup] || [];

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">Historical Medication Pattern Analysis</h1>
        <p className="text-sm text-slate-600">
          Observational study of recorded inpatient orders, dosages, routes, and outcome associations in MIMIC-IV.
        </p>
      </div>

      <ResearchBanner text={data.disclaimer} />

      {/* Quality KPIs */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard title="Prescription Orders" value={dq.total_prescription_records?.toLocaleString()} subtitle={`${dq.unique_admissions_with_rx} admissions`} accent="teal" />
        <StatCard title="Unique Medications" value={dq.unique_drug_names} subtitle="Recorded in hosp.prescriptions" accent="blue" />
        <StatCard title="Median Order Duration" value={`${dq.median_prescription_duration_hours} hrs`} subtitle={`${dq.valid_duration_records?.toLocaleString()} valid intervals`} accent="indigo" />
        <StatCard title="Non-Numeric Doses" value={dq.non_numeric_dose_count?.toLocaleString()} subtitle="Excluded from numeric stats (not fabricated)" accent="amber" />
      </div>

      {/* Filter Bar */}
      <div className="flex flex-col gap-3 rounded-xl border border-slate-200 bg-white p-4 sm:flex-row sm:items-center">
        <input
          type="text"
          value={search}
          onChange={(e) => {
            setSearch(e.target.value);
            loadMeds(diagGroup, e.target.value);
          }}
          placeholder="Filter medications or dosage table by drug name..."
          className="flex-1 rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-sky-500 focus:outline-none"
        />
        <select
          value={diagGroup}
          onChange={(e) => setDiagGroup(e.target.value)}
          className="rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-sky-500 focus:outline-none"
        >
          {diagGroups.map((g) => (
            <option key={g} value={g}>
              Diagnosis Group: {g}
            </option>
          ))}
        </select>
      </div>

      {/* Charts: Top Medications & Routes */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="text-sm font-semibold text-slate-800">Most Frequently Recorded Medications (Historical)</h3>
          <div className="mt-3 h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={(data.top_medications || []).slice(0, 10)} layout="vertical" margin={{ left: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis type="number" tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="drug" width={145} tick={{ fontSize: 10 }} />
                <Tooltip />
                <Bar dataKey="order_count" name="Orders" fill="#0d9488" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="text-sm font-semibold text-slate-800">Recorded Administration Routes</h3>
          <div className="mt-3 h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={(data.route_distributions || []).slice(0, 8)}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="route" tick={{ fontSize: 11 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="count" name="Orders" fill="#0284c7" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Historical Dosage Distributions Table */}
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
        <h3 className="text-sm font-semibold text-slate-800">Observed Historical Dosage Distributions (Not Prescribing Targets)</h3>
        <p className="mb-3 text-xs text-slate-500">Summary statistics computed strictly from valid numeric dose_val_rx entries.</p>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-50 text-slate-600">
              <tr>
                <th className="px-3 py-2 font-semibold">Medication</th>
                <th className="px-3 py-2 font-semibold">Unit</th>
                <th className="px-3 py-2 font-semibold">Valid Orders</th>
                <th className="px-3 py-2 font-semibold">Min</th>
                <th className="px-3 py-2 font-semibold">P25</th>
                <th className="px-3 py-2 font-semibold">Median</th>
                <th className="px-3 py-2 font-semibold">Mean</th>
                <th className="px-3 py-2 font-semibold">P75</th>
                <th className="px-3 py-2 font-semibold">Max</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {(data.dosage_distributions || []).map((d) => (
                <tr key={d.drug} className="hover:bg-slate-50">
                  <td className="px-3 py-2 font-semibold text-slate-800">{d.drug}</td>
                  <td className="px-3 py-2 text-slate-600">{d.unit}</td>
                  <td className="px-3 py-2">{d.valid_numeric_orders}</td>
                  <td className="px-3 py-2">{d.min_dose}</td>
                  <td className="px-3 py-2">{d.p25_dose}</td>
                  <td className="px-3 py-2 font-semibold text-teal-700">{d.median_dose}</td>
                  <td className="px-3 py-2">{d.mean_dose}</td>
                  <td className="px-3 py-2">{d.p75_dose}</td>
                  <td className="px-3 py-2">{d.max_dose}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Diagnosis Group Patterns & Outcome Associations */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="text-sm font-semibold text-slate-800">Observed Drugs in Diagnosis Group: {diagGroup}</h3>
          <div className="mt-3 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-600">
                <tr>
                  <th className="px-3 py-2">Medication</th>
                  <th className="px-3 py-2">Orders</th>
                  <th className="px-3 py-2">Unique Admissions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {selectedDiagMeds.map((m) => (
                  <tr key={m.drug}>
                    <td className="px-3 py-2 font-medium text-slate-800">{m.drug}</td>
                    <td className="px-3 py-2">{m.order_count}</td>
                    <td className="px-3 py-2">{m.unique_admissions}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-3">
          <h3 className="text-sm font-semibold text-slate-800">Historical Medication Intensity vs Outcomes (Observational)</h3>
          <p className="text-xs text-slate-500">
            Pearson correlation (unique drugs vs LOS days):{' '}
            <span className="font-semibold text-slate-800">
              r = {data.outcome_associations?.correlation_unique_drugs_vs_los_days}
            </span>{' '}
            (reflects higher care complexity during longer stays, not causation).
          </p>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-slate-600">
                <tr>
                  <th className="px-3 py-2">Cohort</th>
                  <th className="px-3 py-2">Admissions</th>
                  <th className="px-3 py-2">Median Unique Drugs</th>
                  <th className="px-3 py-2">Median Total Orders</th>
                  <th className="px-3 py-2">Median IV Orders</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {[...(data.outcome_associations?.by_prolonged_los || []), ...(data.outcome_associations?.by_icu_stay || [])].map(
                  (row) => (
                    <tr key={row.group}>
                      <td className="px-3 py-2 font-semibold text-slate-800">{row.group}</td>
                      <td className="px-3 py-2">{row.admissions}</td>
                      <td className="px-3 py-2">{row.median_unique_drugs}</td>
                      <td className="px-3 py-2">{row.median_total_orders}</td>
                      <td className="px-3 py-2">{row.median_iv_orders}</td>
                    </tr>
                  )
                )}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
