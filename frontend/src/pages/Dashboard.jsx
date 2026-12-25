import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { Stethoscope } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import ResearchBanner from '../components/ResearchBanner';
import StatCard from '../components/StatCard';
import { ErrorState, LoadingState } from '../components/StatePanel';
import { fetchDashboardOverview } from '../services/api';

const PIE_COLORS = ['#0284c7', '#0d9488', '#f59e0b', '#6366f1'];

export default function Dashboard() {
  const [data, setData] = useState(null);
  const [error, setError] = useState('');

  useEffect(() => {
    fetchDashboardOverview()
      .then(setData)
      .catch((err) => setError(err.response?.data?.detail || err.message));
  }, []);

  if (error) return <ErrorState message={error} />;
  if (!data) return <LoadingState />;

  const cc = data.cohort_counts || {};
  const admTypes = Object.entries(data.admissions?.admission_type_counts || {}).map(([name, count]) => ({
    name: name.length > 20 ? `${name.slice(0, 18)}…` : name,
    count,
  }));
  const losHist = data.admissions?.los_histogram || [];
  const outcomeData = [
    { name: 'LOS < 7 Days', count: cc.non_prolonged_los_count || 0 },
    { name: 'LOS >= 7 Days', count: cc.prolonged_los_count || 0 },
    { name: 'ICU Stay', count: cc.icu_admission_count || 0 },
    { name: 'Mortality', count: cc.hospital_mortality_count || 0 },
  ];

  const mlClassRows = (data.ml_comparison || []).filter((r) => r.task_type === 'classification');

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-col gap-1">
          <h1 className="text-2xl font-bold text-slate-900">{data.project_name} Research Dashboard</h1>
          <p className="text-sm text-slate-600">{data.subtitle}</p>
        </div>
        <Link
          to="/recommend"
          className="inline-flex items-center gap-2 rounded-lg bg-gradient-to-r from-sky-600 to-teal-600 px-4 py-2.5 text-sm font-semibold text-white shadow-xs hover:opacity-95"
        >
          <Stethoscope className="h-4 w-4" />
          <span>Medicine &amp; Dosage AI</span>
        </Link>
      </div>

      <ResearchBanner text={data.disclaimer} />

      {/* KPI Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <StatCard
          title="MIMIC-IV Patients"
          value={cc.unique_patients}
          subtitle={`${data.dataset_overview?.total_tables || 0} authorized tables inspected`}
          accent="blue"
        />
        <StatCard
          title="Hospital Admissions"
          value={cc.total_admissions}
          subtitle={`Median LOS: ${data.admissions?.los_days_median} days`}
          accent="teal"
        />
        <StatCard
          title="ICU Stay Rate"
          value={`${Math.round(((cc.icu_admission_count || 0) / (cc.total_admissions || 1)) * 100)}%`}
          subtitle={`${cc.icu_admission_count} admissions with ICU stay`}
          accent="indigo"
        />
        <StatCard
          title="Prolonged LOS (>=7d)"
          value={cc.prolonged_los_count}
          subtitle={`${cc.hospital_mortality_count} in-hospital deaths recorded`}
          accent="amber"
        />
      </div>

      {/* Charts Row 1: Admission & LOS Distributions */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="text-sm font-semibold text-slate-800">Admission Type Distribution</h3>
          <p className="mb-4 text-xs text-slate-500">Observed across 275 MIMIC-IV hospital admissions</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={admTypes} layout="vertical" margin={{ left: 20, right: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis type="number" tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="name" width={135} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="count" fill="#0284c7" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="text-sm font-semibold text-slate-800">Length-of-Stay (Days) Distribution</h3>
          <p className="mb-4 text-xs text-slate-500">Capped at 30 days for visual clarity (mean: {data.admissions?.los_days_mean}d)</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={losHist}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="range" tick={{ fontSize: 10 }} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="count" fill="#0d9488" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Charts Row 2: Outcomes, Top Medications, ML Comparison */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="text-sm font-semibold text-slate-800">Hospital Outcome Distribution</h3>
          <p className="mb-3 text-xs text-slate-500">Counts across 275 admissions</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie data={outcomeData} dataKey="count" nameKey="name" cx="50%" cy="50%" outerRadius={80} label>
                  {outcomeData.map((_, idx) => (
                    <Cell key={idx} fill={PIE_COLORS[idx % PIE_COLORS.length]} />
                  ))}
                </Pie>
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
              </PieChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs lg:col-span-2">
          <h3 className="text-sm font-semibold text-slate-800">Top Historical Medications (Observational)</h3>
          <p className="mb-3 text-xs text-slate-500">Most frequently recorded orders in hosp.prescriptions</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={(data.top_medications || []).slice(0, 8)}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="drug" tick={{ fontSize: 10 }} interval={0} angle={-15} textAnchor="end" height={55} />
                <YAxis tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="order_count" name="Orders" fill="#0d9488" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Model Comparison & Key Findings */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="text-sm font-semibold text-slate-800">ML Classification Comparison (ROC-AUC)</h3>
          <p className="mb-3 text-xs text-slate-500">Patient-disjoint held-out test set evaluation</p>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={mlClassRows}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="model" tick={{ fontSize: 11 }} />
                <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: '12px' }} />
                <Bar dataKey="roc_auc" name="ROC-AUC" fill="#0284c7" radius={[4, 4, 0, 0]} />
                <Bar dataKey="f1_score" name="F1-Score" fill="#0d9488" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="text-sm font-semibold text-slate-800">Key Analytical Findings</h3>
          <ul className="mt-3 space-y-3 text-sm text-slate-700">
            {(data.key_findings || []).map((item, idx) => (
              <li key={idx} className="flex items-start gap-2.5 rounded-lg bg-slate-50 p-3">
                <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-sky-100 text-xs font-bold text-sky-700">
                  {idx + 1}
                </span>
                <span>{item}</span>
              </li>
            ))}
          </ul>
        </div>
      </div>
    </div>
  );
}
