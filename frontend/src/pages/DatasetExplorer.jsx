import React, { useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Search } from 'lucide-react';
import ResearchBanner from '../components/ResearchBanner';
import { ErrorState, LoadingState } from '../components/StatePanel';
import { fetchDatasetEda, fetchDatasetTables } from '../services/api';

export default function DatasetExplorer() {
  const [tablesData, setTablesData] = useState(null);
  const [eda, setEda] = useState(null);
  const [moduleFilter, setModuleFilter] = useState('');
  const [search, setSearch] = useState('');
  const [selectedTable, setSelectedTable] = useState(null);
  const [error, setError] = useState('');

  useEffect(() => {
    Promise.all([fetchDatasetTables(), fetchDatasetEda()])
      .then(([tData, eData]) => {
        setTablesData(tData);
        setEda(eData);
        if (tData.tables?.length) {
          setSelectedTable(tData.tables.find((t) => t.full_name === 'hosp.admissions') || tData.tables[0]);
        }
      })
      .catch((err) => setError(err.response?.data?.detail || err.message));
  }, []);

  if (error) return <ErrorState message={error} />;
  if (!tablesData || !eda) return <LoadingState />;

  const filteredTables = (tablesData.tables || []).filter((t) => {
    const matchMod = !moduleFilter || t.module === moduleFilter;
    const matchSearch =
      !search ||
      t.full_name.toLowerCase().includes(search.toLowerCase()) ||
      t.description.toLowerCase().includes(search.toLowerCase());
    return matchMod && matchSearch;
  });

  const missingData = Object.entries(eda.missing_values || {}).map(([name, info]) => ({
    name: name.replace('first_', ''),
    missing_pct: info.missing_pct,
  }));

  const diagData = (eda.top_diagnoses || []).slice(0, 10).map((d) => ({
    name: d.diagnosis.length > 32 ? `${d.diagnosis.slice(0, 30)}…` : d.diagnosis,
    count: d.count,
  }));

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-900">MIMIC-IV Dataset Explorer</h1>
        <p className="text-sm text-slate-600">
          Explore verified table schemas, data quality metrics, and distributions. Direct patient identifiers are never exposed.
        </p>
      </div>

      <ResearchBanner text="Privacy Notice: Aggregate schema, missingness, and clinical distributions are displayed without exposing subject_id or individual patient records." />

      {/* Filters */}
      <div className="flex flex-col gap-3 rounded-xl border border-slate-200 bg-white p-4 sm:flex-row sm:items-center">
        <div className="relative flex-1">
          <Search className="absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search MIMIC-IV tables (e.g. labevents, prescriptions, icustays)..."
            className="w-full rounded-lg border border-slate-300 py-2 pl-9 pr-3 text-sm focus:border-sky-500 focus:outline-none"
          />
        </div>
        <select
          value={moduleFilter}
          onChange={(e) => setModuleFilter(e.target.value)}
          className="rounded-lg border border-slate-300 px-3 py-2 text-sm focus:border-sky-500 focus:outline-none"
        >
          <option value="">All Modules ({tablesData.total_tables_found})</option>
          <option value="hosp">Hospital (hosp)</option>
          <option value="icu">ICU (icu)</option>
          <option value="root">Root Metadata</option>
        </select>
      </div>

      {/* Tables Master-Detail */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs max-h-[460px] overflow-y-auto">
          <h3 className="mb-3 text-sm font-semibold text-slate-800">
            Discovered Tables ({filteredTables.length})
          </h3>
          <div className="space-y-1.5">
            {filteredTables.map((t) => (
              <button
                key={t.full_name}
                onClick={() => setSelectedTable(t)}
                className={`w-full rounded-lg border px-3 py-2 text-left transition-colors ${
                  selectedTable?.full_name === t.full_name
                    ? 'border-sky-400 bg-sky-50'
                    : 'border-slate-100 hover:bg-slate-50'
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="text-sm font-semibold text-slate-800">{t.full_name}</span>
                  <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-600">
                    {t.rows.toLocaleString()} rows
                  </span>
                </div>
                <p className="mt-0.5 line-clamp-1 text-xs text-slate-500">{t.description}</p>
              </button>
            ))}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs lg:col-span-2">
          {selectedTable ? (
            <>
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-3">
                <div>
                  <h3 className="text-base font-bold text-slate-900">{selectedTable.full_name}</h3>
                  <p className="text-xs text-slate-600">{selectedTable.description}</p>
                </div>
                <div className="flex gap-2 text-xs">
                  <span className="rounded-md bg-sky-50 px-2.5 py-1 font-medium text-sky-700">
                    Rows: {selectedTable.rows.toLocaleString()}
                  </span>
                  <span className="rounded-md bg-teal-50 px-2.5 py-1 font-medium text-teal-700">
                    Cols: {selectedTable.columns_count}
                  </span>
                  <span className="rounded-md bg-slate-100 px-2.5 py-1 font-medium text-slate-700">
                    Duplicates: {selectedTable.duplicate_rows}
                  </span>
                </div>
              </div>

              <div className="mt-4 max-h-[340px] overflow-y-auto">
                <table className="w-full text-left text-xs">
                  <thead className="sticky top-0 bg-slate-50 text-slate-600">
                    <tr>
                      <th className="px-3 py-2 font-semibold">Column Name</th>
                      <th className="px-3 py-2 font-semibold">Type</th>
                      <th className="px-3 py-2 font-semibold">Missing (%)</th>
                      <th className="px-3 py-2 font-semibold">Unique Values</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {selectedTable.columns.map((c) => (
                      <tr key={c.name} className="hover:bg-slate-50">
                        <td className="px-3 py-2 font-mono font-medium text-slate-800">{c.name}</td>
                        <td className="px-3 py-2 text-slate-500">{c.dtype}</td>
                        <td className="px-3 py-2 text-slate-700">
                          {c.missing_count.toLocaleString()} ({c.missing_pct}%)
                        </td>
                        <td className="px-3 py-2 text-slate-700">{c.n_unique.toLocaleString()}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          ) : (
            <p className="text-sm text-slate-500">Select a table to inspect columns and data quality.</p>
          )}
        </div>
      </div>

      {/* Data Quality & Top Diagnoses Charts */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="text-sm font-semibold text-slate-800">First-24h Lab Feature Missingness (%)</h3>
          <p className="mb-3 text-xs text-slate-500">Observed missingness before median imputation inside ML pipelines</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={missingData} layout="vertical" margin={{ left: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis type="number" domain={[0, 100]} tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="name" width={110} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="missing_pct" name="Missing %" fill="#64748b" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <h3 className="text-sm font-semibold text-slate-800">Top Recorded ICD Diagnoses</h3>
          <p className="mb-3 text-xs text-slate-500">Most frequent diagnosis titles in hosp.diagnoses_icd</p>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={diagData} layout="vertical" margin={{ left: 10 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis type="number" tick={{ fontSize: 11 }} />
                <YAxis type="category" dataKey="name" width={190} tick={{ fontSize: 10 }} />
                <Tooltip />
                <Bar dataKey="count" name="Admissions" fill="#0284c7" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  );
}
