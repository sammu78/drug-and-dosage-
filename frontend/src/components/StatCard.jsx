import React from 'react';

export default function StatCard({ title, value, subtitle, accent = 'blue' }) {
  const accentMap = {
    blue: 'border-l-sky-600 text-sky-700',
    teal: 'border-l-teal-600 text-teal-700',
    indigo: 'border-l-indigo-600 text-indigo-700',
    amber: 'border-l-amber-500 text-amber-700',
  };

  return (
    <div className={`rounded-xl border border-slate-200 border-l-4 bg-white p-4 shadow-xs ${accentMap[accent] || accentMap.blue}`}>
      <p className="text-xs font-semibold uppercase tracking-wide text-slate-500">{title}</p>
      <p className="mt-1 text-2xl font-bold text-slate-900">{value}</p>
      {subtitle && <p className="mt-1 text-xs text-slate-600">{subtitle}</p>}
    </div>
  );
}
