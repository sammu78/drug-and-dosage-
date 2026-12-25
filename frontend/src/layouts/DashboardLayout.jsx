import React, { useState } from 'react';
import { NavLink } from 'react-router-dom';
import {
  Activity,
  BarChart3,
  Bot,
  Database,
  Info,
  LayoutDashboard,
  Menu,
  Pill,
  Sparkles,
  Stethoscope,
  X,
} from 'lucide-react';

const NAV_ITEMS = [
  { to: '/', label: 'Drug & Dosage AI', icon: Stethoscope },
  { to: '/dashboard', label: 'Analytics Dashboard', icon: LayoutDashboard },
  { to: '/dataset', label: 'Dataset Explorer', icon: Database },
  { to: '/analysis', label: 'Model Evaluation', icon: BarChart3 },
  { to: '/medication', label: 'Medication Patterns', icon: Pill },
  { to: '/explainability', label: 'Explainable AI', icon: Sparkles },
  { to: '/assistant', label: 'GenAI Assistant', icon: Bot },
  { to: '/about', label: 'About & Base Paper', icon: Info },
];

export default function DashboardLayout({ children }) {
  const [mobileOpen, setMobileOpen] = useState(false);

  return (
    <div className="flex min-h-screen bg-slate-50 text-slate-900">
      {/* Mobile backdrop */}
      {mobileOpen && (
        <div
          className="fixed inset-0 z-20 bg-slate-900/30 lg:hidden"
          onClick={() => setMobileOpen(false)}
        />
      )}

      {/* Sidebar */}
      <aside
        className={`fixed inset-y-0 left-0 z-30 flex w-64 flex-col border-r border-slate-200 bg-white transition-transform duration-200 lg:static lg:translate-x-0 ${
          mobileOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="flex items-center justify-between border-b border-slate-200 px-5 py-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-gradient-to-br from-sky-600 to-teal-600 text-white shadow-xs">
              <Activity className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-base font-bold tracking-tight text-slate-900">MediFusion-X</h1>
              <p className="text-[11px] font-medium text-teal-700">MIMIC-IV Research AI</p>
            </div>
          </div>
          <button className="lg:hidden" onClick={() => setMobileOpen(false)}>
            <X className="h-5 w-5 text-slate-500" />
          </button>
        </div>

        <nav className="flex-1 space-y-1 p-3">
          {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === '/'}
              onClick={() => setMobileOpen(false)}
              className={({ isActive }) =>
                `flex items-center gap-3 rounded-lg px-3.5 py-2.5 text-sm font-medium transition-colors ${
                  isActive
                    ? 'bg-sky-50 text-sky-700 ring-1 ring-sky-200'
                    : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                }`
              }
            >
              <Icon className="h-4 w-4 shrink-0" />
              <span>{label}</span>
            </NavLink>
          ))}
        </nav>

        <div className="border-t border-slate-200 p-4 text-xs text-slate-500">
          <p className="font-semibold text-slate-700">Dataset: MIMIC-IV Demo v2.2</p>
          <p className="mt-0.5">100 Patients · 275 Admissions · Privacy Protected</p>
        </div>
      </aside>

      {/* Main content */}
      <div className="flex flex-1 flex-col min-w-0">
        <header className="sticky top-0 z-10 flex items-center justify-between border-b border-slate-200 bg-white/95 px-6 py-3.5 backdrop-blur-xs">
          <div className="flex items-center gap-3">
            <button
              onClick={() => setMobileOpen(true)}
              className="rounded-lg border border-slate-200 p-1.5 text-slate-600 lg:hidden"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div>
              <h2 className="text-sm font-semibold text-slate-800">
                Explainable Hybrid AI Framework for Outcome Prediction & Medication Pattern Analysis
              </h2>
            </div>
          </div>
          <span className="hidden rounded-full bg-teal-50 px-3 py-1 text-xs font-semibold text-teal-700 ring-1 ring-teal-200 sm:inline-block">
            Academic Research Prototype
          </span>
        </header>

        <main className="flex-1 p-5 sm:p-7 max-w-7xl w-full mx-auto space-y-6">{children}</main>
      </div>
    </div>
  );
}
