import React from 'react';
import { ShieldAlert } from 'lucide-react';

export default function ResearchBanner({ text }) {
  return (
    <div className="flex items-start gap-3 rounded-xl border border-teal-200 bg-teal-50/80 px-4 py-3 text-sm text-teal-950">
      <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-teal-700" />
      <p className="leading-relaxed">
        <span className="font-semibold">Academic Research Boundary: </span>
        {text ||
          'MediFusion-X analyzes retrospective MIMIC-IV Demo v2.2 records for healthcare AI research only. It does not diagnose patients, prescribe medications, or replace qualified clinicians.'}
      </p>
    </div>
  );
}
