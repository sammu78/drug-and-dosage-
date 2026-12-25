import React from 'react';
import { AlertCircle, Loader2 } from 'lucide-react';

export function LoadingState({ message = 'Loading verified MIMIC-IV analytics...' }) {
  return (
    <div className="flex flex-col items-center justify-center rounded-xl border border-slate-200 bg-white py-14 text-slate-600">
      <Loader2 className="h-7 w-7 animate-spin text-sky-600" />
      <p className="mt-3 text-sm font-medium">{message}</p>
    </div>
  );
}

export function ErrorState({ message }) {
  return (
    <div className="flex items-start gap-3 rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-800">
      <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-red-600" />
      <div>
        <p className="font-semibold">Unable to load data</p>
        <p className="mt-0.5 text-red-700">{message}</p>
      </div>
    </div>
  );
}
