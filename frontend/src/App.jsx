import React from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import DashboardLayout from './layouts/DashboardLayout';
import Dashboard from './pages/Dashboard';
import MedicineDosageRecommender from './pages/MedicineDosageRecommender';
import DatasetExplorer from './pages/DatasetExplorer';
import AIAnalysis from './pages/AIAnalysis';
import MedicationAnalysis from './pages/MedicationAnalysis';
import ExplainableAI from './pages/ExplainableAI';
import GenAIAssistant from './pages/GenAIAssistant';
import About from './pages/About';

export default function App() {
  return (
    <BrowserRouter>
      <DashboardLayout>
        <Routes>
          <Route path="/" element={<MedicineDosageRecommender />} />
          <Route path="/recommend" element={<MedicineDosageRecommender />} />
          <Route path="/dashboard" element={<Dashboard />} />
          <Route path="/dataset" element={<DatasetExplorer />} />
          <Route path="/analysis" element={<AIAnalysis />} />
          <Route path="/medication" element={<MedicationAnalysis />} />
          <Route path="/explainability" element={<ExplainableAI />} />
          <Route path="/assistant" element={<GenAIAssistant />} />
          <Route path="/about" element={<About />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </DashboardLayout>
    </BrowserRouter>
  );
}
