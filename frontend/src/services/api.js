import axios from 'axios';

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000').replace(/\/$/, '');

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 30000,
  headers: {
    'Content-Type': 'application/json',
  },
});

export const getReportImageUrl = (filename) => `${API_BASE_URL}/reports/${filename}`;

export const fetchHealth = async () => (await apiClient.get('/health')).data;
export const fetchDashboardOverview = async () => (await apiClient.get('/api/dashboard/overview')).data;
export const fetchDatasetTables = async (params = {}) => (await apiClient.get('/api/dataset/tables', { params })).data;
export const fetchDatasetEda = async () => (await apiClient.get('/api/dataset/eda')).data;
export const fetchModelEvaluation = async () => (await apiClient.get('/api/analysis/evaluation')).data;
export const fetchFairnessAudit = async () => (await apiClient.get('/api/analysis/fairness')).data;
export const runModelPrediction = async (payload) => (await apiClient.post('/api/analysis/predict', payload)).data;
export const fetchMedicationAnalysis = async (params = {}) => (await apiClient.get('/api/medication/analysis', { params })).data;
export const fetchRecommenderMeta = async () => (await apiClient.get('/api/medication/recommender-meta')).data;
export const recommendMedicationAndDosage = async (payload) =>
  (await apiClient.post('/api/medication/recommend', payload)).data;
export const recommendBySymptoms = async (payload) =>
  (await apiClient.post('/api/medication/symptom-recommend', payload)).data;
export const simulateCounterfactual = async (baseline, counterfactual) =>
  (await apiClient.post('/api/medication/simulate', { baseline, counterfactual })).data;
export const fetchShapSummary = async () => (await apiClient.get('/api/explainability/summary')).data;
export const explainInstance = async (payload) => (await apiClient.post('/api/explainability/explain', payload)).data;
export const fetchAssistantStatus = async () => (await apiClient.get('/api/assistant/status')).data;
export const fetchAssistantHistory = async (sessionId) => (await apiClient.get(`/api/assistant/history/${sessionId}`)).data;
export const askAssistant = async (question, sessionId = 'default') =>
  (await apiClient.post('/api/assistant/chat', { question, session_id: sessionId })).data;
