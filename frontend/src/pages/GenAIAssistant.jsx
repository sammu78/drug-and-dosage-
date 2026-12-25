import React, { useEffect, useState } from 'react';
import { Bot, Send, Sparkles, User } from 'lucide-react';
import ResearchBanner from '../components/ResearchBanner';
import { ErrorState } from '../components/StatePanel';
import { askAssistant, fetchAssistantHistory, fetchAssistantStatus } from '../services/api';

const SESSION_ID = 'medifusion_research_session';

export default function GenAIAssistant() {
  const [status, setStatus] = useState(null);
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [sending, setSending] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    Promise.all([fetchAssistantStatus(), fetchAssistantHistory(SESSION_ID)])
      .then(([st, hist]) => {
        setStatus(st);
        setMessages(hist.history || []);
      })
      .catch((err) => setError(err.response?.data?.detail || err.message));
  }, []);

  const sendQuestion = async (questionText) => {
    const q = questionText.trim();
    if (!q || sending) return;
    setError('');
    setInput('');
    setMessages((prev) => [...prev, { role: 'user', content: q, citations: [] }]);
    setSending(true);
    try {
      const res = await askAssistant(q, SESSION_ID);
      setMessages(res.history || []);
    } catch (err) {
      setError(err.response?.data?.detail || err.message);
    } finally {
      setSending(false);
    }
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-slate-900">GenAI + RAG Research Assistant</h1>
          <p className="text-sm text-slate-600">
            Ask questions grounded in verified MIMIC-IV analytics and FAISS-indexed research documents.
          </p>
        </div>
        {status && (
          <span
            className={`rounded-full px-3 py-1 text-xs font-semibold ${
              status.live_llm_configured
                ? 'bg-teal-50 text-teal-700 ring-1 ring-teal-200'
                : 'bg-sky-50 text-sky-700 ring-1 ring-sky-200'
            }`}
          >
            {status.live_llm_configured ? 'Live LLM + FAISS RAG Active' : 'Verified Analytics + FAISS RAG Active'}
          </span>
        )}
      </div>

      <ResearchBanner text="Strict Grounding Guarantee: The assistant only reports verified statistics from processed MIMIC-IV outputs and retrieved documents. It never fabricates data or generates prescriptions." />

      {error && <ErrorState message={error} />}

      {/* Suggested Questions */}
      {status?.suggested_questions && (
        <div className="flex flex-wrap gap-2">
          {status.suggested_questions.map((sq, idx) => (
            <button
              key={idx}
              onClick={() => sendQuestion(sq)}
              disabled={sending}
              className="flex items-center gap-1.5 rounded-full border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:border-sky-400 hover:bg-sky-50"
            >
              <Sparkles className="h-3 w-3 text-teal-600" />
              <span>{sq}</span>
            </button>
          ))}
        </div>
      )}

      {/* Chat Window */}
      <div className="flex flex-col rounded-xl border border-slate-200 bg-white shadow-xs h-[520px]">
        <div className="flex-1 overflow-y-auto p-5 space-y-4">
          {messages.length === 0 ? (
            <div className="flex h-full flex-col items-center justify-center text-center text-slate-500">
              <Bot className="h-10 w-10 text-sky-600 mb-2" />
              <p className="text-sm font-semibold text-slate-700">Ask MediFusion-X Assistant</p>
              <p className="mt-1 max-w-md text-xs">
                Click one of the suggested research questions above or type your own query about MIMIC-IV tables, ML/DL models, SHAP, or historical medications.
              </p>
            </div>
          ) : (
            messages.map((m, idx) => (
              <div key={idx} className={`flex gap-3 ${m.role === 'user' ? 'justify-end' : 'justify-start'}`}>
                {m.role !== 'user' && (
                  <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-teal-100 text-teal-700">
                    <Bot className="h-4 w-4" />
                  </div>
                )}
                <div
                  className={`max-w-3xl rounded-xl px-4 py-3 text-sm ${
                    m.role === 'user'
                      ? 'bg-sky-600 text-white'
                      : 'border border-slate-200 bg-slate-50 text-slate-800'
                  }`}
                >
                  <div className="whitespace-pre-wrap leading-relaxed">{m.content}</div>
                  {m.citations && m.citations.length > 0 && (
                    <div className="mt-3 border-t border-slate-200 pt-2">
                      <p className="text-[11px] font-semibold uppercase text-slate-500">Retrieved Source Citations</p>
                      <div className="mt-1.5 flex flex-wrap gap-1.5">
                        {m.citations.map((c, cIdx) => (
                          <span
                            key={cIdx}
                            title={c.excerpt}
                            className="rounded-md bg-white px-2 py-0.5 text-[11px] font-medium text-sky-700 ring-1 ring-slate-200"
                          >
                            {c.source} (score: {c.score})
                          </span>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
                {m.role === 'user' && (
                  <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-sky-100 text-sky-700">
                    <User className="h-4 w-4" />
                  </div>
                )}
              </div>
            ))
          )}
          {sending && (
            <div className="flex items-center gap-2 text-xs text-slate-500">
              <Bot className="h-4 w-4 animate-pulse text-teal-600" />
              <span>Retrieving FAISS context and verifying analytics...</span>
            </div>
          )}
        </div>

        {/* Input Form */}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            sendQuestion(input);
          }}
          className="flex gap-2 border-t border-slate-200 p-3 bg-slate-50/70"
        >
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask about MIMIC-IV dataset, XGBoost vs LSTM, SHAP features, or medication patterns..."
            className="flex-1 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm focus:border-sky-500 focus:outline-none"
          />
          <button
            type="submit"
            disabled={sending || !input.trim()}
            className="flex items-center gap-1.5 rounded-lg bg-sky-600 px-4 py-2 text-sm font-semibold text-white hover:bg-sky-700 disabled:opacity-50"
          >
            <Send className="h-4 w-4" />
            <span>Send</span>
          </button>
        </form>
      </div>
    </div>
  );
}
