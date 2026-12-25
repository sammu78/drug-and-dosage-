"""RAG + GenAI Research Assistant API endpoints."""
from fastapi import APIRouter, HTTPException

from app.database import get_chat_history, init_db
from app.genai.assistant import answer_research_question
from app.genai.llm import is_live_llm_configured
from app.schemas.requests import AssistantQuery

router = APIRouter(prefix="/api/assistant", tags=["GenAI Assistant"])

SUGGESTED_QUESTIONS = [
    "Explain the MIMIC-IV dataset and cohort counts used in MediFusion-X.",
    "Compare the Logistic Regression, Random Forest, XGBoost, and PyTorch LSTM results.",
    "Which features influenced the ICU admission prediction most according to SHAP?",
    "What historical medication patterns and dosages were observed?",
    "Summarize the main research findings and limitations.",
]


@router.get("/status")
def get_assistant_status():
    init_db()
    return {
        "rag_engine": "LangChain + FAISS",
        "live_llm_configured": is_live_llm_configured(),
        "suggested_questions": SUGGESTED_QUESTIONS,
    }


@router.get("/history/{session_id}")
def get_session_history(session_id: str):
    init_db()
    return {"session_id": session_id, "history": get_chat_history(session_id)}


@router.post("/chat")
def chat_with_assistant(payload: AssistantQuery):
    try:
        return answer_research_question(payload.question, session_id=payload.session_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Assistant error: {exc}") from exc
