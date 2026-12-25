"""SHAP Explainable AI endpoints."""
import json
from fastapi import APIRouter, HTTPException

from app.config import settings
from app.explainability.shap_analysis import explain_single_prediction
from app.schemas.requests import PredictionInput

router = APIRouter(prefix="/api/explainability", tags=["Explainable AI"])


@router.get("/summary")
def get_shap_summary():
    """Return global SHAP importances, additivity checks, and anonymized test explanations."""
    path = settings.REPORTS_DIR / "shap_report.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="SHAP report not found.")
    return json.loads(path.read_text(encoding="utf-8"))


@router.post("/explain")
def explain_instance(payload: PredictionInput):
    """Compute local SHAP contributions for an interactive clinical feature profile."""
    if payload.task_key == "los_days" or payload.model_key == "ridge_regression":
        raise HTTPException(
            status_code=400,
            detail="Interactive SHAP explanation supports classification tasks ('prolonged_los', 'icu_admission') with 'logistic_regression', 'random_forest', or 'xgboost'.",
        )
    try:
        return explain_single_prediction(payload.task_key, payload.model_key, payload.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"SHAP explanation error: {exc}") from exc
