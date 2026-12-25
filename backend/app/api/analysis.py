"""AI Analysis endpoints: ML/DL model metrics, comparisons, and validated single-profile predictions."""
import json
from fastapi import APIRouter, HTTPException

from app.config import settings
from app.data.feature_engineering import BASE_FEATURE_COLUMNS, FEATURE_LABELS
from app.ml.model_registry import list_available_models
from app.ml.predict import run_prediction
from app.schemas.requests import PredictionInput

router = APIRouter(prefix="/api/analysis", tags=["AI Analysis"])


@router.get("/evaluation")
def get_model_evaluation():
    """Return full ML and DL evaluation metrics, confusion matrices, and error analysis."""
    ml_report = list_available_models()
    dl_path = settings.REPORTS_DIR / "dl_evaluation_report.json"
    dl_report = json.loads(dl_path.read_text(encoding="utf-8")) if dl_path.exists() else {}

    return {
        "ml": ml_report,
        "dl": dl_report,
        "features": [
            {"key": col, "label": FEATURE_LABELS.get(col, col)}
            for col in BASE_FEATURE_COLUMNS
            if col not in ("bun_creatinine_ratio", "abnormal_lab_ratio")
        ],
    }


@router.get("/fairness")
def get_fairness_and_validation():
    """Return demographic fairness (sex/age), sparsity stress test, and safety adversarial validation."""
    path = settings.REPORTS_DIR / "fairness_and_validation_report.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Fairness & validation report not generated yet.")
    return json.loads(path.read_text(encoding="utf-8"))


@router.post("/predict")
def predict_outcome(payload: PredictionInput):
    """Run outcome prediction using a trained ML model and validated clinical research features."""
    try:
        if payload.task_key == "los_days" and payload.model_key == "logistic_regression":
            raise HTTPException(
                status_code=400,
                detail="Use 'ridge_regression', 'random_forest', or 'xgboost' for continuous los_days regression.",
            )
        if payload.task_key != "los_days" and payload.model_key == "ridge_regression":
            raise HTTPException(
                status_code=400,
                detail="Use 'logistic_regression', 'random_forest', or 'xgboost' for classification tasks.",
            )
        return run_prediction(payload.task_key, payload.model_key, payload.model_dump())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction error: {exc}") from exc
