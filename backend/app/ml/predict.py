"""Phase 4: Interactive ML prediction service using validated feature inputs."""
from typing import Any, Dict, List
import pandas as pd

from app.data.feature_engineering import BASE_FEATURE_COLUMNS, build_feature_matrix
from app.ml.model_registry import load_model_artifact


def run_prediction(task_key: str, model_key: str, input_features: Dict[str, Any]) -> Dict[str, Any]:
    """Run inference for a single research profile using a saved ML pipeline."""
    artifact = load_model_artifact(task_key, model_key)
    pipeline = artifact["pipeline"]
    feature_cols: List[str] = artifact["feature_cols"]

    # Build single-row raw frame aligned to preprocessing expectations
    row = {col: input_features.get(col) for col in BASE_FEATURE_COLUMNS}
    X_df, _ = build_feature_matrix(pd.DataFrame([row]))
    X_df = X_df[feature_cols]

    task_type = artifact["task_type"]
    result: Dict[str, Any] = {
        "task_key": task_key,
        "model_key": model_key,
        "task_type": task_type,
        "features_used": {col: (None if pd.isna(X_df.iloc[0][col]) else round(float(X_df.iloc[0][col]), 3)) for col in feature_cols},
        "disclaimer": (
            "Research outcome prediction only. Trained on retrospective MIMIC-IV demo admissions "
            "(100 patients). Not a clinical diagnosis or treatment directive."
        ),
    }

    if task_type == "classification":
        pred_label = int(pipeline.predict(X_df)[0])
        prob_pos = float(pipeline.predict_proba(X_df)[0][1])
        result["predicted_class"] = pred_label
        result["probability_positive"] = round(prob_pos, 4)
        result["probability_negative"] = round(1.0 - prob_pos, 4)
        result["uncertainty_note"] = _uncertainty_note(prob_pos)
    else:
        pred_val = max(0.0, float(pipeline.predict(X_df)[0]))
        result["predicted_value"] = round(pred_val, 2)
        result["unit"] = "days"
        result["uncertainty_note"] = "Continuous estimate on small retrospective demo cohort; evaluate alongside clinical context."

    return result


def _uncertainty_note(prob_pos: float) -> str:
    margin = abs(prob_pos - 0.5)
    if margin < 0.12:
        return "High uncertainty: predicted probability is close to the 0.50 decision boundary."
    if margin < 0.25:
        return "Moderate confidence: interpret cautiously given retrospective cohort size (N=275 admissions)."
    return "Stronger model separation, though retrospective demo cohort limits generalizability."
