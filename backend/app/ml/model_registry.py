"""Phase 4: Model artifact loading and registry metadata."""
import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import settings


def get_model_path(task_name: str, model_key: str) -> Path:
    return settings.MODELS_DIR / f"{task_name}__{model_key}.pkl"


def save_model_artifact(task_name: str, model_key: str, artifact: Dict[str, Any]) -> Path:
    path = get_model_path(task_name, model_key)
    with open(path, "wb") as f:
        pickle.dump(artifact, f)
    return path


def load_model_artifact(task_name: str, model_key: str) -> Dict[str, Any]:
    path = get_model_path(task_name, model_key)
    if not path.exists():
        raise FileNotFoundError(f"Trained model artifact not found: {path}")
    with open(path, "rb") as f:
        return pickle.load(f)


def list_available_models() -> Dict[str, Any]:
    report_path = settings.REPORTS_DIR / "ml_evaluation_report.json"
    if not report_path.exists():
        return {"tasks": {}, "comparison_table": []}
    with open(report_path, "r", encoding="utf-8") as f:
        return json.load(f)
