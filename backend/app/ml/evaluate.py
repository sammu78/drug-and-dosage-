"""Phase 4: Model evaluation metrics and error analysis helpers."""
from typing import Any, Dict, List
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over predicted probabilities."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(mask):
            acc_bin = float(np.mean(y_true[mask]))
            conf_bin = float(np.mean(y_prob[mask]))
            ece += (float(np.sum(mask)) / n) * abs(acc_bin - conf_bin)
    return round(float(ece), 4)


def evaluate_classifier(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> Dict[str, Any]:
    """Compute full classification metrics, ECE calibration, and error analysis breakdown."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
    try:
        auc = round(float(roc_auc_score(y_true, y_prob)), 4)
    except ValueError:
        auc = None

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": auc,
        "ece": compute_ece(y_true, y_prob),
        "confusion_matrix": {
            "labels": ["Negative (0)", "Positive (1)"],
            "matrix": cm,
        },
        "error_analysis": {
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
            "false_positive_rate": round(float(fp / max(1, fp + tn)), 4),
            "false_negative_rate": round(float(fn / max(1, fn + tp)), 4),
            "mean_predicted_prob_positive": round(float(np.mean(y_prob[y_true == 1])) if (y_true == 1).any() else 0.0, 4),
            "mean_predicted_prob_negative": round(float(np.mean(y_prob[y_true == 0])) if (y_true == 0).any() else 0.0, 4),
        },
    }


def evaluate_regressor(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """Compute regression evaluation metrics (MAE, RMSE, R2)."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
    }


def summarize_model_comparison(results: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Flatten task/model metrics into a table-friendly list."""
    rows: List[Dict[str, Any]] = []
    for task_key, task_info in results.get("tasks", {}).items():
        for model_name, metrics in task_info.get("models", {}).items():
            row = {
                "task": task_key,
                "task_label": task_info["task_label"],
                "task_type": task_info["task_type"],
                "model": model_name,
            }
            row.update(metrics)
            rows.append(row)
    return rows
