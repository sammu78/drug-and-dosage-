"""Phase 6: Global, local, and cross-model SHAP explainability with additivity verification."""
import json
from typing import Any, Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb

from app.config import settings
from app.data.feature_engineering import BASE_FEATURE_COLUMNS, FEATURE_LABELS, build_feature_matrix
from app.database import init_db, save_analysis_metadata
from app.ml.model_registry import load_model_artifact


def _compute_shap_for_pipeline(artifact: Dict[str, Any], X_train: pd.DataFrame, X_eval: pd.DataFrame):
    """Extract underlying estimator and transformed features to compute exact/consistent SHAP values."""
    pipe = artifact["pipeline"]
    model_key = artifact["model_key"]
    feature_cols = artifact["feature_cols"]

    imputer = pipe.named_steps["imputer"]
    X_train_imp = pd.DataFrame(imputer.transform(X_train[feature_cols]), columns=feature_cols)
    X_eval_imp = pd.DataFrame(imputer.transform(X_eval[feature_cols]), columns=feature_cols)

    if model_key == "logistic_regression":
        scaler = pipe.named_steps["scaler"]
        X_train_scaled = scaler.transform(X_train_imp.values)
        X_eval_scaled = scaler.transform(X_eval_imp.values)
        clf = pipe.named_steps["clf"]
        explainer = shap.LinearExplainer(clf, X_train_scaled)
        raw_vals = explainer.shap_values(X_eval_scaled)
        base_val = float(np.atleast_1d(explainer.expected_value)[0])
        shap_matrix = np.asarray(raw_vals, dtype=float)
        X_display = X_eval_imp
        margin_preds = clf.decision_function(X_eval_scaled)
        max_additivity_err = float(np.max(np.abs(margin_preds - (base_val + shap_matrix.sum(axis=1)))))
    elif model_key == "random_forest":
        clf = pipe.named_steps["clf"]
        explainer = shap.TreeExplainer(clf)
        raw_vals = explainer.shap_values(X_eval_imp.values)
        if isinstance(raw_vals, list):
            shap_matrix = np.asarray(raw_vals[1], dtype=float)
            base_val = float(np.atleast_1d(explainer.expected_value)[1])
        elif np.asarray(raw_vals).ndim == 3:
            shap_matrix = np.asarray(raw_vals, dtype=float)[:, :, 1]
            base_val = float(np.atleast_1d(explainer.expected_value)[1])
        else:
            shap_matrix = np.asarray(raw_vals, dtype=float)
            base_val = float(np.atleast_1d(explainer.expected_value)[0])
        X_display = X_eval_imp
        probs = clf.predict_proba(X_eval_imp.values)[:, 1]
        max_additivity_err = float(np.max(np.abs(probs - (base_val + shap_matrix.sum(axis=1)))))
    else:  # xgboost native exact TreeSHAP (avoids SHAP base_score '[5E-1]' parser bug in XGBoost >=2.1/3.x)
        clf = pipe.named_steps["clf"]
        dmat = xgb.DMatrix(X_eval_imp.values, feature_names=feature_cols)
        contribs = clf.get_booster().predict(dmat, pred_contribs=True)
        shap_matrix = np.asarray(contribs[:, :-1], dtype=float)
        base_val = float(contribs[0, -1])
        X_display = X_eval_imp
        margin_preds = clf.predict(X_eval_imp.values, output_margin=True)
        max_additivity_err = float(np.max(np.abs(margin_preds - (base_val + shap_matrix.sum(axis=1)))))

    return shap_matrix, base_val, X_display, round(max_additivity_err, 8)


def run_shap_analysis() -> Dict[str, Any]:
    """Generate global importance, local explanations, plots, and consistency checks across models."""
    cohort_df = pd.read_csv(settings.PROCESSED_DIR / "cohort_admissions.csv")
    split_info = json.loads((settings.PROCESSED_DIR / "patient_split.json").read_text(encoding="utf-8"))

    train_df = cohort_df[cohort_df["hadm_id"].isin(split_info["train_hadm_ids"])].reset_index(drop=True)
    test_df = cohort_df[cohort_df["hadm_id"].isin(split_info["test_hadm_ids"])].reset_index(drop=True)

    X_train, feature_cols = build_feature_matrix(train_df)
    X_test, _ = build_feature_matrix(test_df)

    tasks_out: Dict[str, Any] = {}
    generated_plots: List[str] = []

    for task_key in ["prolonged_los", "icu_admission"]:
        task_models: Dict[str, Any] = {}
        comparison_top_features: Dict[str, List[Dict[str, Any]]] = {}

        for model_key in ["logistic_regression", "random_forest", "xgboost"]:
            artifact = load_model_artifact(task_key, model_key)
            shap_matrix, base_val, X_disp, add_err = _compute_shap_for_pipeline(artifact, X_train, X_test)

            mean_abs = np.mean(np.abs(shap_matrix), axis=0)
            importance_list = sorted(
                [
                    {
                        "feature": col,
                        "label": FEATURE_LABELS.get(col, col),
                        "mean_abs_shap": round(float(val), 5),
                    }
                    for col, val in zip(feature_cols, mean_abs)
                ],
                key=lambda x: x["mean_abs_shap"],
                reverse=True,
            )
            comparison_top_features[model_key] = importance_list[:6]

            # Save SHAP bar + summary plots for primary tree models & logistic regression
            plot_name = f"shap_global_{task_key}_{model_key}.png"
            _save_global_shap_plot(importance_list[:10], task_key, model_key, plot_name)
            generated_plots.append(plot_name)

            if model_key in ("random_forest", "xgboost"):
                beeswarm_name = f"shap_summary_{task_key}_{model_key}.png"
                _save_beeswarm_plot(shap_matrix, X_disp, feature_cols, task_key, model_key, beeswarm_name)
                generated_plots.append(beeswarm_name)

            # Build sample anonymized individual test explanations (no subject_id or hadm_id exposed)
            probs = artifact["pipeline"].predict_proba(X_test[feature_cols])[:, 1]
            y_true = test_df[task_key].astype(int).values
            sample_explanations = []
            for idx in range(min(5, len(test_df))):
                contribs = sorted(
                    [
                        {
                            "feature": col,
                            "label": FEATURE_LABELS.get(col, col),
                            "value": None if pd.isna(X_disp.iloc[idx][col]) else round(float(X_disp.iloc[idx][col]), 2),
                            "shap_value": round(float(shap_matrix[idx, j]), 5),
                        }
                        for j, col in enumerate(feature_cols)
                    ],
                    key=lambda x: abs(x["shap_value"]),
                    reverse=True,
                )
                sample_explanations.append(
                    {
                        "sample_index": idx + 1,
                        "actual_outcome": int(y_true[idx]),
                        "predicted_probability": round(float(probs[idx]), 4),
                        "base_value": round(base_val, 5),
                        "top_contributions": contribs[:8],
                    }
                )

            task_models[model_key] = {
                "global_importance": importance_list,
                "additivity_max_error": add_err,
                "additivity_verified": bool(add_err < 1e-4),
                "sample_explanations": sample_explanations,
            }

        tasks_out[task_key] = {
            "models": task_models,
            "model_comparison_top_features": comparison_top_features,
        }

    report = {
        "disclaimer": (
            "SHAP explanations quantify how input features shift the trained model's mathematical output. "
            "They do not prove clinical causation or medical responsibility."
        ),
        "generated_plots": generated_plots,
        "tasks": tasks_out,
    }

    with open(settings.REPORTS_DIR / "shap_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    init_db()
    save_analysis_metadata("shap_explainability", "explainability", report)
    return report


def explain_single_prediction(task_key: str, model_key: str, input_features: Dict[str, Any]) -> Dict[str, Any]:
    """Compute local SHAP feature contributions for an interactive user-submitted profile."""
    cohort_df = pd.read_csv(settings.PROCESSED_DIR / "cohort_admissions.csv")
    split_info = json.loads((settings.PROCESSED_DIR / "patient_split.json").read_text(encoding="utf-8"))
    train_df = cohort_df[cohort_df["hadm_id"].isin(split_info["train_hadm_ids"])].reset_index(drop=True)
    X_train, feature_cols = build_feature_matrix(train_df)

    row = {col: input_features.get(col) for col in BASE_FEATURE_COLUMNS}
    X_single, _ = build_feature_matrix(pd.DataFrame([row]))
    X_single = X_single[feature_cols]

    artifact = load_model_artifact(task_key, model_key)
    shap_matrix, base_val, X_disp, _ = _compute_shap_for_pipeline(artifact, X_train, X_single)
    prob = float(artifact["pipeline"].predict_proba(X_single)[0][1])

    contributions = sorted(
        [
            {
                "feature": col,
                "label": FEATURE_LABELS.get(col, col),
                "value": None if pd.isna(X_disp.iloc[0][col]) else round(float(X_disp.iloc[0][col]), 2),
                "shap_value": round(float(shap_matrix[0, j]), 5),
                "direction": "increases_risk" if shap_matrix[0, j] >= 0 else "decreases_risk",
            }
            for j, col in enumerate(feature_cols)
        ],
        key=lambda x: abs(x["shap_value"]),
        reverse=True,
    )

    top_pos = [c["label"] for c in contributions if c["shap_value"] > 0][:3]
    top_neg = [c["label"] for c in contributions if c["shap_value"] < 0][:2]
    plain_summary = (
        f"For this input profile, the model estimated a {prob * 100:.1f}% probability. "
        + (f"Features pushing the score higher: {', '.join(top_pos)}. " if top_pos else "")
        + (f"Features pulling the score lower: {', '.join(top_neg)}. " if top_neg else "")
        + "Note: SHAP describes model behavior, not clinical causation."
    )

    return {
        "task_key": task_key,
        "model_key": model_key,
        "predicted_probability": round(prob, 4),
        "base_value": round(base_val, 5),
        "contributions": contributions,
        "plain_english_explanation": plain_summary,
    }


def _save_global_shap_plot(items: List[Dict[str, Any]], task_key: str, model_key: str, filename: str) -> None:
    ordered = list(reversed(items))
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.barh([x["label"] for x in ordered], [x["mean_abs_shap"] for x in ordered], color="#0284c7")
    ax.set_title(f"Global SHAP Importance: {task_key} ({model_key})")
    ax.set_xlabel("Mean |SHAP value|")
    plt.tight_layout()
    plt.savefig(settings.REPORTS_DIR / filename, dpi=140)
    plt.close()


def _save_beeswarm_plot(
    shap_matrix: np.ndarray, X_disp: pd.DataFrame, feature_cols: List[str], task_key: str, model_key: str, filename: str
) -> None:
    plt.figure(figsize=(9, 5))
    renamed = X_disp.rename(columns={c: FEATURE_LABELS.get(c, c) for c in feature_cols})
    shap.summary_plot(shap_matrix, renamed, max_display=10, show=False)
    plt.title(f"SHAP Summary Plot: {task_key} ({model_key})")
    plt.tight_layout()
    plt.savefig(settings.REPORTS_DIR / filename, dpi=140, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    res = run_shap_analysis()
    for tk, tv in res["tasks"].items():
        print(f"\n=== SHAP Task: {tk} ===")
        for mk, mv in tv["models"].items():
            top3 = [f"{x['feature']} ({x['mean_abs_shap']})" for x in mv["global_importance"][:3]]
            print(f"  {mk}: additivity_verified={mv['additivity_verified']} (err={mv['additivity_max_error']}), top3={top3}")
