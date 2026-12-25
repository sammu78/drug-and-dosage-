"""Phase 4: Train and compare Logistic Regression, Random Forest, and XGBoost using patient-level splits."""
import json
from typing import Any, Dict
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from app.config import settings
from app.data.feature_engineering import BASE_FEATURE_COLUMNS, build_feature_matrix
from app.database import init_db, save_analysis_metadata, save_model_experiment
from app.ml.evaluate import evaluate_classifier, evaluate_regressor, summarize_model_comparison
from app.ml.model_registry import save_model_artifact


CLASSIFICATION_TASKS = {
    "prolonged_los": {
        "label": "Prolonged Hospital Stay (LOS >= 7 Days)",
        "target_col": "prolonged_los",
        "description": "Predicts whether an admission lasts >= 7 days using only first-24h baseline labs and admission characteristics.",
    },
    "icu_admission": {
        "label": "ICU Admission / Transfer Risk",
        "target_col": "icu_admission",
        "description": "Predicts whether an admission involves an ICU stay using only first-24h baseline labs and admission characteristics.",
    },
}

REGRESSION_TASKS = {
    "los_days": {
        "label": "Hospital Length of Stay (Days)",
        "target_col": "los_days",
        "description": "Predicts continuous hospital length of stay in days from first-24h baseline labs and admission features.",
    }
}


def train_all_ml_models() -> Dict[str, Any]:
    """Train classification and regression models with strict patient-disjoint GroupShuffleSplit."""
    cohort_path = settings.PROCESSED_DIR / "cohort_admissions.csv"
    if not cohort_path.exists():
        raise FileNotFoundError("cohort_admissions.csv not found. Run Phase 3 preprocessing first.")

    df = pd.read_csv(cohort_path)
    X, feature_cols = build_feature_matrix(df)
    groups = df["subject_id"].values

    # Patient-level train/test split (shared across tasks for consistent test patient cohort)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=settings.RANDOM_STATE)
    train_idx, test_idx = next(gss.split(X, df["prolonged_los"], groups=groups))

    train_patients = set(groups[train_idx])
    test_patients = set(groups[test_idx])
    assert len(train_patients.intersection(test_patients)) == 0, "Patient leakage detected in split!"

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    train_groups = groups[train_idx]

    # Persist split indices for Phase 5 Deep Learning so ML and DL are compared on the exact same patients
    split_info = {
        "train_hadm_ids": [int(x) for x in df.iloc[train_idx]["hadm_id"].tolist()],
        "test_hadm_ids": [int(x) for x in df.iloc[test_idx]["hadm_id"].tolist()],
        "train_patients_count": len(train_patients),
        "test_patients_count": len(test_patients),
        "train_admissions_count": int(len(train_idx)),
        "test_admissions_count": int(len(test_idx)),
    }
    with open(settings.PROCESSED_DIR / "patient_split.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2)

    init_db()
    tasks_report: Dict[str, Any] = {}

    # 1. Classification Tasks
    cv = GroupKFold(n_splits=4)
    for task_key, meta in CLASSIFICATION_TASKS.items():
        y = df[meta["target_col"]].astype(int).values
        y_train, y_test = y[train_idx], y[test_idx]
        pos_weight = float((y_train == 0).sum() / max(1, (y_train == 1).sum()))

        candidates = {
            "logistic_regression": (
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=settings.RANDOM_STATE)),
                    ]
                ),
                {"clf__C": [0.1, 0.5, 1.0, 2.0]},
            ),
            "random_forest": (
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("clf", RandomForestClassifier(class_weight="balanced", random_state=settings.RANDOM_STATE)),
                    ]
                ),
                {"clf__n_estimators": [100, 200], "clf__max_depth": [3, 5, 7]},
            ),
            "xgboost": (
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        (
                            "clf",
                            XGBClassifier(
                                scale_pos_weight=pos_weight,
                                eval_metric="logloss",
                                random_state=settings.RANDOM_STATE,
                            ),
                        ),
                    ]
                ),
                {"clf__n_estimators": [80, 150], "clf__max_depth": [2, 3, 4], "clf__learning_rate": [0.05, 0.1]},
            ),
        }

        task_models: Dict[str, Any] = {}
        for model_key, (pipe, param_grid) in candidates.items():
            gs = GridSearchCV(
                estimator=pipe,
                param_grid=param_grid,
                cv=cv,
                scoring="roc_auc",
                n_jobs=1,
            )
            gs.fit(X_train, y_train, groups=train_groups)
            best_model = gs.best_estimator_
            y_pred = best_model.predict(X_test)
            y_prob = best_model.predict_proba(X_test)[:, 1]
            metrics = evaluate_classifier(y_test, y_pred, y_prob)
            metrics["cv_roc_auc"] = round(float(gs.best_score_), 4)
            metrics["best_params"] = gs.best_params_

            save_model_artifact(
                task_key,
                model_key,
                {
                    "task_key": task_key,
                    "task_type": "classification",
                    "model_key": model_key,
                    "pipeline": best_model,
                    "feature_cols": feature_cols,
                    "metrics": metrics,
                    "train_medians": X_train.median().to_dict(),
                },
            )
            save_model_experiment(f"{task_key}__{model_key}", task_key, model_key, metrics)
            task_models[model_key] = metrics

        best_model_name = max(
            task_models.keys(),
            key=lambda k: task_models[k].get("roc_auc") or 0.0,
        )
        tasks_report[task_key] = {
            "task_label": meta["label"],
            "task_type": "classification",
            "description": meta["description"],
            "positive_rate_train": round(float(y_train.mean()), 4),
            "positive_rate_test": round(float(y_test.mean()), 4),
            "best_model": best_model_name,
            "models": task_models,
        }

    # 2. Regression Task (Hospital LOS in Days)
    for task_key, meta in REGRESSION_TASKS.items():
        y = df[meta["target_col"]].astype(float).values
        y_train, y_test = y[train_idx], y[test_idx]

        reg_candidates = {
            "ridge_regression": Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("reg", Ridge(alpha=5.0, random_state=settings.RANDOM_STATE)),
                ]
            ),
            "random_forest": Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("reg", RandomForestRegressor(n_estimators=150, max_depth=4, random_state=settings.RANDOM_STATE)),
                ]
            ),
            "xgboost": Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "reg",
                        XGBRegressor(
                            n_estimators=100,
                            max_depth=3,
                            learning_rate=0.05,
                            random_state=settings.RANDOM_STATE,
                        ),
                    ),
                ]
            ),
        }

        reg_models: Dict[str, Any] = {}
        for model_key, pipe in reg_candidates.items():
            pipe.fit(X_train, y_train)
            y_pred = np.clip(pipe.predict(X_test), 0.0, None)
            metrics = evaluate_regressor(y_test, y_pred)

            save_model_artifact(
                task_key,
                model_key,
                {
                    "task_key": task_key,
                    "task_type": "regression",
                    "model_key": model_key,
                    "pipeline": pipe,
                    "feature_cols": feature_cols,
                    "metrics": metrics,
                    "train_medians": X_train.median().to_dict(),
                },
            )
            save_model_experiment(f"{task_key}__{model_key}", task_key, model_key, metrics)
            reg_models[model_key] = metrics

        best_reg = min(reg_models.keys(), key=lambda k: reg_models[k]["mae"])
        tasks_report[task_key] = {
            "task_label": meta["label"],
            "task_type": "regression",
            "description": meta["description"],
            "best_model": best_reg,
            "models": reg_models,
        }

    report = {
        "split_info": split_info,
        "feature_columns": BASE_FEATURE_COLUMNS,
        "tasks": tasks_report,
    }
    report["comparison_table"] = summarize_model_comparison(report)

    with open(settings.REPORTS_DIR / "ml_evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    save_analysis_metadata("ml_evaluation", "machine_learning", report)
    return report


if __name__ == "__main__":
    res = train_all_ml_models()
    for t_key, t_val in res["tasks"].items():
        print(f"\n=== Task: {t_val['task_label']} ({t_val['task_type']}) | Best: {t_val['best_model']} ===")
        for m_name, m_metrics in t_val["models"].items():
            summary = {k: v for k, v in m_metrics.items() if k not in ("confusion_matrix", "error_analysis", "best_params")}
            print(f"  {m_name}: {summary}")
