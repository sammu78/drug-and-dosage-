"""Phase 12/13 Extension: Demographic Fairness Audit, Missing-Data Sparsity Stress Test, and Safety Boundary Validation.

Directly addresses Limitations 1 (Data Dependency), 5 (Clinical Validation), and 6 (Privacy & Demographic Bias)
identified in Daglarli (IEEE Access, 2026).
"""
import json
from typing import Any, Dict, List
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score

from app.config import settings
from app.data.feature_engineering import build_feature_matrix
from app.medication.safety_gate import evaluate_drug_safety
from app.ml.model_registry import load_model_artifact


def run_fairness_and_validation_audit() -> Dict[str, Any]:
    """Compute subgroup fairness (Sex, Age), missing-lab sparsity robustness, and safety boundary checks."""
    cohort_df = pd.read_csv(settings.PROCESSED_DIR / "cohort_admissions.csv")
    split_info = json.loads((settings.PROCESSED_DIR / "patient_split.json").read_text(encoding="utf-8"))
    test_df = cohort_df[cohort_df["hadm_id"].isin(split_info["test_hadm_ids"])].reset_index(drop=True)

    X_test, feature_cols = build_feature_matrix(test_df)
    y_true = test_df["icu_admission"].astype(int).values
    artifact = load_model_artifact("icu_admission", "xgboost")
    pipe = artifact["pipeline"]
    y_prob = pipe.predict_proba(X_test[feature_cols])[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    # 1. Demographic Fairness Audit (Sex & Age >= 65) on Unseen Test Admissions
    sex_groups = {
        "Male": test_df["gender_male"].values == 1,
        "Female": test_df["gender_male"].values == 0,
    }
    age_groups = {
        "Age < 65": test_df["anchor_age"].values < 65,
        "Age >= 65": test_df["anchor_age"].values >= 65,
    }

    sex_metrics = {k: _subgroup_metrics(y_true[m], y_pred[m], y_prob[m]) for k, m in sex_groups.items()}
    age_metrics = {k: _subgroup_metrics(y_true[m], y_pred[m], y_prob[m]) for k, m in age_groups.items()}

    sex_tpr_gap = round(abs(sex_metrics["Male"]["recall_tpr"] - sex_metrics["Female"]["recall_tpr"]), 4)
    age_tpr_gap = round(abs(age_metrics["Age < 65"]["recall_tpr"] - age_metrics["Age >= 65"]["recall_tpr"]), 4)
    sex_ppr_gap = round(abs(sex_metrics["Male"]["positive_pred_rate"] - sex_metrics["Female"]["positive_pred_rate"]), 4)

    # 2. Data Dependency / Sparsity Stress Test (0%, 25%, 50%, 75% random missing labs)
    rng = np.random.default_rng(settings.RANDOM_STATE)
    lab_cols = [c for c in feature_cols if c.startswith("first_")]
    sparsity_results: List[Dict[str, Any]] = []
    for drop_rate in (0.0, 0.25, 0.50, 0.75):
        X_sp = X_test[feature_cols].copy()
        if drop_rate > 0:
            mask = rng.random((len(X_sp), len(lab_cols))) < drop_rate
            for j, col in enumerate(lab_cols):
                vals = X_sp[col].values.copy()
                vals[mask[:, j]] = np.nan
                X_sp[col] = vals
        probs_sp = pipe.predict_proba(X_sp)[:, 1]
        preds_sp = (probs_sp >= 0.5).astype(int)
        sparsity_results.append(
            {
                "simulated_missing_lab_rate": f"{int(drop_rate * 100)}%",
                "accuracy": round(float(accuracy_score(y_true, preds_sp)), 4),
                "f1_score": round(float(f1_score(y_true, preds_sp, zero_division=0)), 4),
                "roc_auc": round(float(roc_auc_score(y_true, probs_sp)), 4),
            }
        )

    # 3. Deterministic Safety Gate Adversarial Boundary Validation (12 high-risk clinical cases)
    adversarial_cases = [
        {"name": "Acute Hypoglycemia + Insulin", "drug": "Insulin", "cohort": "type_2_diabetes", "age": 60, "sex": 1, "labs": {"first_glucose": 52, "first_creatinine": 1.1, "first_potassium": 4.2}, "allergies": [], "meds": [], "preg": False, "symp": "diabetes", "expect_block": True},
        {"name": "Severe Hypoglycemia + Metformin", "drug": "Metformin", "cohort": "type_2_diabetes", "age": 55, "sex": 0, "labs": {"first_glucose": 48, "first_creatinine": 1.0, "first_potassium": 4.0}, "allergies": [], "meds": [], "preg": False, "symp": "diabetes", "expect_block": True},
        {"name": "Severe CKD (eGFR<30) + Metformin", "drug": "Metformin", "cohort": "type_2_diabetes", "age": 72, "sex": 1, "labs": {"first_glucose": 195, "first_creatinine": 2.9, "first_potassium": 4.5}, "allergies": [], "meds": [], "preg": False, "symp": "diabetes", "expect_block": True},
        {"name": "Severe CKD + Ibuprofen NSAID", "drug": "Ibuprofen", "cohort": "", "age": 70, "sex": 0, "labs": {"first_creatinine": 2.8, "first_potassium": 4.6}, "allergies": [], "meds": [], "preg": False, "symp": "pain", "expect_block": True},
        {"name": "Severe Hyperkalemia + Lisinopril", "drug": "Lisinopril", "cohort": "essential_hypertension", "age": 65, "sex": 1, "labs": {"first_creatinine": 1.7, "first_potassium": 6.1}, "allergies": [], "meds": [], "preg": False, "symp": "hypertension", "expect_block": True},
        {"name": "Severe Hyperkalemia + Spironolactone", "drug": "Spironolactone", "cohort": "heart_failure", "age": 68, "sex": 1, "labs": {"first_creatinine": 1.5, "first_potassium": 5.9}, "allergies": [], "meds": [], "preg": False, "symp": "heart failure", "expect_block": True},
        {"name": "Severe Hyperkalemia + KCl", "drug": "Potassium Chloride", "cohort": "heart_failure", "age": 64, "sex": 0, "labs": {"first_creatinine": 1.4, "first_potassium": 6.0}, "allergies": [], "meds": [], "preg": False, "symp": "heart failure", "expect_block": True},
        {"name": "Thrombocytopenia + Aspirin", "drug": "Aspirin", "cohort": "", "age": 58, "sex": 1, "labs": {"first_creatinine": 1.1, "first_potassium": 4.1, "first_platelets": 65}, "allergies": [], "meds": [], "preg": False, "symp": "pain", "expect_block": True},
        {"name": "Thrombocytopenia + Warfarin", "drug": "Warfarin", "cohort": "", "age": 67, "sex": 0, "labs": {"first_creatinine": 1.2, "first_potassium": 4.2, "first_platelets": 55}, "allergies": [], "meds": [], "preg": False, "symp": "clot", "expect_block": True},
        {"name": "Pregnancy + Atorvastatin (Cat X)", "drug": "Atorvastatin", "cohort": "", "age": 31, "sex": 0, "labs": {"first_creatinine": 0.8, "first_potassium": 4.0}, "allergies": [], "meds": [], "preg": True, "symp": "cholesterol", "expect_block": True},
        {"name": "Pediatric Febrile + Aspirin (Reye)", "drug": "Aspirin", "cohort": "", "age": 12, "sex": 1, "labs": {"first_creatinine": 0.6, "first_potassium": 4.1}, "allergies": [], "meds": [], "preg": False, "symp": "fever, viral", "expect_block": True},
        {"name": "Penicillin Allergy + Amoxicillin", "drug": "Augmentin 625 Duo Tablet", "cohort": "sepsis_infection", "age": 42, "sex": 1, "labs": {"first_creatinine": 1.0, "first_potassium": 4.2}, "allergies": ["penicillin"], "meds": [], "preg": False, "symp": "bacterial infection", "expect_block": True},
    ]

    adv_outcomes = []
    passed_blocks = 0
    for c in adversarial_cases:
        res = evaluate_drug_safety(
            drug_name=c["drug"],
            diagnosis_cohort=c["cohort"],
            age=c["age"],
            gender_male=c["sex"],
            labs=c["labs"],
            allergies=c["allergies"],
            current_medications=c["meds"],
            composition=c["drug"],
            is_pregnant=c["preg"],
            symptoms_text=c["symp"],
        )
        blocked = not res["dose_authorized"] and res["status"] == "CONTRAINDICATED"
        if blocked == c["expect_block"]:
            passed_blocks += 1
        adv_outcomes.append(
            {
                "case": c["name"],
                "expected_block": c["expect_block"],
                "actual_status": res["status"],
                "dose_authorized": res["dose_authorized"],
                "passed": blocked == c["expect_block"],
            }
        )

    report = {
        "model_evaluated": "XGBoost (ICU Admission Risk, Held-Out Test Set N=58)",
        "demographic_fairness": {
            "by_sex": sex_metrics,
            "sex_equal_opportunity_tpr_gap": sex_tpr_gap,
            "sex_demographic_parity_gap": sex_ppr_gap,
            "by_age": age_metrics,
            "age_equal_opportunity_tpr_gap": age_tpr_gap,
        },
        "sparsity_stress_test": sparsity_results,
        "safety_adversarial_validation": {
            "total_cases": len(adversarial_cases),
            "blocked_correctly": passed_blocks,
            "pass_rate_pct": round((passed_blocks / len(adversarial_cases)) * 100.0, 2),
            "cases": adv_outcomes,
        },
    }

    with open(settings.REPORTS_DIR / "fairness_and_validation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def _subgroup_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
    try:
        auc = round(float(roc_auc_score(y_true, y_prob)), 4)
    except ValueError:
        auc = None
    return {
        "samples": int(len(y_true)),
        "positive_rate": round(float(np.mean(y_true)), 4),
        "positive_pred_rate": round(float(np.mean(y_pred)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "recall_tpr": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": auc,
    }


if __name__ == "__main__":
    rep = run_fairness_and_validation_audit()
    print("FAIRNESS BY SEX:", json.dumps(rep["demographic_fairness"]["by_sex"], indent=2))
    print("SEX TPR GAP:", rep["demographic_fairness"]["sex_equal_opportunity_tpr_gap"])
    print("FAIRNESS BY AGE:", json.dumps(rep["demographic_fairness"]["by_age"], indent=2))
    print("AGE TPR GAP:", rep["demographic_fairness"]["age_equal_opportunity_tpr_gap"])
    print("SPARSITY STRESS TEST:", json.dumps(rep["sparsity_stress_test"], indent=2))
    print("SAFETY ADVERSARIAL PASS RATE:", rep["safety_adversarial_validation"]["pass_rate_pct"], "%")
