"""Leakage-free MIMIC-IV Medicine Classification & Dosage Regression Models with TreeSHAP."""
import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

from app.config import settings
from app.data.loader import load_mimic_table
from app.data.preprocessing import LAB_ITEM_MAP
from app.database import init_db, save_analysis_metadata, save_model_experiment
from app.medication.safety_gate import compute_ckd_epi_2021_egfr, evaluate_drug_safety

# Exclude carrier/flush solutions so candidate ranking focuses on active therapeutic drugs
EXCLUDED_CARRIERS = {
    "0.9% Sodium Chloride",
    "Sodium Chloride 0.9%",
    "Sodium Chloride 0.9%  Flush",
    "0.9% Sodium Chloride (Mini Bag Plus)",
    "Bag",
    "5% Dextrose",
    "Iso-Osmotic Dextrose",
    "SW",
    "Sterile Water",
    "D5W",
    "NS",
    "LR",
    "Lactated Ringers",
    "Heparin Flush (10 units/ml)",
    "Dextrose 50%",
    "Glucagon",
    "Glucose Gel",
    "Senna",
    "Docusate Sodium",
    "Bisacodyl",
}

COHORT_PATTERNS = {
    "type_2_diabetes": {
        "label": "Type 2 Diabetes Mellitus",
        "regex": r"type 2 diabetes|diabetes mellitus without complication",
    },
    "essential_hypertension": {
        "label": "Essential Hypertension",
        "regex": r"essential.*hypertension|hypertensive",
    },
    "heart_failure": {
        "label": "Heart Failure",
        "regex": r"heart failure",
    },
    "kidney_disease": {
        "label": "Kidney Disease / Renal Impairment",
        "regex": r"chronic kidney disease|acute kidney failure",
    },
    "sepsis_infection": {
        "label": "Sepsis / Bacterial Infection",
        "regex": r"sepsis|pneumonia|urinary tract infection",
    },
}

PRE_DECISION_FEATURES = [
    "anchor_age",
    "gender_male",
    "first_glucose",
    "first_creatinine",
    "first_potassium",
    "first_sodium",
    "first_bun",
    "first_chloride",
    "first_bicarbonate",
    "first_anion_gap",
    "first_hemoglobin",
    "first_wbc",
    "first_platelets",
]

FEATURE_LABELS = {
    "anchor_age": "Age (years)",
    "gender_male": "Male Sex",
    "first_glucose": "Pre-Decision Glucose (mg/dL)",
    "first_creatinine": "Pre-Decision Creatinine (mg/dL)",
    "first_potassium": "Pre-Decision Potassium (mEq/L)",
    "first_sodium": "Pre-Decision Sodium (mEq/L)",
    "first_bun": "Pre-Decision BUN (mg/dL)",
    "first_chloride": "Pre-Decision Chloride (mEq/L)",
    "first_bicarbonate": "Pre-Decision Bicarbonate (mEq/L)",
    "first_anion_gap": "Pre-Decision Anion Gap (mEq/L)",
    "first_hemoglobin": "Pre-Decision Hemoglobin (g/dL)",
    "first_wbc": "Pre-Decision WBC (K/uL)",
    "first_platelets": "Pre-Decision Platelets (K/uL)",
}

DOSE_REGRESSION_TARGETS = [
    {"drug": "Insulin", "route": "SC", "unit": "UNIT", "key": "insulin_sc"},
    {"drug": "Furosemide", "route": "IV", "unit": "mg", "key": "furosemide_iv"},
    {"drug": "Metoprolol Tartrate", "route": "PO/NG", "unit": "mg", "key": "metoprolol_po"},
    {"drug": "Vancomycin", "route": "IV", "unit": "mg", "key": "vancomycin_iv"},
    {"drug": "Magnesium Sulfate", "route": "IV", "unit": "gm", "key": "magnesium_iv"},
    {"drug": "Potassium Chloride", "route": "PO", "unit": "mEq", "key": "potassium_po"},
    {"drug": "Aspirin", "route": "PO/NG", "unit": "mg", "key": "aspirin_po"},
    {"drug": "Lisinopril", "route": "PO/NG", "unit": "mg", "key": "lisinopril_po"},
    {"drug": "Atorvastatin", "route": "PO/NG", "unit": "mg", "key": "atorvastatin_po"},
]


def _extract_pre_decision_rx_table(mimic_dir: Optional[Path] = None) -> pd.DataFrame:
    """Build leakage-free prescription rows joined with most recent prior labs (charttime <= starttime)."""
    base_dir = Path(mimic_dir or settings.MIMIC_IV_DIR)
    patients = load_mimic_table("hosp", "patients", mimic_dir=base_dir)[["subject_id", "gender", "anchor_age"]]
    rx = load_mimic_table(
        "hosp",
        "prescriptions",
        mimic_dir=base_dir,
        usecols=["subject_id", "hadm_id", "starttime", "drug", "dose_val_rx", "dose_unit_rx", "doses_per_24_hrs", "route"],
    ).drop_duplicates()
    labs = load_mimic_table(
        "hosp",
        "labevents",
        mimic_dir=base_dir,
        usecols=["hadm_id", "itemid", "charttime", "valuenum"],
    ).drop_duplicates()

    rx["drug_clean"] = rx["drug"].fillna("").astype(str).str.strip()
    rx = rx[(rx["drug_clean"] != "") & (~rx["drug_clean"].isin(EXCLUDED_CARRIERS))].copy()
    rx["dose_numeric"] = pd.to_numeric(rx["dose_val_rx"], errors="coerce")
    rx = rx[rx["dose_numeric"].notna() & (rx["dose_numeric"] > 0)].copy()
    rx["start_dt"] = pd.to_datetime(rx["starttime"], errors="coerce")
    rx = rx.dropna(subset=["start_dt"]).copy()
    rx["rx_id"] = np.arange(len(rx))

    # Merge demographics
    rx = rx.merge(patients, on="subject_id", how="left")
    rx["gender_male"] = (rx["gender"] == "M").astype(int)

    # Filter labs to target itemids and align strictly before prescription starttime (<= 72h lookback)
    target_labs = labs[labs["itemid"].isin(LAB_ITEM_MAP.keys())].copy()
    target_labs["lab_name"] = target_labs["itemid"].map(LAB_ITEM_MAP)
    target_labs["chart_dt"] = pd.to_datetime(target_labs["charttime"], errors="coerce")
    target_labs["valuenum"] = pd.to_numeric(target_labs["valuenum"], errors="coerce")
    target_labs = target_labs.dropna(subset=["hadm_id", "chart_dt", "valuenum"]).copy()

    # Merge on hadm_id and filter strictly chart_dt <= start_dt
    merged = rx[["rx_id", "hadm_id", "start_dt"]].merge(
        target_labs[["hadm_id", "lab_name", "chart_dt", "valuenum"]],
        on="hadm_id",
        how="inner",
    )
    delta_hrs = (merged["start_dt"] - merged["chart_dt"]).dt.total_seconds() / 3600.0
    prior = merged[(delta_hrs >= 0.0) & (delta_hrs <= 72.0)].copy()
    prior = prior.sort_values(["rx_id", "lab_name", "chart_dt"]).groupby(["rx_id", "lab_name"])["valuenum"].last()
    prior_wide = prior.unstack("lab_name").add_prefix("first_").reset_index()

    rx_full = rx.merge(prior_wide, on="rx_id", how="left")
    for col in PRE_DECISION_FEATURES:
        if col not in rx_full.columns:
            rx_full[col] = np.nan
    return rx_full


def train_medication_and_dosage_models(mimic_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Train cohort-specific candidate medicine classifiers and drug-specific dosage regressors."""
    base_dir = Path(mimic_dir or settings.MIMIC_IV_DIR)
    rx_df = _extract_pre_decision_rx_table(base_dir)
    diag = load_mimic_table("hosp", "diagnoses_icd", mimic_dir=base_dir)
    dicd = load_mimic_table("hosp", "d_icd_diagnoses", mimic_dir=base_dir)
    diag_merged = diag.merge(dicd, on=["icd_code", "icd_version"], how="left")
    diag_merged["title_lower"] = diag_merged["long_title"].fillna("").str.lower()

    init_db()
    cohort_models_report: Dict[str, Any] = {}
    dose_models_report: Dict[str, Any] = {}

    # 1. Cohort-Specific Medicine Candidate Classifiers
    for cohort_key, meta in COHORT_PATTERNS.items():
        hadms = set(
            diag_merged[diag_merged["title_lower"].str.contains(meta["regex"], regex=True, na=False)]["hadm_id"].unique()
        )
        cdf = rx_df[rx_df["hadm_id"].isin(hadms)].copy()
        # Keep top 8 therapeutic drugs in this cohort with >= 15 orders
        drug_counts = cdf["drug_clean"].value_counts()
        eligible_drugs = drug_counts[drug_counts >= 15].head(8).index.tolist()
        cdf = cdf[cdf["drug_clean"].isin(eligible_drugs)].copy()

        # Build observed historical summary per eligible drug
        drug_profiles = {}
        for dname in eligible_drugs:
            dsub = cdf[cdf["drug_clean"] == dname]
            unit_mode = dsub["dose_unit_rx"].dropna().mode()
            route_mode = dsub["route"].dropna().mode()
            freq_mode = dsub["doses_per_24_hrs"].dropna().mode()
            drug_profiles[dname] = {
                "drug": dname,
                "order_count": int(len(dsub)),
                "unique_patients": int(dsub["subject_id"].nunique()),
                "unit": str(unit_mode.iloc[0]) if len(unit_mode) > 0 else "unit",
                "route": str(route_mode.iloc[0]) if len(route_mode) > 0 else "PO",
                "typical_doses_per_24h": float(freq_mode.iloc[0]) if len(freq_mode) > 0 else None,
                "observed_p25": round(float(dsub["dose_numeric"].quantile(0.25)), 2),
                "observed_median": round(float(dsub["dose_numeric"].median()), 2),
                "observed_p75": round(float(dsub["dose_numeric"].quantile(0.75)), 2),
            }

        X = cdf[PRE_DECISION_FEATURES].copy()
        y = cdf["drug_clean"].values
        groups = cdf["subject_id"].values

        gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=settings.RANDOM_STATE)
        train_idx, test_idx = next(gss.split(X, y, groups=groups))
        assert len(set(groups[train_idx]).intersection(set(groups[test_idx]))) == 0

        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        base_clf = Pipeline([("imputer", SimpleImputer(strategy="median")), ("clf", DummyClassifier(strategy="most_frequent"))])
        base_clf.fit(X_train, y_train)
        base_acc = float(accuracy_score(y_test, base_clf.predict(X_test)))

        rf_clf = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", RandomForestClassifier(n_estimators=120, max_depth=5, class_weight="balanced", random_state=settings.RANDOM_STATE)),
            ]
        )
        rf_clf.fit(X_train, y_train)
        rf_preds = rf_clf.predict(X_test)
        rf_acc = float(accuracy_score(y_test, rf_preds))
        rf_f1 = float(f1_score(y_test, rf_preds, average="weighted", zero_division=0))

        artifact = {
            "cohort_key": cohort_key,
            "label": meta["label"],
            "pipeline": rf_clf,
            "classes": rf_clf.named_steps["clf"].classes_.tolist(),
            "drug_profiles": drug_profiles,
            "feature_cols": PRE_DECISION_FEATURES,
        }
        with open(settings.MODELS_DIR / f"med_clf__{cohort_key}.pkl", "wb") as f:
            pickle.dump(artifact, f)

        metrics = {
            "total_records": int(len(cdf)),
            "unique_patients": int(cdf["subject_id"].nunique()),
            "candidate_drugs": eligible_drugs,
            "baseline_accuracy": round(base_acc, 4),
            "model_accuracy": round(rf_acc, 4),
            "weighted_f1": round(rf_f1, 4),
        }
        save_model_experiment(f"med_clf__{cohort_key}", f"medicine_ranking_{cohort_key}", "random_forest", metrics)
        cohort_models_report[cohort_key] = {"label": meta["label"], **metrics, "drug_profiles": drug_profiles}

    # 2. Drug-Specific Dosage Regression Models (XGBRegressor + TreeSHAP)
    for target in DOSE_REGRESSION_TARGETS:
        dname = target["drug"]
        route = target["route"]
        unit = target["unit"]
        tkey = target["key"]

        mdf = rx_df[
            (rx_df["drug_clean"] == dname)
            & (rx_df["route"] == route)
            & (rx_df["dose_unit_rx"] == unit)
        ].copy()

        if len(mdf) < 25 or mdf["subject_id"].nunique() < 8:
            continue

        X = mdf[PRE_DECISION_FEATURES].copy()
        y = mdf["dose_numeric"].astype(float).values
        groups = mdf["subject_id"].values

        gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=settings.RANDOM_STATE)
        train_idx, test_idx = next(gss.split(X, y, groups=groups))
        assert len(set(groups[train_idx]).intersection(set(groups[test_idx]))) == 0

        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        imputer = SimpleImputer(strategy="median")
        X_train_imp = imputer.fit_transform(X_train)
        X_test_imp = imputer.transform(X_test)

        dummy = DummyRegressor(strategy="median").fit(X_train_imp, y_train)
        base_preds = dummy.predict(X_test_imp)
        base_mae = float(mean_absolute_error(y_test, base_preds))

        reg = xgb.XGBRegressor(
            n_estimators=80,
            max_depth=3,
            learning_rate=0.06,
            random_state=settings.RANDOM_STATE,
        )
        reg.fit(X_train_imp, y_train)
        preds = np.clip(reg.predict(X_test_imp), 0.1, None)
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))

        artifact = {
            "key": tkey,
            "drug": dname,
            "route": route,
            "unit": unit,
            "imputer": imputer,
            "model": reg,
            "feature_cols": PRE_DECISION_FEATURES,
            "observed_min": round(float(mdf["dose_numeric"].min()), 2),
            "observed_max": round(float(mdf["dose_numeric"].max()), 2),
            "observed_median": round(float(mdf["dose_numeric"].median()), 2),
        }
        with open(settings.MODELS_DIR / f"dose_reg__{tkey}.pkl", "wb") as f:
            pickle.dump(artifact, f)

        d_metrics = {
            "drug": dname,
            "route": route,
            "unit": unit,
            "records": int(len(mdf)),
            "unique_patients": int(mdf["subject_id"].nunique()),
            "baseline_median_mae": round(base_mae, 2),
            "model_mae": round(mae, 2),
            "model_rmse": round(rmse, 2),
        }
        save_model_experiment(f"dose_reg__{tkey}", f"dosage_regression_{tkey}", "xgboost_regressor", d_metrics)
        dose_models_report[f"{dname}||{route}"] = {"key": tkey, **d_metrics}

    summary = {
        "cohorts": cohort_models_report,
        "dose_regressors": dose_models_report,
        "features": PRE_DECISION_FEATURES,
    }
    with open(settings.REPORTS_DIR / "medication_recommender_report.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    save_analysis_metadata("medication_recommender", "ml", summary)
    return summary


def _load_dose_regressors() -> Dict[str, Dict[str, Any]]:
    loaded = {}
    for target in DOSE_REGRESSION_TARGETS:
        p = settings.MODELS_DIR / f"dose_reg__{target['key']}.pkl"
        if p.exists():
            with open(p, "rb") as f:
                art = pickle.load(f)
                loaded[art["drug"]] = art
    return loaded


def recommend_medicines_and_dosage(
    diagnosis_cohort: str,
    age: float,
    gender_male: int,
    labs: Dict[str, Optional[float]],
    allergies: List[str],
    current_medications: List[str],
) -> Dict[str, Any]:
    """Rank candidate medicines, compute ML+SHAP dosage estimates, and enforce deterministic safety gates."""
    clf_path = settings.MODELS_DIR / f"med_clf__{diagnosis_cohort}.pkl"
    if not clf_path.exists():
        raise FileNotFoundError(f"Trained cohort medicine model not found for '{diagnosis_cohort}'.")

    with open(clf_path, "rb") as f:
        clf_art = pickle.load(f)

    row = {"anchor_age": float(age), "gender_male": int(gender_male)}
    for col in PRE_DECISION_FEATURES:
        if col not in row:
            row[col] = labs.get(col)
    X_df = pd.DataFrame([row], columns=PRE_DECISION_FEATURES)

    probs = clf_art["pipeline"].predict_proba(X_df)[0]
    classes = clf_art["classes"]
    ranked_pairs = sorted(zip(classes, [float(p) for p in probs]), key=lambda x: x[1], reverse=True)

    dose_regressors = _load_dose_regressors()
    egfr = compute_ckd_epi_2021_egfr(labs.get("first_creatinine"), age, gender_male)

    recommendations: List[Dict[str, Any]] = []
    for drug_name, prob in ranked_pairs:
        profile = clf_art["drug_profiles"][drug_name]
        safety = evaluate_drug_safety(
            drug_name=drug_name,
            diagnosis_cohort=diagnosis_cohort,
            age=age,
            gender_male=gender_male,
            labs=labs,
            allergies=allergies,
            current_medications=current_medications,
        )

        predicted_dose = None
        dose_source = "HISTORICAL_MIMIC_MEDIAN"
        shap_breakdown: List[Dict[str, Any]] = []
        base_dose = None

        if safety["dose_authorized"]:
            if drug_name in dose_regressors:
                reg_art = dose_regressors[drug_name]
                X_imp = reg_art["imputer"].transform(X_df)
                dmat = xgb.DMatrix(X_imp, feature_names=PRE_DECISION_FEATURES)
                raw_pred = float(reg_art["model"].predict(X_imp)[0])
                # Clamp within observed clinical bounds for stability
                predicted_dose = round(
                    float(np.clip(raw_pred, reg_art["observed_min"], reg_art["observed_max"])),
                    1,
                )
                dose_source = "XGBOOST_DOSAGE_MODEL"

                contribs = reg_art["model"].get_booster().predict(dmat, pred_contribs=True)[0]
                base_dose = round(float(contribs[-1]), 2)
                shap_breakdown = sorted(
                    [
                        {
                            "feature": col,
                            "label": FEATURE_LABELS.get(col, col),
                            "value": None if pd.isna(X_imp[0, i]) else round(float(X_imp[0, i]), 2),
                            "shap_contribution": round(float(contribs[i]), 3),
                        }
                        for i, col in enumerate(PRE_DECISION_FEATURES)
                    ],
                    key=lambda x: abs(x["shap_contribution"]),
                    reverse=True,
                )[:6]
            else:
                predicted_dose = profile["observed_median"]

        recommendations.append(
            {
                "drug": drug_name,
                "candidate_probability": round(prob, 4),
                "route": profile["route"],
                "unit": profile["unit"],
                "typical_doses_per_24h": profile["typical_doses_per_24h"],
                "historical_iqr_range": f"{profile['observed_p25']} - {profile['observed_p75']} {profile['unit']}",
                "historical_median_dose": profile["observed_median"],
                "recommended_dose": predicted_dose,
                "dose_status": "AUTHORIZED_CANDIDATE" if safety["dose_authorized"] else "WITHHELD_BY_SAFETY_GATE",
                "dose_source": dose_source if safety["dose_authorized"] else "WITHHELD",
                "safety": safety,
                "shap_base_dose": base_dose,
                "shap_contributions": shap_breakdown,
                "cohort_orders_count": profile["order_count"],
                "cohort_patients_count": profile["unique_patients"],
            }
        )

    any_withheld = any(not r["safety"]["dose_authorized"] for r in recommendations)
    safe_count = sum(1 for r in recommendations if r["safety"]["dose_authorized"])

    return {
        "diagnosis_cohort": diagnosis_cohort,
        "diagnosis_label": clf_art["label"],
        "egfr_ckd_epi_2021": egfr,
        "overall_status": (
            "SAFETY_RESTRICTIONS_APPLIED"
            if any_withheld and safe_count > 0
            else "ALL_CANDIDATES_WITHHELD"
            if safe_count == 0
            else "CANDIDATES_EVALUATED"
        ),
        "recommendations": recommendations,
        "disclaimer": (
            "DECISION-SUPPORT RESEARCH ESTIMATE ONLY: Ranked candidate medicines and dosages are derived from "
            "retrospective MIMIC-IV Demo v2.2 inpatient patterns gated by deterministic safety rules. "
            "Requires independent licensed physician review and must never be used as an autonomous prescription."
        ),
    }


if __name__ == "__main__":
    summary = train_medication_and_dosage_models()
    print("Cohort Medicine Classifiers:")
    for ck, cv in summary["cohorts"].items():
        print(f"  {ck}: N={cv['total_records']}, Acc={cv['model_accuracy']} (Baseline={cv['baseline_accuracy']}), F1={cv['weighted_f1']}")
    print("\nDrug Dosage Regressors:")
    for dk, dv in summary["dose_regressors"].items():
        print(f"  {dk}: N={dv['records']} ({dv['unique_patients']} pts), Model MAE={dv['model_mae']} vs Baseline Median MAE={dv['baseline_median_mae']}")
