"""Phase 7: Historical MIMIC-IV medication pattern and outcome association analysis.

Strictly observational research analysis: never fabricates dosages, never claims causation,
and never generates patient-specific prescriptions.
"""
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from app.config import settings
from app.data.loader import load_mimic_table
from app.database import init_db, save_analysis_metadata


def run_medication_analysis(mimic_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Analyze historical prescriptions, dosages, routes, diagnoses, and outcome associations."""
    base_dir = Path(mimic_dir or settings.MIMIC_IV_DIR)

    prescriptions = load_mimic_table("hosp", "prescriptions", mimic_dir=base_dir)
    admissions = load_mimic_table("hosp", "admissions", mimic_dir=base_dir)
    diagnoses = load_mimic_table("hosp", "diagnoses_icd", mimic_dir=base_dir)
    d_icd = load_mimic_table("hosp", "d_icd_diagnoses", mimic_dir=base_dir)
    icustays = load_mimic_table("icu", "icustays", mimic_dir=base_dir)

    prescriptions = prescriptions.drop_duplicates().copy()
    prescriptions["drug_clean"] = prescriptions["drug"].fillna("UNKNOWN").astype(str).str.strip()
    prescriptions["route_clean"] = prescriptions["route"].fillna("UNKNOWN").astype(str).str.strip()

    # Parse timestamps and calculate prescription duration in hours
    prescriptions["start_dt"] = pd.to_datetime(prescriptions["starttime"], errors="coerce")
    prescriptions["stop_dt"] = pd.to_datetime(prescriptions["stoptime"], errors="coerce")
    prescriptions["duration_hours"] = (
        prescriptions["stop_dt"] - prescriptions["start_dt"]
    ).dt.total_seconds() / 3600.0
    valid_dur = prescriptions["duration_hours"].where(prescriptions["duration_hours"] >= 0)

    # Strictly parse numeric doses without fabricating non-numeric strings (e.g. ranges like '10-20')
    prescriptions["dose_numeric"] = pd.to_numeric(prescriptions["dose_val_rx"], errors="coerce")

    # 1. Data quality audit
    total_rx = int(len(prescriptions))
    data_quality = {
        "total_prescription_records": total_rx,
        "unique_drug_names": int(prescriptions["drug_clean"].nunique()),
        "unique_admissions_with_rx": int(prescriptions["hadm_id"].nunique()),
        "missing_drug_count": int(prescriptions["drug"].isna().sum()),
        "missing_dose_val_count": int(prescriptions["dose_val_rx"].isna().sum()),
        "non_numeric_dose_count": int(prescriptions["dose_val_rx"].notna().sum() - prescriptions["dose_numeric"].notna().sum()),
        "missing_dose_unit_count": int(prescriptions["dose_unit_rx"].isna().sum()),
        "missing_route_count": int(prescriptions["route"].isna().sum()),
        "missing_stoptime_count": int(prescriptions["stoptime"].isna().sum()),
        "valid_duration_records": int(valid_dur.notna().sum()),
        "median_prescription_duration_hours": round(float(valid_dur.median()), 2) if valid_dur.notna().any() else None,
    }

    # 2. Most frequently recorded medications
    top_meds_df = (
        prescriptions.groupby("drug_clean")
        .agg(
            order_count=("hadm_id", "count"),
            unique_admissions=("hadm_id", "nunique"),
            unique_patients=("subject_id", "nunique"),
        )
        .sort_values("order_count", ascending=False)
        .head(20)
        .reset_index()
    )
    top_meds_df["share_pct"] = (top_meds_df["order_count"] / total_rx * 100.0).round(2)
    top_medications = top_meds_df.rename(columns={"drug_clean": "drug"}).to_dict(orient="records")

    # 3. Recorded dosage distributions for top medications with valid numeric doses & units
    dosage_distributions: List[Dict[str, Any]] = []
    for drug_name in top_meds_df["drug_clean"].head(12).tolist():
        sub = prescriptions[
            (prescriptions["drug_clean"] == drug_name)
            & (prescriptions["dose_numeric"].notna())
            & (prescriptions["dose_numeric"] > 0)
        ]
        if len(sub) < 10:
            continue
        common_unit = sub["dose_unit_rx"].dropna().mode()
        unit_label = str(common_unit.iloc[0]) if len(common_unit) > 0 else "Unknown"
        unit_sub = sub[sub["dose_unit_rx"] == unit_label]["dose_numeric"]
        if len(unit_sub) < 10:
            continue
        dosage_distributions.append(
            {
                "drug": drug_name,
                "unit": unit_label,
                "valid_numeric_orders": int(len(unit_sub)),
                "min_dose": round(float(unit_sub.min()), 2),
                "p25_dose": round(float(unit_sub.quantile(0.25)), 2),
                "median_dose": round(float(unit_sub.median()), 2),
                "mean_dose": round(float(unit_sub.mean()), 2),
                "p75_dose": round(float(unit_sub.quantile(0.75)), 2),
                "max_dose": round(float(unit_sub.max()), 2),
            }
        )

    # 4. Route & frequency distributions
    route_dist = (
        prescriptions["route_clean"]
        .value_counts()
        .head(12)
        .reset_index()
    )
    route_dist.columns = ["route", "count"]
    route_dist["share_pct"] = (route_dist["count"] / total_rx * 100.0).round(2)

    freq_dist = (
        prescriptions["doses_per_24_hrs"]
        .dropna()
        .value_counts()
        .head(8)
        .reset_index()
    )
    freq_dist.columns = ["doses_per_24_hrs", "count"]

    # 5. Medication patterns by clinical diagnosis category (based on ICD long_title keywords)
    diag_merged = diagnoses.merge(d_icd, on=["icd_code", "icd_version"], how="left")
    diag_merged["title_lower"] = diag_merged["long_title"].fillna("").str.lower()

    cohort_rules = {
        "Hypertension": "hypertension",
        "Type 2 Diabetes": "type 2 diabetes|diabetes mellitus without complication",
        "Heart Failure": "heart failure",
        "Kidney Disease / CKD": "chronic kidney disease|acute kidney failure",
        "Sepsis / Infection": "sepsis|pneumonia|urinary tract infection",
    }

    meds_by_diagnosis: Dict[str, List[Dict[str, Any]]] = {}
    for diag_group, pattern in cohort_rules.items():
        group_hadms = set(
            diag_merged[diag_merged["title_lower"].str.contains(pattern, regex=True, na=False)]["hadm_id"].unique()
        )
        sub_rx = prescriptions[prescriptions["hadm_id"].isin(group_hadms)]
        if len(sub_rx) == 0:
            meds_by_diagnosis[diag_group] = []
            continue
        top_g = (
            sub_rx.groupby("drug_clean")
            .agg(order_count=("hadm_id", "count"), unique_admissions=("hadm_id", "nunique"))
            .sort_values("order_count", ascending=False)
            .head(8)
            .reset_index()
        )
        meds_by_diagnosis[diag_group] = top_g.rename(columns={"drug_clean": "drug"}).to_dict(orient="records")

    # 6. Medication intensity (polypharmacy / unique drugs per admission) vs hospital outcomes
    admissions["admittime_dt"] = pd.to_datetime(admissions["admittime"], errors="coerce")
    admissions["dischtime_dt"] = pd.to_datetime(admissions["dischtime"], errors="coerce")
    admissions["los_days"] = (admissions["dischtime_dt"] - admissions["admittime_dt"]).dt.total_seconds() / 86400.0
    admissions["prolonged_los"] = (admissions["los_days"] >= 7.0).astype(int)
    icu_hadm_set = set(icustays["hadm_id"].dropna().unique())
    admissions["icu_admission"] = admissions["hadm_id"].isin(icu_hadm_set).astype(int)

    rx_per_adm = (
        prescriptions.groupby("hadm_id")
        .agg(
            total_rx_orders=("drug_clean", "count"),
            unique_drugs_count=("drug_clean", "nunique"),
            iv_orders=("route_clean", lambda s: int((s == "IV").sum())),
        )
        .reset_index()
    )
    adm_med = admissions.merge(rx_per_adm, on="hadm_id", how="left").fillna(
        {"total_rx_orders": 0, "unique_drugs_count": 0, "iv_orders": 0}
    )

    outcome_associations = {
        "by_prolonged_los": [
            {
                "group": "LOS < 7 Days",
                "admissions": int((adm_med["prolonged_los"] == 0).sum()),
                "median_unique_drugs": round(float(adm_med[adm_med["prolonged_los"] == 0]["unique_drugs_count"].median()), 1),
                "median_total_orders": round(float(adm_med[adm_med["prolonged_los"] == 0]["total_rx_orders"].median()), 1),
                "median_iv_orders": round(float(adm_med[adm_med["prolonged_los"] == 0]["iv_orders"].median()), 1),
            },
            {
                "group": "LOS >= 7 Days",
                "admissions": int((adm_med["prolonged_los"] == 1).sum()),
                "median_unique_drugs": round(float(adm_med[adm_med["prolonged_los"] == 1]["unique_drugs_count"].median()), 1),
                "median_total_orders": round(float(adm_med[adm_med["prolonged_los"] == 1]["total_rx_orders"].median()), 1),
                "median_iv_orders": round(float(adm_med[adm_med["prolonged_los"] == 1]["iv_orders"].median()), 1),
            },
        ],
        "by_icu_stay": [
            {
                "group": "No ICU Stay",
                "admissions": int((adm_med["icu_admission"] == 0).sum()),
                "median_unique_drugs": round(float(adm_med[adm_med["icu_admission"] == 0]["unique_drugs_count"].median()), 1),
                "median_total_orders": round(float(adm_med[adm_med["icu_admission"] == 0]["total_rx_orders"].median()), 1),
                "median_iv_orders": round(float(adm_med[adm_med["icu_admission"] == 0]["iv_orders"].median()), 1),
            },
            {
                "group": "ICU Stay",
                "admissions": int((adm_med["icu_admission"] == 1).sum()),
                "median_unique_drugs": round(float(adm_med[adm_med["icu_admission"] == 1]["unique_drugs_count"].median()), 1),
                "median_total_orders": round(float(adm_med[adm_med["icu_admission"] == 1]["total_rx_orders"].median()), 1),
                "median_iv_orders": round(float(adm_med[adm_med["icu_admission"] == 1]["iv_orders"].median()), 1),
            },
        ],
        "correlation_unique_drugs_vs_los_days": round(
            float(adm_med["unique_drugs_count"].corr(adm_med["los_days"])), 3
        ),
    }

    # 7. Generate medication visualizations
    _generate_medication_charts(top_meds_df, route_dist, adm_med)

    report = {
        "disclaimer": (
            "HISTORICAL RESEARCH ANALYSIS ONLY: These statistics reflect observed inpatient prescription "
            "orders in MIMIC-IV Demo v2.2. Correlation does not imply causation, and historical patterns "
            "do not represent treatment recommendations."
        ),
        "data_quality": data_quality,
        "top_medications": top_medications,
        "dosage_distributions": dosage_distributions,
        "route_distributions": route_dist.to_dict(orient="records"),
        "frequency_distributions": freq_dist.to_dict(orient="records"),
        "medications_by_diagnosis_group": meds_by_diagnosis,
        "outcome_associations": outcome_associations,
        "generated_charts": [
            "med_top_drugs.png",
            "med_routes.png",
            "med_outcome_associations.png",
        ],
    }

    with open(settings.REPORTS_DIR / "medication_analysis_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    init_db()
    save_analysis_metadata("medication_analysis", "medication", report)
    return report


def _generate_medication_charts(
    top_meds_df: pd.DataFrame, route_dist: pd.DataFrame, adm_med: pd.DataFrame
) -> None:
    # 1. Top Drugs
    fig, ax = plt.subplots(figsize=(9, 5))
    sub = top_meds_df.head(12).sort_values("order_count", ascending=True)
    ax.barh(sub["drug_clean"].str.slice(0, 38), sub["order_count"], color="#0d9488")
    ax.set_title("Historical Top 12 Recorded Medications (MIMIC-IV)")
    ax.set_xlabel("Prescription Orders")
    plt.tight_layout()
    plt.savefig(settings.REPORTS_DIR / "med_top_drugs.png", dpi=140)
    plt.close()

    # 2. Administration Routes
    fig, ax = plt.subplots(figsize=(8, 4.5))
    rsub = route_dist.head(8).sort_values("count", ascending=True)
    ax.barh(rsub["route"], rsub["count"], color="#0284c7")
    ax.set_title("Historical Medication Administration Routes")
    ax.set_xlabel("Order Count")
    plt.tight_layout()
    plt.savefig(settings.REPORTS_DIR / "med_routes.png", dpi=140)
    plt.close()

    # 3. Polypharmacy vs Hospital Outcomes
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    adm_med.boxplot(column="unique_drugs_count", by="prolonged_los", ax=axes[0])
    axes[0].set_title("Unique Medications vs Prolonged LOS (>=7d)")
    axes[0].set_xlabel("Prolonged LOS (0=No, 1=Yes)")
    axes[0].set_ylabel("Unique Drugs per Admission")

    adm_med.boxplot(column="unique_drugs_count", by="icu_admission", ax=axes[1])
    axes[1].set_title("Unique Medications vs ICU Stay")
    axes[1].set_xlabel("ICU Stay (0=No, 1=Yes)")
    axes[1].set_ylabel("Unique Drugs per Admission")
    plt.suptitle("")
    plt.tight_layout()
    plt.savefig(settings.REPORTS_DIR / "med_outcome_associations.png", dpi=140)
    plt.close()


if __name__ == "__main__":
    res = run_medication_analysis()
    print("Medication analysis complete.")
    print("Data Quality:", json.dumps(res["data_quality"], indent=2))
    print("Outcome Associations:", json.dumps(res["outcome_associations"], indent=2))
