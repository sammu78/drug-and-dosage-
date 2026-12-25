"""Phase 3: MIMIC-IV data cleaning, preprocessing, privacy protection, and Exploratory Data Analysis (EDA)."""
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

from app.config import settings
from app.data.loader import load_mimic_table
from app.database import init_db, save_analysis_metadata


# Verified top blood chemistry & hematology itemids from Phase 2 inspection
LAB_ITEM_MAP = {
    50971: "potassium",
    50983: "sodium",
    50912: "creatinine",
    50902: "chloride",
    51006: "bun",
    51221: "hematocrit",
    50882: "bicarbonate",
    50868: "anion_gap",
    51265: "platelets",
    51222: "hemoglobin",
    51301: "wbc",
    50931: "glucose",
}


def run_preprocessing_and_eda(mimic_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Load, clean, join, and analyze MIMIC-IV tables; produce processed datasets and EDA artifacts."""
    base_dir = Path(mimic_dir or settings.MIMIC_IV_DIR)

    # 1. Load authorized MIMIC-IV tables
    patients = load_mimic_table("hosp", "patients", mimic_dir=base_dir)
    admissions = load_mimic_table("hosp", "admissions", mimic_dir=base_dir)
    diagnoses = load_mimic_table("hosp", "diagnoses_icd", mimic_dir=base_dir)
    d_icd = load_mimic_table("hosp", "d_icd_diagnoses", mimic_dir=base_dir)
    labevents = load_mimic_table(
        "hosp",
        "labevents",
        mimic_dir=base_dir,
        usecols=["subject_id", "hadm_id", "itemid", "charttime", "valuenum", "valueuom", "flag"],
    )
    prescriptions = load_mimic_table(
        "hosp",
        "prescriptions",
        mimic_dir=base_dir,
        usecols=[
            "subject_id",
            "hadm_id",
            "starttime",
            "stoptime",
            "drug_type",
            "drug",
            "dose_val_rx",
            "dose_unit_rx",
            "doses_per_24_hrs",
            "route",
        ],
    )
    icustays = load_mimic_table("icu", "icustays", mimic_dir=base_dir)

    # 2. Deduplication checks
    dup_stats = {
        "patients_duplicates": int(patients.duplicated().sum()),
        "admissions_duplicates": int(admissions.duplicated().sum()),
        "diagnoses_duplicates": int(diagnoses.duplicated().sum()),
        "labevents_duplicates": int(labevents.duplicated().sum()),
        "prescriptions_duplicates": int(prescriptions.duplicated().sum()),
        "icustays_duplicates": int(icustays.duplicated().sum()),
    }
    patients = patients.drop_duplicates().copy()
    admissions = admissions.drop_duplicates().copy()
    labevents = labevents.drop_duplicates().copy()
    prescriptions = prescriptions.drop_duplicates().copy()

    # 3. Date/time processing and admission outcomes
    admissions["admittime_dt"] = pd.to_datetime(admissions["admittime"], errors="coerce")
    admissions["dischtime_dt"] = pd.to_datetime(admissions["dischtime"], errors="coerce")
    admissions["los_days"] = (
        admissions["dischtime_dt"] - admissions["admittime_dt"]
    ).dt.total_seconds() / 86400.0
    # Filter invalid negative LOS if any
    valid_los_mask = admissions["los_days"].notna() & (admissions["los_days"] >= 0)
    admissions = admissions.loc[valid_los_mask].copy()

    admissions["prolonged_los"] = (admissions["los_days"] >= 7.0).astype(int)
    icu_hadm_set = set(icustays["hadm_id"].dropna().unique())
    admissions["icu_admission"] = admissions["hadm_id"].isin(icu_hadm_set).astype(int)
    admissions["ed_visit_flag"] = admissions["edregtime"].notna().astype(int)
    admissions["is_emergency_admit"] = (
        admissions["admission_type"].astype(str).str.contains("EMER|URGENT", case=False, na=False)
    ).astype(int)

    # 4. Join patients + admissions
    cohort = admissions.merge(
        patients[["subject_id", "gender", "anchor_age"]],
        on="subject_id",
        how="left",
    )
    cohort["gender_male"] = (cohort["gender"] == "M").astype(int)

    # 5. Early admission lab processing (-6h to +24h from admittime) to avoid temporal leakage
    target_labs = labevents[labevents["itemid"].isin(LAB_ITEM_MAP.keys())].copy()
    target_labs["lab_name"] = target_labs["itemid"].map(LAB_ITEM_MAP)
    target_labs["charttime_dt"] = pd.to_datetime(target_labs["charttime"], errors="coerce")
    target_labs["valuenum"] = pd.to_numeric(target_labs["valuenum"], errors="coerce")
    target_labs = target_labs.dropna(subset=["hadm_id", "charttime_dt", "valuenum"]).copy()

    target_labs = target_labs.merge(
        cohort[["hadm_id", "admittime_dt"]], on="hadm_id", how="inner"
    )
    target_labs["hours_from_admit"] = (
        target_labs["charttime_dt"] - target_labs["admittime_dt"]
    ).dt.total_seconds() / 3600.0

    early_labs = target_labs[
        (target_labs["hours_from_admit"] >= -6.0) & (target_labs["hours_from_admit"] <= 24.0)
    ].copy()

    # Save cleaned early labs sequence for Phase 5 Deep Learning
    early_labs_out = early_labs[
        ["subject_id", "hadm_id", "lab_name", "hours_from_admit", "valuenum"]
    ].copy()
    early_labs_out.to_parquet(settings.PROCESSED_DIR / "early_labs_timeseries.parquet", index=False) \
        if _has_parquet() else early_labs_out.to_csv(settings.PROCESSED_DIR / "early_labs_timeseries.csv", index=False)

    # Aggregate early lab statistics (first value, mean, abnormal count)
    early_sorted = early_labs.sort_values(["hadm_id", "lab_name", "hours_from_admit"])
    first_labs = (
        early_sorted.groupby(["hadm_id", "lab_name"])["valuenum"]
        .first()
        .unstack("lab_name")
        .add_prefix("first_")
    )
    lab_counts = early_sorted.groupby("hadm_id").size().rename("early_lab_count")
    abnormal_counts = (
        early_sorted[early_sorted["flag"].notna()]
        .groupby("hadm_id")
        .size()
        .rename("early_abnormal_lab_count")
    )

    cohort = cohort.merge(first_labs, on="hadm_id", how="left")
    cohort = cohort.merge(lab_counts, on="hadm_id", how="left")
    cohort = cohort.merge(abnormal_counts, on="hadm_id", how="left")
    cohort["early_lab_count"] = cohort["early_lab_count"].fillna(0).astype(int)
    cohort["early_abnormal_lab_count"] = cohort["early_abnormal_lab_count"].fillna(0).astype(int)

    # Save modeling cohort (includes subject_id ONLY internally for GroupShuffleSplit; stripped in API)
    cohort_cols = [
        "subject_id",
        "hadm_id",
        "anchor_age",
        "gender",
        "gender_male",
        "admission_type",
        "insurance",
        "marital_status",
        "ed_visit_flag",
        "is_emergency_admit",
        "early_lab_count",
        "early_abnormal_lab_count",
        *[f"first_{name}" for name in sorted(set(LAB_ITEM_MAP.values()))],
        "los_days",
        "prolonged_los",
        "icu_admission",
        "hospital_expire_flag",
    ]
    cohort_clean = cohort[[c for c in cohort_cols if c in cohort.columns]].copy()
    cohort_clean.to_csv(settings.PROCESSED_DIR / "cohort_admissions.csv", index=False)

    # 6. Prepare diagnosis and medication summary tables for EDA
    diag_merged = diagnoses.merge(d_icd, on=["icd_code", "icd_version"], how="left")
    top_diagnoses = (
        diag_merged["long_title"]
        .dropna()
        .value_counts()
        .head(12)
        .reset_index()
    )
    top_diagnoses.columns = ["diagnosis", "count"]

    top_meds = (
        prescriptions["drug"]
        .dropna()
        .astype(str)
        .str.strip()
        .value_counts()
        .head(15)
        .reset_index()
    )
    top_meds.columns = ["drug", "count"]

    # 7. Generate EDA Charts (saved to backend/data/reports)
    _generate_eda_charts(cohort_clean, top_diagnoses, top_meds)

    # 8. Build privacy-safe EDA JSON summary
    lab_feature_cols = [f"first_{name}" for name in sorted(set(LAB_ITEM_MAP.values()))]
    missing_summary = {}
    for col in lab_feature_cols + ["anchor_age", "gender", "admission_type", "insurance"]:
        if col in cohort_clean.columns:
            mc = int(cohort_clean[col].isna().sum())
            missing_summary[col] = {
                "missing_count": mc,
                "missing_pct": round((mc / len(cohort_clean)) * 100.0, 2),
            }

    lab_distributions = {}
    for col in lab_feature_cols:
        if col in cohort_clean.columns:
            s = cohort_clean[col].dropna()
            if len(s) > 0:
                lab_distributions[col.replace("first_", "")] = {
                    "count": int(len(s)),
                    "mean": round(float(s.mean()), 2),
                    "median": round(float(s.median()), 2),
                    "std": round(float(s.std()), 2),
                    "min": round(float(s.min()), 2),
                    "max": round(float(s.max()), 2),
                }

    eda_summary = {
        "cohort_counts": {
            "unique_patients": int(cohort_clean["subject_id"].nunique()),
            "total_admissions": int(len(cohort_clean)),
            "prolonged_los_count": int(cohort_clean["prolonged_los"].sum()),
            "non_prolonged_los_count": int((cohort_clean["prolonged_los"] == 0).sum()),
            "icu_admission_count": int(cohort_clean["icu_admission"].sum()),
            "non_icu_admission_count": int((cohort_clean["icu_admission"] == 0).sum()),
            "hospital_mortality_count": int(cohort_clean["hospital_expire_flag"].sum()),
        },
        "demographics": {
            "age_min": int(cohort_clean["anchor_age"].min()),
            "age_max": int(cohort_clean["anchor_age"].max()),
            "age_mean": round(float(cohort_clean["anchor_age"].mean()), 1),
            "age_median": round(float(cohort_clean["anchor_age"].median()), 1),
            "gender_distribution": {
                str(k): int(v) for k, v in cohort_clean["gender"].value_counts().to_dict().items()
            },
            "age_histogram": _compute_histogram(cohort_clean["anchor_age"], bins=8),
        },
        "admissions": {
            "admission_type_counts": {
                str(k): int(v)
                for k, v in cohort_clean["admission_type"].value_counts().to_dict().items()
            },
            "insurance_counts": {
                str(k): int(v)
                for k, v in cohort_clean["insurance"].fillna("Unknown").value_counts().to_dict().items()
            },
            "los_days_median": round(float(cohort_clean["los_days"].median()), 2),
            "los_days_mean": round(float(cohort_clean["los_days"].mean()), 2),
            "los_histogram": _compute_histogram(cohort_clean["los_days"].clip(upper=30), bins=10),
        },
        "top_diagnoses": top_diagnoses.to_dict(orient="records"),
        "top_medications": top_meds.to_dict(orient="records"),
        "lab_distributions": lab_distributions,
        "missing_values": missing_summary,
        "deduplication_stats": dup_stats,
        "generated_charts": [
            "eda_demographics_outcomes.png",
            "eda_los_distribution.png",
            "eda_top_diagnoses.png",
            "eda_top_medications.png",
            "eda_missing_values.png",
        ],
    }

    with open(settings.REPORTS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    _write_preprocessing_report(eda_summary, settings.REPORTS_DIR / "preprocessing_report.md")
    init_db()
    save_analysis_metadata("eda_summary", "data_preprocessing", eda_summary)
    return eda_summary


def _has_parquet() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


def _compute_histogram(series: pd.Series, bins: int = 8) -> List[Dict[str, Any]]:
    clean = series.dropna()
    if len(clean) == 0:
        return []
    counts, edges = np.histogram(clean, bins=bins)
    out = []
    for i in range(len(counts)):
        out.append(
            {
                "range": f"{edges[i]:.1f}-{edges[i+1]:.1f}",
                "count": int(counts[i]),
            }
        )
    return out


def _generate_eda_charts(
    cohort: pd.DataFrame, top_diagnoses: pd.DataFrame, top_meds: pd.DataFrame
) -> None:
    sns.set_theme(style="whitegrid")

    # 1. Demographics & Outcomes
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    sns.histplot(cohort["anchor_age"], bins=15, kde=True, color="#0284c7", ax=axes[0])
    axes[0].set_title("Patient Age Distribution (Admissions)")
    axes[0].set_xlabel("Anchor Age (Years)")

    cohort["gender"].value_counts().plot(kind="bar", color=["#0f766e", "#0284c7"], ax=axes[1])
    axes[1].set_title("Biological Sex Distribution")
    axes[1].set_xlabel("Gender")
    axes[1].tick_params(axis="x", rotation=0)

    outcome_counts = pd.Series(
        {
            "LOS < 7d": int((cohort["prolonged_los"] == 0).sum()),
            "LOS >= 7d": int((cohort["prolonged_los"] == 1).sum()),
            "ICU Stay": int((cohort["icu_admission"] == 1).sum()),
            "Mortality": int((cohort["hospital_expire_flag"] == 1).sum()),
        }
    )
    outcome_counts.plot(kind="bar", color=["#0d9488", "#f59e0b", "#2563eb", "#dc2626"], ax=axes[2])
    axes[2].set_title("Hospital Outcome Counts")
    axes[2].tick_params(axis="x", rotation=20)
    plt.tight_layout()
    plt.savefig(settings.REPORTS_DIR / "eda_demographics_outcomes.png", dpi=150)
    plt.close()

    # 2. Length of Stay Distribution
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(cohort["los_days"].clip(upper=30), bins=20, color="#0d9488", kde=True, ax=ax)
    ax.axvline(7.0, color="#dc2626", linestyle="--", label="Prolonged LOS Threshold (7 Days)")
    ax.set_title("Hospital Length of Stay Distribution (Capped at 30d for Display)")
    ax.set_xlabel("Length of Stay (Days)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(settings.REPORTS_DIR / "eda_los_distribution.png", dpi=150)
    plt.close()

    # 3. Top Diagnoses
    fig, ax = plt.subplots(figsize=(10, 5))
    td = top_diagnoses.sort_values("count", ascending=True)
    ax.barh(td["diagnosis"].str.slice(0, 48), td["count"], color="#0284c7")
    ax.set_title("Top 12 Recorded ICD Diagnoses (MIMIC-IV)")
    ax.set_xlabel("Frequency")
    plt.tight_layout()
    plt.savefig(settings.REPORTS_DIR / "eda_top_diagnoses.png", dpi=150)
    plt.close()

    # 4. Top Medications
    fig, ax = plt.subplots(figsize=(10, 5))
    tm = top_meds.sort_values("count", ascending=True)
    ax.barh(tm["drug"].str.slice(0, 40), tm["count"], color="#0d9488")
    ax.set_title("Top 15 Historically Prescribed Medications")
    ax.set_xlabel("Prescription Orders")
    plt.tight_layout()
    plt.savefig(settings.REPORTS_DIR / "eda_top_medications.png", dpi=150)
    plt.close()

    # 5. Missing Values in Early 24h Lab Features
    lab_cols = [c for c in cohort.columns if c.startswith("first_")]
    miss_pct = (cohort[lab_cols].isna().mean() * 100.0).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.barh([c.replace("first_", "") for c in miss_pct.index], miss_pct.values, color="#64748b")
    ax.set_title("Missing Value Percentage in First-24h Admission Labs")
    ax.set_xlabel("Missing (%)")
    plt.tight_layout()
    plt.savefig(settings.REPORTS_DIR / "eda_missing_values.png", dpi=150)
    plt.close()


def _write_preprocessing_report(summary: Dict[str, Any], out_path: Path) -> None:
    cc = summary["cohort_counts"]
    lines = [
        "# MediFusion-X: Data Preprocessing & Exploratory Data Analysis Report",
        "",
        "## 1. Cohort Summary (Leakage-Free Early Admission Window)",
        f"- **Unique Patients:** {cc['unique_patients']}",
        f"- **Total Valid Admissions:** {cc['total_admissions']}",
        f"- **Prolonged LOS (>= 7 days):** {cc['prolonged_los_count']} ({round(cc['prolonged_los_count']/cc['total_admissions']*100, 1)}%)",
        f"- **ICU Admissions:** {cc['icu_admission_count']} ({round(cc['icu_admission_count']/cc['total_admissions']*100, 1)}%)",
        f"- **In-Hospital Mortality:** {cc['hospital_mortality_count']} ({round(cc['hospital_mortality_count']/cc['total_admissions']*100, 1)}%)",
        "",
        "## 2. Temporal Leakage Prevention",
        "- Only laboratory measurements recorded within **[-6 hours, +24 hours]** relative to `admittime` are aggregated as baseline predictive features.",
        "- Discharge diagnoses, total prescription counts, and post-24h events are **excluded** from outcome predictors.",
        "- Patient identifiers (`subject_id`, `hadm_id`) are retained strictly internally for patient-disjoint `GroupShuffleSplit` and stripped from frontend APIs.",
        "",
        "## 3. Deduplication Audit",
        f"```json\n{json.dumps(summary['deduplication_stats'], indent=2)}\n```",
        "",
        "## 4. Generated EDA Visualizations",
    ]
    for chart in summary["generated_charts"]:
        lines.append(f"- `{chart}`")
    out_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    res = run_preprocessing_and_eda()
    print("Preprocessing & EDA complete. Cohort counts:", res["cohort_counts"])
