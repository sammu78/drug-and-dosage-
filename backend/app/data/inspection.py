"""Phase 2: Automated MIMIC-IV dataset inspection and structure reporting."""
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd

from app.config import settings
from app.data.loader import discover_mimic_tables, load_mimic_table
from app.database import init_db, save_analysis_metadata


KEY_TABLES_PRIORITY = [
    ("hosp", "patients"),
    ("hosp", "admissions"),
    ("hosp", "transfers"),
    ("hosp", "diagnoses_icd"),
    ("hosp", "d_icd_diagnoses"),
    ("hosp", "procedures_icd"),
    ("hosp", "d_icd_procedures"),
    ("hosp", "labevents"),
    ("hosp", "d_labitems"),
    ("hosp", "prescriptions"),
    ("hosp", "pharmacy"),
    ("hosp", "emar"),
    ("hosp", "emar_detail"),
    ("hosp", "microbiologyevents"),
    ("icu", "icustays"),
    ("icu", "chartevents"),
    ("icu", "d_items"),
    ("icu", "inputevents"),
    ("icu", "outputevents"),
]

TABLE_DESCRIPTIONS = {
    "hosp.patients": "Core patient demographics (de-identified anchor age, gender, date of death).",
    "hosp.admissions": "Hospital inpatient admissions (admittime, dischtime, admission_type, hospital_expire_flag).",
    "hosp.transfers": "In-hospital unit transfers and careunit movements.",
    "hosp.diagnoses_icd": "ICD-9/ICD-10 billed diagnosis codes assigned per admission.",
    "hosp.d_icd_diagnoses": "Reference dictionary mapping ICD codes to clinical diagnosis titles.",
    "hosp.procedures_icd": "ICD procedure codes recorded during hospitalization.",
    "hosp.d_icd_procedures": "Reference dictionary for ICD procedure descriptions.",
    "hosp.labevents": "Timestamped laboratory measurements and reference flags.",
    "hosp.d_labitems": "Laboratory item reference dictionary (itemid -> label, fluid, category).",
    "hosp.prescriptions": "Medication orders (drug, formulary_drug_cd, dose_val_rx, dose_unit_rx, route, starttime, stoptime).",
    "hosp.pharmacy": "Pharmacy dispensing and medication frequency/dosing metadata.",
    "hosp.emar": "Electronic Medication Administration Record events.",
    "hosp.emar_detail": "Detailed medication administration dose given and administration site/notes.",
    "hosp.microbiologyevents": "Microbiology culture tests and antibiotic susceptibility records.",
    "icu.icustays": "ICU stay records (intime, outtime, length of stay los, careunit).",
    "icu.chartevents": "High-frequency charted ICU vitals and clinical observations.",
    "icu.d_items": "ICU item dictionary mapping itemid to labels and units.",
    "icu.inputevents": "Intravenous fluids and continuous infusion administration events.",
    "icu.outputevents": "Fluid output measurements during ICU stays.",
}


def inspect_mimic_dataset(mimic_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Inspect all available MIMIC-IV tables, dimensions, columns, missing values, duplicates, and key fields."""
    base_dir = Path(mimic_dir or settings.MIMIC_IV_DIR)
    discovered = discover_mimic_tables(base_dir)

    table_summaries: List[Dict[str, Any]] = []
    for full_name, meta in discovered.items():
        df = load_mimic_table(meta["module"], meta["table"], mimic_dir=base_dir)
        row_count = int(len(df))
        col_count = int(len(df.columns))
        duplicate_rows = int(df.duplicated().sum())

        columns_info = []
        for col in df.columns:
            missing_cnt = int(df[col].isna().sum())
            missing_pct = round((missing_cnt / row_count) * 100.0, 2) if row_count > 0 else 0.0
            columns_info.append(
                {
                    "name": str(col),
                    "dtype": str(df[col].dtype),
                    "missing_count": missing_cnt,
                    "missing_pct": missing_pct,
                    "n_unique": int(df[col].nunique(dropna=True)),
                }
            )

        table_summaries.append(
            {
                "full_name": full_name,
                "module": meta["module"],
                "table": meta["table"],
                "format": meta["format"],
                "file_size_bytes": Path(meta["path"]).stat().st_size,
                "description": TABLE_DESCRIPTIONS.get(
                    full_name, "Authorized MIMIC-IV auxiliary/reference table."
                ),
                "rows": row_count,
                "columns_count": col_count,
                "duplicate_rows": duplicate_rows,
                "columns": columns_info,
            }
        )

    # Investigate core outcome and clinical variables from actual data
    patients_df = load_mimic_table("hosp", "patients", mimic_dir=base_dir)
    admissions_df = load_mimic_table("hosp", "admissions", mimic_dir=base_dir)
    prescriptions_df = load_mimic_table("hosp", "prescriptions", mimic_dir=base_dir)
    icustays_df = load_mimic_table("icu", "icustays", mimic_dir=base_dir)

    admissions_df["admittime_dt"] = pd.to_datetime(admissions_df["admittime"], errors="coerce")
    admissions_df["dischtime_dt"] = pd.to_datetime(admissions_df["dischtime"], errors="coerce")
    los_days = (admissions_df["dischtime_dt"] - admissions_df["admittime_dt"]).dt.total_seconds() / 86400.0

    # Medication field audit
    med_fields = {
        "prescriptions_columns": [str(c) for c in prescriptions_df.columns],
        "prescriptions_row_count": int(len(prescriptions_df)),
        "unique_drugs_count": int(prescriptions_df["drug"].dropna().nunique()),
        "dose_val_rx_non_null": int(prescriptions_df["dose_val_rx"].notna().sum()),
        "dose_unit_rx_non_null": int(prescriptions_df["dose_unit_rx"].notna().sum()),
        "route_non_null": int(prescriptions_df["route"].notna().sum()),
        "starttime_non_null": int(prescriptions_df["starttime"].notna().sum()),
        "stoptime_non_null": int(prescriptions_df["stoptime"].notna().sum()),
    }

    outcome_summary = {
        "unique_patients": int(patients_df["subject_id"].nunique()),
        "total_admissions": int(len(admissions_df)),
        "total_icu_stays": int(len(icustays_df)),
        "hospital_expire_flag_counts": {
            str(k): int(v) for k, v in admissions_df["hospital_expire_flag"].value_counts(dropna=False).to_dict().items()
        },
        "admission_los_days_median": round(float(los_days.median()), 2),
        "admission_los_days_mean": round(float(los_days.mean()), 2),
        "admission_los_days_p75": round(float(los_days.quantile(0.75)), 2),
        "prolonged_los_ge_7_days_count": int((los_days >= 7.0).sum()),
        "prolonged_los_lt_7_days_count": int((los_days < 7.0).sum()),
    }

    report = {
        "dataset_path": str(base_dir),
        "total_tables_found": len(table_summaries),
        "tables": table_summaries,
        "outcome_summary": outcome_summary,
        "medication_fields_audit": med_fields,
    }

    report_json_path = settings.REPORTS_DIR / "dataset_inspection_report.json"
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    report_md_path = settings.REPORTS_DIR / "dataset_inspection_report.md"
    _write_markdown_report(report, report_md_path)

    init_db()
    save_analysis_metadata("dataset_inspection", "data_inspection", report)
    return report


def _write_markdown_report(report: Dict[str, Any], out_path: Path) -> None:
    lines = [
        "# MediFusion-X: MIMIC-IV Dataset Inspection Report",
        "",
        f"- **Authorized Dataset Path:** `{report['dataset_path']}`",
        f"- **Total Discovered Tables:** {report['total_tables_found']}",
        "",
        "## 1. Outcome & Cohort Feasibility Summary",
        "",
    ]
    out = report["outcome_summary"]
    lines.extend(
        [
            f"- **Unique Patients (`subject_id`):** {out['unique_patients']}",
            f"- **Total Hospital Admissions (`hadm_id`):** {out['total_admissions']}",
            f"- **Total ICU Stays (`stay_id`):** {out['total_icu_stays']}",
            f"- **Hospital Mortality (`hospital_expire_flag`):** {out['hospital_expire_flag_counts']}",
            f"- **Admission Length of Stay (days):** Median = {out['admission_los_days_median']}, Mean = {out['admission_los_days_mean']}, P75 = {out['admission_los_days_p75']}",
            f"- **Prolonged LOS (>= 7 days):** {out['prolonged_los_ge_7_days_count']} admissions vs {out['prolonged_los_lt_7_days_count']} (< 7 days)",
            "",
            "## 2. Medication Fields Verification (`hosp.prescriptions`)",
            "",
        ]
    )
    med = report["medication_fields_audit"]
    lines.extend(
        [
            f"- **Total Prescription Rows:** {med['prescriptions_row_count']}",
            f"- **Unique Drug Names:** {med['unique_drugs_count']}",
            f"- **`dose_val_rx` non-null:** {med['dose_val_rx_non_null']}",
            f"- **`dose_unit_rx` non-null:** {med['dose_unit_rx_non_null']}",
            f"- **`route` non-null:** {med['route_non_null']}",
            f"- **`starttime` / `stoptime` non-null:** {med['starttime_non_null']} / {med['stoptime_non_null']}",
            "",
            "## 3. Discovered Tables & Dimensions",
            "",
            "| Table | Module | Format | Rows | Columns | Duplicate Rows |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    for t in report["tables"]:
        lines.append(
            f"| `{t['full_name']}` | {t['module']} | {t['format']} | {t['rows']} | {t['columns_count']} | {t['duplicate_rows']} |"
        )
    out_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    summary = inspect_mimic_dataset()
    print(f"Inspected {summary['total_tables_found']} tables from {summary['dataset_path']}")
    print("Outcome summary:", json.dumps(summary["outcome_summary"], indent=2))
    print("Medication fields:", json.dumps(summary["medication_fields_audit"], indent=2))
