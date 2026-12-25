"""Dashboard API endpoints serving verified MIMIC-IV overview, EDA, and model summaries."""
import json
from fastapi import APIRouter, HTTPException

from app.config import settings
from app.database import list_model_experiments

router = APIRouter(prefix="/api/dashboard", tags=["Dashboard"])


def _read_report(name: str):
    path = settings.REPORTS_DIR / name
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Report '{name}' not generated yet.")
    return json.loads(path.read_text(encoding="utf-8"))


@router.get("/overview")
def get_dashboard_overview():
    """Return high-level verified statistics for Page 1: Dashboard."""
    inspection = _read_report("dataset_inspection_report.json")
    eda = _read_report("eda_summary.json")
    ml = _read_report("ml_evaluation_report.json")
    dl = _read_report("dl_evaluation_report.json")
    meds = _read_report("medication_analysis_report.json")

    return {
        "project_name": "MediFusion-X",
        "subtitle": "Explainable Hybrid AI Framework for Patient Outcome Prediction and Medication Pattern Analysis Using MIMIC-IV",
        "disclaimer": (
            "Academic research analytics platform powered strictly by MIMIC-IV Demo v2.2. "
            "Not a medical device or clinical prescribing tool."
        ),
        "dataset_overview": {
            "total_tables": inspection.get("total_tables_found", 0),
            "tables": [
                {
                    "full_name": t["full_name"],
                    "module": t["module"],
                    "rows": t["rows"],
                    "columns_count": t["columns_count"],
                }
                for t in inspection.get("tables", [])
            ],
        },
        "cohort_counts": eda.get("cohort_counts", {}),
        "demographics": eda.get("demographics", {}),
        "admissions": eda.get("admissions", {}),
        "top_diagnoses": eda.get("top_diagnoses", [])[:8],
        "top_medications": meds.get("top_medications", [])[:10],
        "ml_comparison": ml.get("comparison_table", []),
        "dl_summary": {
            tk: {
                "task_label": tv.get("task_label"),
                "metrics": tv.get("metrics"),
                "comparison_vs_best_ml": tv.get("comparison_vs_best_ml"),
            }
            for tk, tv in dl.get("tasks", {}).items()
        },
        "experiments_logged": len(list_model_experiments()),
        "key_findings": [
            f"Evaluated {eda['cohort_counts']['total_admissions']} hospital admissions across {eda['cohort_counts']['unique_patients']} unique MIMIC-IV patients with zero patient overlap between train and test splits.",
            f"XGBoost achieved {ml['tasks']['icu_admission']['models']['xgboost']['roc_auc']} ROC-AUC (F1={ml['tasks']['icu_admission']['models']['xgboost']['f1_score']}) for ICU admission risk from first-24h baseline labs.",
            "Tabular ML outperformed the PyTorch LSTM on this 100-patient cohort, demonstrating why model selection must match sample size.",
            f"Historical medication analysis across {meds['data_quality']['total_prescription_records']} prescription orders shows higher polypharmacy (median {meds['outcome_associations']['by_prolonged_los'][1]['median_unique_drugs']} vs {meds['outcome_associations']['by_prolonged_los'][0]['median_unique_drugs']} drugs) in stays >= 7 days (r={meds['outcome_associations']['correlation_unique_drugs_vs_los_days']}).",
        ],
    }
