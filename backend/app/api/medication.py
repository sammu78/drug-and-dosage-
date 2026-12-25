"""Historical Medication Pattern Analysis & Candidate Dosage Decision-Support endpoints."""
import json
from typing import Optional
from fastapi import APIRouter, HTTPException, Query

from app.config import settings
from app.medication.indian_formulary import recommend_by_symptoms_and_factors
from app.medication.simulator import run_counterfactual_simulation
from app.ml.medication_recommender import COHORT_PATTERNS, recommend_medicines_and_dosage
from app.schemas.requests import (
    CounterfactualSimulationRequest,
    MedicationRecommendationRequest,
    SymptomRecommendationRequest,
)

router = APIRouter(prefix="/api/medication", tags=["Medication Analysis"])


@router.get("/recommender-meta")
def get_recommender_metadata():
    """Return available diagnosis cohorts and trained model performance summary."""
    report_path = settings.REPORTS_DIR / "medication_recommender_report.json"
    metrics = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    return {
        "cohorts": [
            {"key": k, "label": v["label"]} for k, v in COHORT_PATTERNS.items()
        ],
        "metrics": metrics,
    }


@router.post("/recommend")
def recommend_medication_and_dosage(payload: MedicationRecommendationRequest):
    """Evaluate safety gates, rank MIMIC-IV candidate medicines, and compute ML+SHAP dosage estimates."""
    try:
        labs = {
            "first_glucose": payload.first_glucose,
            "first_creatinine": payload.first_creatinine,
            "first_potassium": payload.first_potassium,
            "first_sodium": payload.first_sodium,
            "first_bun": payload.first_bun,
            "first_chloride": payload.first_chloride,
            "first_bicarbonate": payload.first_bicarbonate,
            "first_anion_gap": payload.first_anion_gap,
            "first_hemoglobin": payload.first_hemoglobin,
            "first_wbc": payload.first_wbc,
            "first_platelets": payload.first_platelets,
        }
        return recommend_medicines_and_dosage(
            diagnosis_cohort=payload.diagnosis_cohort,
            age=payload.anchor_age,
            gender_male=payload.gender_male,
            labs=labs,
            allergies=payload.allergies,
            current_medications=payload.current_medications,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Recommendation error: {exc}") from exc


@router.post("/symptom-recommend")
def recommend_by_patient_symptoms(payload: SymptomRecommendationRequest):
    """Recommend Indian medicines & age/weight/renal-adjusted dosages from symptoms & patient factors."""
    try:
        return recommend_by_symptoms_and_factors(
            symptoms_query=payload.symptoms_query,
            age_years=payload.age_years,
            gender_male=payload.gender_male,
            weight_kg=payload.weight_kg,
            creatinine=payload.creatinine,
            glucose=payload.glucose,
            potassium=payload.potassium,
            platelets=payload.platelets,
            is_pregnant=payload.is_pregnant,
            allergies=payload.allergies,
            current_medications=payload.current_medications,
            top_k=payload.top_k,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Symptom recommendation error: {exc}") from exc


@router.post("/simulate")
def simulate_counterfactual_patient(payload: CounterfactualSimulationRequest):
    """Run digital-twin counterfactual simulation comparing baseline vs modified patient parameters."""
    try:
        return run_counterfactual_simulation(payload.baseline, payload.counterfactual)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Simulation error: {exc}") from exc


@router.get("/analysis")
def get_medication_analysis(
    diagnosis_group: Optional[str] = Query(None, description="Optional diagnosis cohort filter"),
    search: Optional[str] = Query(None, description="Filter top medications by drug name"),
):
    path = settings.REPORTS_DIR / "medication_analysis_report.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Medication analysis report not found.")
    report = json.loads(path.read_text(encoding="utf-8"))

    if search:
        q = search.lower()
        report["top_medications"] = [
            m for m in report.get("top_medications", []) if q in m["drug"].lower()
        ]
        report["dosage_distributions"] = [
            d for d in report.get("dosage_distributions", []) if q in d["drug"].lower()
        ]

    groups = report.get("medications_by_diagnosis_group", {})
    if diagnosis_group and diagnosis_group in groups:
        report["selected_diagnosis_medications"] = groups[diagnosis_group]
    else:
        report["selected_diagnosis_medications"] = []

    return report
