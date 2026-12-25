"""Counterfactual Digital-Twin Patient Simulator (aligned with Daglarli, IEEE Access 2026).

Simulates how changes in renal function (creatinine/eGFR/CrCl), electrolytes, glucose, weight,
or concomitant medications alter drug safety gating, dosage predictions, and clinical acuity risk.
"""
from typing import Any, Dict, List
from app.medication.indian_formulary import recommend_by_symptoms_and_factors
from app.ml.predict import run_prediction
from app.schemas.requests import SymptomRecommendationRequest


def run_counterfactual_simulation(
    baseline: SymptomRecommendationRequest,
    counterfactual: SymptomRecommendationRequest,
) -> Dict[str, Any]:
    """Compare baseline vs counterfactual patient profiles across dosing, safety, and acuity risk."""
    base_res = recommend_by_symptoms_and_factors(
        symptoms_query=baseline.symptoms_query,
        age_years=baseline.age_years,
        gender_male=baseline.gender_male,
        weight_kg=baseline.weight_kg,
        creatinine=baseline.creatinine,
        glucose=baseline.glucose,
        potassium=baseline.potassium,
        platelets=baseline.platelets,
        is_pregnant=baseline.is_pregnant,
        allergies=baseline.allergies,
        current_medications=baseline.current_medications,
        top_k=5,
    )
    sim_res = recommend_by_symptoms_and_factors(
        symptoms_query=counterfactual.symptoms_query,
        age_years=counterfactual.age_years,
        gender_male=counterfactual.gender_male,
        weight_kg=counterfactual.weight_kg,
        creatinine=counterfactual.creatinine,
        glucose=counterfactual.glucose,
        potassium=counterfactual.potassium,
        platelets=counterfactual.platelets,
        is_pregnant=counterfactual.is_pregnant,
        allergies=counterfactual.allergies,
        current_medications=counterfactual.current_medications,
        top_k=5,
    )

    # Compute baseline vs simulated ICU / Clinical Acuity Risk using trained MIMIC-IV XGBoost model
    base_risk = _compute_acuity_risk(baseline)
    sim_risk = _compute_acuity_risk(counterfactual)
    risk_delta = round((sim_risk - base_risk) * 100.0, 2)

    # Compare drug-by-drug safety & dosage shifts
    sim_by_name = {
        r["medicine_name"]: r for r in sim_res["indian_medicines_recommendations"]
    }
    drug_deltas: List[Dict[str, Any]] = []
    safety_changes_summary: List[str] = []

    for b_rec in base_res["indian_medicines_recommendations"]:
        name = b_rec["medicine_name"]
        s_rec = sim_by_name.get(name)
        if not s_rec:
            continue
        b_status = b_rec["safety"]["status"]
        s_status = s_rec["safety"]["status"]
        b_dose = b_rec["recommended_dose"] or "WITHHELD"
        s_dose = s_rec["recommended_dose"] or "WITHHELD"

        changed = (b_status != s_status) or (b_dose != s_dose) or (b_rec["renal_adjustment_note"] != s_rec["renal_adjustment_note"])
        if changed:
            safety_changes_summary.append(
                f"{name} ({b_rec['primary_ingredient']}): Safety {b_status} -> {s_status}; Dose '{b_dose}' -> '{s_dose}'."
            )

        drug_deltas.append(
            {
                "medicine_name": name,
                "generic_composition": b_rec["generic_composition"],
                "baseline_status": b_status,
                "simulated_status": s_status,
                "baseline_dose": b_dose,
                "simulated_dose": s_dose,
                "baseline_renal_note": b_rec["renal_adjustment_note"],
                "simulated_renal_note": s_rec["renal_adjustment_note"],
                "changed": changed,
            }
        )

    # MIMIC-IV ML dose deltas if applicable
    ml_deltas: List[Dict[str, Any]] = []
    sim_ml_map = {m["drug"]: m for m in sim_res.get("mimic_ml_recommendations", [])}
    for b_ml in base_res.get("mimic_ml_recommendations", []):
        s_ml = sim_ml_map.get(b_ml["drug"])
        if not s_ml:
            continue
        ml_deltas.append(
            {
                "drug": b_ml["drug"],
                "unit": b_ml["unit"],
                "baseline_dose": b_ml["recommended_dose"],
                "simulated_dose": s_ml["recommended_dose"],
                "baseline_safety": b_ml["safety"]["status"],
                "simulated_safety": s_ml["safety"]["status"],
            }
        )

    return {
        "baseline_factors": base_res["patient_factors"],
        "simulated_factors": sim_res["patient_factors"],
        "acuity_risk": {
            "model": "XGBoost (MIMIC-IV ICU Admission Risk)",
            "baseline_probability": round(base_risk, 4),
            "simulated_probability": round(sim_risk, 4),
            "delta_percentage_points": risk_delta,
        },
        "drug_deltas": drug_deltas,
        "mimic_ml_deltas": ml_deltas,
        "summary_changes": safety_changes_summary
        if safety_changes_summary
        else ["No safety gate or dosage shifts triggered across top candidate medicines under these counterfactual inputs."],
    }


def _compute_acuity_risk(req: SymptomRecommendationRequest) -> float:
    payload = {
        "anchor_age": req.age_years,
        "gender_male": req.gender_male,
        "ed_visit_flag": 1,
        "is_emergency_admit": 1,
        "early_lab_count": 18,
        "early_abnormal_lab_count": _count_abnormal(req),
        "first_creatinine": req.creatinine,
        "first_glucose": req.glucose,
        "first_potassium": req.potassium,
        "first_platelets": req.platelets,
    }
    res = run_prediction("icu_admission", "xgboost", payload)
    return float(res["probability_positive"])


def _count_abnormal(req: SymptomRecommendationRequest) -> int:
    cnt = 0
    if req.creatinine is not None and req.creatinine > 1.3:
        cnt += 1
    if req.glucose is not None and (req.glucose < 70 or req.glucose > 180):
        cnt += 1
    if req.potassium is not None and (req.potassium < 3.5 or req.potassium > 5.2):
        cnt += 1
    if req.platelets is not None and req.platelets < 150:
        cnt += 1
    return cnt
