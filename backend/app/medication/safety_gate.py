"""Deterministic clinical safety gate & CKD-EPI 2021 eGFR calculator.

Runs independently of ML predictions to block contraindicated medications and withhold unsafe doses.
"""
from typing import Any, Dict, List, Optional


def compute_ckd_epi_2021_egfr(
    creatinine: Optional[float], age: float, gender_male: int
) -> Optional[float]:
    """Compute race-free CKD-EPI 2021 eGFR (mL/min/1.73m^2)."""
    if creatinine is None or creatinine <= 0 or age <= 0:
        return None
    if gender_male == 1:
        kappa = 0.9
        alpha = -0.302
        sex_factor = 1.0
    else:
        kappa = 0.7
        alpha = -0.241
        sex_factor = 1.012
    ratio = creatinine / kappa
    egfr = 142.0 * (min(ratio, 1.0) ** alpha) * (max(ratio, 1.0) ** -1.200) * (0.9938 ** age) * sex_factor
    return round(float(egfr), 1)


def compute_cockcroft_gault_crcl(
    creatinine: Optional[float], age: float, weight_kg: Optional[float], gender_male: int
) -> Optional[float]:
    """Compute Cockcroft-Gault Creatinine Clearance (mL/min) for renal dose adjustments."""
    if creatinine is None or creatinine <= 0 or age <= 0 or weight_kg is None or weight_kg <= 0:
        return None
    crcl = ((140.0 - age) * weight_kg) / (72.0 * creatinine)
    if gender_male == 0:
        crcl *= 0.85
    return round(float(crcl), 1)


def evaluate_drug_safety(
    drug_name: str,
    diagnosis_cohort: str,
    age: float,
    gender_male: int,
    labs: Dict[str, Optional[float]],
    allergies: List[str],
    current_medications: List[str],
    composition: str = "",
    is_pregnant: bool = False,
    symptoms_text: str = "",
) -> Dict[str, Any]:
    """Evaluate safety rules for a single candidate medication or Indian formulation."""
    d_low = f"{drug_name} {composition}".lower()
    allergies_low = " ".join(a.lower() for a in allergies)
    current_low = " ".join(m.lower() for m in current_medications)
    symp_low = (symptoms_text or "").lower()

    glucose = labs.get("first_glucose")
    creatinine = labs.get("first_creatinine")
    potassium = labs.get("first_potassium")
    platelets = labs.get("first_platelets")
    egfr = compute_ckd_epi_2021_egfr(creatinine, age, gender_male)

    blocks: List[str] = []
    warnings: List[str] = []
    missing_labs: List[str] = []

    if diagnosis_cohort in ("type_2_diabetes", "essential_hypertension", "heart_failure", "kidney_disease", "sepsis_infection"):
        if creatinine is None:
            missing_labs.append("Serum Creatinine")
        if potassium is None:
            missing_labs.append("Serum Potassium")
        if diagnosis_cohort == "type_2_diabetes" and glucose is None:
            missing_labs.append("Blood Glucose")

    # 1. Acute Hypoglycemia Check (< 70 mg/dL)
    if glucose is not None and glucose < 70.0:
        if any(k in d_low for k in ("insulin", "glipizide", "glimepiride", "gliclazide", "metformin", "sitagliptin", "empagliflozin", "dapagliflozin")):
            blocks.append(
                f"CRITICAL HYPOGLYCEMIA (Glucose = {glucose} mg/dL < 70): Glucose-lowering therapy contraindicated; numeric dose withheld."
            )

    # 2. Hyperkalemia Check (> 5.5 mEq/L)
    if potassium is not None and potassium > 5.5:
        if any(k in d_low for k in ("potassium", "lisinopril", "enalapril", "ramipril", "losartan", "telmisartan", "olmesartan", "spironolactone")):
            blocks.append(
                f"SEVERE HYPERKALEMIA (K+ = {potassium} mEq/L > 5.5): Potassium-raising / RAAS-blocking agent contraindicated; dose withheld."
            )

    # 3. Hypokalemia Caution (< 3.5 mEq/L)
    if potassium is not None and potassium < 3.5:
        if any(k in d_low for k in ("furosemide", "torsemide", "hydrochlorothiazide")):
            warnings.append(
                f"HYPOKALEMIA CAUTION (K+ = {potassium} mEq/L < 3.5): Diuretics can worsen hypokalemia; electrolyte repletion advised."
            )

    # 4. Renal Function (CKD-EPI eGFR)
    if egfr is not None:
        if egfr < 30.0:
            if "metformin" in d_low:
                blocks.append(
                    f"SEVERE RENAL IMPAIRMENT (eGFR = {egfr} mL/min/1.73m² < 30): Metformin contraindicated (lactic acidosis risk)."
                )
            elif any(k in d_low for k in ("ibuprofen", "diclofenac", "aceclofenac", "naproxen", "ketorolac", "aspirin")):
                blocks.append(
                    f"SEVERE RENAL IMPAIRMENT (eGFR = {egfr} mL/min/1.73m² < 30): Systemic NSAIDs contraindicated due to nephrotoxicity."
                )
            elif any(k in d_low for k in ("vancomycin", "lisinopril", "spironolactone", "furosemide", "piperacillin", "amikacin", "gentamicin", "ciprofloxacin", "levofloxacin")):
                warnings.append(
                    f"SEVERE CKD RENAL ADJUSTMENT (eGFR = {egfr} mL/min/1.73m² < 30): Extended interval or reduced dose monitoring required."
                )
        elif egfr < 45.0:
            if any(k in d_low for k in ("metformin", "vancomycin", "lisinopril", "spironolactone", "ibuprofen", "diclofenac", "aceclofenac")):
                warnings.append(
                    f"MODERATE CKD CAUTION (eGFR = {egfr} mL/min/1.73m² < 45): Dose reduction and renal monitoring recommended."
                )

    # 5. Thrombocytopenia / Bleeding Gate (< 100 K/uL)
    if platelets is not None and platelets < 100.0:
        if any(k in d_low for k in ("aspirin", "heparin", "warfarin", "enoxaparin", "clopidogrel", "ibuprofen", "diclofenac", "aceclofenac")):
            blocks.append(
                f"THROMBOCYTOPENIA (Platelets = {platelets} K/uL < 100): Anticoagulant/antiplatelet/NSAID withheld due to bleeding risk."
            )

    # 6. Pregnancy & Pediatric Safety Gates
    if is_pregnant and any(k in d_low for k in ("atorvastatin", "rosuvastatin", "lisinopril", "ramipril", "losartan", "telmisartan", "warfarin", "isotretinoin")):
        blocks.append("PREGNANCY CONTRAINDICATION: Teratogenic / Category X agent withheld during pregnancy.")

    if age < 18 and "aspirin" in d_low and any(k in symp_low for k in ("fever", "viral", "flu", "cold", "cough")):
        blocks.append("PEDIATRIC REYE SYNDROME GATE: Aspirin withheld in patients < 18 years with febrile/viral symptoms.")

    # 7. Allergy Screening (matches generic or Indian formulation composition)
    if allergies_low:
        for token, drug_kws in [
            ("penicillin", ("piperacillin", "amoxycillin", "amoxicillin", "ampicillin", "penicillin", "augmentin", "amoxyclav")),
            ("amoxicillin", ("amoxycillin", "amoxicillin")),
            ("aspirin", ("aspirin",)),
            ("nsaid", ("aspirin", "ibuprofen", "diclofenac", "aceclofenac", "naproxen")),
            ("ace", ("lisinopril", "enalapril", "ramipril")),
            ("lisinopril", ("lisinopril",)),
            ("beta", ("metoprolol", "atenolol", "propranolol", "bisoprolol")),
            ("sulfa", ("furosemide", "sulfamethoxazole", "cotrimoxazole", "glipizide", "glimepiride")),
            ("macrolide", ("azithromycin", "erythromycin", "clarithromycin")),
            ("vancomycin", ("vancomycin",)),
            ("paracetamol", ("paracetamol", "acetaminophen")),
        ]:
            if token in allergies_low and any(kw in d_low for kw in drug_kws):
                blocks.append(f"DOCUMENTED ALLERGY MATCH ('{token}'): {drug_name} contraindicated.")

    # 8. Drug-Drug Interaction Screening
    if "spironolactone" in current_low and any(k in d_low for k in ("potassium", "lisinopril", "losartan", "ramipril", "telmisartan")):
        warnings.append("INTERACTION WARNING: Concurrent Spironolactone increases hyperkalemia risk.")
    if "warfarin" in current_low and any(k in d_low for k in ("aspirin", "heparin", "ibuprofen", "diclofenac")):
        warnings.append("BLEEDING INTERACTION: Concurrent Warfarin increases hemorrhage risk.")

    if blocks:
        status = "CONTRAINDICATED"
        dose_authorized = False
    elif missing_labs:
        status = "MORE_INFO_NEEDED"
        dose_authorized = False
        warnings.append(f"Missing baseline lab(s): {', '.join(missing_labs)}. Exact numeric dose withheld until labs are provided.")
    elif warnings:
        status = "CAUTION"
        dose_authorized = True
    else:
        status = "SAFE"
        dose_authorized = True

    return {
        "status": status,
        "dose_authorized": dose_authorized,
        "egfr": egfr,
        "blocks": blocks,
        "warnings": warnings,
        "missing_labs": missing_labs,
    }
