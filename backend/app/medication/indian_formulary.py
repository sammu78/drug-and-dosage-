"""Symptom & Patient-Factor Indian Medicines + Age/Weight/Renal Dosage Engine.

Combines:
1. indian_medicines.csv (11,825 real commercial Indian products: name, composition, uses, side_effects)
2. d_dose.csv / s_dose.csv / r_dose.csv (age, weight, disease, and Cockcroft-Gault CrCl dosing tables)
3. Deterministic clinical safety gates (allergy, eGFR, electrolytes, pregnancy, pediatric checks)
4. Optional MIMIC-IV ML + TreeSHAP cross-link when symptoms align with trained inpatient cohorts
"""
from functools import lru_cache
import re
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.config import settings
from app.medication.safety_gate import (
    compute_ckd_epi_2021_egfr,
    compute_cockcroft_gault_crcl,
    evaluate_drug_safety,
)
from app.ml.medication_recommender import recommend_medicines_and_dosage


SYMPTOM_EXPANSIONS = {
    "sugar": "type 2 diabetes mellitus hyperglycemia",
    "diabetes": "type 2 diabetes mellitus",
    "bp": "hypertension high blood pressure",
    "blood pressure": "hypertension high blood pressure",
    "hypertension": "hypertension high blood pressure",
    "fever": "fever pain relief",
    "pain": "pain relief",
    "headache": "pain relief headache migraine",
    "acidity": "gastroesophageal reflux disease acid reflux peptic ulcer",
    "gas": "gastroesophageal reflux disease acid reflux",
    "heartburn": "gastroesophageal reflux disease acid reflux",
    "ulcer": "peptic ulcer disease gastroesophageal reflux",
    "cough": "cough respiratory tract infection bronchitis",
    "cold": "allergic conditions sneezing common cold",
    "allergy": "allergic conditions sneezing itching",
    "allergic": "allergic conditions sneezing",
    "sneezing": "allergic conditions",
    "bacterial": "bacterial infections",
    "uti": "urinary tract infection",
    "urine": "urinary tract infection",
    "pneumonia": "pneumonia bacterial infections respiratory",
    "fungal": "fungal skin infections",
    "itching": "allergic conditions fungal skin infections",
    "asthma": "asthma chronic obstructive pulmonary disease",
    "breathing": "asthma chronic obstructive pulmonary disease",
    "heart": "heart failure prevention of heart attack",
    "swelling": "edema heart failure",
    "vomiting": "nausea vomiting",
    "nausea": "nausea vomiting",
    "diarrhea": "diarrhea",
    "cholesterol": "high cholesterol",
    "thyroid": "hypothyroidism",
    "acne": "acne",
}

COHORT_TRIGGERS = {
    "type_2_diabetes": ("diabetes", "blood sugar", "glucose", "hyperglycemia"),
    "essential_hypertension": ("hypertension", "high blood pressure", "bp"),
    "heart_failure": ("heart failure", "edema", "fluid overload"),
    "kidney_disease": ("kidney", "renal", "ckd"),
    "sepsis_infection": ("sepsis", "pneumonia", "bacterial", "uti", "urinary tract", "bacteremia", "infection"),
}


def _clean_uses_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    # Insert space before concatenated 'Treatment of' or 'Prevention of'
    cleaned = re.sub(r"(?<=[a-z0-9\)])(Treatment of|Prevention of)", r" \1", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def _normalize_generic_key(comp: str) -> str:
    if not isinstance(comp, str):
        return ""
    # Strip strength parentheses e.g. 'Amoxycillin (500mg) + Clavulanic Acid (125mg)' -> 'amoxycillin + clavulanic acid'
    no_parens = re.sub(r"\([^)]*\)", "", comp)
    no_parens = no_parens.replace("Amoxycillin", "Amoxicillin").replace("amoxycillin", "amoxicillin")
    return re.sub(r"\s+", " ", no_parens).strip().lower()


def _extract_primary_ingredient(comp: str) -> str:
    if not isinstance(comp, str) or not comp.strip():
        return ""
    first_part = comp.split("+")[0]
    cleaned = re.sub(r"\([^)]*\)", "", first_part).strip()
    cleaned = cleaned.replace("Amoxycillin", "Amoxicillin")
    return cleaned


def _expand_query(raw_query: str) -> str:
    q = raw_query.strip().lower()
    extras = [exp for kw, exp in SYMPTOM_EXPANSIONS.items() if kw in q]
    return f"{raw_query} {' '.join(extras)}".strip()


def _detect_mimic_cohort(query: str) -> Optional[str]:
    ql = query.lower()
    for cohort_key, kws in COHORT_TRIGGERS.items():
        if any(k in ql for k in kws):
            return cohort_key
    return None


@lru_cache(maxsize=1)
def _load_formulary_index() -> Dict[str, Any]:
    sdir = settings.STAGING_DATA_DIR
    im_path = sdir / "indian_medicines.csv"
    dd_path = sdir / "d_dose.csv"
    sd_path = sdir / "s_dose.csv"
    rd_path = sdir / "r_dose.csv"

    if not im_path.exists():
        raise FileNotFoundError(f"Indian medicines dataset not found at {im_path}")

    im_df = pd.read_csv(im_path, low_memory=False)
    im_df["uses_clean"] = im_df["uses"].fillna("").map(_clean_uses_text)
    im_df["composition_clean"] = im_df["composition"].fillna("").astype(str).str.strip()
    im_df["generic_key"] = im_df["composition_clean"].map(_normalize_generic_key)
    im_df["search_text"] = im_df["uses_clean"] + " | " + im_df["composition_clean"]

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=12000)
    tfidf_matrix = vectorizer.fit_transform(im_df["uses_clean"])

    dd_df = pd.read_csv(dd_path, low_memory=False) if dd_path.exists() else pd.DataFrame()
    sd_df = pd.read_csv(sd_path, low_memory=False) if sd_path.exists() else pd.DataFrame()
    rd_df = pd.read_csv(rd_path, low_memory=False) if rd_path.exists() else pd.DataFrame()

    if not dd_df.empty:
        dd_df["generic_norm"] = dd_df["generic"].fillna("").astype(str).str.strip().str.lower()
        dd_df["disease_norm"] = dd_df["disease"].fillna("").astype(str).str.strip().str.lower()
        dd_vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        dd_mat = dd_vec.fit_transform(dd_df["disease"].fillna("") + " " + dd_df["generic"].fillna(""))
    else:
        dd_vec, dd_mat = None, None

    if not sd_df.empty:
        sd_df["generic_norm"] = sd_df["generic"].fillna("").astype(str).str.strip().str.lower()
    if not rd_df.empty:
        rd_df["generic_norm"] = rd_df["generic"].fillna("").astype(str).str.strip().str.lower()

    return {
        "im_df": im_df,
        "vectorizer": vectorizer,
        "tfidf_matrix": tfidf_matrix,
        "dd_df": dd_df,
        "dd_vec": dd_vec,
        "dd_mat": dd_mat,
        "sd_df": sd_df,
        "rd_df": rd_df,
    }


def _match_age_band(row: pd.Series, age_years: float) -> bool:
    min_y = row.get("min_age_y")
    max_y = row.get("max_age_y")
    min_m = row.get("min_age_m")
    max_m = row.get("max_age_m")
    min_d = row.get("min_age_d")
    max_d = row.get("max_age_d")

    age_m = age_years * 12.0
    age_d = age_years * 365.25

    if pd.notna(min_y) and age_years < float(min_y):
        return False
    if pd.notna(max_y) and age_years > float(max_y):
        return False
    if pd.isna(min_y) and pd.notna(min_m) and age_m < float(min_m):
        return False
    if pd.isna(max_y) and pd.notna(max_m) and age_m > float(max_m):
        return False
    if pd.isna(min_y) and pd.isna(min_m) and pd.notna(min_d) and age_d < float(min_d):
        return False
    if pd.isna(max_y) and pd.isna(max_m) and pd.notna(max_d) and age_d > float(max_d):
        return False
    return True


def _match_weight_band(row: pd.Series, weight_kg: Optional[float]) -> bool:
    if weight_kg is None:
        return True
    min_w = row.get("min_weight")
    max_w = row.get("max_weight")
    if pd.notna(min_w) and weight_kg < float(min_w):
        return False
    if pd.notna(max_w) and weight_kg > float(max_w):
        return False
    return True


def _format_dose_from_row(
    row: pd.Series, weight_kg: Optional[float], crcl: Optional[float], rd_df: pd.DataFrame, generic_norm: str
) -> Dict[str, Any]:
    """Compute patient-specific dose range from d_dose/s_dose and check r_dose renal ceiling."""
    route = str(row.get("route")) if pd.notna(row.get("route")) else "PO"
    limit_mg = float(row["limit_mg"]) if pd.notna(row.get("limit_mg")) else None
    limit_iu = float(row["limit_iu"]) if pd.notna(row.get("limit_iu")) else None

    dose_text = None
    calc_basis = []

    # 1. Weight-based mg/kg/day dosing
    if pd.notna(row.get("min_dose_dw_mg")) or pd.notna(row.get("max_dose_dw_mg")):
        min_dw = float(row["min_dose_dw_mg"]) if pd.notna(row.get("min_dose_dw_mg")) else float(row["max_dose_dw_mg"])
        max_dw = float(row["max_dose_dw_mg"]) if pd.notna(row.get("max_dose_dw_mg")) else min_dw
        if weight_kg is not None and weight_kg > 0:
            lo = min_dw * weight_kg
            hi = max_dw * weight_kg
            if limit_mg is not None:
                lo = min(lo, limit_mg)
                hi = min(hi, limit_mg)
            dose_text = f"{round(lo, 1)} - {round(hi, 1)} mg/day" if abs(lo - hi) > 0.1 else f"{round(lo, 1)} mg/day"
            calc_basis.append(f"Weight-based ({min_dw}-{max_dw} mg/kg × {weight_kg} kg)")
        else:
            dose_text = f"{min_dw} - {max_dw} mg/kg/day"
            calc_basis.append("Weight-based mg/kg/day")

    # 2. Fixed daily mg dosing
    elif pd.notna(row.get("min_dose_dd_mg")) or pd.notna(row.get("max_dose_dd_mg")):
        min_dd = float(row["min_dose_dd_mg"]) if pd.notna(row.get("min_dose_dd_mg")) else float(row["max_dose_dd_mg"])
        max_dd = float(row["max_dose_dd_mg"]) if pd.notna(row.get("max_dose_dd_mg")) else min_dd
        dose_text = f"{round(min_dd, 1)} - {round(max_dd, 1)} mg/day" if abs(min_dd - max_dd) > 0.1 else f"{round(min_dd, 1)} mg/day"
        calc_basis.append("Daily reference dose (mg/day)")

    # 3. IU / UNIT dosing
    elif pd.notna(row.get("min_dose_dw_iu")) or pd.notna(row.get("max_dose_dd_iu")) or pd.notna(row.get("min_dose_dd_UNIT")):
        if pd.notna(row.get("max_dose_dd_iu")):
            dose_text = f"Up to {row['max_dose_dd_iu']} IU/day"
        elif pd.notna(row.get("min_dose_dd_UNIT")):
            dose_text = f"{row['min_dose_dd_UNIT']} UNIT/day"
        calc_basis.append("IU / UNIT dosing reference")

    if limit_mg is not None:
        calc_basis.append(f"Max daily ceiling: {limit_mg} mg")
    elif limit_iu is not None:
        calc_basis.append(f"Max daily ceiling: {limit_iu} IU")

    # Check r_dose.csv renal CrCl adjustment
    renal_note = None
    if crcl is not None and not rd_df.empty:
        rsub = rd_df[
            (rd_df["generic_norm"] == generic_norm)
            | (rd_df["generic_norm"].str.contains(re.escape(generic_norm.split()[0]), na=False))
        ]
        for _, rrow in rsub.iterrows():
            min_c = float(rrow["min_crcl"]) if pd.notna(rrow.get("min_crcl")) else 0.0
            max_c = float(rrow["max_crcl"]) if pd.notna(rrow.get("max_crcl")) else 999.0
            if min_c <= crcl <= max_c:
                if pd.notna(rrow.get("max_dose_dd_mg")):
                    renal_note = f"Renal adjustment (CrCl {crcl} mL/min): max {rrow['max_dose_dd_mg']} mg/day ({rrow.get('route', route)})"
                elif pd.notna(rrow.get("max_dose_dw_mg")) and weight_kg:
                    adj_val = round(float(rrow["max_dose_dw_mg"]) * weight_kg, 1)
                    renal_note = f"Renal adjustment (CrCl {crcl} mL/min): {rrow['max_dose_dw_mg']} mg/kg -> {adj_val} mg/day"
                break

    return {
        "calculated_dose": dose_text,
        "route": route,
        "calculation_basis": "; ".join(calc_basis),
        "renal_adjustment_note": renal_note,
    }


def _lookup_reference_dose(
    composition: str,
    brand_name: str,
    age_years: float,
    weight_kg: Optional[float],
    crcl: Optional[float],
    query_text: str,
    idx: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Find best matching d_dose / s_dose rule for a generic or composition."""
    dd_df = idx["dd_df"]
    sd_df = idx["sd_df"]
    rd_df = idx["rd_df"]

    generic_norm = _normalize_generic_key(composition)
    primary_ing = _extract_primary_ingredient(composition).lower()
    if not generic_norm and not primary_ing:
        return None

    is_parenteral_brand = any(k in brand_name.lower() for k in ("injection", "infusion", " iv"))

    # Try exact or primary-ingredient match in d_dose.csv
    candidates = pd.DataFrame()
    if not dd_df.empty:
        candidates = dd_df[
            (dd_df["generic_norm"] == generic_norm)
            | (dd_df["generic_norm"] == primary_ing)
            | (dd_df["generic_norm"].str.contains(re.escape(primary_ing), na=False) if len(primary_ing) >= 4 else False)
        ]
        if not candidates.empty:
            # Prefer rows matching disease keywords + age + weight + compatible route
            q_tokens = [t for t in re.split(r"\W+", query_text.lower()) if len(t) >= 4]
            scored = []
            for _, row in candidates.iterrows():
                if not _match_age_band(row, age_years) or not _match_weight_band(row, weight_kg):
                    continue
                row_route = str(row.get("route", "")).upper()
                if not is_parenteral_brand and row_route in ("IV", "IM"):
                    continue
                d_str = str(row.get("disease_norm", ""))
                overlap = sum(1 for t in q_tokens if t in d_str)
                scored.append((overlap, row))
            if scored:
                scored.sort(key=lambda x: x[0], reverse=True)
                best_row = scored[0][1]
                res = _format_dose_from_row(best_row, weight_kg, crcl, rd_df, best_row["generic_norm"])
                if res["calculated_dose"]:
                    res["matched_disease_rule"] = str(best_row.get("disease", ""))
                    res["dose_source"] = "CLINICAL_DOSE_REFERENCE (d_dose + r_dose)"
                    return res

    # Fallback to s_dose.csv standard age/weight dosing
    if not sd_df.empty and primary_ing:
        scands = sd_df[
            (sd_df["generic_norm"] == generic_norm)
            | (sd_df["generic_norm"] == primary_ing)
        ]
        for _, row in scands.iterrows():
            row_route = str(row.get("route", "")).upper()
            if not is_parenteral_brand and row_route in ("IV", "IM"):
                continue
            if _match_age_band(row, age_years) and _match_weight_band(row, weight_kg):
                res = _format_dose_from_row(row, weight_kg, crcl, rd_df, row["generic_norm"])
                if res["calculated_dose"]:
                    res["matched_disease_rule"] = "Standard Age/Weight Protocol"
                    res["dose_source"] = "STANDARD_DOSE_REFERENCE (s_dose + r_dose)"
                    return res
    return None


def recommend_by_symptoms_and_factors(
    symptoms_query: str,
    age_years: float,
    gender_male: int,
    weight_kg: Optional[float] = 65.0,
    creatinine: Optional[float] = None,
    glucose: Optional[float] = None,
    potassium: Optional[float] = None,
    platelets: Optional[float] = None,
    is_pregnant: bool = False,
    allergies: Optional[List[str]] = None,
    current_medications: Optional[List[str]] = None,
    top_k: int = 8,
) -> Dict[str, Any]:
    """Recommend Indian medicines & patient-adjusted dosages from symptoms and clinical factors."""
    idx = _load_formulary_index()
    im_df = idx["im_df"]
    allergies = allergies or []
    current_medications = current_medications or []

    labs = {
        "first_creatinine": creatinine,
        "first_glucose": glucose,
        "first_potassium": potassium,
        "first_platelets": platelets,
    }
    egfr = compute_ckd_epi_2021_egfr(creatinine, age_years, gender_male)
    crcl = compute_cockcroft_gault_crcl(creatinine, age_years, weight_kg, gender_male)
    cohort_key = _detect_mimic_cohort(symptoms_query) or ""

    expanded_q = _expand_query(symptoms_query)
    q_vec = idx["vectorizer"].transform([expanded_q])
    sims = cosine_similarity(q_vec, idx["tfidf_matrix"]).ravel()

    # Keyword boost on uses_clean and prefer clinically established multi-brand generics
    q_words = [w for w in re.split(r"\W+", expanded_q.lower()) if len(w) >= 4]
    top_indices = np.argsort(sims)[::-1][:400]

    # Deduplicate by normalized generic composition so user sees diverse active ingredients + alternative brands
    grouped: Dict[str, Dict[str, Any]] = {}
    for row_idx in top_indices:
        score = float(sims[row_idx])
        if score <= 0.02:
            continue
        row = im_df.iloc[row_idx]
        gkey = row["generic_key"] or row["name"].lower()
        uses_low = row["uses_clean"].lower()
        word_hits = sum(1 for w in q_words if w in uses_low)
        # Slight preference for concise primary uses & single-ingredient or established brands
        single_bonus = 0.03 if "+" not in row["composition_clean"] else 0.0
        combined_score = score + 0.03 * min(word_hits, 4) + single_bonus

        if gkey not in grouped:
            grouped[gkey] = {
                "score": combined_score,
                "brand_count": 1,
                "primary": row,
                "brands": [str(row["name"])],
            }
        else:
            grouped[gkey]["brand_count"] += 1
            if len(grouped[gkey]["brands"]) < 5 and str(row["name"]) not in grouped[gkey]["brands"]:
                grouped[gkey]["brands"].append(str(row["name"]))
            if combined_score > grouped[gkey]["score"]:
                grouped[gkey]["score"] = combined_score

    for g in grouped.values():
        g["score"] += min(g["brand_count"], 25) * 0.004

    ranked_groups = sorted(grouped.values(), key=lambda x: x["score"], reverse=True)[:top_k]

    indian_recommendations: List[Dict[str, Any]] = []
    for item in ranked_groups:
        row = item["primary"]
        comp = str(row["composition_clean"])
        brand_name = str(row["name"])
        primary_ing = _extract_primary_ingredient(comp)

        safety = evaluate_drug_safety(
            drug_name=brand_name,
            diagnosis_cohort=cohort_key,
            age=age_years,
            gender_male=gender_male,
            labs=labs,
            allergies=allergies,
            current_medications=current_medications,
            composition=comp,
            is_pregnant=is_pregnant,
            symptoms_text=symptoms_query,
        )

        # Look up exact age/weight/renal dosage from d_dose / s_dose / r_dose
        dose_info = _lookup_reference_dose(
            composition=comp,
            brand_name=brand_name,
            age_years=age_years,
            weight_kg=weight_kg,
            crcl=crcl,
            query_text=symptoms_query,
            idx=idx,
        )

        if not safety["dose_authorized"] and safety["status"] == "CONTRAINDICATED":
            recommended_dose = None
            dose_source = "WITHHELD_BY_SAFETY_GATE"
            route = dose_info["route"] if dose_info else "See formulation"
            calc_basis = "Contraindicated for entered patient factors"
            renal_note = None
        elif dose_info is not None:
            recommended_dose = dose_info["calculated_dose"]
            dose_source = dose_info["dose_source"]
            route = dose_info["route"]
            calc_basis = dose_info["calculation_basis"]
            renal_note = dose_info["renal_adjustment_note"]
        else:
            # Extract formulation unit strength from composition (e.g. 'Paracetamol (650mg)')
            recommended_dose = f"1 unit formulation ({comp})"
            dose_source = "INDIAN_FORMULATION_STRENGTH (indian_medicines.csv)"
            route = _infer_route_from_name(brand_name)
            calc_basis = "Derived directly from commercial product composition strength"
            renal_note = (
                f"Renal caution (CrCl {crcl} mL/min): verify renal clearance before dosing."
                if crcl is not None and crcl < 45.0
                else None
            )

        indian_recommendations.append(
            {
                "medicine_name": brand_name,
                "generic_composition": comp,
                "primary_ingredient": primary_ing,
                "brand_alternatives": item["brands"][1:],
                "indication_uses": row["uses_clean"],
                "side_effects": str(row.get("side_effects") or ""),
                "image_url": str(row.get("image_url") or ""),
                "match_score": round(min(item["score"], 1.0), 4),
                "recommended_dose": recommended_dose,
                "route": route,
                "dose_source": dose_source,
                "calculation_basis": calc_basis,
                "renal_adjustment_note": renal_note,
                "safety": safety,
            }
        )

    # Also compute MIMIC-IV ML + SHAP cohort insights if symptoms map to a trained MIMIC-IV cohort
    mimic_ml_result = None
    if cohort_key:
        try:
            mimic_ml_result = recommend_medicines_and_dosage(
                diagnosis_cohort=cohort_key,
                age=age_years,
                gender_male=gender_male,
                labs=labs,
                allergies=allergies,
                current_medications=current_medications,
            )
        except Exception:
            mimic_ml_result = None

    return {
        "symptoms_query": symptoms_query,
        "patient_factors": {
            "age_years": age_years,
            "gender": "Male" if gender_male == 1 else "Female",
            "weight_kg": weight_kg,
            "egfr_ckd_epi_2021": egfr,
            "crcl_cockcroft_gault": crcl,
            "is_pregnant": is_pregnant,
        },
        "matched_mimic_cohort": cohort_key or None,
        "indian_medicines_recommendations": indian_recommendations,
        "mimic_ml_recommendations": mimic_ml_result["recommendations"][:6] if mimic_ml_result else [],
        "catalogue_stats": {
            "indian_medicines_total": int(len(im_df)),
            "disease_dose_rules_total": int(len(idx["dd_df"])),
            "renal_dose_rules_total": int(len(idx["rd_df"])),
        },
        "disclaimer": (
            "CLINICAL DECISION-SUPPORT & FORMULARY REFERENCE ONLY: Matches symptoms against 11,825 Indian "
            "commercial formulations and age/weight/CrCl dosing tables gated by deterministic safety rules. "
            "Must be reviewed by a licensed physician before clinical prescribing."
        ),
    }


def _infer_route_from_name(name: str) -> str:
    nl = name.lower()
    if any(k in nl for k in ("injection", "infusion", "iv")):
        return "IV / IM"
    if any(k in nl for k in ("drop", "eye", "ear", "nasal")):
        return "Topical / Ophthalmic / Nasal"
    if any(k in nl for k in ("cream", "gel", "ointment", "lotion")):
        return "Topical"
    if any(k in nl for k in ("inhaler", "rotacap", "respules", "nebul")):
        return "Inhalation"
    if any(k in nl for k in ("syrup", "suspension", "oral", "tablet", "capsule")):
        return "PO (Oral)"
    return "PO"
