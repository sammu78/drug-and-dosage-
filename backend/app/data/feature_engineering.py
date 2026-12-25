"""Phase 3: Reusable feature engineering utilities for ML and inference."""
from typing import Dict, List, Tuple
import pandas as pd


BASE_FEATURE_COLUMNS: List[str] = [
    "anchor_age",
    "gender_male",
    "ed_visit_flag",
    "is_emergency_admit",
    "early_lab_count",
    "early_abnormal_lab_count",
    "first_anion_gap",
    "first_bicarbonate",
    "first_bun",
    "first_chloride",
    "first_creatinine",
    "first_glucose",
    "first_hematocrit",
    "first_hemoglobin",
    "first_platelets",
    "first_potassium",
    "first_sodium",
    "first_wbc",
    "bun_creatinine_ratio",
    "abnormal_lab_ratio",
]

FEATURE_LABELS: Dict[str, str] = {
    "anchor_age": "Age (years)",
    "gender_male": "Male Sex (1=M, 0=F)",
    "ed_visit_flag": "ED Registration Flag",
    "is_emergency_admit": "Emergency / Urgent Admission",
    "early_lab_count": "First-24h Lab Tests Ordered",
    "early_abnormal_lab_count": "First-24h Abnormal Lab Flags",
    "first_anion_gap": "Anion Gap (mEq/L)",
    "first_bicarbonate": "Bicarbonate (mEq/L)",
    "first_bun": "Blood Urea Nitrogen (mg/dL)",
    "first_chloride": "Chloride (mEq/L)",
    "first_creatinine": "Serum Creatinine (mg/dL)",
    "first_glucose": "Blood Glucose (mg/dL)",
    "first_hematocrit": "Hematocrit (%)",
    "first_hemoglobin": "Hemoglobin (g/dL)",
    "first_platelets": "Platelets (K/uL)",
    "first_potassium": "Potassium (mEq/L)",
    "first_sodium": "Sodium (mEq/L)",
    "first_wbc": "White Blood Cells (K/uL)",
    "bun_creatinine_ratio": "BUN / Creatinine Ratio",
    "abnormal_lab_ratio": "Abnormal Lab Ratio (First 24h)",
}


def build_feature_matrix(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Create derived clinical features safely without touching target labels or leaking future data."""
    work = df.copy()

    # Derived physiological ratios
    creatinine_safe = pd.to_numeric(work.get("first_creatinine"), errors="coerce").replace(0, float("nan"))
    bun_val = pd.to_numeric(work.get("first_bun"), errors="coerce")
    work["bun_creatinine_ratio"] = bun_val / creatinine_safe

    lab_cnt = pd.to_numeric(work.get("early_lab_count"), errors="coerce").fillna(0)
    abn_cnt = pd.to_numeric(work.get("early_abnormal_lab_count"), errors="coerce").fillna(0)
    work["abnormal_lab_ratio"] = abn_cnt / lab_cnt.replace(0, 1)

    for col in BASE_FEATURE_COLUMNS:
        if col not in work.columns:
            work[col] = float("nan")

    X = work[BASE_FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    return X, list(BASE_FEATURE_COLUMNS)
