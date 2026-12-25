"""Pydantic validation models for MediFusion-X API endpoints."""
from typing import List, Optional
from pydantic import BaseModel, Field


class PredictionInput(BaseModel):
    """Validated clinical research feature input (no direct patient identifiers)."""

    task_key: str = Field(..., pattern="^(prolonged_los|icu_admission|los_days)$")
    model_key: str = Field(..., pattern="^(logistic_regression|ridge_regression|random_forest|xgboost)$")

    anchor_age: float = Field(..., ge=18, le=100, description="Patient anchor age (years)")
    gender_male: int = Field(..., ge=0, le=1, description="1 for Male, 0 for Female")
    ed_visit_flag: int = Field(1, ge=0, le=1)
    is_emergency_admit: int = Field(1, ge=0, le=1)
    early_lab_count: int = Field(12, ge=0, le=500)
    early_abnormal_lab_count: int = Field(2, ge=0, le=500)

    first_anion_gap: Optional[float] = Field(None, ge=0, le=60)
    first_bicarbonate: Optional[float] = Field(None, ge=2, le=60)
    first_bun: Optional[float] = Field(None, ge=1, le=250)
    first_chloride: Optional[float] = Field(None, ge=50, le=160)
    first_creatinine: Optional[float] = Field(None, ge=0.1, le=30)
    first_glucose: Optional[float] = Field(None, ge=10, le=1500)
    first_hematocrit: Optional[float] = Field(None, ge=10, le=75)
    first_hemoglobin: Optional[float] = Field(None, ge=2, le=25)
    first_platelets: Optional[float] = Field(None, ge=5, le=1500)
    first_potassium: Optional[float] = Field(None, ge=1.0, le=12.0)
    first_sodium: Optional[float] = Field(None, ge=90, le=190)
    first_wbc: Optional[float] = Field(None, ge=0.1, le=200)


class AssistantQuery(BaseModel):
    """Chat query payload for the grounded GenAI research assistant."""

    question: str = Field(..., min_length=2, max_length=1500)
    session_id: str = Field("default", min_length=1, max_length=64)


class MedicationRecommendationRequest(BaseModel):
    """Validated patient & pre-decision lab profile for candidate medicine and dosage analysis."""

    diagnosis_cohort: str = Field(
        ...,
        pattern="^(type_2_diabetes|essential_hypertension|heart_failure|kidney_disease|sepsis_infection)$",
    )
    anchor_age: float = Field(..., ge=18, le=100)
    gender_male: int = Field(..., ge=0, le=1)

    first_glucose: Optional[float] = Field(None, ge=10, le=1500)
    first_creatinine: Optional[float] = Field(None, ge=0.1, le=30)
    first_potassium: Optional[float] = Field(None, ge=1.0, le=12.0)
    first_sodium: Optional[float] = Field(None, ge=90, le=190)
    first_bun: Optional[float] = Field(None, ge=1, le=250)
    first_chloride: Optional[float] = Field(None, ge=50, le=160)
    first_bicarbonate: Optional[float] = Field(None, ge=2, le=60)
    first_anion_gap: Optional[float] = Field(None, ge=0, le=60)
    first_hemoglobin: Optional[float] = Field(None, ge=2, le=25)
    first_wbc: Optional[float] = Field(None, ge=0.1, le=200)
    first_platelets: Optional[float] = Field(None, ge=5, le=1500)

    allergies: List[str] = Field(default_factory=list)
    current_medications: List[str] = Field(default_factory=list)


class SymptomRecommendationRequest(BaseModel):
    """Validated symptoms and major patient factors for Indian medicines & dosage recommendation."""

    symptoms_query: str = Field(..., min_length=2, max_length=500, description="Symptoms or condition (e.g. 'fever, body pain')")
    age_years: float = Field(..., ge=0.1, le=120)
    gender_male: int = Field(..., ge=0, le=1)
    weight_kg: Optional[float] = Field(65.0, ge=2.0, le=300.0)
    creatinine: Optional[float] = Field(None, ge=0.1, le=30.0)
    glucose: Optional[float] = Field(None, ge=10.0, le=1500.0)
    potassium: Optional[float] = Field(None, ge=1.0, le=12.0)
    platelets: Optional[float] = Field(None, ge=5.0, le=1500.0)
    is_pregnant: bool = Field(False)
    allergies: List[str] = Field(default_factory=list)
    current_medications: List[str] = Field(default_factory=list)
    top_k: int = Field(8, ge=1, le=20)


class CounterfactualSimulationRequest(BaseModel):
    """Baseline and counterfactual patient profiles for digital-twin simulation."""

    baseline: SymptomRecommendationRequest
    counterfactual: SymptomRecommendationRequest
