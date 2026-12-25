"""Phase 12: Automated end-to-end verification suite for MediFusion-X."""
import json
import pandas as pd
from fastapi.testclient import TestClient

from app.config import settings
from app.data.loader import discover_mimic_tables
from app.main import app
from app.rag.retrieval import retrieve_relevant_context


client = TestClient(app)


def test_mimic_dataset_discovery():
    tables = discover_mimic_tables()
    assert len(tables) == 32
    assert "hosp.patients" in tables
    assert "hosp.admissions" in tables
    assert "hosp.prescriptions" in tables
    assert "icu.icustays" in tables


def test_preprocessing_and_zero_patient_leakage():
    cohort = pd.read_csv(settings.PROCESSED_DIR / "cohort_admissions.csv")
    split = json.loads((settings.PROCESSED_DIR / "patient_split.json").read_text(encoding="utf-8"))

    assert len(cohort) == 275
    assert cohort["subject_id"].nunique() == 100

    train_subjects = set(cohort[cohort["hadm_id"].isin(split["train_hadm_ids"])]["subject_id"])
    test_subjects = set(cohort[cohort["hadm_id"].isin(split["test_hadm_ids"])]["subject_id"])
    assert len(train_subjects.intersection(test_subjects)) == 0, "Patient overlap detected!"


def test_ml_and_dl_reports_present():
    ml = json.loads((settings.REPORTS_DIR / "ml_evaluation_report.json").read_text(encoding="utf-8"))
    dl = json.loads((settings.REPORTS_DIR / "dl_evaluation_report.json").read_text(encoding="utf-8"))

    assert "prolonged_los" in ml["tasks"]
    assert "icu_admission" in ml["tasks"]
    assert "los_days" in ml["tasks"]
    assert set(ml["tasks"]["icu_admission"]["models"].keys()) == {
        "logistic_regression",
        "random_forest",
        "xgboost",
    }
    assert "icu_admission" in dl["tasks"]
    assert "prolonged_los" in dl["tasks"]


def test_shap_additivity_verified():
    shap_rep = json.loads((settings.REPORTS_DIR / "shap_report.json").read_text(encoding="utf-8"))
    for task_key in ("prolonged_los", "icu_admission"):
        for model_key in ("logistic_regression", "random_forest", "xgboost"):
            m_info = shap_rep["tasks"][task_key]["models"][model_key]
            assert m_info["additivity_verified"] is True
            assert m_info["additivity_max_error"] < 1e-4


def test_medication_analysis_and_disclaimer():
    meds = json.loads((settings.REPORTS_DIR / "medication_analysis_report.json").read_text(encoding="utf-8"))
    assert "HISTORICAL RESEARCH ANALYSIS ONLY" in meds["disclaimer"]
    assert meds["data_quality"]["total_prescription_records"] == 18087
    assert len(meds["top_medications"]) > 0
    assert len(meds["dosage_distributions"]) > 0


def test_rag_retrieval_returns_citations():
    results = retrieve_relevant_context("patient-level splitting GroupShuffleSplit MIMIC-IV", top_k=3)
    assert len(results) == 3
    assert all("source" in r and "excerpt" in r and "bm25_score" in r and "dense_score" in r for r in results)


def test_fastapi_endpoints_and_privacy_boundary():
    for path in (
        "/health",
        "/api/dashboard/overview",
        "/api/dataset/tables",
        "/api/dataset/eda",
        "/api/analysis/evaluation",
        "/api/medication/analysis",
        "/api/explainability/summary",
        "/api/assistant/status",
    ):
        resp = client.get(path)
        assert resp.status_code == 200, f"GET {path} failed: {resp.text}"

    # Verify raw identifiers are not dumped in explainability sample explanations
    shap_json = client.get("/api/explainability/summary").json()
    for sample in shap_json["tasks"]["icu_admission"]["models"]["xgboost"]["sample_explanations"]:
        assert "subject_id" not in sample
        assert "hadm_id" not in sample

    # Test interactive prediction & SHAP explanation
    payload = {
        "task_key": "icu_admission",
        "model_key": "xgboost",
        "anchor_age": 66,
        "gender_male": 1,
        "ed_visit_flag": 1,
        "is_emergency_admit": 1,
        "early_lab_count": 22,
        "early_abnormal_lab_count": 5,
        "first_creatinine": 1.5,
        "first_bun": 26,
        "first_glucose": 150,
        "first_potassium": 4.5,
        "first_sodium": 138,
        "first_chloride": 102,
    }
    pred_resp = client.post("/api/analysis/predict", json=payload)
    assert pred_resp.status_code == 200
    assert 0.0 <= pred_resp.json()["probability_positive"] <= 1.0

    exp_resp = client.post("/api/explainability/explain", json=payload)
    assert exp_resp.status_code == 200
    assert len(exp_resp.json()["contributions"]) == 20

    # Test GenAI assistant chat endpoint
    chat_resp = client.post(
        "/api/assistant/chat",
        json={"question": "Summarize the MIMIC-IV dataset and XGBoost ICU model results", "session_id": "pytest_session"},
    )
    assert chat_resp.status_code == 200
    chat_body = chat_resp.json()
    assert "answer" in chat_body and len(chat_body["citations"]) > 0


def test_medicine_and_dosage_recommender_with_safety_gates():
    meta_resp = client.get("/api/medication/recommender-meta")
    assert meta_resp.status_code == 200
    assert len(meta_resp.json()["cohorts"]) == 5

    # 1. Valid T2D hyperglycemia case -> Insulin authorized with ML predicted dose + SHAP
    ok_resp = client.post(
        "/api/medication/recommend",
        json={
            "diagnosis_cohort": "type_2_diabetes",
            "anchor_age": 62,
            "gender_male": 1,
            "first_glucose": 240,
            "first_creatinine": 1.1,
            "first_potassium": 4.3,
            "first_sodium": 138,
            "first_bun": 19,
        },
    )
    assert ok_resp.status_code == 200
    recs = {r["drug"]: r for r in ok_resp.json()["recommendations"]}
    assert "Insulin" in recs
    assert recs["Insulin"]["dose_status"] == "AUTHORIZED_CANDIDATE"
    assert recs["Insulin"]["recommended_dose"] > 0
    assert len(recs["Insulin"]["shap_contributions"]) > 0

    # 2. Acute hypoglycemia (<70 mg/dL) -> Insulin strictly withheld by safety gate
    hypo_resp = client.post(
        "/api/medication/recommend",
        json={
            "diagnosis_cohort": "type_2_diabetes",
            "anchor_age": 62,
            "gender_male": 1,
            "first_glucose": 55,
            "first_creatinine": 1.1,
            "first_potassium": 4.3,
        },
    )
    assert hypo_resp.status_code == 200
    hypo_recs = {r["drug"]: r for r in hypo_resp.json()["recommendations"]}
    assert hypo_recs["Insulin"]["dose_status"] == "WITHHELD_BY_SAFETY_GATE"
    assert hypo_recs["Insulin"]["recommended_dose"] is None
    assert hypo_recs["Insulin"]["safety"]["status"] == "CONTRAINDICATED"

    # 3. Hyperkalemia (>5.5 mEq/L) -> Potassium Chloride withheld by safety gate
    hyperk_resp = client.post(
        "/api/medication/recommend",
        json={
            "diagnosis_cohort": "essential_hypertension",
            "anchor_age": 65,
            "gender_male": 1,
            "first_glucose": 115,
            "first_creatinine": 1.8,
            "first_potassium": 5.9,
        },
    )
    assert hyperk_resp.status_code == 200
    hk_recs = {r["drug"]: r for r in hyperk_resp.json()["recommendations"]}
    if "Potassium Chloride" in hk_recs:
        assert hk_recs["Potassium Chloride"]["dose_status"] == "WITHHELD_BY_SAFETY_GATE"


def test_symptom_indian_medicines_and_safety_gates():
    # 1. Bacterial infection -> returns Indian brands & calculated mg/day dose
    resp = client.post(
        "/api/medication/symptom-recommend",
        json={
            "symptoms_query": "bacterial infection, fever",
            "age_years": 45,
            "weight_kg": 70.0,
            "gender_male": 1,
            "creatinine": 1.1,
            "glucose": 110,
            "potassium": 4.2,
            "platelets": 220,
            "top_k": 5,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["indian_medicines_recommendations"]) == 5
    assert body["patient_factors"]["crcl_cockcroft_gault"] is not None

    # 2. Diabetes with hypoglycemia -> Metformin / Glimepiride withheld by safety gate
    hypo = client.post(
        "/api/medication/symptom-recommend",
        json={
            "symptoms_query": "type 2 diabetes high blood sugar",
            "age_years": 60,
            "weight_kg": 70.0,
            "gender_male": 1,
            "creatinine": 2.8,
            "glucose": 55,
            "potassium": 4.3,
            "top_k": 5,
        },
    )
    assert hypo.status_code == 200
    for r in hypo.json()["indian_medicines_recommendations"]:
        comp_low = r["generic_composition"].lower()
        if "metformin" in comp_low or "glimepiride" in comp_low:
            assert r["safety"]["status"] == "CONTRAINDICATED"
            assert r["recommended_dose"] is None


def test_digital_twin_counterfactual_simulation_and_ece():
    ml = json.loads((settings.REPORTS_DIR / "ml_evaluation_report.json").read_text(encoding="utf-8"))
    assert "ece" in ml["tasks"]["icu_admission"]["models"]["xgboost"]

    sim_resp = client.post(
        "/api/medication/simulate",
        json={
            "baseline": {
                "symptoms_query": "type 2 diabetes, high blood sugar",
                "age_years": 60,
                "weight_kg": 75,
                "gender_male": 1,
                "creatinine": 1.0,
                "glucose": 210,
                "potassium": 4.2,
                "platelets": 220,
            },
            "counterfactual": {
                "symptoms_query": "type 2 diabetes, high blood sugar",
                "age_years": 60,
                "weight_kg": 75,
                "gender_male": 1,
                "creatinine": 2.9,
                "glucose": 58,
                "potassium": 5.8,
                "platelets": 220,
            },
        },
    )
    assert sim_resp.status_code == 200
    body = sim_resp.json()
    assert body["simulated_factors"]["egfr_ckd_epi_2021"] < 30.0
    assert any(d["changed"] for d in body["drug_deltas"])

    fair_resp = client.get("/api/analysis/fairness")
    assert fair_resp.status_code == 200
    fbody = fair_resp.json()
    assert fbody["safety_adversarial_validation"]["pass_rate_pct"] == 100.0
    assert len(fbody["sparsity_stress_test"]) == 4



