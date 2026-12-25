"""Phase 9: FastAPI application entrypoint for MediFusion-X."""
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api import analysis, assistant, dashboard, dataset, explainability, medication
from app.config import settings
from app.database import init_db


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="MediFusion-X Research API",
    description=(
        "Explainable Hybrid AI Framework for Patient Outcome Prediction and "
        "Historical Medication Pattern Analysis Using MIMIC-IV."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[settings.FRONTEND_ORIGIN, "http://127.0.0.1:5173", "http://localhost:5173", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount generated EDA & SHAP PNG figures for optional direct viewing
app.mount("/reports", StaticFiles(directory=str(settings.REPORTS_DIR)), name="reports")

app.include_router(dashboard.router)
app.include_router(dataset.router)
app.include_router(analysis.router)
app.include_router(medication.router)
app.include_router(explainability.router)
app.include_router(assistant.router)


@app.get("/health", tags=["Health"])
def health_check():
    return {
        "status": "healthy",
        "app": settings.APP_NAME,
        "version": "1.0.0",
        "mimic_dataset_available": settings.MIMIC_IV_DIR.exists(),
    }
