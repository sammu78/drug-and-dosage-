"""Dataset Explorer API endpoints (privacy-safe: never exposes subject_id or raw patient identifiers)."""
import json
from typing import Optional
from fastapi import APIRouter, HTTPException, Query

from app.config import settings

router = APIRouter(prefix="/api/dataset", tags=["Dataset Explorer"])


@router.get("/tables")
def get_dataset_tables(
    module: Optional[str] = Query(None, description="Filter by module (hosp, icu, root)"),
    search: Optional[str] = Query(None, description="Search table name or description"),
):
    path = settings.REPORTS_DIR / "dataset_inspection_report.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Dataset inspection report not found.")
    report = json.loads(path.read_text(encoding="utf-8"))
    tables = report.get("tables", [])

    if module:
        tables = [t for t in tables if t["module"].lower() == module.lower()]
    if search:
        s = search.lower()
        tables = [
            t
            for t in tables
            if s in t["full_name"].lower() or s in t.get("description", "").lower()
        ]

    return {
        "total_tables_found": report.get("total_tables_found", 0),
        "filtered_count": len(tables),
        "outcome_summary": report.get("outcome_summary", {}),
        "medication_fields_audit": report.get("medication_fields_audit", {}),
        "tables": tables,
    }


@router.get("/eda")
def get_eda_and_quality():
    path = settings.REPORTS_DIR / "eda_summary.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="EDA summary not found.")
    return json.loads(path.read_text(encoding="utf-8"))
