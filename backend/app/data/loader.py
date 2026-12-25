"""Authorized MIMIC-IV table discovery and safe dataframe loading."""
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd

from app.config import settings


def discover_mimic_tables(mimic_dir: Optional[Path] = None) -> Dict[str, Dict[str, str]]:
    """Scan the authorized MIMIC-IV directory for CSV and CSV.GZ tables."""
    base_dir = Path(mimic_dir or settings.MIMIC_IV_DIR)
    if not base_dir.exists():
        raise FileNotFoundError(f"MIMIC-IV directory not found at: {base_dir}")

    discovered: Dict[str, Dict[str, str]] = {}
    for path in sorted(base_dir.rglob("*")):
        if not path.is_file():
            continue
        name_lower = path.name.lower()
        if name_lower.endswith(".csv.gz"):
            table_name = path.name[:-7]
            module = path.parent.name if path.parent != base_dir else "root"
            discovered[f"{module}.{table_name}"] = {
                "table": table_name,
                "module": module,
                "path": str(path),
                "format": "csv.gz",
            }
        elif name_lower.endswith(".csv"):
            table_name = path.name[:-4]
            module = path.parent.name if path.parent != base_dir else "root"
            discovered[f"{module}.{table_name}"] = {
                "table": table_name,
                "module": module,
                "path": str(path),
                "format": "csv",
            }
    return discovered


def load_mimic_table(
    module: str,
    table_name: str,
    mimic_dir: Optional[Path] = None,
    usecols: Optional[List[str]] = None,
    nrows: Optional[int] = None,
) -> pd.DataFrame:
    """Load a specific MIMIC-IV table safely (supports .csv.gz and .csv)."""
    base_dir = Path(mimic_dir or settings.MIMIC_IV_DIR)
    sub_dir = base_dir if module == "root" else base_dir / module
    gz_path = sub_dir / f"{table_name}.csv.gz"
    csv_path = sub_dir / f"{table_name}.csv"

    if gz_path.exists():
        return pd.read_csv(gz_path, compression="gzip", usecols=usecols, nrows=nrows, low_memory=False)
    if csv_path.exists():
        return pd.read_csv(csv_path, usecols=usecols, nrows=nrows, low_memory=False)
    raise FileNotFoundError(f"Table '{module}.{table_name}' not found under {base_dir}")
