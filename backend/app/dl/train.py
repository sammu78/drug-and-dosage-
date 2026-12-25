"""Phase 5: PyTorch LSTM training, evaluation, and honest comparison with ML baselines."""
import json
from typing import Any, Dict
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from app.config import settings
from app.database import init_db, save_analysis_metadata, save_model_experiment
from app.dl.dataset import BIN_EDGES, LAB_CHANNELS, ClinicalSequenceDataset, build_sequence_tensors
from app.dl.model import ClinicalOutcomeLSTM
from app.ml.evaluate import evaluate_classifier


def _load_early_labs() -> pd.DataFrame:
    parquet_path = settings.PROCESSED_DIR / "early_labs_timeseries.parquet"
    csv_path = settings.PROCESSED_DIR / "early_labs_timeseries.csv"
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    if csv_path.exists():
        return pd.read_csv(csv_path)
    raise FileNotFoundError("Early labs timeseries file not found. Run Phase 3 preprocessing first.")


def train_and_evaluate_dl() -> Dict[str, Any]:
    """Train PyTorch LSTM on the exact patient-disjoint split and compare against ML baselines."""
    torch.manual_seed(settings.RANDOM_STATE)
    np.random.seed(settings.RANDOM_STATE)

    cohort_df = pd.read_csv(settings.PROCESSED_DIR / "cohort_admissions.csv")
    early_labs_df = _load_early_labs()

    with open(settings.PROCESSED_DIR / "patient_split.json", "r", encoding="utf-8") as f:
        split_info = json.load(f)

    train_ids = split_info["train_hadm_ids"]
    test_ids = split_info["test_hadm_ids"]

    ml_report_path = settings.REPORTS_DIR / "ml_evaluation_report.json"
    ml_report = json.loads(ml_report_path.read_text(encoding="utf-8")) if ml_report_path.exists() else {}

    init_db()
    dl_tasks: Dict[str, Any] = {}

    for target_col, task_label in [
        ("prolonged_los", "Prolonged Hospital Stay (LOS >= 7 Days)"),
        ("icu_admission", "ICU Admission / Transfer Risk"),
    ]:
        X_train, y_train, means, stds = build_sequence_tensors(
            cohort_df, early_labs_df, train_ids, target_col
        )
        X_test, y_test, _, _ = build_sequence_tensors(
            cohort_df, early_labs_df, test_ids, target_col, channel_means=means, channel_stds=stds
        )

        train_loader = DataLoader(ClinicalSequenceDataset(X_train, y_train), batch_size=32, shuffle=True)

        pos_count = float((y_train == 1).sum())
        neg_count = float((y_train == 0).sum())
        pos_weight = torch.tensor([neg_count / max(1.0, pos_count)], dtype=torch.float32)

        model = ClinicalOutcomeLSTM(input_dim=len(LAB_CHANNELS), hidden_dim=32, num_layers=1, dropout=0.25)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)

        loss_history = []
        epochs = 35
        model.train()
        for epoch in range(epochs):
            epoch_loss = 0.0
            for xb, yb in train_loader:
                optimizer.zero_grad()
                logits = model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item()) * len(yb)
            loss_history.append(round(epoch_loss / len(train_ids), 4))

        model.eval()
        with torch.no_grad():
            test_logits = model(torch.tensor(X_test, dtype=torch.float32))
            test_probs = torch.sigmoid(test_logits).numpy()
            test_preds = (test_probs >= 0.5).astype(int)

        metrics = evaluate_classifier(y_test.astype(int), test_preds, test_probs)
        metrics["epochs"] = epochs
        metrics["final_train_loss"] = loss_history[-1]
        metrics["loss_history"] = loss_history

        # Save PyTorch weights
        ckpt_path = settings.MODELS_DIR / f"{target_col}__lstm.pt"
        torch.save(
            {
                "state_dict": model.state_dict(),
                "input_dim": len(LAB_CHANNELS),
                "channels": LAB_CHANNELS,
                "means": means.tolist(),
                "stds": stds.tolist(),
            },
            ckpt_path,
        )

        # Compare against ML models on the exact same test set
        ml_models_metrics = ml_report.get("tasks", {}).get(target_col, {}).get("models", {})
        best_ml_name = None
        best_ml_auc = -1.0
        for mk, mv in ml_models_metrics.items():
            auc = mv.get("roc_auc") or 0.0
            if auc > best_ml_auc:
                best_ml_auc = auc
                best_ml_name = mk

        dl_auc = metrics.get("roc_auc") or 0.0
        dl_improves = bool(dl_auc > best_ml_auc)

        save_model_experiment(f"{target_col}__pytorch_lstm", target_col, "pytorch_lstm", metrics)

        dl_tasks[target_col] = {
            "task_label": task_label,
            "architecture": "ClinicalOutcomeLSTM (LayerNorm -> 1-Layer LSTM[32] -> MeanPool -> Linear[32->16->1])",
            "sequence_shape": [len(BIN_EDGES), len(LAB_CHANNELS)],
            "time_bins_hours": [list(b) for b in BIN_EDGES],
            "input_channels": LAB_CHANNELS,
            "metrics": metrics,
            "comparison_vs_best_ml": {
                "best_ml_model": best_ml_name,
                "best_ml_roc_auc": best_ml_auc,
                "lstm_roc_auc": dl_auc,
                "dl_improves_over_ml": dl_improves,
                "interpretation": (
                    "LSTM outperformed the best tabular ML model on held-out ROC-AUC."
                    if dl_improves
                    else "Tabular ML outperformed LSTM on held-out ROC-AUC, which is expected on a small cohort (100 patients / 275 admissions) where sparse 5-hour lab bins limit deep sequence learning."
                ),
            },
        }

    dl_report = {
        "model_family": "PyTorch LSTM",
        "justification_and_limitations": (
            "A compact 1-layer LSTM was evaluated because MIMIC-IV provides timestamped [-6h, +24h] lab trajectories. "
            "However, because the authorized demo cohort contains 100 unique patients (275 admissions) with sparse sampling across 5-hour bins, "
            "regularized tabular ML models remain stronger or more stable baselines than deep neural networks."
        ),
        "tasks": dl_tasks,
    }

    with open(settings.REPORTS_DIR / "dl_evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(dl_report, f, indent=2)

    save_analysis_metadata("dl_evaluation", "deep_learning", dl_report)
    return dl_report


if __name__ == "__main__":
    res = train_and_evaluate_dl()
    for tk, tv in res["tasks"].items():
        m = tv["metrics"]
        print(f"\n=== DL Task: {tv['task_label']} ===")
        print(f"  LSTM Acc={m['accuracy']}, F1={m['f1_score']}, ROC-AUC={m['roc_auc']}")
        print(f"  Comparison: {tv['comparison_vs_best_ml']}")
