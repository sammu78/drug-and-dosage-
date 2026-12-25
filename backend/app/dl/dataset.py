"""Phase 5: Sequential temporal dataset builder for first-24h MIMIC-IV lab trajectories."""
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from app.data.preprocessing import LAB_ITEM_MAP

LAB_CHANNELS: List[str] = sorted(set(LAB_ITEM_MAP.values()))
# 6 temporal bins spanning [-6h, +24h] relative to admittime (5-hour bins)
BIN_EDGES: List[Tuple[float, float]] = [
    (-6.0, -1.0),
    (-1.0, 4.0),
    (4.0, 9.0),
    (9.0, 14.0),
    (14.0, 19.0),
    (19.0, 24.01),
]


def build_sequence_tensors(
    cohort_df: pd.DataFrame,
    early_labs_df: pd.DataFrame,
    hadm_ids: List[int],
    target_col: str,
    channel_means: np.ndarray = None,
    channel_stds: np.ndarray = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct (N, T=6, F=12) lab sequence tensors with forward-fill and zero-leakage standardization."""
    hadm_to_target = dict(zip(cohort_df["hadm_id"].astype(int), cohort_df[target_col].astype(int)))
    lab_idx = {name: i for i, name in enumerate(LAB_CHANNELS)}

    # Group labs by hadm_id
    grouped = early_labs_df.groupby("hadm_id")
    n_samples = len(hadm_ids)
    n_steps = len(BIN_EDGES)
    n_feats = len(LAB_CHANNELS)

    X = np.full((n_samples, n_steps, n_feats), np.nan, dtype=np.float32)
    y = np.zeros(n_samples, dtype=np.float32)

    for row_i, hid in enumerate(hadm_ids):
        y[row_i] = float(hadm_to_target[int(hid)])
        if int(hid) not in grouped.groups:
            continue
        sub = grouped.get_group(int(hid))
        for t_i, (lo, hi) in enumerate(BIN_EDGES):
            win = sub[(sub["hours_from_admit"] >= lo) & (sub["hours_from_admit"] < hi)]
            if len(win) == 0:
                continue
            for lab_name, val in win.groupby("lab_name")["valuenum"].mean().items():
                if lab_name in lab_idx:
                    X[row_i, t_i, lab_idx[lab_name]] = float(val)

    # Fit channel normalization statistics strictly on training set when not provided
    if channel_means is None or channel_stds is None:
        flat = X.reshape(-1, n_feats)
        channel_means = np.nanmean(flat, axis=0)
        channel_means = np.where(np.isnan(channel_means), 0.0, channel_means).astype(np.float32)
        channel_stds = np.nanstd(flat, axis=0)
        channel_stds = np.where((np.isnan(channel_stds)) | (channel_stds < 1e-6), 1.0, channel_stds).astype(np.float32)

    # Forward-fill within admission sequence, then impute remaining missing bins with training mean
    for i in range(n_samples):
        for f in range(n_feats):
            last_val = np.nan
            for t in range(n_steps):
                if not np.isnan(X[i, t, f]):
                    last_val = X[i, t, f]
                elif not np.isnan(last_val):
                    X[i, t, f] = last_val
            for t in range(n_steps):
                if np.isnan(X[i, t, f]):
                    X[i, t, f] = channel_means[f]

    # Z-score standardization
    X = (X - channel_means.reshape(1, 1, -1)) / channel_stds.reshape(1, 1, -1)
    return X.astype(np.float32), y, channel_means, channel_stds


class ClinicalSequenceDataset(Dataset):
    """PyTorch Dataset wrapping longitudinal admission lab tensors."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]
