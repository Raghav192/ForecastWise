"""Forecasting models: Seasonal Naive, LightGBM Quantiles, and PyTorch LSTM."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from forecastwise.data import PROCESSED_PARQUET
from forecastwise.features import FEATURE_COLUMNS, TARGET_COLUMN, build_features, split_by_time

ARTIFACTS_DIR = Path("artifacts")
QUANTILES: tuple[float, ...] = (0.1, 0.5, 0.9)
MODEL_VERSION = "lgbm-q-v1"


def pinball_loss(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    quantiles: tuple[float, ...],
) -> torch.Tensor:
    """Compute mean pinball (quantile) loss across all quantiles."""
    losses = []
    for idx, q in enumerate(quantiles):
        err = y_true - y_pred[:, idx]
        losses.append(torch.maximum(q * err, (q - 1.0) * err).mean())
    return torch.stack(losses).mean()


@dataclass
class SeasonalNaiveModel:
    """Baseline forecasting demand from the same hour one week ago (lag 168h)."""

    name: str = "Seasonal Naive"

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Return (n, 1) array of point predictions using 168h lag."""
        return df["demand_lag_168"].to_numpy(dtype=np.float64)


class DemandLSTM(nn.Module):
    """Small LSTM over 7-day pre-midnight demand history plus calendar/weather features."""

    def __init__(self, n_tab_features: int, hidden_size: int = 32, n_quantiles: int = 3) -> None:
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_size + n_tab_features, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, n_quantiles),
        )

    def forward(self, seq_x: torch.Tensor, tab_x: torch.Tensor) -> torch.Tensor:
        _, (h_n, _) = self.lstm(seq_x)
        combined = torch.cat([h_n[-1], tab_x], dim=1)
        return self.head(combined)


def _extract_pre_midnight_sequences(
    full_df: pd.DataFrame,
    target_timestamps: pd.Series,
    seq_len: int = 168,
) -> np.ndarray:
    """Build (N, seq_len, 1) demand sequences strictly before each target's UTC midnight.

    For any target timestamp t on date D (00:00..23:00 UTC), origin = D 00:00 UTC.
    The sequence spans [origin - seq_len hours, ..., origin - 1 hour], ensuring
    zero leakage of demand observations at or after midnight D 00:00.
    """
    ts_to_pos = pd.Series(np.arange(len(full_df)), index=full_df["timestamp"])
    demand_vals = full_df[TARGET_COLUMN].to_numpy(dtype=np.float32)

    origins = target_timestamps.dt.normalize()
    origin_pos = ts_to_pos.reindex(origins).to_numpy()
    if np.isnan(origin_pos).any():
        raise ValueError("Some forecast origins are missing from the hourly series.")

    origin_pos_int = origin_pos.astype(np.int64)
    offsets = np.arange(-seq_len, 0, dtype=np.int64)[None, :]  # (1, 168)
    idx_matrix = origin_pos_int[:, None] + offsets
    if (idx_matrix < 0).any():
        raise ValueError("Insufficient history (< 168h before midnight) for some targets.")
    return demand_vals[idx_matrix][:, :, None]


def train_lightgbm_quantiles(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: tuple[str, ...] = FEATURE_COLUMNS,
) -> dict[float, lgb.LGBMRegressor]:
    """Train three LightGBM quantile regressors (p10, p50, p90) with validation early stopping."""
    X_train = train_df[list(feature_cols)]
    y_train = train_df[TARGET_COLUMN]
    X_val = val_df[list(feature_cols)]
    y_val = val_df[TARGET_COLUMN]

    models: dict[float, lgb.LGBMRegressor] = {}
    for q in QUANTILES:
        model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=q,
            n_estimators=1000,
            learning_rate=0.03,
            num_leaves=63,
            min_child_samples=30,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        models[q] = model
    return models


def predict_lightgbm_quantiles(
    models: dict[float, lgb.LGBMRegressor],
    df: pd.DataFrame,
    feature_cols: tuple[str, ...] = FEATURE_COLUMNS,
    cqr_offset: float = 0.0,
) -> np.ndarray:
    """Predict sorted (N, 3) quantile array [p10, p50, p90] with optional CQR offset."""
    X = df[list(feature_cols)]
    preds = np.column_stack([models[q].predict(X) for q in QUANTILES])
    preds = np.sort(preds, axis=1)
    if cqr_offset != 0.0:
        preds = apply_conformal_offset(preds, cqr_offset)
    return preds


def fit_conformal_offset(
    y_val: np.ndarray,
    val_preds: np.ndarray,
    coverage: float = 0.80,
) -> float:
    """Compute conformalized quantile regression (CQR) symmetric margin on validation residuals."""
    scores = np.maximum(val_preds[:, 0] - y_val, y_val - val_preds[:, 2])
    n = len(scores)
    level = min(1.0, float(np.ceil((n + 1) * coverage) / n))
    return float(np.quantile(scores, level))


def apply_conformal_offset(preds: np.ndarray, offset: float) -> np.ndarray:
    """Widen (or tighten) [p10, p90] symmetrically by a validation CQR offset."""
    out = np.sort(preds.copy(), axis=1)
    out[:, 0] = out[:, 0] - offset
    out[:, 2] = out[:, 2] + offset
    return np.sort(out, axis=1)


def train_torch_lstm(
    full_df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: tuple[str, ...] = FEATURE_COLUMNS,
    epochs: int = 30,
    batch_size: int = 256,
    lr: float = 1e-3,
    seed: int = 42,
) -> dict:
    """Train DemandLSTM with pinball loss and early stopping on validation pinball loss."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Filter out rows that do not have 168h before their forecast midnight
    min_valid_ts = full_df["timestamp"].min() + pd.Timedelta(hours=168)
    train_sub = train_df[train_df["timestamp"] >= min_valid_ts].reset_index(drop=True)
    val_sub = val_df[val_df["timestamp"] >= min_valid_ts].reset_index(drop=True)

    tab_scaler = StandardScaler()
    X_train_tab = tab_scaler.fit_transform(train_sub[list(feature_cols)]).astype(np.float32)
    X_val_tab = tab_scaler.transform(val_sub[list(feature_cols)]).astype(np.float32)

    seq_train_raw = _extract_pre_midnight_sequences(full_df, train_sub["timestamp"])
    seq_val_raw = _extract_pre_midnight_sequences(full_df, val_sub["timestamp"])

    seq_mean = float(seq_train_raw.mean())
    seq_std = float(seq_train_raw.std()) or 1.0
    seq_train = (seq_train_raw - seq_mean) / seq_std
    seq_val = (seq_val_raw - seq_mean) / seq_std

    y_train_raw = train_sub[TARGET_COLUMN].to_numpy(dtype=np.float32)
    y_val_raw = val_sub[TARGET_COLUMN].to_numpy(dtype=np.float32)
    y_mean = float(y_train_raw.mean())
    y_std = float(y_train_raw.std()) or 1.0

    y_train_scaled = (y_train_raw - y_mean) / y_std
    y_val_scaled = (y_val_raw - y_mean) / y_std

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(seq_train),
            torch.from_numpy(X_train_tab),
            torch.from_numpy(y_train_scaled),
        ),
        batch_size=batch_size,
        shuffle=True,
    )

    device = torch.device("cpu")
    model = DemandLSTM(n_tab_features=len(feature_cols)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    val_seq_t = torch.from_numpy(seq_val).to(device)
    val_tab_t = torch.from_numpy(X_val_tab).to(device)
    val_y_t = torch.from_numpy(y_val_scaled).to(device)

    best_val_loss = float("inf")
    best_state = None
    patience = 6
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for b_seq, b_tab, b_y in train_loader:
            optimizer.zero_grad()
            preds = model(b_seq.to(device), b_tab.to(device))
            loss = pinball_loss(b_y.to(device), preds, QUANTILES)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_preds = model(val_seq_t, val_tab_t)
            val_loss = float(pinball_loss(val_y_t, val_preds, QUANTILES).item())

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  LSTM early stop at epoch {epoch} (best val pinball={best_val_loss:.4f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return {
        "model": model,
        "state_dict": model.state_dict(),
        "tab_scaler": tab_scaler,
        "seq_mean": seq_mean,
        "seq_std": seq_std,
        "y_mean": y_mean,
        "y_std": y_std,
        "feature_cols": list(feature_cols),
        "best_val_loss": best_val_loss,
    }


def predict_torch_lstm(
    bundle: dict,
    full_df: pd.DataFrame,
    df: pd.DataFrame,
    apply_cqr: bool = False,
) -> np.ndarray:
    """Predict sorted (N, 3) quantile array [p10, p50, p90] from trained LSTM bundle."""
    feature_cols = bundle["feature_cols"]
    model: DemandLSTM | None = bundle.get("model")
    if model is None:
        model = DemandLSTM(n_tab_features=len(feature_cols))
        model.load_state_dict(bundle["state_dict"])
    model.eval()

    seq_raw = _extract_pre_midnight_sequences(full_df, df["timestamp"])
    seq_scaled = ((seq_raw - bundle["seq_mean"]) / bundle["seq_std"]).astype(np.float32)
    tab_scaled = bundle["tab_scaler"].transform(df[feature_cols]).astype(np.float32)

    with torch.no_grad():
        preds_scaled = model(torch.from_numpy(seq_scaled), torch.from_numpy(tab_scaled)).numpy()

    preds = np.sort(preds_scaled * bundle["y_std"] + bundle["y_mean"], axis=1)
    if apply_cqr and bundle.get("cqr_offset", 0.0) != 0.0:
        preds = apply_conformal_offset(preds, float(bundle["cqr_offset"]))
    return preds


def train_and_save_all(
    parquet_path: Path = PROCESSED_PARQUET,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict:
    """Load processed Parquet, split chronologically, train all models, and save artifacts."""
    raw_df = pd.read_parquet(parquet_path)
    feat_df = build_features(raw_df)
    train_df, val_df, test_df = split_by_time(feat_df)

    print(
        f"Chronological split -> train: {len(train_df):,}, "
        f"val: {len(val_df):,}, test: {len(test_df):,}"
    )

    print("Training LightGBM quantile models (p10, p50, p90)...")
    lgb_models = train_lightgbm_quantiles(train_df, val_df)
    lgb_val_preds = predict_lightgbm_quantiles(lgb_models, val_df)
    lgb_cqr_offset = fit_conformal_offset(
        val_df[TARGET_COLUMN].to_numpy(dtype=np.float64), lgb_val_preds, coverage=0.80
    )
    print(f"  LightGBM validation CQR offset (80% band): {lgb_cqr_offset:+.2f} MW")

    print("Training PyTorch DemandLSTM with pinball loss...")
    lstm_bundle = train_torch_lstm(feat_df, train_df, val_df)
    lstm_val_preds = predict_torch_lstm(lstm_bundle, feat_df, val_df)
    lstm_cqr_offset = fit_conformal_offset(
        val_df[TARGET_COLUMN].to_numpy(dtype=np.float64), lstm_val_preds, coverage=0.80
    )
    print(f"  PyTorch LSTM validation CQR offset (80% band): {lstm_cqr_offset:+.2f} MW")

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    lgb_path = artifacts_dir / "lightgbm_quantiles.pkl"
    joblib.dump(
        {
            "models": lgb_models,
            "feature_cols": list(FEATURE_COLUMNS),
            "quantiles": QUANTILES,
            "model_version": MODEL_VERSION,
            "cqr_offset": lgb_cqr_offset,
        },
        lgb_path,
    )

    lstm_path = artifacts_dir / "torch_lstm.pt"
    torch.save(
        {
            "state_dict": lstm_bundle["state_dict"],
            "tab_scaler": lstm_bundle["tab_scaler"],
            "seq_mean": lstm_bundle["seq_mean"],
            "seq_std": lstm_bundle["seq_std"],
            "y_mean": lstm_bundle["y_mean"],
            "y_std": lstm_bundle["y_std"],
            "feature_cols": lstm_bundle["feature_cols"],
            "best_val_loss": lstm_bundle["best_val_loss"],
            "cqr_offset": lstm_cqr_offset,
        },
        lstm_path,
    )
    print(f"Saved artifacts to {lgb_path} and {lstm_path}")
    return {"lgb_path": lgb_path, "lstm_path": lstm_path}


if __name__ == "__main__":
    train_and_save_all()
