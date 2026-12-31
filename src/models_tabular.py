"""Tabular ML baselines (Random Forest & XGBoost) on identical chronological windows."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor

from src.data_pipeline import WindowDataset
from src.metrics_eval import evaluate_predictions, tune_threshold_on_val


def build_tabular_features(
    H: np.ndarray,
    F: np.ndarray,
    ID: np.ndarray,
    hist_names: list[str],
    fut_names: list[str],
) -> tuple[np.ndarray, list[str]]:
    """
    Convert (N, L, C_h), (N, H, C_f), (N,) window tensors into per-(window, horizon_day)
    tabular rows so tree models use identical history + future + station info.
    """
    n_win, L, c_h = H.shape
    _, horizon, c_f = F.shape

    # Multi-lag summary statistics over history window per sample: (N, ...)
    last1 = H[:, -1, :]
    mean3 = H[:, max(0, L - 3) :, :].mean(axis=1)
    mean7 = H[:, max(0, L - 7) :, :].mean(axis=1)
    mean_all = H.mean(axis=1)
    max7 = H[:, max(0, L - 7) :, :].max(axis=1)
    std_all = H.std(axis=1)

    hist_summary = np.concatenate([last1, mean3, mean7, mean_all, max7, std_all], axis=1)  # (N, 6*c_h)
    hist_col_names = (
        [f"h_last1_{n}" for n in hist_names]
        + [f"h_mean3_{n}" for n in hist_names]
        + [f"h_mean7_{n}" for n in hist_names]
        + [f"h_meanAll_{n}" for n in hist_names]
        + [f"h_max7_{n}" for n in hist_names]
        + [f"h_stdAll_{n}" for n in hist_names]
    )

    # Expand across horizon days
    hist_rep = np.repeat(hist_summary, horizon, axis=0)
    fut_flat = F.reshape(n_win * horizon, c_f)
    st_rep = np.repeat(ID[:, None], horizon, axis=0).astype(np.float32)
    h_day = np.tile(np.arange(1, horizon + 1, dtype=np.float32), n_win)[:, None]

    # Also add yesterday-to-future-day delta for core meteo if needed via raw matrix
    X = np.concatenate([fut_flat, hist_rep, st_rep, h_day], axis=1).astype(np.float32)
    feat_names = [f"fut_{n}" for n in fut_names] + hist_col_names + ["station_idx", "horizon_day"]
    return X, feat_names


def train_tabular_model(
    kind: str,
    ds: WindowDataset,
    seed: int = 42,
) -> dict[str, Any]:
    """Train two-stage (Classifier + Conditional Rainy-Day Regressor) RF or XGBoost."""
    t0 = time.perf_counter()
    X_tr, feat_names = build_tabular_features(ds.H_train, ds.F_train, ds.ID_train, ds.hist_feature_names, ds.future_feature_names)
    X_va, _ = build_tabular_features(ds.H_val, ds.F_val, ds.ID_val, ds.hist_feature_names, ds.future_feature_names)
    X_te, _ = build_tabular_features(ds.H_test, ds.F_test, ds.ID_test, ds.hist_feature_names, ds.future_feature_names)

    y_occ_tr = ds.YO_train.reshape(-1).astype(int)
    y_amt_tr = ds.YA_train.reshape(-1)
    y_occ_va = ds.YO_val.reshape(-1).astype(int)
    y_amt_va = ds.YA_val.reshape(-1)

    rain_tr = y_occ_tr == 1
    rain_va = y_occ_va == 1
    pos_ratio = float((y_occ_tr == 0).sum() / max((y_occ_tr == 1).sum(), 1))

    if kind == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=250,
            max_depth=14,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            n_jobs=4,
            random_state=seed,
        )
        reg = RandomForestRegressor(
            n_estimators=250,
            max_depth=14,
            min_samples_leaf=4,
            n_jobs=4,
            random_state=seed,
        )
        clf.fit(X_tr, y_occ_tr)
        reg.fit(X_tr[rain_tr], y_amt_tr[rain_tr])
    elif kind == "xgboost":
        clf = XGBClassifier(
            n_estimators=450,
            max_depth=5,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.8,
            scale_pos_weight=float(np.sqrt(pos_ratio)),
            eval_metric="logloss",
            early_stopping_rounds=30,
            n_jobs=4,
            random_state=seed,
        )
        reg = XGBRegressor(
            n_estimators=450,
            max_depth=5,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.8,
            early_stopping_rounds=30,
            n_jobs=4,
            random_state=seed,
        )
        clf.fit(X_tr, y_occ_tr, eval_set=[(X_va, y_occ_va)], verbose=False)
        reg.fit(X_tr[rain_tr], y_amt_tr[rain_tr], eval_set=[(X_va[rain_va], y_amt_va[rain_va])], verbose=False)
    else:
        raise ValueError(f"Unknown tabular kind: {kind}")

    n_va, hor = ds.YO_val.shape
    n_te, _ = ds.YO_test.shape

    val_probs = clf.predict_proba(X_va)[:, 1].reshape(n_va, hor)
    val_cond = np.expm1(np.maximum(0.0, reg.predict(X_va))).reshape(n_va, hor)
    test_probs = clf.predict_proba(X_te)[:, 1].reshape(n_te, hor)
    test_cond = np.expm1(np.maximum(0.0, reg.predict(X_te))).reshape(n_te, hor)

    best_thr, sweep = tune_threshold_on_val(ds.YO_val, val_probs, metric="F1")
    val_metrics = evaluate_predictions(ds.YMM_val, val_probs, val_cond, threshold=best_thr)
    test_metrics = evaluate_predictions(ds.YMM_test, test_probs, test_cond, threshold=best_thr)

    return {
        "train_time_s": round(time.perf_counter() - t0, 2),
        "threshold": float(best_thr),
        "threshold_sweep": sweep,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "val_probs": val_probs,
        "val_cond_mm": val_cond,
        "test_probs": test_probs,
        "test_cond_mm": test_cond,
        "clf": clf,
        "reg": reg,
        "feature_names": feat_names,
        "X_test": X_te,
        "X_train": X_tr,
    }
