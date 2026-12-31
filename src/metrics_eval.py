"""Comprehensive scientific evaluation metrics across overall, extreme, station, and seasonal slices."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    roc_auc_score,
)

from src.data_pipeline import HEAVY_THRESHOLD_MM, RAIN_THRESHOLD_MM, SEASON_MAP, VERY_HEAVY_THRESHOLD_MM


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float | None]:
    """Compute MAE, RMSE, R2, and Bias."""
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.asarray(y_pred, dtype=float).ravel()
    if len(y) == 0:
        return {"MAE_mm": None, "RMSE_mm": None, "R2": None, "Bias_mm": None, "n": 0}
    return {
        "MAE_mm": float(mean_absolute_error(y, p)),
        "RMSE_mm": float(np.sqrt(mean_squared_error(y, p))),
        "R2": float(r2_score(y, p)) if len(np.unique(y)) > 1 else None,
        "Bias_mm": float(np.mean(p - y)),
        "n": int(len(y)),
    }


def occurrence_metrics(
    y_occ: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float | None]:
    """Compute binary rain occurrence metrics."""
    y = np.asarray(y_occ, dtype=int).ravel()
    pr = np.clip(np.asarray(probs, dtype=float).ravel(), 0.0, 1.0)
    pred = (pr >= threshold).astype(int)
    has_both = len(np.unique(y)) > 1
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tp = int(((y == 1) & (pred == 1)).sum())
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else None
    csi = float(tp / (tp + fp + fn)) if (tp + fp + fn) > 0 else 0.0
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score_safe(y, pred)),
        "F1": float(f1_score(y, pred, zero_division=0)),
        "CSI": csi,
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)) if has_both else None,
        "specificity": specificity,
        "Brier": float(brier_score_loss(y, pr)),
        "PR_AUC": float(average_precision_score(y, pr)) if has_both else None,
        "ROC_AUC": float(roc_auc_score(y, pr)) if has_both else None,
        "pos_rate": float(y.mean()),
        "pred_pos_rate": float(pred.mean()),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def recall_score_safe(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    pos = int((y_true == 1).sum())
    if pos == 0:
        return 0.0
    return float(((y_true == 1) & (y_pred == 1)).sum() / pos)


def tune_threshold_on_val(
    y_val_occ: np.ndarray,
    val_probs: np.ndarray,
    metric: str = "F1",
) -> tuple[float, list[dict]]:
    """Sweep classification thresholds on validation predictions only."""
    y = np.asarray(y_val_occ, dtype=int).ravel()
    pr = np.asarray(val_probs, dtype=float).ravel()
    grid = np.round(np.arange(0.10, 0.91, 0.05), 2)
    sweep = []
    best_thr = 0.5
    best_score = -1.0
    for thr in grid:
        m = occurrence_metrics(y, pr, threshold=float(thr))
        sweep.append(
            {
                "threshold": float(thr),
                "precision": m["precision"],
                "recall": m["recall"],
                "F1": m["F1"],
                "CSI": m["CSI"],
                "balanced_accuracy": m["balanced_accuracy"],
            }
        )
        score = m[metric] if m[metric] is not None else 0.0
        if score > best_score:
            best_score = score
            best_thr = float(thr)
    return best_thr, sweep


def evaluate_predictions(
    y_mm: np.ndarray,
    probs: np.ndarray,
    cond_mm: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """Compute full suite: occurrence, expected rainfall, conditional amount, dry-day FA, extreme events."""
    y_mm = np.asarray(y_mm, dtype=float)
    probs = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    cond_mm = np.clip(np.asarray(cond_mm, dtype=float), 0.0, None)
    expected_mm = probs * cond_mm

    y_occ = (y_mm >= RAIN_THRESHOLD_MM).astype(int)
    rainy = y_occ == 1
    dry = y_occ == 0

    occ = occurrence_metrics(y_occ, probs, threshold=threshold)
    exp_m = regression_metrics(y_mm.ravel(), expected_mm.ravel())
    cond_m = regression_metrics(y_mm[rainy], cond_mm[rainy]) if rainy.any() else regression_metrics([], [])

    # Dry-day vs rainy-day breakdown
    dry_m = {
        "n_dry": int(dry.sum()),
        "false_alarm_rate": float((probs[dry] >= threshold).mean()) if dry.any() else None,
        "mean_expected_mm_on_dry": float(expected_mm[dry].mean()) if dry.any() else None,
        "mae_expected_mm_on_dry": float(np.mean(np.abs(expected_mm[dry] - y_mm[dry]))) if dry.any() else None,
    }
    rainy_exp_m = regression_metrics(y_mm[rainy], expected_mm[rainy]) if rainy.any() else regression_metrics([], [])

    # Extreme / heavy rainfall evaluation (IMD thresholds: >=35.6mm Rather Heavy, >=64.5mm Heavy)
    heavy_true = (y_mm >= HEAVY_THRESHOLD_MM).astype(int).ravel()
    very_heavy_true = (y_mm >= VERY_HEAVY_THRESHOLD_MM).astype(int).ravel()
    exp_flat = expected_mm.ravel()
    cond_flat = cond_mm.ravel()
    prob_flat = probs.ravel()

    # Predicted heavy event via expected rainfall OR gated conditional amount
    heavy_pred_exp = (exp_flat >= HEAVY_THRESHOLD_MM).astype(int)
    heavy_pred_gated = ((prob_flat >= threshold) & (cond_flat >= HEAVY_THRESHOLD_MM)).astype(int)
    vh_pred_gated = ((prob_flat >= threshold) & (cond_flat >= VERY_HEAVY_THRESHOLD_MM)).astype(int)

    extreme_m = {
        "heavy_35_6mm_count": int(heavy_true.sum()),
        "very_heavy_64_5mm_count": int(very_heavy_true.sum()),
        "heavy_expected_precision": float(precision_score(heavy_true, heavy_pred_exp, zero_division=0)),
        "heavy_expected_recall": recall_score_safe(heavy_true, heavy_pred_exp),
        "heavy_expected_F1": float(f1_score(heavy_true, heavy_pred_exp, zero_division=0)),
        "heavy_gated_precision": float(precision_score(heavy_true, heavy_pred_gated, zero_division=0)),
        "heavy_gated_recall": recall_score_safe(heavy_true, heavy_pred_gated),
        "heavy_gated_F1": float(f1_score(heavy_true, heavy_pred_gated, zero_division=0)),
        "very_heavy_gated_F1": float(f1_score(very_heavy_true, vh_pred_gated, zero_division=0)),
        "heavy_amount_MAE_mm": float(mean_absolute_error(y_mm.ravel()[heavy_true == 1], cond_flat[heavy_true == 1]))
        if heavy_true.any()
        else None,
    }

    return {
        "occurrence": occ,
        "expected_rainfall": exp_m,
        "rainy_day_conditional_amount": cond_m,
        "rainy_day_expected_amount": rainy_exp_m,
        "dry_day_analysis": dry_m,
        "extreme_events": extreme_m,
    }


def detailed_validation_breakdown(
    dates: pd.DatetimeIndex,
    station_ids_arr: np.ndarray,
    id_to_name: dict[int, str],
    y_mm: np.ndarray,
    probs: np.ndarray,
    cond_mm: np.ndarray,
    threshold: float,
) -> dict[str, list[dict]]:
    """
    Compute Station-wise, Season-wise, Monsoon vs Non-Monsoon,
    Rainy vs Non-Rainy, and Horizon-wise breakdowns.
    """
    n_win, horizon = y_mm.shape
    rows = []
    for i in range(n_win):
        base_d = pd.Timestamp(dates[i])
        sid_int = int(station_ids_arr[i])
        sname = id_to_name.get(sid_int, str(sid_int))
        for h in range(horizon):
            d = base_d + pd.Timedelta(days=h)
            mon = d.month
            season = SEASON_MAP[mon]
            is_monsoon = "Monsoon (JJAS)" if mon in (6, 7, 8, 9) else "Non-Monsoon"
            rows.append(
                {
                    "date": d,
                    "station": sname,
                    "season": season,
                    "regime": is_monsoon,
                    "horizon_day": h + 1,
                    "y_mm": float(y_mm[i, h]),
                    "prob": float(probs[i, h]),
                    "cond_mm": float(cond_mm[i, h]),
                }
            )
    df = pd.DataFrame(rows)

    def summarize(group_col: str) -> list[dict]:
        out = []
        for key, g in df.groupby(group_col, sort=True):
            ev = evaluate_predictions(
                g["y_mm"].to_numpy(),
                g["prob"].to_numpy(),
                g["cond_mm"].to_numpy(),
                threshold=threshold,
            )
            out.append(
                {
                    group_col: key,
                    "n_samples": int(len(g)),
                    "rain_rate": ev["occurrence"]["pos_rate"],
                    "precision": ev["occurrence"]["precision"],
                    "recall": ev["occurrence"]["recall"],
                    "F1": ev["occurrence"]["F1"],
                    "PR_AUC": ev["occurrence"]["PR_AUC"],
                    "exp_MAE": ev["expected_rainfall"]["MAE_mm"],
                    "exp_RMSE": ev["expected_rainfall"]["RMSE_mm"],
                    "exp_R2": ev["expected_rainfall"]["R2"],
                    "cond_MAE": ev["rainy_day_conditional_amount"]["MAE_mm"],
                    "cond_RMSE": ev["rainy_day_conditional_amount"]["RMSE_mm"],
                    "cond_R2": ev["rainy_day_conditional_amount"]["R2"],
                    "dry_FA_rate": ev["dry_day_analysis"]["false_alarm_rate"],
                }
            )
        return out

    return {
        "by_station": summarize("station"),
        "by_season": summarize("season"),
        "monsoon_vs_non_monsoon": summarize("regime"),
        "by_horizon": summarize("horizon_day"),
    }
