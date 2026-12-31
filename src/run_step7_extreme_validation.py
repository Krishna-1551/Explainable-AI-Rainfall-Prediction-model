"""Step 7: Extreme Rainfall Classification/Detection + Multi-Axis Chronological Validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from xgboost import XGBClassifier

from src.data_pipeline import HEAVY_THRESHOLD_MM, RAIN_THRESHOLD_MM, VERY_HEAVY_THRESHOLD_MM, build_chronological_windows
from src.metrics_eval import detailed_validation_breakdown, evaluate_predictions, tune_threshold_on_val
from src.models_tabular import build_tabular_features

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"


def imd_tier(mm_arr: np.ndarray) -> np.ndarray:
    """Map rainfall (mm) to 4 IMD tiers: 0=NoRain, 1=Light, 2=Moderate, 3=Heavy+(>=35.6mm)."""
    out = np.zeros_like(mm_arr, dtype=int)
    out[(mm_arr >= 0.1) & (mm_arr < 7.6)] = 1
    out[(mm_arr >= 7.6) & (mm_arr < HEAVY_THRESHOLD_MM)] = 2
    out[mm_arr >= HEAVY_THRESHOLD_MM] = 3
    return out


def main():
    REPORTS.mkdir(exist_ok=True)
    ds = build_chronological_windows(history_len=30, horizon=7, use_engineered_meteo=True)
    id_to_name = {v: ds.station_names[k] for k, v in ds.station_ids.items()}

    # 1. Compare all saved 30d models on Extreme Rainfall (>=35.6mm & >=64.5mm) + Dry/Rainy separation
    model_files = [
        ("Improved_EncDec_Transformer", "preds_improved_enc_dec.npz"),
        ("iTransformer", "preds_itransformer.npz"),
        ("TFT", "preds_tft.npz"),
        ("PatchTST", "preds_patchtst.npz"),
        ("MultiScale_Transformer", "preds_multiscale_full.npz"),
        ("XGBoost", "preds_xgboost.npz"),
        ("Random_Forest", "preds_random_forest.npz"),
        ("LSTM_Seq2Seq", "preds_lstm.npz"),
    ]

    extreme_rows = []
    loaded_preds = {}
    for label, fname in model_files:
        p = REPORTS / fname
        if not p.exists():
            continue
        data = np.load(p)
        val_probs = data["val_probs"]
        val_cond = data["val_cond_mm"]
        test_probs = data["test_probs"]
        test_cond = data["test_cond_mm"]
        thr = float(data["threshold"][0])
        loaded_preds[label] = (test_probs, test_cond, thr)

        ev = evaluate_predictions(ds.YMM_test, test_probs, test_cond, threshold=thr)
        ext = ev["extreme_events"]
        dry = ev["dry_day_analysis"]
        rainy_exp = ev["rainy_day_expected_amount"]

        # 4-tier IMD intensity classification using expected rainfall & gated conditional amount
        y_tier = imd_tier(ds.YMM_test.ravel())
        pred_mm_gated = np.where(test_probs >= thr, test_cond, 0.0).ravel()
        p_tier = imd_tier(pred_mm_gated)
        macro_f1 = float(f1_score(y_tier, p_tier, average="macro", zero_division=0))

        extreme_rows.append(
            {
                "Model": label,
                "Heavy_35.6_Count": ext["heavy_35_6mm_count"],
                "Heavy_Gated_Prec": round(ext["heavy_gated_precision"], 4),
                "Heavy_Gated_Rec": round(ext["heavy_gated_recall"], 4),
                "Heavy_Gated_F1": round(ext["heavy_gated_F1"], 4),
                "Heavy_Exp_F1": round(ext["heavy_expected_F1"], 4),
                "VeryHeavy_64.5_F1": round(ext["very_heavy_gated_F1"], 4),
                "Heavy_Amt_MAE_mm": round(ext["heavy_amount_MAE_mm"], 2) if ext["heavy_amount_MAE_mm"] is not None else None,
                "IMD_4Tier_MacroF1": round(macro_f1, 4),
                "Dry_FA_Rate": round(dry["false_alarm_rate"], 4),
                "Dry_Mean_Exp_mm": round(dry["mean_expected_mm_on_dry"], 3),
                "Rainy_Exp_MAE": round(rainy_exp["MAE_mm"], 2),
                "Rainy_Exp_R2": round(rainy_exp["R2"], 4),
            }
        )

    # 2. Dedicated Extreme-Event (Heavy >=35.6mm) Classifier + Multi-Class IMD Classifier (XGBoost)
    X_tr, feat_names = build_tabular_features(ds.H_train, ds.F_train, ds.ID_train, ds.hist_feature_names, ds.future_feature_names)
    X_va, _ = build_tabular_features(ds.H_val, ds.F_val, ds.ID_val, ds.hist_feature_names, ds.future_feature_names)
    X_te, _ = build_tabular_features(ds.H_test, ds.F_test, ds.ID_test, ds.hist_feature_names, ds.future_feature_names)

    y_heavy_tr = (ds.YMM_train.ravel() >= HEAVY_THRESHOLD_MM).astype(int)
    y_heavy_va = (ds.YMM_val.ravel() >= HEAVY_THRESHOLD_MM).astype(int)
    y_heavy_te = (ds.YMM_test.ravel() >= HEAVY_THRESHOLD_MM).astype(int)
    heavy_pos_ratio = float((y_heavy_tr == 0).sum() / max((y_heavy_tr == 1).sum(), 1))

    heavy_clf = XGBClassifier(
        n_estimators=400,
        max_depth=4,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.8,
        scale_pos_weight=float(np.sqrt(heavy_pos_ratio)),
        eval_metric="aucpr",
        early_stopping_rounds=30,
        n_jobs=4,
        random_state=42,
    )
    heavy_clf.fit(X_tr, y_heavy_tr, eval_set=[(X_va, y_heavy_va)], verbose=False)
    h_va_p = heavy_clf.predict_proba(X_va)[:, 1]
    h_te_p = heavy_clf.predict_proba(X_te)[:, 1]
    h_thr, _ = tune_threshold_on_val(y_heavy_va, h_va_p, metric="F1")
    h_pred = (h_te_p >= h_thr).astype(int)

    heavy_special_summary = {
        "train_heavy_rate": round(float(y_heavy_tr.mean()), 4),
        "val_heavy_rate": round(float(y_heavy_va.mean()), 4),
        "test_heavy_rate": round(float(y_heavy_te.mean()), 4),
        "test_heavy_count": int(y_heavy_te.sum()),
        "val_tuned_threshold": float(h_thr),
        "precision": round(float(precision_score(y_heavy_te, h_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_heavy_te, h_pred, zero_division=0)), 4),
        "F1": round(float(f1_score(y_heavy_te, h_pred, zero_division=0)), 4),
        "PR_AUC": round(float(average_precision_score(y_heavy_te, h_te_p)), 4),
    }

    # 4-Class IMD Classifier
    y_tier_tr = imd_tier(ds.YMM_train.ravel())
    y_tier_va = imd_tier(ds.YMM_val.ravel())
    y_tier_te = imd_tier(ds.YMM_test.ravel())
    tier_clf = XGBClassifier(
        n_estimators=350, max_depth=4, learning_rate=0.05, subsample=0.85, colsample_bytree=0.8,
        objective="multi:softprob", num_class=4, eval_metric="mlogloss",
        early_stopping_rounds=25, n_jobs=4, random_state=42,
    )
    tier_clf.fit(X_tr, y_tier_tr, eval_set=[(X_va, y_tier_va)], verbose=False)
    tier_pred = tier_clf.predict(X_te)
    tier_report = classification_report(
        y_tier_te, tier_pred,
        target_names=["No Rain (<0.1)", "Light (0.1-7.5)", "Moderate (7.6-35.5)", "Heavy+ (>=35.6)"],
        output_dict=True, zero_division=0,
    )

    df_ext = pd.DataFrame(extreme_rows)
    df_ext.to_csv(REPORTS / "step7_extreme_and_dry_rainy.csv", index=False)
    (REPORTS / "step7_dedicated_extreme_summary.json").write_text(
        json.dumps({"heavy_binary_detector": heavy_special_summary, "imd_4tier_classifier": tier_report}, indent=2),
        encoding="utf-8",
    )

    # 3. Strong Multi-Axis Validation Breakdown for Top-3 Models (Improved_EncDec, iTransformer, XGBoost)
    for model_name in ["Improved_EncDec_Transformer", "iTransformer", "XGBoost"]:
        if model_name not in loaded_preds:
            continue
        probs, cond, thr = loaded_preds[model_name]
        bd = detailed_validation_breakdown(
            ds.D_test, ds.ID_test, id_to_name, ds.YMM_test, probs, cond, threshold=thr
        )
        slug = model_name.lower()
        for axis_name, axis_rows in bd.items():
            pd.DataFrame(axis_rows).to_csv(REPORTS / f"val_{slug}_{axis_name}.csv", index=False)

    print("=== STEP 7 EXTREME RAINFALL & DRY/RAINY SEPARATION ===")
    print(df_ext.to_string(index=False))
    print("\n=== DEDICATED HEAVY RAINFALL (>=35.6mm) CLASSIFIER ===")
    print(json.dumps(heavy_special_summary, indent=2))
    print("\n=== MULTI-AXIS VALIDATION (Improved_EncDec_Transformer) ===")
    for axis in ["by_station", "by_season", "monsoon_vs_non_monsoon", "by_horizon"]:
        print(f"\n-- {axis} --")
        print(pd.read_csv(REPORTS / f"val_improved_encdec_transformer_{axis}.csv").to_string(index=False))
    print("\n=== MULTI-AXIS VALIDATION (iTransformer) ===")
    for axis in ["by_station", "monsoon_vs_non_monsoon"]:
        print(f"\n-- {axis} --")
        print(pd.read_csv(REPORTS / f"val_itransformer_{axis}.csv").to_string(index=False))


if __name__ == "__main__":
    main()
