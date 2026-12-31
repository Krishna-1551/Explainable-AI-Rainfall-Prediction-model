"""Step 4: Compare Random Forest, XGBoost, and LSTM against Transformer architectures on identical splits."""

from __future__ import annotations

import joblib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data_pipeline import build_chronological_windows
from src.models_architectures import LSTMRainfallForecaster, count_parameters
from src.models_tabular import train_tabular_model
from src.trainer_core import train_pytorch_model

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"


def summarize(name: str, res: dict, params: int | str) -> dict:
    tm = res["test_metrics"]
    occ = tm["occurrence"]
    exp = tm["expected_rainfall"]
    cond = tm["rainy_day_conditional_amount"]
    return {
        "Model": name,
        "Params": params,
        "Thr": res["threshold"],
        "Precision": round(occ["precision"], 4),
        "Recall": round(occ["recall"], 4),
        "F1": round(occ["F1"], 4),
        "CSI": round(occ["CSI"], 4),
        "PR_AUC": round(occ["PR_AUC"], 4) if occ["PR_AUC"] is not None else None,
        "ROC_AUC": round(occ["ROC_AUC"], 4) if occ["ROC_AUC"] is not None else None,
        "Brier": round(occ["Brier"], 4),
        "Exp_MAE": round(exp["MAE_mm"], 4),
        "Exp_RMSE": round(exp["RMSE_mm"], 4),
        "Exp_R2": round(exp["R2"], 4),
        "Cond_MAE": round(cond["MAE_mm"], 4),
        "Cond_RMSE": round(cond["RMSE_mm"], 4),
        "Cond_R2": round(cond["R2"], 4),
        "Time_s": res["train_time_s"],
    }


def main():
    REPORTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    ds = build_chronological_windows(history_len=30, horizon=7, use_engineered_meteo=True)
    n_st = len(ds.station_ids)
    hf = ds.H_train.shape[-1]
    ff = ds.F_train.shape[-1]

    rows = []

    # 1. Random Forest
    print("Training Random Forest (Classifier + Conditional Regressor)...", flush=True)
    rf_res = train_tabular_model("random_forest", ds, seed=42)
    rows.append(summarize("Random_Forest", rf_res, "250x2 trees"))
    np.savez_compressed(
        REPORTS / "preds_random_forest.npz",
        val_probs=rf_res["val_probs"],
        val_cond_mm=rf_res["val_cond_mm"],
        test_probs=rf_res["test_probs"],
        test_cond_mm=rf_res["test_cond_mm"],
        threshold=np.array([rf_res["threshold"]], dtype=np.float32),
    )
    joblib.dump(
        {"clf": rf_res["clf"], "reg": rf_res["reg"], "feature_names": rf_res["feature_names"], "threshold": rf_res["threshold"]},
        MODELS / "model_random_forest.joblib",
    )
    print(f"Finished Random Forest: F1={rows[-1]['F1']}, Exp_R2={rows[-1]['Exp_R2']}, Cond_R2={rows[-1]['Cond_R2']}", flush=True)

    # 2. XGBoost
    print("Training XGBoost (Classifier + Conditional Regressor)...", flush=True)
    xgb_res = train_tabular_model("xgboost", ds, seed=42)
    rows.append(summarize("XGBoost", xgb_res, "450x2 boost"))
    np.savez_compressed(
        REPORTS / "preds_xgboost.npz",
        val_probs=xgb_res["val_probs"],
        val_cond_mm=xgb_res["val_cond_mm"],
        test_probs=xgb_res["test_probs"],
        test_cond_mm=xgb_res["test_cond_mm"],
        threshold=np.array([xgb_res["threshold"]], dtype=np.float32),
    )
    joblib.dump(
        {"clf": xgb_res["clf"], "reg": xgb_res["reg"], "feature_names": xgb_res["feature_names"], "threshold": xgb_res["threshold"]},
        MODELS / "model_xgboost.joblib",
    )
    print(f"Finished XGBoost: F1={rows[-1]['F1']}, Exp_R2={rows[-1]['Exp_R2']}, Cond_R2={rows[-1]['Cond_R2']}", flush=True)

    # 3. LSTM Baseline
    lstm = LSTMRainfallForecaster(n_st, history_features=hf, future_features=ff, d_model=64, n_layers=2, dropout=0.15)
    lstm_params = count_parameters(lstm)
    print(f"Training LSTM Baseline (params={lstm_params:,})...", flush=True)
    lstm_res = train_pytorch_model(
        lstm, ds, epochs=30, batch_size=128, lr=1e-3, patience=7,
        loss_mode="focal", pos_weight_mode="sqrt", focal_gamma=1.5,
        amount_loss_type="huber", intensity_weighting=True, amount_loss_weight=1.25,
        tune_threshold=True, separate_amount_finetune=False, seed=42,
    )
    rows.append(summarize("LSTM_Seq2Seq", lstm_res, lstm_params))
    np.savez_compressed(
        REPORTS / "preds_lstm.npz",
        val_probs=lstm_res["val_probs"],
        val_cond_mm=lstm_res["val_cond_mm"],
        test_probs=lstm_res["test_probs"],
        test_cond_mm=lstm_res["test_cond_mm"],
        threshold=np.array([lstm_res["threshold"]], dtype=np.float32),
    )
    torch.save(
        {
            "state_dict": lstm_res["state_dict"],
            "station_ids": ds.station_ids,
            "history_features": hf,
            "future_features": ff,
            "threshold": lstm_res["threshold"],
        },
        MODELS / "model_lstm.pt",
    )
    print(f"Finished LSTM: F1={rows[-1]['F1']}, Exp_R2={rows[-1]['Exp_R2']}, Cond_R2={rows[-1]['Cond_R2']}", flush=True)

    df_base = pd.DataFrame(rows)
    df_base.to_csv(REPORTS / "step4_traditional_baselines.csv", index=False)

    # Combined Table with Step 3 Transformers
    df_trans = pd.read_csv(REPORTS / "step3_transformer_architectures.csv")
    common_cols = [c for c in df_base.columns if c in df_trans.columns]
    combined = pd.concat([df_trans[common_cols], df_base[common_cols]], ignore_index=True)
    combined.to_csv(REPORTS / "all_models_30d_comparison.csv", index=False)
    print("\n=== STEP 4 COMBINED COMPARISON (TRANSFORMERS vs ML/DL BASELINES) ===")
    print(combined.to_string(index=False))


if __name__ == "__main__":
    main()
