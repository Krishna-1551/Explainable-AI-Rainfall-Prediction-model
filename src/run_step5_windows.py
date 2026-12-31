"""Step 5: Lookback window ablation (7..365 days) & Multi-Scale Temporal Learning."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data_pipeline import build_chronological_windows
from src.models_architectures import (
    ITransformerForecaster,
    ImprovedRainfallTransformer,
    count_parameters,
)
from src.trainer_core import train_pytorch_model

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"


def summarize(label: str, lookback: int, res: dict, ds, params: int) -> dict:
    tm = res["test_metrics"]
    occ = tm["occurrence"]
    exp = tm["expected_rainfall"]
    cond = tm["rainy_day_conditional_amount"]
    return {
        "Experiment": label,
        "Lookback_d": lookback,
        "Train_Win": len(ds.H_train),
        "Val_Win": len(ds.H_val),
        "Test_Win": len(ds.H_test),
        "Params": params,
        "Thr": res["threshold"],
        "Precision": round(occ["precision"], 4),
        "Recall": round(occ["recall"], 4),
        "F1": round(occ["F1"], 4),
        "PR_AUC": round(occ["PR_AUC"], 4) if occ["PR_AUC"] is not None else None,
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

    lookbacks = [7, 15, 30, 60, 90, 180, 365]
    rows = []

    # Part A: Controlled sample-matched lookback sweep (Train starts 2023-02-01 for all L)
    for L in lookbacks:
        ds = build_chronological_windows(
            history_len=L,
            horizon=7,
            min_window_date="2023-02-01",
            use_engineered_meteo=True,
            include_multiscale=False,
        )
        n_st = len(ds.station_ids)
        hf = ds.H_train.shape[-1]
        ff = ds.F_train.shape[-1]
        model = ITransformerForecaster(
            n_st, history_features=hf, future_features=ff, history_len=L, horizon=7,
            d_model=64, n_heads=4, n_layers=2, dropout=0.15,
        )
        print(f"[Controlled] Training iTransformer lookback={L}d (train={len(ds.H_train)}, val={len(ds.H_val)}, test={len(ds.H_test)})...", flush=True)
        res = train_pytorch_model(
            model, ds, epochs=30, batch_size=128, lr=1e-3, patience=7,
            loss_mode="focal", pos_weight_mode="sqrt", focal_gamma=1.5,
            amount_loss_type="huber", intensity_weighting=True, amount_loss_weight=1.25,
            tune_threshold=True, separate_amount_finetune=False, seed=42,
        )
        row = summarize(f"iTransformer_L{L}d_Controlled", L, res, ds, count_parameters(model))
        rows.append(row)
        print(f"  -> L={L}d: F1={row['F1']}, PR_AUC={row['PR_AUC']}, Exp_R2={row['Exp_R2']}, Cond_R2={row['Cond_R2']}", flush=True)

    # Part B1: Multi-Scale Temporal Learning on exact same 2023-02-01+ controlled split
    ds_ms_ctrl = build_chronological_windows(
        history_len=30,
        horizon=7,
        min_window_date="2023-02-01",
        use_engineered_meteo=True,
        include_multiscale=True,
    )
    m_ms_ctrl = ImprovedRainfallTransformer(
        len(ds_ms_ctrl.station_ids),
        history_features=ds_ms_ctrl.H_train.shape[-1],
        future_features=ds_ms_ctrl.F_train.shape[-1],
        history_len=30,
        horizon=7,
        d_model=64,
        n_heads=4,
        n_layers=2,
        dropout=0.15,
        multiscale_features=ds_ms_ctrl.MS_train.shape[-1],
    )
    print(f"[Controlled] Training MultiScale_Transformer (30d + 7/15/30/90/180/365d + 1991-2021 clim)...", flush=True)
    res_ms_ctrl = train_pytorch_model(
        m_ms_ctrl, ds_ms_ctrl, epochs=30, batch_size=128, lr=1e-3, patience=7,
        loss_mode="focal", pos_weight_mode="sqrt", focal_gamma=1.5,
        amount_loss_type="huber", intensity_weighting=True, amount_loss_weight=1.25,
        tune_threshold=True, separate_amount_finetune=True, seed=42, use_multiscale=True,
    )
    rows.append(summarize("MultiScale_Transformer_Controlled", 365, res_ms_ctrl, ds_ms_ctrl, count_parameters(m_ms_ctrl)))
    print(f"  -> MultiScale (Ctrl): F1={rows[-1]['F1']}, PR_AUC={rows[-1]['PR_AUC']}, Exp_R2={rows[-1]['Exp_R2']}, Cond_R2={rows[-1]['Cond_R2']}", flush=True)

    # Part B2: Multi-Scale Temporal Learning on FULL 2022-2023 training data (3,791 windows)
    ds_ms_full = build_chronological_windows(
        history_len=30,
        horizon=7,
        min_window_date=None,
        use_engineered_meteo=True,
        include_multiscale=True,
    )
    m_ms_full = ImprovedRainfallTransformer(
        len(ds_ms_full.station_ids),
        history_features=ds_ms_full.H_train.shape[-1],
        future_features=ds_ms_full.F_train.shape[-1],
        history_len=30,
        horizon=7,
        d_model=64,
        n_heads=4,
        n_layers=2,
        dropout=0.15,
        multiscale_features=ds_ms_full.MS_train.shape[-1],
    )
    print(f"[Full 2022-23] Training MultiScale_Transformer (train={len(ds_ms_full.H_train)})...", flush=True)
    res_ms_full = train_pytorch_model(
        m_ms_full, ds_ms_full, epochs=30, batch_size=128, lr=1e-3, patience=7,
        loss_mode="focal", pos_weight_mode="sqrt", focal_gamma=1.5,
        amount_loss_type="huber", intensity_weighting=True, amount_loss_weight=1.25,
        tune_threshold=True, separate_amount_finetune=True, seed=42, use_multiscale=True,
    )
    rows.append(summarize("MultiScale_Transformer_Full22_23", 365, res_ms_full, ds_ms_full, count_parameters(m_ms_full)))
    print(f"  -> MultiScale (Full): F1={rows[-1]['F1']}, PR_AUC={rows[-1]['PR_AUC']}, Exp_R2={rows[-1]['Exp_R2']}, Cond_R2={rows[-1]['Cond_R2']}", flush=True)

    np.savez_compressed(
        REPORTS / "preds_multiscale_full.npz",
        val_probs=res_ms_full["val_probs"],
        val_cond_mm=res_ms_full["val_cond_mm"],
        test_probs=res_ms_full["test_probs"],
        test_cond_mm=res_ms_full["test_cond_mm"],
        threshold=np.array([res_ms_full["threshold"]], dtype=np.float32),
    )
    torch.save(
        {
            "state_dict": res_ms_full["state_dict"],
            "station_ids": ds_ms_full.station_ids,
            "station_names": ds_ms_full.station_names,
            "history_len": 30,
            "horizon": 7,
            "history_features": ds_ms_full.H_train.shape[-1],
            "future_features": ds_ms_full.F_train.shape[-1],
            "multiscale_features": ds_ms_full.MS_train.shape[-1],
            "hist_feature_names": ds_ms_full.hist_feature_names,
            "future_feature_names": ds_ms_full.future_feature_names,
            "multiscale_feature_names": ds_ms_full.multiscale_feature_names,
            "history_scaler_mean": ds_ms_full.history_scaler.mean_.tolist(),
            "history_scaler_scale": ds_ms_full.history_scaler.scale_.tolist(),
            "future_scaler_mean": ds_ms_full.future_scaler.mean_.tolist(),
            "future_scaler_scale": ds_ms_full.future_scaler.scale_.tolist(),
            "multiscale_scaler_mean": ds_ms_full.multiscale_scaler.mean_.tolist(),
            "multiscale_scaler_scale": ds_ms_full.multiscale_scaler.scale_.tolist(),
            "threshold": res_ms_full["threshold"],
            "val_metrics": res_ms_full["val_metrics"],
            "test_metrics": res_ms_full["test_metrics"],
        },
        MODELS / "model_multiscale_transformer.pt",
    )

    df = pd.DataFrame(rows)
    df.to_csv(REPORTS / "step5_lookback_and_multiscale.csv", index=False)
    print("\n=== STEP 5 LOOKBACK WINDOW & MULTI-SCALE COMPARISON ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
