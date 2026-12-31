"""Step 3: Compare Improved Encoder-Decoder Transformer vs TFT, PatchTST, and iTransformer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data_pipeline import build_chronological_windows
from src.models_architectures import (
    ITransformerForecaster,
    ImprovedRainfallTransformer,
    PatchTSTForecaster,
    TemporalFusionTransformer,
    count_parameters,
)
from src.trainer_core import train_pytorch_model

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"


def summarize(name: str, res: dict, params: int) -> dict:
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
        "Epochs": res["epochs_ran"],
        "Time_s": res["train_time_s"],
    }


def save_artifacts(slug: str, res: dict, ds, meta: dict):
    np.savez_compressed(
        REPORTS / f"preds_{slug}.npz",
        val_probs=res["val_probs"],
        val_cond_mm=res["val_cond_mm"],
        test_probs=res["test_probs"],
        test_cond_mm=res["test_cond_mm"],
        threshold=np.array([res["threshold"]], dtype=np.float32),
    )
    ck = {
        "state_dict": res["state_dict"],
        "station_ids": ds.station_ids,
        "station_names": ds.station_names,
        "history_len": ds.H_train.shape[1],
        "horizon": ds.F_train.shape[1],
        "history_features": ds.H_train.shape[2],
        "future_features": ds.F_train.shape[2],
        "hist_feature_names": ds.hist_feature_names,
        "future_feature_names": ds.future_feature_names,
        "history_scaler_mean": ds.history_scaler.mean_.tolist(),
        "history_scaler_scale": ds.history_scaler.scale_.tolist(),
        "future_scaler_mean": ds.future_scaler.mean_.tolist(),
        "future_scaler_scale": ds.future_scaler.scale_.tolist(),
        "threshold": res["threshold"],
        "val_metrics": res["val_metrics"],
        "test_metrics": res["test_metrics"],
        "meta": meta,
    }
    torch.save(ck, MODELS / f"model_{slug}.pt")


def main():
    REPORTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    ds = build_chronological_windows(history_len=30, horizon=7, use_engineered_meteo=True)
    n_st = len(ds.station_ids)
    hf = ds.H_train.shape[-1]
    ff = ds.F_train.shape[-1]
    print(f"Dataset ready: Train={len(ds.H_train)}, Val={len(ds.H_val)}, Test={len(ds.H_test)}, HF={hf}, FF={ff}", flush=True)

    candidates = [
        (
            "improved_enc_dec",
            "Improved_EncDec_Transformer",
            ImprovedRainfallTransformer(
                n_st, history_features=hf, future_features=ff, history_len=30, horizon=7,
                d_model=64, n_heads=4, n_layers=2, dropout=0.15,
            ),
            True,
        ),
        (
            "tft",
            "Temporal_Fusion_Transformer (TFT)",
            TemporalFusionTransformer(
                n_st, history_features=hf, future_features=ff, history_len=30, horizon=7,
                d_model=64, n_heads=4, dropout=0.15,
            ),
            False,
        ),
        (
            "patchtst",
            "PatchTST",
            PatchTSTForecaster(
                n_st, history_features=hf, future_features=ff, history_len=30, horizon=7,
                patch_len=6, stride=3, d_model=64, n_heads=4, n_layers=2, dropout=0.15,
            ),
            False,
        ),
        (
            "itransformer",
            "iTransformer",
            ITransformerForecaster(
                n_st, history_features=hf, future_features=ff, history_len=30, horizon=7,
                d_model=64, n_heads=4, n_layers=2, dropout=0.15,
            ),
            False,
        ),
    ]

    rows = []
    for slug, label, model, two_stage in candidates:
        params = count_parameters(model)
        print(f"Training {label} (params={params:,})...", flush=True)
        res = train_pytorch_model(
            model, ds, epochs=30, batch_size=128, lr=1e-3, patience=7,
            loss_mode="focal", pos_weight_mode="sqrt", focal_gamma=1.5,
            amount_loss_type="huber", intensity_weighting=True, amount_loss_weight=1.25,
            tune_threshold=True, separate_amount_finetune=two_stage, seed=42,
        )
        row = summarize(label, res, params)
        rows.append(row)
        save_artifacts(slug, res, ds, {"model_type": slug, "label": label})
        print(f"Finished {label}: F1={row['F1']}, PR_AUC={row['PR_AUC']}, Exp_R2={row['Exp_R2']}, Cond_R2={row['Cond_R2']}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(REPORTS / "step3_transformer_architectures.csv", index=False)
    print("\n=== STEP 3 TRANSFORMER ARCHITECTURES COMPARISON ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
