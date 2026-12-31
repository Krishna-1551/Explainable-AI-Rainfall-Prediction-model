"""Step 2: Incremental one-by-one improvements of the existing V3 Transformer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_pipeline import build_chronological_windows
from src.model import LiveWeatherRainfallTransformer
from src.models_architectures import ImprovedRainfallTransformer, count_parameters
from src.trainer_core import train_pytorch_model

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"


def summarize_row(name: str, res: dict, n_train: int, n_val: int, n_test: int, params: int) -> dict:
    tm = res["test_metrics"]
    occ = tm["occurrence"]
    exp = tm["expected_rainfall"]
    cond = tm["rainy_day_conditional_amount"]
    return {
        "Experiment": name,
        "Train_Win": n_train,
        "Val_Win": n_val,
        "Test_Win": n_test,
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
    rows = []

    # 0. Baseline reproduced
    orig = json.loads((REPORTS / "v3_metrics_baseline_orig.json").read_text(encoding="utf-8"))
    rows.append(
        {
            "Experiment": "0_Baseline_Reproduced (Nov-Dec24 val, data-drop bug)",
            "Train_Win": 1323,
            "Val_Win": 329,
            "Test_Win": 329,
            "Params": 44586,
            "Thr": 0.50,
            "Precision": round(orig["occurrence"]["precision"], 4),
            "Recall": round(orig["occurrence"]["recall"], 4),
            "F1": round(orig["occurrence"]["F1"], 4),
            "PR_AUC": round(orig["occurrence"]["PR_AUC"], 4),
            "Brier": round(orig["occurrence"]["Brier"], 4),
            "Exp_MAE": round(orig["expected_rainfall"]["MAE_mm"], 4),
            "Exp_RMSE": round(orig["expected_rainfall"]["RMSE_mm"], 4),
            "Exp_R2": round(orig["expected_rainfall"]["R2"], 4),
            "Cond_MAE": round(orig["rainy_day_conditional_amount"]["MAE_mm"], 4),
            "Cond_RMSE": round(orig["rainy_day_conditional_amount"]["RMSE_mm"], 4),
            "Cond_R2": round(orig["rainy_day_conditional_amount"]["R2"], 4),
            "Time_s": 9.3,
        }
    )

    # Dataset without engineered features (clean 2022-2024 chronological split)
    ds_core = build_chronological_windows(history_len=30, horizon=7, use_engineered_meteo=False)
    n_st = len(ds_core.station_ids)
    hf_c = ds_core.H_train.shape[-1]
    ff_c = ds_core.F_train.shape[-1]
    print(
        f"Clean Core Dataset -> Train={len(ds_core.H_train)} (rain={ds_core.YO_train.mean():.3f}), "
        f"Val={len(ds_core.H_val)} (rain={ds_core.YO_val.mean():.3f}), "
        f"Test={len(ds_core.H_test)} (rain={ds_core.YO_test.mean():.3f})"
    )

    # 1.1 Fix silent data drop + proper chronological 2024 Test split, unmodified model & 10 epochs
    m1 = LiveWeatherRainfallTransformer(n_st, history_features=hf_c, future_features=ff_c, history_len=30, horizon=7)
    r1 = train_pytorch_model(
        m1, ds_core, epochs=10, lr=7e-4, patience=3,
        loss_mode="bce_weighted", pos_weight_mode="balanced",
        tune_threshold=False,
    )
    rows.append(summarize_row("1.1_Fix_DataDrop_ChronoSplit (Orig Arch, 10ep, thr=0.5)", r1, len(ds_core.H_train), len(ds_core.H_val), len(ds_core.H_test), count_parameters(m1)))
    print("Done 1.1:", rows[-1])

    # 1.2a Class Imbalance + Threshold Tuning (BCE balanced + Val threshold sweep, 25 epochs)
    m2a = LiveWeatherRainfallTransformer(n_st, history_features=hf_c, future_features=ff_c, history_len=30, horizon=7)
    r2a = train_pytorch_model(
        m2a, ds_core, epochs=25, lr=7e-4, patience=6,
        loss_mode="bce_weighted", pos_weight_mode="balanced",
        tune_threshold=True,
    )
    rows.append(summarize_row("1.2a_BCE_Balanced + ThrTuning (25ep)", r2a, len(ds_core.H_train), len(ds_core.H_val), len(ds_core.H_test), count_parameters(m2a)))
    print("Done 1.2a:", rows[-1])

    # 1.2b Focal Loss (gamma=1.5, sqrt pos_weight) + Threshold Tuning
    m2b = LiveWeatherRainfallTransformer(n_st, history_features=hf_c, future_features=ff_c, history_len=30, horizon=7)
    r2b = train_pytorch_model(
        m2b, ds_core, epochs=25, lr=7e-4, patience=6,
        loss_mode="focal", pos_weight_mode="sqrt", focal_gamma=1.5,
        tune_threshold=True,
    )
    rows.append(summarize_row("1.2b_FocalLoss_SqrtPW + ThrTuning (25ep)", r2b, len(ds_core.H_train), len(ds_core.H_val), len(ds_core.H_test), count_parameters(m2b)))
    print("Done 1.2b:", rows[-1])

    # 1.3 Hyperparameter Tuning + Thermodynamic Features
    ds_eng = build_chronological_windows(history_len=30, horizon=7, use_engineered_meteo=True)
    hf_e = ds_eng.H_train.shape[-1]
    ff_e = ds_eng.F_train.shape[-1]

    best_hp_row = None
    best_hp_score = -999.0
    for d_model, n_layers, lr in [(64, 2, 1e-3), (96, 3, 8e-4)]:
        m3 = LiveWeatherRainfallTransformer(
            n_st, history_features=hf_e, future_features=ff_e, history_len=30, horizon=7,
            d_model=d_model, n_heads=4, n_layers=n_layers, dropout=0.15,
        )
        r3 = train_pytorch_model(
            m3, ds_eng, epochs=35, lr=lr, patience=7,
            loss_mode="focal", pos_weight_mode="sqrt", focal_gamma=1.5,
            tune_threshold=True,
        )
        tag = f"1.3_HP_Thermo (d={d_model},L={n_layers},lr={lr})"
        row = summarize_row(tag, r3, len(ds_eng.H_train), len(ds_eng.H_val), len(ds_eng.H_test), count_parameters(m3))
        rows.append(row)
        print(f"Done {tag}:", row)
        val_score = r3["val_metrics"]["occurrence"]["F1"] + 0.5 * (r3["val_metrics"]["rainy_day_conditional_amount"]["R2"] or 0.0)
        if val_score > best_hp_score:
            best_hp_score = val_score
            best_hp_row = (d_model, n_layers, lr)

    # 1.4 Decoupled Heads + Intensity-Weighted Huber + Stage-2 Separate Amount Finetuning
    d_best, l_best, lr_best = best_hp_row
    m4 = ImprovedRainfallTransformer(
        n_st, history_features=hf_e, future_features=ff_e, history_len=30, horizon=7,
        d_model=d_best, n_heads=4, n_layers=l_best, dropout=0.15,
    )
    r4 = train_pytorch_model(
        m4, ds_eng, epochs=35, lr=lr_best, patience=8,
        loss_mode="focal", pos_weight_mode="sqrt", focal_gamma=1.5,
        amount_loss_type="huber", intensity_weighting=True, amount_loss_weight=1.25,
        tune_threshold=True, separate_amount_finetune=True,
    )
    rows.append(summarize_row(f"1.4_Decoupled_TwoStage_Thermo (d={d_best},L={l_best})", r4, len(ds_eng.H_train), len(ds_eng.H_val), len(ds_eng.H_test), count_parameters(m4)))
    print("Done 1.4:", rows[-1])

    df_res = pd.DataFrame(rows)
    df_res.to_csv(REPORTS / "step2_transformer_improvements.csv", index=False)
    print("\n=== STEP 2 COMPARATIVE TABLE ===")
    print(df_res.to_string(index=False))

    # Save threshold sweep of best model for documentation
    (REPORTS / "step2_threshold_sweep.json").write_text(json.dumps(r4["threshold_sweep"], indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
