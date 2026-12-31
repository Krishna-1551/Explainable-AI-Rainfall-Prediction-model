"""Step 6: Explainable AI (IG, SHAP, LIME, Transformer Attention) & Spatial Modelling (IDW, Kriging, Correlation)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from src.data_pipeline import SEASON_MAP, build_chronological_windows
from src.explainability import (
    compute_lime_local_explanation,
    compute_shap_xgb_analysis,
    compute_transformer_attention_profiles,
    compute_transformer_ig_global,
    compute_transformer_kernel_shap,
)
from src.models_architectures import ImprovedRainfallTransformer
from src.models_tabular import build_tabular_features
from src.spatial_analysis import compute_spatial_correlation_and_distribution

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"


def main():
    REPORTS.mkdir(exist_ok=True)

    # Load test dataset & checkpoints
    ds = build_chronological_windows(history_len=30, horizon=7, use_engineered_meteo=True)
    id_to_name = {v: ds.station_names[k] for k, v in ds.station_ids.items()}

    # 1. Load Improved Transformer for IG, KernelSHAP, and Attention Visualization
    ck = torch.load(MODELS / "model_improved_enc_dec.pt", map_location="cpu", weights_only=True)
    trans_model = ImprovedRainfallTransformer(
        n_stations=len(ds.station_ids),
        history_features=ck["history_features"],
        future_features=ck["future_features"],
        history_len=ck["history_len"],
        horizon=ck["horizon"],
        d_model=64,
        n_heads=4,
        n_layers=2,
        dropout=0.15,
    )
    trans_model.load_state_dict(ck["state_dict"])
    trans_model.eval()

    print("1/5 Computing global Integrated Gradients for Improved Transformer...", flush=True)
    ig_df = compute_transformer_ig_global(
        trans_model, ds.H_test, ds.F_test, ds.ID_test,
        ds.hist_feature_names, ds.future_feature_names, max_samples=150,
    )
    ig_df.to_csv(REPORTS / "xai_integrated_gradients_global.csv", index=False)

    print("2/5 Extracting Transformer Cross-Attention profiles by season and station...", flush=True)
    attn_profiles = compute_transformer_attention_profiles(
        trans_model, ds.H_test, ds.F_test, ds.ID_test, ds.D_test, id_to_name
    )
    (REPORTS / "xai_transformer_attention.json").write_text(json.dumps(attn_profiles, indent=2), encoding="utf-8")

    # Pick a high-rain monsoon sample in 2024 Test for local KernelSHAP & LIME comparison
    flat_rain = ds.YMM_test[:, 0]
    rain_idx = int(np.argmax(flat_rain))
    print(f"3/5 Computing KernelSHAP on peak rainy test sample (idx={rain_idx}, rain={flat_rain[rain_idx]:.1f} mm)...", flush=True)
    kshap_df = compute_transformer_kernel_shap(
        trans_model,
        ds.H_train[:120], ds.F_train[:120], ds.ID_train[:120],
        ds.H_test[rain_idx : rain_idx + 1], ds.F_test[rain_idx : rain_idx + 1], ds.ID_test[rain_idx : rain_idx + 1],
        ds.future_feature_names, ds.hist_feature_names, nsamples=80,
    )
    kshap_df.to_csv(REPORTS / "xai_transformer_kernel_shap_sample.csv", index=False)

    # 4. TreeSHAP (Global + Station-wise + Season-wise) + LIME on XGBoost
    print("4/5 Computing TreeSHAP (global, station-wise, season-wise) & LIME on XGBoost...", flush=True)
    xgb_bundle = joblib.load(MODELS / "model_xgboost.joblib")
    X_tr, feat_names = build_tabular_features(ds.H_train, ds.F_train, ds.ID_train, ds.hist_feature_names, ds.future_feature_names)
    X_te, _ = build_tabular_features(ds.H_test, ds.F_test, ds.ID_test, ds.hist_feature_names, ds.future_feature_names)

    meta_rows = []
    for i in range(len(ds.D_test)):
        base_d = pd.Timestamp(ds.D_test[i])
        sname = id_to_name[int(ds.ID_test[i])]
        for h in range(7):
            d = base_d + pd.Timedelta(days=h)
            meta_rows.append({"station": sname, "season": SEASON_MAP[d.month], "date": d, "y_mm": float(ds.YMM_test[i, h])})
    meta_df = pd.DataFrame(meta_rows)

    shap_out = compute_shap_xgb_analysis(
        xgb_bundle["clf"], xgb_bundle["reg"], X_te, feat_names, meta_df, max_samples=1500, seed=42
    )
    shap_out["global_shap"].to_csv(REPORTS / "xai_shap_global.csv", index=False)
    shap_out["by_season_shap"].to_csv(REPORTS / "xai_shap_by_season.csv", index=False)
    shap_out["by_station_shap"].to_csv(REPORTS / "xai_shap_by_station.csv", index=False)

    lime_df = compute_lime_local_explanation(
        X_tr, X_te[rain_idx * 7], feat_names, xgb_bundle["clf"].predict_proba, num_features=12, seed=42
    )
    lime_df.to_csv(REPORTS / "xai_lime_peak_sample.csv", index=False)

    # 5. Spatial Rainfall Modelling: IDW vs Ordinary Kriging + Correlation + Distribution
    print("5/5 Running Spatial Rainfall Modelling (IDW, Ordinary Kriging, LOSO-CV, Correlation)...", flush=True)
    spatial = compute_spatial_correlation_and_distribution()
    spatial["station_distribution"].to_csv(REPORTS / "spatial_station_distribution.csv", index=False)
    spatial["correlation_matrix"].to_csv(REPORTS / "spatial_correlation_matrix.csv")
    spatial["distance_correlation_pairs"].to_csv(REPORTS / "spatial_distance_correlation.csv", index=False)
    (REPORTS / "spatial_loso_cv.json").write_text(json.dumps(spatial["loso_cv"], indent=2), encoding="utf-8")

    print("\n=== XAI TOP-8 INTEGRATED GRADIENTS (TRANSFORMER) ===")
    print(ig_df.head(8).to_string(index=False))
    print("\n=== XAI TOP-8 SHAP FEATURES (XGBOOST) ===")
    print(shap_out["global_shap"].head(8).to_string(index=False))
    print("\n=== XAI LIME LOCAL EXPLANATION (PEAK RAINY EVENT) ===")
    print(lime_df.head(8).to_string(index=False))
    print("\n=== SPATIAL INTERPOLATION LOSO CROSS-VALIDATION (IDW vs KRIGING) ===")
    print(json.dumps(spatial["loso_cv"]["methods"], indent=2))
    print("Pooled variogram:", spatial["loso_cv"]["pooled_variogram"])


if __name__ == "__main__":
    main()
