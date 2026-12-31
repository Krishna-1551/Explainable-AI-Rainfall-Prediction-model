"""V3 training CLI supporting improved and benchmark Transformer/DL architectures."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import torch

from src.data_pipeline import build_chronological_windows
from src.models_architectures import (
    ITransformerForecaster,
    ImprovedRainfallTransformer,
    LSTMRainfallForecaster,
    PatchTSTForecaster,
    TemporalFusionTransformer,
)
from src.trainer_core import train_pytorch_model

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
REPORTS = ROOT / "reports"
LOGS = ROOT / "logs"


def build_model(arch: str, n_stations: int, hf: int, ff: int, history_len: int, horizon: int, ms_dim: int = 0):
    if arch == "improved_enc_dec":
        return ImprovedRainfallTransformer(
            n_stations, history_features=hf, future_features=ff,
            history_len=history_len, horizon=horizon, d_model=64, n_heads=4, n_layers=2, dropout=0.15,
            multiscale_features=ms_dim,
        )
    if arch == "itransformer":
        return ITransformerForecaster(
            n_stations, history_features=hf, future_features=ff,
            history_len=history_len, horizon=horizon, d_model=64, n_heads=4, n_layers=2, dropout=0.15,
        )
    if arch == "tft":
        return TemporalFusionTransformer(
            n_stations, history_features=hf, future_features=ff,
            history_len=history_len, horizon=horizon, d_model=64, n_heads=4, dropout=0.15,
        )
    if arch == "patchtst":
        return PatchTSTForecaster(
            n_stations, history_features=hf, future_features=ff,
            history_len=history_len, horizon=horizon, d_model=64, n_heads=4, n_layers=2, dropout=0.15,
        )
    if arch == "lstm":
        return LSTMRainfallForecaster(n_stations, history_features=hf, future_features=ff, d_model=64, n_layers=2, dropout=0.15)
    raise ValueError(f"Unknown architecture: {arch}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="improved_enc_dec", choices=["improved_enc_dec", "itransformer", "tft", "patchtst", "lstm"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--history-len", type=int, default=30)
    ap.add_argument("--multiscale", action="store_true")
    args = ap.parse_args()

    for d in (MODEL_DIR, REPORTS, LOGS):
        d.mkdir(exist_ok=True)
    logging.basicConfig(filename=LOGS / "v3_training.log", level=logging.INFO, format="%(asctime)s %(message)s")

    ds = build_chronological_windows(
        history_len=args.history_len,
        horizon=7,
        use_engineered_meteo=True,
        include_multiscale=args.multiscale,
    )
    hf = ds.H_train.shape[-1]
    ff = ds.F_train.shape[-1]
    ms_dim = ds.MS_train.shape[-1] if (args.multiscale and ds.MS_train is not None) else 0

    model = build_model(args.arch, len(ds.station_ids), hf, ff, args.history_len, 7, ms_dim=ms_dim)
    res = train_pytorch_model(
        model,
        ds,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=1e-3,
        patience=7,
        loss_mode="focal",
        pos_weight_mode="sqrt",
        focal_gamma=1.5,
        amount_loss_type="huber",
        intensity_weighting=True,
        amount_loss_weight=1.25,
        tune_threshold=True,
        separate_amount_finetune=(args.arch == "improved_enc_dec"),
        use_multiscale=args.multiscale,
    )

    ck = {
        "arch": args.arch,
        "state_dict": res["state_dict"],
        "station_ids": ds.station_ids,
        "station_names": ds.station_names,
        "history_len": args.history_len,
        "horizon": 7,
        "history_features": hf,
        "future_features": ff,
        "hist_feature_names": ds.hist_feature_names,
        "future_feature_names": ds.future_feature_names,
        "history_scaler_mean": ds.history_scaler.mean_.tolist(),
        "history_scaler_scale": ds.history_scaler.scale_.tolist(),
        "future_scaler_mean": ds.future_scaler.mean_.tolist(),
        "future_scaler_scale": ds.future_scaler.scale_.tolist(),
        "threshold": res["threshold"],
        "rain_threshold_mm": 0.1,
        "metrics": res["test_metrics"],
        "val_metrics": res["val_metrics"],
        "train_windows": len(ds.H_train),
        "val_windows": len(ds.H_val),
        "test_windows": len(ds.H_test),
        "validation_start": str(ds.D_test.min().date()),
        "validation_end": str(ds.D_test.max().date()),
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    out_ckpt = MODEL_DIR / "v3_live_weather_transformer.pt"
    torch.save(ck, out_ckpt)
    (REPORTS / "v3_metrics.json").write_text(json.dumps(res["test_metrics"], indent=2), encoding="utf-8")
    logging.info("arch=%s test_F1=%.4f test_cond_R2=%.4f", args.arch, res["test_metrics"]["occurrence"]["F1"], res["test_metrics"]["rainy_day_conditional_amount"]["R2"] or 0.0)
    print(f"Saved {out_ckpt} (arch={args.arch}, threshold={res['threshold']})")
    print(json.dumps(res["test_metrics"], indent=2))


if __name__ == "__main__":
    main()
