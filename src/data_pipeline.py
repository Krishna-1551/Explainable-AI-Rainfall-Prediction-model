"""Data loading, feature engineering, multi-scale context, and chronological windowing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
V3_DATA_PATH = ROOT / "data" / "v3_training_daily.csv"
LONG_RAIN_PATH = ROOT / "data" / "rainfall_daily_long.csv"
STATION_META_PATH = ROOT / "data" / "station_metadata.csv"

CORE_METEO = [
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "dew_point_2m_mean",
    "pressure_msl_mean",
    "wind_speed_10m_mean",
    "cloud_cover_mean",
]
ALL_METEO = CORE_METEO + ["precipitation_probability_max"]

RAIN_THRESHOLD_MM = 0.1
HEAVY_THRESHOLD_MM = 35.6      # IMD "Rather Heavy" & above (>= 35.6 mm)
VERY_HEAVY_THRESHOLD_MM = 64.5 # IMD "Heavy" & above (>= 64.5 mm)

SEASON_MAP = {
    1: "Winter (JF)",
    2: "Winter (JF)",
    3: "Pre-Monsoon (MAM)",
    4: "Pre-Monsoon (MAM)",
    5: "Pre-Monsoon (MAM)",
    6: "Monsoon (JJAS)",
    7: "Monsoon (JJAS)",
    8: "Monsoon (JJAS)",
    9: "Monsoon (JJAS)",
    10: "Post-Monsoon (OND)",
    11: "Post-Monsoon (OND)",
    12: "Post-Monsoon (OND)",
}


def cyclic_calendar(dates: pd.DatetimeIndex | Sequence) -> np.ndarray:
    """Return 4 cyclic calendar features [sin/cos day_of_year, sin/cos month]."""
    d = pd.DatetimeIndex(dates)
    doy = d.day_of_year.to_numpy(dtype=np.float32)
    mon = d.month.to_numpy(dtype=np.float32)
    return np.column_stack(
        [
            np.sin(2.0 * np.pi * doy / 365.25),
            np.cos(2.0 * np.pi * doy / 365.25),
            np.sin(2.0 * np.pi * mon / 12.0),
            np.cos(2.0 * np.pi * mon / 12.0),
        ]
    ).astype(np.float32)


def add_thermodynamic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive physically meaningful atmospheric features from core meteo variables."""
    out = df.copy()
    t = pd.to_numeric(out["temperature_2m_mean"], errors="coerce")
    td = pd.to_numeric(out["dew_point_2m_mean"], errors="coerce")
    rh = pd.to_numeric(out["relative_humidity_2m_mean"], errors="coerce")
    p = pd.to_numeric(out["pressure_msl_mean"], errors="coerce")
    cloud = pd.to_numeric(out["cloud_cover_mean"], errors="coerce")

    out["dew_point_depression"] = (t - td).clip(lower=0.0)
    # Magnus saturation vapor pressure proxy (hPa) & actual vapor pressure
    es = 6.112 * np.exp((17.67 * t) / (t + 243.5))
    ea = 6.112 * np.exp((17.67 * td) / (td + 243.5))
    out["vapor_pressure_deficit"] = (es - ea).clip(lower=0.0)
    out["moisture_cloud_index"] = (rh / 100.0) * (cloud / 100.0)
    out["pressure_anomaly"] = p - 1013.25
    return out


def compute_longterm_climatology(
    long_rain_path: Path = LONG_RAIN_PATH,
    cutoff_date: str = "2021-12-31",
) -> pd.DataFrame:
    """Compute pre-2022 station-day climatology (no leakage into 2022-2024)."""
    rain = pd.read_csv(long_rain_path, parse_dates=["date"], dtype={"station_id": str})
    hist = rain[rain["date"] <= pd.Timestamp(cutoff_date)].copy()
    hist["rainfall_mm"] = pd.to_numeric(hist["rainfall_mm"], errors="coerce")
    hist = hist.dropna(subset=["rainfall_mm"])
    hist["month"] = hist["date"].dt.month
    hist["is_rain"] = (hist["rainfall_mm"] >= RAIN_THRESHOLD_MM).astype(float)

    clim = (
        hist.groupby(["station_id", "month"], as_index=False)
        .agg(
            clim_rain_prob=("is_rain", "mean"),
            clim_rain_mean_mm=("rainfall_mm", "mean"),
        )
    )
    return clim


def load_station_frames(
    data_path: Path = V3_DATA_PATH,
    use_engineered_meteo: bool = False,
    include_climatology: bool = False,
) -> dict[str, pd.DataFrame]:
    """Load daily training CSV into per-station continuous daily DataFrames."""
    df = pd.read_csv(data_path, parse_dates=["date"], dtype={"station_id": str})
    if use_engineered_meteo:
        df = add_thermodynamic_features(df)
    if include_climatology and LONG_RAIN_PATH.exists():
        clim = compute_longterm_climatology()
        df["month"] = df["date"].dt.month
        df = df.merge(clim, on=["station_id", "month"], how="left")
        # Fallback for stations starting >=2022 (e.g. BERASIA) using regional month mean
        reg_clim = clim.groupby("month", as_index=False)[["clim_rain_prob", "clim_rain_mean_mm"]].mean()
        df = df.merge(reg_clim, on="month", how="left", suffixes=("", "_reg"))
        df["clim_rain_prob"] = df["clim_rain_prob"].fillna(df["clim_rain_prob_reg"]).fillna(0.2)
        df["clim_rain_mean_mm"] = df["clim_rain_mean_mm"].fillna(df["clim_rain_mean_mm_reg"]).fillna(4.0)
        df = df.drop(columns=["month", "clim_rain_prob_reg", "clim_rain_mean_mm_reg"])

    frames: dict[str, pd.DataFrame] = {}
    for sid, g in df.groupby("station_id"):
        g = g.sort_values("date").drop_duplicates("date").set_index("date")
        idx = pd.date_range(g.index.min(), g.index.max(), freq="D")
        g = g.reindex(idx)
        g.index.name = "date"
        if "station_name" in g.columns:
            g["station_name"] = g["station_name"].ffill().bfill()
        frames[str(sid)] = g
    return frames


@dataclass
class WindowDataset:
    H_train: np.ndarray
    F_train: np.ndarray
    YO_train: np.ndarray
    YA_train: np.ndarray
    YMM_train: np.ndarray
    ID_train: np.ndarray
    D_train: pd.DatetimeIndex
    MS_train: np.ndarray | None

    H_val: np.ndarray
    F_val: np.ndarray
    YO_val: np.ndarray
    YA_val: np.ndarray
    YMM_val: np.ndarray
    ID_val: np.ndarray
    D_val: pd.DatetimeIndex
    MS_val: np.ndarray | None

    H_test: np.ndarray
    F_test: np.ndarray
    YO_test: np.ndarray
    YA_test: np.ndarray
    YMM_test: np.ndarray
    ID_test: np.ndarray
    D_test: pd.DatetimeIndex
    MS_test: np.ndarray | None

    station_ids: dict[str, int]
    station_names: dict[str, str]
    hist_feature_names: list[str]
    future_feature_names: list[str]
    multiscale_feature_names: list[str]
    history_scaler: StandardScaler
    future_scaler: StandardScaler
    multiscale_scaler: StandardScaler | None


def _compute_multiscale_vector(
    rain_hist: np.ndarray,
    met_hist: np.ndarray,
    clim_prob: float,
    clim_mm: float,
    t: int,
) -> np.ndarray:
    """Summarize multi-scale history (7d, 15d, 30d, 90d, 180d, 365d) up to day t-1."""
    scales = [7, 15, 30, 90, 180, 365]
    feats = []
    # Rain history stats across scales (mean log1p rain, wet-day fraction, max log1p rain)
    for w in scales:
        start = max(0, t - w)
        seg = rain_hist[start:t]
        valid = seg[np.isfinite(seg)]
        if len(valid) == 0:
            feats.extend([0.0, 0.0, 0.0])
        else:
            logv = np.log1p(np.clip(valid, 0.0, None))
            feats.extend(
                [
                    float(logv.mean()),
                    float((valid >= RAIN_THRESHOLD_MM).mean()),
                    float(logv.max()),
                ]
            )
    # Meteorological regime anomalies (7d vs 30d vs 90d for humidity, pressure, cloud, temp)
    # Core meteo indices: 0=temp, 1=rh, 2=td, 3=pressure, 4=wind, 5=cloud
    for idx in (0, 1, 3, 5):
        m7 = np.nanmean(met_hist[max(0, t - 7):t, idx])
        m30 = np.nanmean(met_hist[max(0, t - 30):t, idx])
        m90 = np.nanmean(met_hist[max(0, t - 90):t, idx])
        m7 = 0.0 if not np.isfinite(m7) else float(m7)
        m30 = m7 if not np.isfinite(m30) else float(m30)
        m90 = m30 if not np.isfinite(m90) else float(m90)
        feats.extend([m7 - m30, m30 - m90])

    # Pre-2022 station monthly climatology (long-term annual prior)
    feats.extend([float(clim_prob), float(np.log1p(max(0.0, clim_mm)))])
    return np.asarray(feats, dtype=np.float32)


def get_multiscale_feature_names() -> list[str]:
    names = []
    for w in [7, 15, 30, 90, 180, 365]:
        names.extend([f"ms_rain_logmean_{w}d", f"ms_wet_frac_{w}d", f"ms_rain_logmax_{w}d"])
    for label in ["temp", "rh", "pressure", "cloud"]:
        names.extend([f"ms_{label}_anom_7v30", f"ms_{label}_anom_30v90"])
    names.extend(["clim_rain_prob", "clim_rain_logmean"])
    return names


def build_chronological_windows(
    history_len: int = 30,
    horizon: int = 7,
    train_end: str = "2023-07-31",
    val_end: str = "2023-12-31",
    min_window_date: str | None = None,
    use_engineered_meteo: bool = False,
    include_multiscale: bool = False,
    drop_sparse_precip_prob: bool = True,
) -> WindowDataset:
    """
    Build strictly chronological Train / Val / Test windows with training-only imputation & scaling.
    Test set defaults to full year 2024 (2024-01-01 .. 2024-12-31).
    """
    frames = load_station_frames(
        use_engineered_meteo=use_engineered_meteo,
        include_climatology=include_multiscale,
    )
    meteo_cols = list(CORE_METEO if drop_sparse_precip_prob else ALL_METEO)
    if use_engineered_meteo:
        meteo_cols += [
            "dew_point_depression",
            "vapor_pressure_deficit",
            "moisture_cloud_index",
            "pressure_anomaly",
        ]

    station_ids = {sid: i for i, sid in enumerate(sorted(frames))}
    station_names = {
        sid: str(frames[sid]["station_name"].dropna().iloc[0])
        for sid in sorted(frames)
    }

    raw_hist, raw_future, raw_ms = [], [], []
    y_occ, y_amt, y_mm, ids, dates = [], [], [], [], []
    min_dt = pd.Timestamp(min_window_date) if min_window_date else None

    for sid in sorted(frames):
        g = frames[sid]
        rain_obs = pd.to_numeric(g["rainfall_mm"], errors="coerce").to_numpy(float)
        precip_proxy = pd.to_numeric(g["precipitation_sum"], errors="coerce").to_numpy(float)
        met = g[meteo_cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        dateidx = g.index

        if include_multiscale:
            c_prob = pd.to_numeric(g["clim_rain_prob"], errors="coerce").to_numpy(float)
            c_mm = pd.to_numeric(g["clim_rain_mean_mm"], errors="coerce").to_numpy(float)

        for t in range(history_len, len(g) - horizon + 1):
            w_date = dateidx[t]
            if min_dt is not None and w_date < min_dt:
                continue
            target = rain_obs[t : t + horizon]
            if not np.isfinite(target).all():
                continue

            h_rain = precip_proxy[t - history_len : t]
            h_met = met[t - history_len : t]
            f_met = met[t : t + horizon]

            if np.isfinite(h_met).mean() < 0.90 or np.isfinite(f_met).mean() < 0.90:
                continue
            if np.isfinite(h_rain).sum() < max(1, history_len // 2):
                continue

            h_obs = np.isfinite(h_rain)
            h_safe = np.where(h_obs, np.log1p(np.clip(h_rain, 0.0, None)), 0.0)
            h = np.column_stack([h_safe, h_obs.astype(float), h_met, cyclic_calendar(dateidx[t - history_len : t])])
            f = np.column_stack([f_met, cyclic_calendar(dateidx[t : t + horizon])])

            raw_hist.append(h)
            raw_future.append(f)
            if include_multiscale:
                ms_vec = _compute_multiscale_vector(
                    precip_proxy,
                    met,
                    float(c_prob[t]) if np.isfinite(c_prob[t]) else 0.2,
                    float(c_mm[t]) if np.isfinite(c_mm[t]) else 4.0,
                    t,
                )
                raw_ms.append(ms_vec)

            y_occ.append((target >= RAIN_THRESHOLD_MM).astype(np.float32))
            y_amt.append(np.log1p(np.clip(target, 0.0, None)).astype(np.float32))
            y_mm.append(np.clip(target, 0.0, None).astype(np.float32))
            ids.append(station_ids[sid])
            dates.append(w_date)

    if not raw_hist:
        raise RuntimeError("No complete windows constructed; inspect date ranges or missingness.")

    H = np.stack(raw_hist).astype(np.float32)
    F = np.stack(raw_future).astype(np.float32)
    YO = np.stack(y_occ).astype(np.float32)
    YA = np.stack(y_amt).astype(np.float32)
    YMM = np.stack(y_mm).astype(np.float32)
    ID = np.asarray(ids, dtype=np.int64)
    D = pd.DatetimeIndex(dates)
    MS = np.stack(raw_ms).astype(np.float32) if include_multiscale else None

    tr_cut = pd.Timestamp(train_end)
    va_cut = pd.Timestamp(val_end)
    tr_mask = D <= tr_cut
    va_mask = (D > tr_cut) & (D <= va_cut)
    te_mask = D > va_cut

    if tr_mask.sum() < 50 or va_mask.sum() < 20 or te_mask.sum() < 20:
        raise RuntimeError(
            f"Insufficient windows after split: train={tr_mask.sum()}, val={va_mask.sum()}, test={te_mask.sum()}"
        )

    n_met = len(meteo_cols)
    h_medians = np.nanmedian(H[tr_mask].reshape(-1, H.shape[-1])[:, 2 : 2 + n_met], axis=0)
    f_medians = np.nanmedian(F[tr_mask].reshape(-1, F.shape[-1])[:, :n_met], axis=0)
    h_medians = np.where(np.isfinite(h_medians), h_medians, 0.0)
    f_medians = np.where(np.isfinite(f_medians), f_medians, 0.0)
    for j in range(n_met):
        H[:, :, 2 + j] = np.where(np.isfinite(H[:, :, 2 + j]), H[:, :, 2 + j], h_medians[j])
        F[:, :, j] = np.where(np.isfinite(F[:, :, j]), F[:, :, j], f_medians[j])

    hs = StandardScaler().fit(H[tr_mask].reshape(-1, H.shape[-1]))
    fs = StandardScaler().fit(F[tr_mask].reshape(-1, F.shape[-1]))
    Hs = hs.transform(H.reshape(-1, H.shape[-1])).reshape(H.shape).astype(np.float32)
    Fs = fs.transform(F.reshape(-1, F.shape[-1])).reshape(F.shape).astype(np.float32)

    ms_scaler = None
    MS_tr = MS_va = MS_te = None
    if MS is not None:
        ms_medians = np.nanmedian(MS[tr_mask], axis=0)
        ms_medians = np.where(np.isfinite(ms_medians), ms_medians, 0.0)
        for j in range(MS.shape[1]):
            MS[:, j] = np.where(np.isfinite(MS[:, j]), MS[:, j], ms_medians[j])
        ms_scaler = StandardScaler().fit(MS[tr_mask])
        MSs = ms_scaler.transform(MS).astype(np.float32)
        MS_tr, MS_va, MS_te = MSs[tr_mask], MSs[va_mask], MSs[te_mask]

    cal_names = ["doy_sin", "doy_cos", "month_sin", "month_cos"]
    hist_names = ["precip_proxy_log", "precip_avail"] + meteo_cols + cal_names
    fut_names = meteo_cols + cal_names
    ms_names = get_multiscale_feature_names() if include_multiscale else []

    return WindowDataset(
        H_train=Hs[tr_mask],
        F_train=Fs[tr_mask],
        YO_train=YO[tr_mask],
        YA_train=YA[tr_mask],
        YMM_train=YMM[tr_mask],
        ID_train=ID[tr_mask],
        D_train=D[tr_mask],
        MS_train=MS_tr,
        H_val=Hs[va_mask],
        F_val=Fs[va_mask],
        YO_val=YO[va_mask],
        YA_val=YA[va_mask],
        YMM_val=YMM[va_mask],
        ID_val=ID[va_mask],
        D_val=D[va_mask],
        MS_val=MS_va,
        H_test=Hs[te_mask],
        F_test=Fs[te_mask],
        YO_test=YO[te_mask],
        YA_test=YA[te_mask],
        YMM_test=YMM[te_mask],
        ID_test=ID[te_mask],
        D_test=D[te_mask],
        MS_test=MS_te,
        station_ids=station_ids,
        station_names=station_names,
        hist_feature_names=hist_names,
        future_feature_names=fut_names,
        multiscale_feature_names=ms_names,
        history_scaler=hs,
        future_scaler=fs,
        multiscale_scaler=ms_scaler,
    )
