"""Spatial rainfall modelling: IDW, Ordinary Kriging, variogram fitting, LOSO-CV, and spatial correlation."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
LONG_RAIN_PATH = ROOT / "data" / "rainfall_daily_long.csv"
STATION_META_PATH = ROOT / "data" / "station_metadata.csv"


def haversine_km_matrix(lats1: np.ndarray, lons1: np.ndarray, lats2: np.ndarray, lons2: np.ndarray) -> np.ndarray:
    """Compute pairwise Haversine distance matrix (km) of shape (len1, len2)."""
    r = 6371.0
    p1 = np.radians(lats1)[:, None]
    p2 = np.radians(lats2)[None, :]
    l1 = np.radians(lons1)[:, None]
    l2 = np.radians(lons2)[None, :]
    dp = p2 - p1
    dl = l2 - l1
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def idw_predict(
    src_lats: np.ndarray,
    src_lons: np.ndarray,
    src_vals: np.ndarray,
    tgt_lats: np.ndarray,
    tgt_lons: np.ndarray,
    power: float = 2.0,
) -> np.ndarray:
    """Inverse Distance Weighting interpolation using great-circle km distances."""
    d = haversine_km_matrix(tgt_lats, tgt_lons, src_lats, src_lons)  # (M, N)
    exact = d < 1e-4
    weights = 1.0 / np.maximum(d, 1e-4) ** power
    preds = (weights @ src_vals) / np.maximum(weights.sum(axis=1), 1e-12)
    for m in range(len(tgt_lats)):
        if exact[m].any():
            preds[m] = src_vals[exact[m]].mean()
    return preds


def _spherical_variogram(h: np.ndarray, nugget: float, sill: float, vrange: float) -> np.ndarray:
    """Spherical semivariogram gamma(h)."""
    hr = np.clip(h / max(vrange, 1e-3), 0.0, 1.0)
    gamma = nugget + sill * (1.5 * hr - 0.5 * (hr ** 3))
    return np.where(h <= 1e-6, 0.0, gamma)


def fit_spherical_variogram(
    lats: np.ndarray,
    lons: np.ndarray,
    values: np.ndarray,
) -> tuple[float, float, float]:
    """Fit (nugget, partial_sill, range_km) from pairwise empirical semivariances."""
    d_mat = haversine_km_matrix(lats, lons, lats, lons)
    n = len(values)
    dists, semivars = [], []
    for i in range(n):
        for j in range(i + 1, n):
            dists.append(d_mat[i, j])
            semivars.append(0.5 * (values[i] - values[j]) ** 2)
    h = np.asarray(dists, dtype=float)
    g = np.asarray(semivars, dtype=float)
    total_var = max(float(np.var(values)), 1e-4)
    max_d = max(float(h.max()) if len(h) else 50.0, 10.0)

    if len(h) < 3 or float(g.max()) < 1e-8:
        return 0.05 * total_var, 0.95 * total_var, 0.6 * max_d

    def resid(p):
        return _spherical_variogram(h, p[0], p[1], p[2]) - g

    x0 = np.array([0.1 * total_var, 0.9 * total_var, 0.65 * max_d])
    bounds = ([0.0, 1e-5, 5.0], [total_var * 2.0, total_var * 4.0, max_d * 2.5])
    res = least_squares(resid, x0=x0, bounds=bounds)
    nugget, sill, vrange = [float(v) for v in res.x]
    return nugget, max(sill, 1e-5), max(vrange, 5.0)


def ordinary_kriging_predict(
    src_lats: np.ndarray,
    src_lons: np.ndarray,
    src_vals: np.ndarray,
    tgt_lats: np.ndarray,
    tgt_lons: np.ndarray,
    variogram_params: tuple[float, float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """
    Ordinary Kriging interpolation returning (estimates, kriging_std, variogram_params).
    """
    if variogram_params is None:
        variogram_params = fit_spherical_variogram(src_lats, src_lons, src_vals)
    nugget, sill, vrange = variogram_params

    n = len(src_vals)
    d_ss = haversine_km_matrix(src_lats, src_lons, src_lats, src_lons)
    gamma_ss = _spherical_variogram(d_ss, nugget, sill, vrange)
    # Regularize diagonal slightly for numerical stability
    gamma_ss += np.eye(n) * 1e-6

    K = np.zeros((n + 1, n + 1), dtype=float)
    K[:n, :n] = gamma_ss
    K[:n, n] = 1.0
    K[n, :n] = 1.0

    d_ts = haversine_km_matrix(tgt_lats, tgt_lons, src_lats, src_lons)
    gamma_ts = _spherical_variogram(d_ts, nugget, sill, vrange)

    preds = np.zeros(len(tgt_lats), dtype=float)
    stds = np.zeros(len(tgt_lats), dtype=float)
    K_inv = np.linalg.pinv(K)

    for m in range(len(tgt_lats)):
        if (d_ts[m] < 1e-4).any():
            idx = int(np.argmin(d_ts[m]))
            preds[m] = float(src_vals[idx])
            stds[m] = 0.0
            continue
        rhs = np.append(gamma_ts[m], 1.0)
        sol = K_inv @ rhs
        w = sol[:n]
        mu = sol[n]
        preds[m] = float(w @ src_vals)
        var = float(w @ gamma_ts[m] + mu)
        stds[m] = float(np.sqrt(max(var, 0.0)))

    return preds, stds, variogram_params


def build_interpolation_grid(
    station_lats: np.ndarray,
    station_lons: np.ndarray,
    station_vals: np.ndarray,
    method: Literal["idw", "kriging"] = "kriging",
    grid_size: int = 32,
    pad_deg: float = 0.12,
) -> dict:
    """Create a 2D regular spatial surface grid over the monitoring network."""
    lat_min, lat_max = float(station_lats.min() - pad_deg), float(station_lats.max() + pad_deg)
    lon_min, lon_max = float(station_lons.min() - pad_deg), float(station_lons.max() + pad_deg)
    glat = np.linspace(lat_min, lat_max, grid_size)
    glon = np.linspace(lon_min, lon_max, grid_size)
    lon_mesh, lat_mesh = np.meshgrid(glon, glat)
    tgt_lats = lat_mesh.ravel()
    tgt_lons = lon_mesh.ravel()

    if method == "idw":
        z = idw_predict(station_lats, station_lons, station_vals, tgt_lats, tgt_lons, power=2.0)
        std = np.zeros_like(z)
        vparams = None
    else:
        z, std, vparams = ordinary_kriging_predict(station_lats, station_lons, station_vals, tgt_lats, tgt_lons)

    return {
        "grid_lat": glat,
        "grid_lon": glon,
        "z_grid": z.reshape(grid_size, grid_size),
        "std_grid": std.reshape(grid_size, grid_size),
        "flat_df": pd.DataFrame(
            {
                "latitude": tgt_lats,
                "longitude": tgt_lons,
                "predicted_mm": np.clip(z, 0.0, None),
                "uncertainty_std": std,
            }
        ),
        "variogram": vparams,
    }


def evaluate_spatial_interpolation_loso(
    rain_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    start_date: str = "2022-01-01",
    end_date: str = "2024-12-31",
) -> dict:
    """
    Leave-One-Station-Out (LOSO) daily cross-validation comparing IDW (p=1, p=2)
    vs Ordinary Kriging across overlapping rainy/active days in the station network.
    """
    sub = rain_df[(rain_df["date"] >= pd.Timestamp(start_date)) & (rain_df["date"] <= pd.Timestamp(end_date))].copy()
    sub["rainfall_mm"] = pd.to_numeric(sub["rainfall_mm"], errors="coerce")
    piv = sub.pivot_table(index="date", columns="station_id", values="rainfall_mm", aggfunc="mean")
    meta_sub = meta_df[meta_df["station_id"].isin(piv.columns)].sort_values("station_id")
    sids = meta_sub["station_id"].tolist()
    lats = meta_sub["latitude"].to_numpy(float)
    lons = meta_sub["longitude"].to_numpy(float)
    piv = piv[sids].dropna(how="any")

    # Fit global pooled spherical variogram across station annual-rain / rainy-day averages for stability
    mean_vals = piv.mean(axis=0).to_numpy(float)
    pooled_vparams = fit_spherical_variogram(lats, lons, mean_vals)

    # Evaluate on days with regional rainfall activity (at least one station >= 0.1 mm) + sample of all days
    active = piv[(piv >= 0.1).any(axis=1)]
    # Subsample up to 250 days evenly across 2022-2024 for fast deterministic Kriging CV
    if len(active) > 250:
        idx = np.linspace(0, len(active) - 1, 250, dtype=int)
        eval_days = active.iloc[idx]
    else:
        eval_days = active

    y_true_all, idw1_all, idw2_all, krig_all = [], [], [], []
    per_station_errs = {sid: {"true": [], "idw2": [], "krig": []} for sid in sids}

    for _, row in eval_days.iterrows():
        vals = row.to_numpy(float)
        day_vparams = fit_spherical_variogram(lats, lons, vals)
        for i in range(len(sids)):
            mask = np.ones(len(sids), dtype=bool)
            mask[i] = False
            p1 = idw_predict(lats[mask], lons[mask], vals[mask], lats[i : i + 1], lons[i : i + 1], power=1.0)[0]
            p2 = idw_predict(lats[mask], lons[mask], vals[mask], lats[i : i + 1], lons[i : i + 1], power=2.0)[0]
            pk, _, _ = ordinary_kriging_predict(
                lats[mask], lons[mask], vals[mask], lats[i : i + 1], lons[i : i + 1], variogram_params=day_vparams
            )
            pk0 = max(0.0, float(pk[0]))
            y_true_all.append(vals[i])
            idw1_all.append(p1)
            idw2_all.append(p2)
            krig_all.append(pk0)
            per_station_errs[sids[i]]["true"].append(vals[i])
            per_station_errs[sids[i]]["idw2"].append(p2)
            per_station_errs[sids[i]]["krig"].append(pk0)

    def _m(y, p):
        return {
            "MAE_mm": round(float(mean_absolute_error(y, p)), 4),
            "RMSE_mm": round(float(np.sqrt(mean_squared_error(y, p))), 4),
            "R2": round(float(r2_score(y, p)), 4),
        }

    station_rows = []
    name_map = dict(zip(meta_sub["station_id"], meta_sub["station_name"]))
    for sid in sids:
        yt = np.array(per_station_errs[sid]["true"])
        pi = np.array(per_station_errs[sid]["idw2"])
        pk = np.array(per_station_errs[sid]["krig"])
        station_rows.append(
            {
                "station_id": sid,
                "station_name": name_map[sid],
                "IDW_p2_MAE": round(float(mean_absolute_error(yt, pi)), 3),
                "IDW_p2_R2": round(float(r2_score(yt, pi)), 3),
                "Kriging_MAE": round(float(mean_absolute_error(yt, pk)), 3),
                "Kriging_R2": round(float(r2_score(yt, pk)), 3),
            }
        )

    return {
        "n_eval_days": int(len(eval_days)),
        "n_station_evals": int(len(y_true_all)),
        "pooled_variogram": {
            "nugget": round(pooled_vparams[0], 4),
            "partial_sill": round(pooled_vparams[1], 4),
            "range_km": round(pooled_vparams[2], 2),
        },
        "methods": {
            "IDW_p1": _m(y_true_all, idw1_all),
            "IDW_p2": _m(y_true_all, idw2_all),
            "Ordinary_Kriging": _m(y_true_all, krig_all),
        },
        "per_station_loso": station_rows,
    }


def compute_spatial_correlation_and_distribution(
    rain_path: Path = LONG_RAIN_PATH,
    meta_path: Path = STATION_META_PATH,
) -> dict:
    """Compute station-wise rainfall distribution metrics and inter-station distance-correlation decay."""
    rain = pd.read_csv(rain_path, parse_dates=["date"], dtype={"station_id": str})
    meta = pd.read_csv(meta_path, dtype={"station_id": str})
    rain["rainfall_mm"] = pd.to_numeric(rain["rainfall_mm"], errors="coerce")
    rain = rain.dropna(subset=["rainfall_mm"])

    # Station-wise distribution stats (all historical + recent 2022-2024)
    dist_rows = []
    for row in meta.itertuples(index=False):
        sub = rain[rain["station_id"] == str(row.station_id)]
        r = sub["rainfall_mm"]
        mon = sub[sub["date"].dt.month.isin([6, 7, 8, 9])]["rainfall_mm"]
        dist_rows.append(
            {
                "station_id": str(row.station_id),
                "station_name": row.station_name,
                "latitude": float(row.latitude),
                "longitude": float(row.longitude),
                "total_days": int(len(sub)),
                "wet_day_pct": round(float((r >= 0.1).mean() * 100.0), 2),
                "mean_daily_mm": round(float(r.mean()), 2),
                "monsoon_mean_mm": round(float(mon.mean()) if len(mon) else 0.0, 2),
                "p95_rainy_mm": round(float(r[r >= 0.1].quantile(0.95)) if (r >= 0.1).any() else 0.0, 2),
                "heavy_days_35_6mm": int((r >= 35.6).sum()),
                "very_heavy_days_64_5mm": int((r >= 64.5).sum()),
                "max_daily_mm": round(float(r.max()), 1),
            }
        )
    dist_df = pd.DataFrame(dist_rows)

    # Inter-station spatial correlation matrix (pairwise overlapping days across all 9 stations)
    piv = rain.pivot_table(index="date", columns="station_id", values="rainfall_mm", aggfunc="mean")
    corr_mat = piv.corr(method="pearson", min_periods=200)
    id_to_name = dict(zip(meta["station_id"], meta["station_name"]))
    lats = meta.set_index("station_id")["latitude"].to_dict()
    lons = meta.set_index("station_id")["longitude"].to_dict()

    pair_rows = []
    sids = [s for s in meta["station_id"] if s in corr_mat.columns]
    for i in range(len(sids)):
        for j in range(i + 1, len(sids)):
            s1, s2 = sids[i], sids[j]
            d_km = float(
                haversine_km_matrix(
                    np.array([lats[s1]]), np.array([lons[s1]]),
                    np.array([lats[s2]]), np.array([lons[s2]]),
                )[0, 0]
            )
            c = corr_mat.loc[s1, s2]
            if np.isfinite(c):
                pair_rows.append(
                    {
                        "station_1": id_to_name[s1],
                        "station_2": id_to_name[s2],
                        "distance_km": round(d_km, 2),
                        "pearson_r": round(float(c), 4),
                    }
                )
    pairs_df = pd.DataFrame(pair_rows).sort_values("distance_km")

    loso = evaluate_spatial_interpolation_loso(rain, meta)

    return {
        "station_distribution": dist_df,
        "correlation_matrix": corr_mat.rename(index=id_to_name, columns=id_to_name),
        "distance_correlation_pairs": pairs_df,
        "loso_cv": loso,
    }
