"""Interactive 3D PyDeck map helpers for monitoring stations, live weather, and V3 AI forecasts."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import numpy as np
import pandas as pd
import pydeck as pdk
import torch

from src.weather_api import current_snapshot, daily_frame, fetch_live_weather


@dataclass(frozen=True)
class MetricSpec:
    """Configuration for a selectable 3D map column metric."""

    column: str
    label: str
    unit: str
    palette: str
    default_max: float


METRIC_SPECS: dict[str, MetricSpec] = {
    "V3 AI Next-Day Rain Probability (%)": MetricSpec(
        column="ai_next_prob_pct",
        label="AI Rain Prob",
        unit="%",
        palette="storm",
        default_max=100.0,
    ),
    "V3 AI 7-Day Expected Rainfall (mm)": MetricSpec(
        column="ai_7d_expected_mm",
        label="AI 7d Rain",
        unit="mm",
        palette="storm",
        default_max=25.0,
    ),
    "Provider 7-Day Forecast Rain (mm)": MetricSpec(
        column="provider_7d_rain_mm",
        label="Provider 7d Rain",
        unit="mm",
        palette="storm",
        default_max=25.0,
    ),
    "Live Humidity (%)": MetricSpec(
        column="humidity_pct",
        label="Humidity",
        unit="%",
        palette="aqua",
        default_max=100.0,
    ),
    "Live Temperature (°C)": MetricSpec(
        column="temperature_c",
        label="Temperature",
        unit="°C",
        palette="thermal",
        default_max=45.0,
    ),
    "Live Cloud Cover (%)": MetricSpec(
        column="cloud_cover_pct",
        label="Cloud Cover",
        unit="%",
        palette="aqua",
        default_max=100.0,
    ),
    "Historical Observations": MetricSpec(
        column="observations",
        label="Observations",
        unit="days",
        palette="emerald",
        default_max=8000.0,
    ),
}

MAP_STYLES: dict[str, str] = {
    "Dark Matter (3D Night)": "dark",
    "Voyager (Terrain & Roads)": "road",
    "Positron (Clean Light)": "light",
}


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return great-circle distance in kilometers between two coordinates."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


def _color_from_norm(norm: float, palette: str, is_selected: bool) -> list[int]:
    """Map a normalized [0, 1] metric value to an RGBA color for 3D columns."""
    t = max(0.0, min(1.0, float(norm)))
    if palette == "thermal":
        r = int(45 + 210 * t)
        g = int(185 - 110 * max(0.0, t - 0.35) / 0.65)
        b = int(235 * (1.0 - t))
    elif palette == "emerald":
        r = int(20 + 80 * t)
        g = int(145 + 100 * t)
        b = int(175 - 45 * t)
    elif palette == "aqua":
        r = int(30 + 75 * t)
        g = int(190 - 40 * t)
        b = int(215 + 40 * t)
    else:  # storm: cyan -> electric blue -> amber/magenta peak
        if t < 0.5:
            u = t * 2.0
            r = int(24 + 32 * u)
            g = int(215 - 65 * u)
            b = int(235 + 20 * u)
        else:
            u = (t - 0.5) * 2.0
            r = int(56 + 194 * u)
            g = int(150 - 55 * u)
            b = int(255 - 125 * u)
    return [r, g, b, 245 if is_selected else 210]


def _fetch_single_station(row, ck, model, make_tensors_fn) -> dict:
    """Fetch live weather and compute V3 AI forecast summary for one station."""
    sid = str(row.station_id)
    lat = float(row.latitude)
    lon = float(row.longitude)
    record = {
        "station_id": sid,
        "station_name": row.station_name,
        "station_label": f"{row.station_name} ({sid})",
        "latitude": lat,
        "longitude": lon,
        "first_record": str(row.first_record),
        "last_record": str(row.last_record),
        "observations": int(row.observations),
        "temperature_c": np.nan,
        "humidity_pct": np.nan,
        "cloud_cover_pct": np.nan,
        "wind_kmh": np.nan,
        "pressure_hpa": np.nan,
        "provider_7d_rain_mm": 0.0,
        "provider_max_prob_pct": 0.0,
        "ai_next_prob_pct": 0.0,
        "ai_next_expected_mm": 0.0,
        "ai_7d_expected_mm": 0.0,
        "ai_status": "No Checkpoint",
        "api_ok": False,
    }
    try:
        payload = fetch_live_weather(lat, lon, forecast_days=7)
        cur = current_snapshot(payload)
        record["temperature_c"] = _to_float(cur["temperature"][0])
        record["humidity_pct"] = _to_float(cur["humidity"][0])
        record["cloud_cover_pct"] = _to_float(cur["cloud"][0])
        record["wind_kmh"] = _to_float(cur["wind"][0])
        record["pressure_hpa"] = _to_float(cur["pressure"][0])
        record["api_ok"] = True

        daily = daily_frame(payload)
        if not daily.empty:
            today = pd.Timestamp.now(tz="Asia/Kolkata").date()
            fut = daily[daily["date"].dt.date >= today].head(7)
            if not fut.empty:
                p_sum = pd.to_numeric(fut.get("precipitation_sum"), errors="coerce").fillna(0.0)
                p_prob = pd.to_numeric(fut.get("precipitation_probability_max"), errors="coerce").fillna(0.0)
                record["provider_7d_rain_mm"] = float(p_sum.sum())
                record["provider_max_prob_pct"] = float(p_prob.max())

        if ck is not None and model is not None:
            sid_map = {str(k): int(v) for k, v in ck["station_ids"].items()}
            if sid in sid_map:
                hist, future, station_t, _ = make_tensors_fn(payload, sid, ck)
                with torch.no_grad():
                    logits, amount = model(hist, future, station_t)
                    probs = torch.sigmoid(logits).numpy().ravel()
                    cond = np.expm1(np.maximum(0.0, amount.numpy().ravel()))
                    expected = probs * cond
                record["ai_next_prob_pct"] = float(probs[0] * 100.0)
                record["ai_next_expected_mm"] = float(expected[0])
                record["ai_7d_expected_mm"] = float(expected.sum())
                record["ai_status"] = "Active V3 AI"
            else:
                record["ai_status"] = "Live Only (Pre-2022)"
    except Exception:
        if ck is not None and sid not in {str(k) for k in ck["station_ids"]}:
            record["ai_status"] = "Live Only (Pre-2022)"
    return record


def _to_float(value) -> float:
    """Convert optional scalar to float or NaN."""
    try:
        return float(value) if value is not None else np.nan
    except (TypeError, ValueError):
        return np.nan


def build_network_snapshot(stations_df: pd.DataFrame, ck, model, make_tensors_fn) -> pd.DataFrame:
    """Concurrently retrieve live weather and AI predictions across all stations."""
    rows = list(stations_df.itertuples(index=False))
    with ThreadPoolExecutor(max_workers=5) as pool:
        records = list(pool.map(lambda r: _fetch_single_station(r, ck, model, make_tensors_fn), rows))
    return pd.DataFrame(records)


def _fmt_metric(val: float, unit: str, decimals: int = 1) -> str:
    if not np.isfinite(val):
        return "N/A"
    return f"{val:.{decimals}f} {unit}".strip()


def prepare_map_layers_data(
    snapshot_df: pd.DataFrame,
    selected_station_id: str,
    metric_name: str,
    elevation_scale: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame, MetricSpec]:
    """Compute 3D column heights, RGBA colors, labels, and network arcs."""
    spec = METRIC_SPECS[metric_name]
    df = snapshot_df.copy()
    raw = pd.to_numeric(df[spec.column], errors="coerce").fillna(0.0).clip(lower=0.0)
    max_val = max(float(raw.max()), spec.default_max * 0.25, 1.0)
    norms = (raw / max_val).clip(0.0, 1.0)

    df["is_selected"] = df["station_id"].astype(str) == str(selected_station_id)
    df["metric_value"] = raw
    df["elevation_m"] = (3500.0 + norms * 32000.0) * float(elevation_scale)
    df["fill_color"] = [
        _color_from_norm(n, spec.palette, sel)
        for n, sel in zip(norms, df["is_selected"])
    ]
    df["halo_color"] = [
        [255, 210, 65, 190] if sel else [56, 189, 248, 70]
        for sel in df["is_selected"]
    ]
    df["halo_radius_m"] = [7800 if sel else 5200 for sel in df["is_selected"]]
    df["line_color"] = [
        [255, 230, 120, 255] if sel else [148, 163, 184, 150]
        for sel in df["is_selected"]
    ]

    decimals = 0 if spec.column == "observations" else 1
    df["metric_display"] = [f"{spec.label}: {_fmt_metric(v, spec.unit, decimals)}" for v in raw]
    df["label_text"] = [
        f"{name.split(' (')[0]}\n{_fmt_metric(v, spec.unit, decimals)}"
        for name, v in zip(df["station_name"], raw)
    ]
    df["ai_prob_display"] = [
        _fmt_metric(v, "%", 1) if st_ == "Active V3 AI" else "N/A (Pre-2022)"
        for v, st_ in zip(df["ai_next_prob_pct"], df["ai_status"])
    ]
    df["ai_7d_display"] = [
        _fmt_metric(v, "mm", 2) if st_ == "Active V3 AI" else "N/A (Pre-2022)"
        for v, st_ in zip(df["ai_7d_expected_mm"], df["ai_status"])
    ]
    df["temp_display"] = [_fmt_metric(v, "°C", 1) for v in df["temperature_c"]]
    df["humidity_display"] = [_fmt_metric(v, "%", 0) for v in df["humidity_pct"]]
    df["cloud_display"] = [_fmt_metric(v, "%", 0) for v in df["cloud_cover_pct"]]
    df["wind_display"] = [_fmt_metric(v, "km/h", 1) for v in df["wind_kmh"]]
    df["provider_rain_display"] = [_fmt_metric(v, "mm", 1) for v in df["provider_7d_rain_mm"]]

    sel_rows = df[df["is_selected"]]
    if sel_rows.empty:
        sel_rows = df.iloc[[0]]
    origin = sel_rows.iloc[0]

    arcs = []
    for row in df.itertuples(index=False):
        if str(row.station_id) == str(origin["station_id"]):
            continue
        dist_km = _haversine_km(origin["latitude"], origin["longitude"], row.latitude, row.longitude)
        arcs.append(
            {
                "src_name": origin["station_name"],
                "dst_name": row.station_name,
                "src_lon": float(origin["longitude"]),
                "src_lat": float(origin["latitude"]),
                "dst_lon": float(row.longitude),
                "dst_lat": float(row.latitude),
                "distance_km": round(dist_km, 1),
                "ai_status": row.ai_status,
                "metric_display": f"{origin['station_name']} ↔ {row.station_name} ({dist_km:.1f} km)",
                "station_id": row.station_id,
                "station_label": row.station_label,
                "ai_prob_display": row.ai_prob_display,
                "ai_7d_display": row.ai_7d_display,
                "temp_display": row.temp_display,
                "humidity_display": row.humidity_display,
                "cloud_display": row.cloud_display,
                "wind_display": row.wind_display,
                "provider_rain_display": row.provider_rain_display,
                "observations": row.observations,
            }
        )
    arcs_df = pd.DataFrame(arcs)
    return df, arcs_df, spec


def build_3d_station_deck(
    map_df: pd.DataFrame,
    arcs_df: pd.DataFrame,
    selected_station_id: str,
    map_style_name: str,
    pitch: int = 50,
    bearing: int = -15,
    camera_focus: str = "All Stations Overview",
    show_columns: bool = True,
    show_halos: bool = True,
    show_arcs: bool = True,
    show_heatmap: bool = False,
    show_labels: bool = True,
) -> pdk.Deck:
    """Create a multi-layer interactive 3D PyDeck visualization for the station network."""
    layers: list[pdk.Layer] = []

    if show_heatmap:
        layers.append(
            pdk.Layer(
                "HeatmapLayer",
                id="regional-heatmap",
                data=map_df,
                get_position="[longitude, latitude]",
                get_weight="metric_value + 1",
                radius_pixels=90,
                intensity=1.4,
                threshold=0.05,
                opacity=0.45,
            )
        )

    if show_halos:
        layers.append(
            pdk.Layer(
                "ScatterplotLayer",
                id="station-halos",
                data=map_df,
                get_position="[longitude, latitude]",
                get_radius="halo_radius_m",
                get_fill_color="halo_color",
                get_line_color="line_color",
                stroked=True,
                filled=True,
                line_width_min_pixels=2,
                pickable=True,
                auto_highlight=True,
            )
        )

    if show_arcs and not arcs_df.empty:
        layers.append(
            pdk.Layer(
                "ArcLayer",
                id="station-arcs",
                data=arcs_df,
                get_source_position="[src_lon, src_lat]",
                get_target_position="[dst_lon, dst_lat]",
                get_source_color=[255, 210, 65, 200],
                get_target_color=[56, 189, 248, 175],
                get_width=3,
                get_height=0.35,
                get_tilt=10,
                pickable=False,
            )
        )

    if show_columns:
        layers.append(
            pdk.Layer(
                "ColumnLayer",
                id="station-columns",
                data=map_df,
                get_position="[longitude, latitude]",
                get_elevation="elevation_m",
                elevation_scale=1,
                radius=2800,
                disk_resolution=24,
                get_fill_color="fill_color",
                get_line_color="line_color",
                extruded=True,
                stroked=True,
                pickable=True,
                auto_highlight=True,
                highlight_color=[255, 235, 130, 220],
            )
        )

    if show_labels:
        layers.append(
            pdk.Layer(
                "TextLayer",
                id="station-labels",
                data=map_df,
                get_position="[longitude, latitude]",
                get_text="label_text",
                get_size=13,
                get_color=[245, 248, 255, 235] if map_style_name != "Positron (Clean Light)" else [15, 23, 42, 235],
                get_background_color=[15, 23, 42, 185] if map_style_name != "Positron (Clean Light)" else [255, 255, 255, 200],
                background=True,
                background_padding=[6, 3],
                get_alignment_baseline="'bottom'",
                get_pixel_offset=[0, -18],
                pickable=False,
            )
        )

    sel = map_df[map_df["station_id"].astype(str) == str(selected_station_id)]
    if camera_focus == "Focus Selected Station" and not sel.empty:
        center_lat = float(sel.iloc[0]["latitude"])
        center_lon = float(sel.iloc[0]["longitude"])
        zoom = 9.6
    else:
        center_lat = float(map_df["latitude"].mean())
        center_lon = float(map_df["longitude"].mean())
        zoom = 8.4

    view_state = pdk.ViewState(
        latitude=center_lat,
        longitude=center_lon,
        zoom=zoom,
        pitch=int(pitch),
        bearing=int(bearing),
        min_zoom=6,
        max_zoom=14,
    )

    tooltip = {
        "html": (
            "<div style='font-family: Inter, sans-serif; min-width: 220px; line-height: 1.45;'>"
            "<div style='font-size: 14px; font-weight: 700; color: #f8fafc;'>{station_name}</div>"
            "<div style='font-size: 11px; color: #94a3b8; margin-bottom: 6px;'>ID: {station_id} &bull; {ai_status}</div>"
            "<div style='font-size: 13px; font-weight: 600; color: #38bdf8; margin-bottom: 6px;'>{metric_display}</div>"
            "<div style='font-size: 12px; color: #e2e8f0;'>"
            "<b>AI Next-Day Prob:</b> {ai_prob_display}<br/>"
            "<b>AI 7-Day Expected:</b> {ai_7d_display}<br/>"
            "<b>Provider 7-Day Rain:</b> {provider_rain_display}<br/>"
            "<b>Live Temp / Humidity:</b> {temp_display} / {humidity_display}<br/>"
            "<b>Cloud / Wind:</b> {cloud_display} / {wind_display}<br/>"
            "<b>Historical Records:</b> {observations} days"
            "</div>"
            "<div style='font-size: 11px; color: #fbbf24; margin-top: 6px;'>Click pillar to select station</div>"
            "</div>"
        ),
        "style": {
            "backgroundColor": "rgba(15, 23, 42, 0.94)",
            "color": "#f8fafc",
            "border": "1px solid rgba(56, 189, 248, 0.45)",
            "borderRadius": "10px",
            "padding": "10px 12px",
            "boxShadow": "0 8px 24px rgba(0, 0, 0, 0.45)",
        },
    }

    return pdk.Deck(
        layers=layers,
        initial_view_state=view_state,
        map_provider="carto",
        map_style=MAP_STYLES.get(map_style_name, "dark"),
        tooltip=tooltip,
    )
