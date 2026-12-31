"""Explainable Rainfall Intelligence — V3 Research & Live Forecasting Dashboard."""

from __future__ import annotations

from pathlib import Path
import json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch

from src.data_pipeline import (
    CORE_METEO,
    HEAVY_THRESHOLD_MM,
    add_thermodynamic_features,
    cyclic_calendar,
)
from src.explainability import compute_integrated_gradients
from src.map_3d import (
    MAP_STYLES,
    METRIC_SPECS,
    build_3d_station_deck,
    build_network_snapshot,
    prepare_map_layers_data,
)
from src.model import LiveWeatherRainfallTransformer
from src.models_architectures import (
    ITransformerForecaster,
    ImprovedRainfallTransformer,
    LSTMRainfallForecaster,
    PatchTSTForecaster,
    TemporalFusionTransformer,
)
from src.spatial_analysis import build_interpolation_grid
from src.weather_api import current_snapshot, daily_frame, fetch_live_weather

ROOT = Path(__file__).resolve().parents[1]
STATIONS = pd.read_csv(ROOT / "data" / "station_metadata.csv", dtype={"station_id": str})
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
CKPT = MODELS_DIR / "v3_live_weather_transformer.pt"

MODEL_REGISTRY = {
    "Improved Enc-Dec Transformer (Default V3)": ("improved_enc_dec", MODELS_DIR / "v3_live_weather_transformer.pt"),
    "iTransformer (Best Amount / R²)": ("itransformer", MODELS_DIR / "model_itransformer.pt"),
    "Temporal Fusion Transformer (TFT)": ("tft", MODELS_DIR / "model_tft.pt"),
    "PatchTST": ("patchtst", MODELS_DIR / "model_patchtst.pt"),
    "LSTM Seq2Seq": ("lstm", MODELS_DIR / "model_lstm.pt"),
}

st.set_page_config(page_title="Rainfall AI V3 — Research & GIS", page_icon="🌧️", layout="wide")


@st.cache_data(ttl=900, show_spinner=False)
def live_data(lat: float, lon: float, refresh_key: int):
    return fetch_live_weather(lat, lon, forecast_days=7)


def _instantiate_from_ck(arch: str, ck: dict):
    n_st = len(ck["station_ids"])
    hl = ck["history_len"]
    hor = ck["horizon"]
    hf = ck["history_features"]
    ff = ck["future_features"]
    if arch == "improved_enc_dec":
        model = ImprovedRainfallTransformer(n_st, hf, ff, hl, hor, d_model=64, n_heads=4, n_layers=2, dropout=0.15)
    elif arch == "itransformer":
        model = ITransformerForecaster(n_st, hf, ff, hl, hor, d_model=64, n_heads=4, n_layers=2, dropout=0.15)
    elif arch == "tft":
        model = TemporalFusionTransformer(n_st, hf, ff, hl, hor, d_model=64, n_heads=4, dropout=0.15)
    elif arch == "patchtst":
        model = PatchTSTForecaster(n_st, hf, ff, hl, hor, patch_len=6, stride=3, d_model=64, n_heads=4, n_layers=2, dropout=0.15)
    elif arch == "lstm":
        model = LSTMRainfallForecaster(n_st, hf, ff, d_model=64, n_layers=2, dropout=0.15)
    else:
        model = LiveWeatherRainfallTransformer(n_st, hf, ff, hl, hor)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model


@st.cache_resource
def load_model_by_name(model_label: str):
    arch, path = MODEL_REGISTRY[model_label]
    if not path.exists():
        path = CKPT
        arch = "improved_enc_dec"
    ck = torch.load(path, map_location="cpu", weights_only=True)
    resolved_arch = ck.get("arch", ck.get("meta", {}).get("model_type", arch))
    # Backward compatibility for legacy 13/11 checkpoint
    if ck["history_features"] == 13 and "hist_feature_names" not in ck:
        resolved_arch = "legacy"
    model = _instantiate_from_ck(resolved_arch, ck)
    return ck, model, resolved_arch


def make_live_tensors(payload, station_id: str, ck: dict):
    daily = daily_frame(payload)
    if daily.empty:
        raise ValueError("Weather API returned no daily records.")
    today = pd.Timestamp.now(tz="Asia/Kolkata").date()
    history_len = int(ck["history_len"])
    horizon = int(ck["horizon"])
    hist = daily[daily["date"].dt.date < today].tail(history_len).copy()
    fut = daily[daily["date"].dt.date >= today].head(horizon).copy()
    if len(hist) < history_len:
        raise ValueError(f"Only {len(hist)} completed history days returned; need {history_len}.")
    if len(fut) < horizon:
        raise ValueError(f"Only {len(fut)} forecast days returned; need {horizon}.")

    # Determine feature set from checkpoint
    if "hist_feature_names" in ck and "dew_point_depression" in ck["hist_feature_names"]:
        hist = add_thermodynamic_features(hist)
        fut = add_thermodynamic_features(fut)
        meteo_cols = CORE_METEO + ["dew_point_depression", "vapor_pressure_deficit", "moisture_cloud_index", "pressure_anomaly"]
    else:
        meteo_cols = CORE_METEO + ["precipitation_probability_max"]

    h_rain = pd.to_numeric(hist["precipitation_sum"], errors="coerce").to_numpy(float)
    h_met = hist[meteo_cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    f_met = fut[meteo_cols].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    if not np.isfinite(h_met).all() or not np.isfinite(f_met).all() or not np.isfinite(h_rain).all():
        raise ValueError("Weather API returned missing required features; refresh later.")

    h = np.column_stack([np.log1p(np.clip(h_rain, 0, None)), np.ones(history_len), h_met, cyclic_calendar(hist.date)])
    f = np.column_stack([f_met, cyclic_calendar(fut.date)])
    h = (h - np.asarray(ck["history_scaler_mean"])) / np.asarray(ck["history_scaler_scale"])
    f = (f - np.asarray(ck["future_scaler_mean"])) / np.asarray(ck["future_scaler_scale"])

    sid_map = {str(k): int(v) for k, v in ck["station_ids"].items()}
    if str(station_id) not in sid_map:
        raise ValueError("This station is not present in the V3 training checkpoint.")
    return (
        torch.tensor(h[None, :, :], dtype=torch.float32),
        torch.tensor(f[None, :, :], dtype=torch.float32),
        torch.tensor([sid_map[str(station_id)]], dtype=torch.long),
        fut,
    )


@st.cache_data(ttl=900, show_spinner=False)
def cached_network_snapshot(refresh_key: int, model_label: str) -> pd.DataFrame:
    if CKPT.exists():
        ck_obj, model_obj, _ = load_model_by_name(model_label)
    else:
        ck_obj, model_obj = None, None
    return build_network_snapshot(STATIONS, ck_obj, model_obj, make_live_tensors)


def _sync_map_click_to_station(station_names: dict) -> None:
    map_state = st.session_state.get("station_3d_map")
    if not map_state:
        return
    selection = map_state.get("selection", {}) if isinstance(map_state, dict) else getattr(map_state, "selection", {})
    objects = selection.get("objects", {}) if isinstance(selection, dict) else {}
    picked = None
    for layer_id in ("station-columns", "station-halos"):
        items = objects.get(layer_id) or []
        if items:
            picked = items[0]
            break
    if not picked:
        return
    picked_id = str(picked.get("station_id", ""))
    if not picked_id or picked_id == st.session_state.get("_last_map_picked_id"):
        return
    for label, row in station_names.items():
        if str(row.station_id) == picked_id:
            st.session_state["_last_map_picked_id"] = picked_id
            st.session_state["selected_station"] = label
            break


def _imd_intensity_label(mm: float, prob: float, thr: float) -> str:
    if prob < thr or mm < 0.1:
        return "No Rain"
    if mm < 7.6:
        return "Light (0.1–7.5 mm)"
    if mm < 35.6:
        return "Moderate (7.6–35.5 mm)"
    if mm < 64.5:
        return "⚠️ Rather Heavy (35.6–64.4 mm)"
    return "🚨 Heavy / Extreme (>=64.5 mm)"


st.title("🌧️ Explainable Rainfall Intelligence — V3 (Research Edition)")
st.caption(
    "Multi-station Transformer & ML forecasting • IDW & Ordinary Kriging Spatial Modelling • "
    "IG, SHAP, LIME & Attention XAI • Multi-Axis Chronological Validation"
)

station_names = {f"{r.station_name} ({r.station_id})": r for r in STATIONS.itertuples()}
station_labels = list(station_names.keys())
if "selected_station" not in st.session_state or st.session_state["selected_station"] not in station_names:
    st.session_state["selected_station"] = station_labels[0]

_sync_map_click_to_station(station_names)

available_models = [k for k, (_, p) in MODEL_REGISTRY.items() if p.exists()] or list(MODEL_REGISTRY.keys())[:1]
c_top1, c_top2, c_top3 = st.columns([2.5, 2.2, 1.0])
with c_top1:
    selected = st.selectbox("Monitoring station", station_labels, key="selected_station")
with c_top2:
    selected_model = st.selectbox("Active AI model architecture", available_models, index=0)
with c_top3:
    st.write("")
    if st.button("🔄 Refresh live data", key="refresh_global", width="stretch"):
        st.session_state["refresh_key"] = st.session_state.get("refresh_key", 0) + 1
        live_data.clear()
        cached_network_snapshot.clear()
        st.rerun()

row = station_names[selected]
refresh_key = st.session_state.get("refresh_key", 0)

with st.spinner("Retrieving live and 30-day weather-model context..."):
    try:
        payload = live_data(float(row.latitude), float(row.longitude), refresh_key)
        api_error = None
    except Exception as e:
        payload = None
        api_error = str(e)

maptab, livetab, modeltab, xaitab, benchtab = st.tabs(
    [
        "🌐 3D Map & Spatial Modelling",
        "🌤️ Live Weather",
        "🤖 AI Forecast & Extreme Events",
        "🔍 Explainable AI (IG/SHAP/LIME/Attn)",
        "📊 Research Benchmarks & Validation",
    ]
)

with maptab:
    st.subheader("Interactive 3D Station Telemetry & Spatial Rainfall Interpolation")
    with st.spinner("Loading network telemetry..."):
        network_df = cached_network_snapshot(refresh_key, selected_model)

    c1, c2, c3 = st.columns([2.2, 1.5, 1.5])
    with c1:
        metric_name = st.selectbox("3D Pillar Metric", list(METRIC_SPECS.keys()), index=0)
    with c2:
        map_style_name = st.selectbox("3D Basemap Theme", list(MAP_STYLES.keys()), index=0)
    with c3:
        camera_focus = st.selectbox("Camera Focus", ["All Stations Overview", "Focus Selected Station"], index=0)

    s1, s2, s3 = st.columns(3)
    with s1:
        pitch = st.slider("3D Tilt (Pitch °)", 0, 65, 50, 5)
    with s2:
        bearing = st.slider("3D Rotation (Bearing °)", -180, 180, -15, 5)
    with s3:
        elevation_scale = st.slider("Pillar Height Scale", 0.4, 2.5, 1.1, 0.1)

    t1, t2, t3, t4, t5 = st.columns(5)
    show_columns = t1.checkbox("3D Pillars", True)
    show_halos = t2.checkbox("Station Halos", True)
    show_arcs = t3.checkbox("Network Arcs", True)
    show_heatmap = t4.checkbox("Density Heatmap", False)
    show_labels = t5.checkbox("Floating Labels", True)

    map_df, arcs_df, spec = prepare_map_layers_data(network_df, str(row.station_id), metric_name, elevation_scale)
    deck = build_3d_station_deck(
        map_df, arcs_df, str(row.station_id), map_style_name,
        pitch, bearing, camera_focus, show_columns, show_halos, show_arcs, show_heatmap, show_labels,
    )
    st.pydeck_chart(deck, width="stretch", height=520, on_select="rerun", selection_mode="single-object", key="station_3d_map")

    st.divider()
    st.subheader("Spatial Interpolation Surface (IDW vs Ordinary Kriging)")
    sp_col1, sp_col2 = st.columns([1.2, 2.8])
    with sp_col1:
        interp_method = st.radio("Interpolation Method", ["Ordinary Kriging", "IDW (Power=2)"])
        interp_source = st.selectbox(
            "Field to Interpolate",
            ["AI 7-Day Expected Rainfall (mm)", "AI Next-Day Rain Probability (%)", "Historical Monsoon Mean (mm/day)"],
        )
        loso_path = REPORTS_DIR / "spatial_loso_cv.json"
        if loso_path.exists():
            loso = json.loads(loso_path.read_text(encoding="utf-8"))
            st.markdown("**Leave-One-Station-Out CV (2022–2024):**")
            st.dataframe(pd.DataFrame(loso["methods"]).T, width="stretch")
            st.caption(f"Fitted Spherical Variogram: {loso['pooled_variogram']}")

    with sp_col2:
        dist_path = REPORTS_DIR / "spatial_station_distribution.csv"
        if interp_source == "Historical Monsoon Mean (mm/day)" and dist_path.exists():
            sdist = pd.read_csv(dist_path, dtype={"station_id": str})
            lats = sdist["latitude"].to_numpy(float)
            lons = sdist["longitude"].to_numpy(float)
            vals = sdist["monsoon_mean_mm"].to_numpy(float)
            snames = sdist["station_name"].tolist()
            unit = "mm/day"
        else:
            active = network_df[network_df["ai_status"] == "Active V3 AI"]
            src_df = active if len(active) >= 4 else network_df
            lats = src_df["latitude"].to_numpy(float)
            lons = src_df["longitude"].to_numpy(float)
            col_key = "ai_7d_expected_mm" if "7-Day" in interp_source else "ai_next_prob_pct"
            vals = src_df[col_key].to_numpy(float)
            snames = src_df["station_name"].tolist()
            unit = "mm" if "7-Day" in interp_source else "%"

        grid = build_interpolation_grid(
            lats, lons, vals,
            method="kriging" if "Kriging" in interp_method else "idw",
            grid_size=30,
        )
        fig_sp = go.Figure()
        fig_sp.add_trace(
            go.Contour(
                x=grid["grid_lon"], y=grid["grid_lat"], z=np.clip(grid["z_grid"], 0.0, None),
                colorscale="YlGnBu", colorbar={"title": unit}, contours={"coloring": "heatmap"},
                name=interp_method,
            )
        )
        fig_sp.add_trace(
            go.Scatter(
                x=lons, y=lats, mode="markers+text", text=[s.split(" (")[0] for s in snames],
                textposition="top center", marker={"size": 10, "color": "crimson", "line": {"width": 1.5, "color": "white"}},
                name="Stations",
            )
        )
        fig_sp.update_layout(title=f"{interp_method} Spatial Surface — {interp_source}", xaxis_title="Longitude", yaxis_title="Latitude", height=420)
        st.plotly_chart(fig_sp, width="stretch")

    corr_path = REPORTS_DIR / "spatial_correlation_matrix.csv"
    pair_path = REPORTS_DIR / "spatial_distance_correlation.csv"
    if corr_path.exists() and pair_path.exists():
        sc1, sc2 = st.columns(2)
        with sc1:
            corr_df = pd.read_csv(corr_path, index_col=0)
            fig_c = px.imshow(corr_df, text_auto=".2f", color_continuous_scale="Blues", title="Inter-Station Rainfall Correlation Matrix (1991–2024)")
            st.plotly_chart(fig_c, width="stretch")
        with sc2:
            pair_df = pd.read_csv(pair_path)
            fig_p = px.scatter(pair_df, x="distance_km", y="pearson_r", hover_data=["station_1", "station_2"], title="Spatial Correlation Decay vs Distance (km)")
            st.plotly_chart(fig_p, width="stretch")

with livetab:
    st.subheader(f"Live weather — {row.station_name}")
    if api_error:
        st.error(f"Weather service unavailable: {api_error}")
    else:
        cur = current_snapshot(payload)
        st.caption(f"Weather-model current conditions valid at {cur['time']} (Asia/Kolkata).")
        cols = st.columns(4)
        for col, (label, key) in zip(cols, [("Temperature", "temperature"), ("Humidity", "humidity"), ("Precipitation", "precipitation"), ("Pressure", "pressure")]):
            val, unit = cur[key]
            col.metric(label, "N/A" if val is None else f"{val} {unit}")
        daily = daily_frame(payload)
        if not daily.empty:
            future = daily[daily.date.dt.date >= pd.Timestamp.now(tz="Asia/Kolkata").date()].head(7)
            fig = go.Figure()
            fig.add_trace(go.Bar(x=future.date, y=future.get("precipitation_sum"), name="Provider precip (mm)"))
            fig.add_trace(go.Scatter(x=future.date, y=future.get("precipitation_probability_max"), name="Provider prob (%)", yaxis="y2", mode="lines+markers"))
            fig.update_layout(title="Open-Meteo Provider Forecast", yaxis={"title": "Precipitation (mm)"}, yaxis2={"title": "Probability (%)", "overlaying": "y", "side": "right", "range": [0, 100]})
            st.plotly_chart(fig, width="stretch")

with modeltab:
    st.subheader(f"AI Rainfall Forecast — {selected_model}")
    if not CKPT.exists():
        st.warning("No trained checkpoint found. Run `python -m src.train`.")
    elif payload is None:
        st.warning("Live weather inputs unavailable.")
    else:
        try:
            ck, model, arch = load_model_by_name(selected_model)
            sid_map = {str(k): int(v) for k, v in ck["station_ids"].items()}
            if str(row.station_id) not in sid_map:
                st.info(f"{row.station_name} ({row.station_id}) ended prior to 2022 and is not in the V3 meteorological archive.")
            else:
                hist, future, station, fut_dates = make_live_tensors(payload, str(row.station_id), ck)
                thr = float(ck.get("threshold", 0.5))
                with torch.no_grad():
                    logits, amount = model(hist, future, station)
                    probs = torch.sigmoid(logits).numpy().ravel()
                    conditional = np.expm1(np.maximum(0.0, amount.numpy().ravel()))
                    expected = probs * conditional

                tiers = [_imd_intensity_label(c, p, thr) for c, p in zip(conditional, probs)]
                forecast = pd.DataFrame(
                    {
                        "Date": fut_dates.date.values,
                        "Rain Prob (%)": np.round(probs * 100, 1),
                        f"Rain Likely (>= {thr:.2f})": probs >= thr,
                        "Conditional Amount (mm)": np.round(conditional, 2),
                        "Expected Rainfall (mm)": np.round(expected, 2),
                        "IMD Intensity Tier": tiers,
                    }
                )
                a, b, c, d = st.columns(4)
                a.metric("Next-Day Rain Prob", f"{probs[0]*100:.1f}%")
                b.metric("Next-Day Conditional Amt", f"{conditional[0]:.2f} mm")
                c.metric("Next-Day Expected Rain", f"{expected[0]:.2f} mm")
                heavy_days = int(((probs >= thr) & (conditional >= HEAVY_THRESHOLD_MM)).sum())
                d.metric("7d Heavy Event Alerts (>=35.6mm)", f"{heavy_days} day(s)")
                st.dataframe(forecast, width="stretch", hide_index=True)

                chart = go.Figure()
                chart.add_trace(go.Bar(x=forecast["Date"], y=forecast["Expected Rainfall (mm)"], name="Expected rainfall (mm)"))
                chart.add_trace(go.Scatter(x=forecast["Date"], y=forecast["Rain Prob (%)"], name="Rain probability (%)", yaxis="y2", mode="lines+markers"))
                chart.update_layout(title=f"7-Day Forecast ({selected_model})", yaxis={"title": "Expected Rainfall (mm)"}, yaxis2={"title": "Probability (%)", "overlaying": "y", "side": "right", "range": [0, 100]})
                st.plotly_chart(chart, width="stretch")
        except Exception as e:
            st.error(f"Inference error: {e}")

with xaitab:
    st.subheader("Explainable AI Suite: Integrated Gradients, Attention, SHAP & LIME")
    if payload is not None and CKPT.exists():
        ck, model, arch = load_model_by_name(selected_model)
        sid_map = {str(k): int(v) for k, v in ck["station_ids"].items()}
        if str(row.station_id) in sid_map:
            hist, future, station, fut_dates = make_live_tensors(payload, str(row.station_id), ck)
            attrs = compute_integrated_gradients(model, hist, future, station, target_day=0, steps=16)
            hist_names = ck.get("hist_feature_names", [f"h_{i}" for i in range(hist.shape[-1])])
            fut_names = ck.get("future_feature_names", [f"f_{i}" for i in range(future.shape[-1])])

            c_ig1, c_ig2 = st.columns(2)
            with c_ig1:
                df_ig_occ = pd.concat(
                    [
                        pd.DataFrame({"Feature": ["hist_" + x for x in hist_names], "IG": attrs["occ_hist"]}),
                        pd.DataFrame({"Feature": ["fut_" + x for x in fut_names], "IG": attrs["occ_future"]}),
                    ]
                ).sort_values("IG").tail(14)
                st.plotly_chart(px.bar(df_ig_occ, x="IG", y="Feature", orientation="h", title="Live Integrated Gradients — Occurrence (Day 1)"), width="stretch")
            with c_ig2:
                df_ig_amt = pd.concat(
                    [
                        pd.DataFrame({"Feature": ["hist_" + x for x in hist_names], "IG": attrs["amt_hist"]}),
                        pd.DataFrame({"Feature": ["fut_" + x for x in fut_names], "IG": attrs["amt_future"]}),
                    ]
                ).sort_values("IG").tail(14)
                st.plotly_chart(px.bar(df_ig_amt, x="IG", y="Feature", orientation="h", title="Live Integrated Gradients — Conditional Amount (Day 1)"), width="stretch")

            if arch in ("improved_enc_dec", "tft", "itransformer"):
                with torch.no_grad():
                    _, _, extras = model(hist, future, station, return_extras=True)
                attn_key = next((k for k in ("cross_attention", "attention", "variate_attention") if k in extras), None)
                if attn_key:
                    amat = extras[attn_key].squeeze(0).numpy()
                    x_labels = (
                        [f"t-{hist.shape[1]-i}" for i in range(hist.shape[1])]
                        if amat.shape[1] == hist.shape[1]
                        else [f"tok_{i}" for i in range(amat.shape[1])]
                    )
                    fig_att = px.imshow(
                        amat, x=x_labels, y=[f"Day +{d}" for d in range(1, amat.shape[0] + 1)],
                        color_continuous_scale="Viridis", title=f"Live Transformer Attention Map ({arch})",
                    )
                    st.plotly_chart(fig_att, width="stretch")

    st.divider()
    st.markdown("### Precomputed 2024 Test-Set XAI Analysis (SHAP, LIME & Seasonal Drivers)")
    shap_g = REPORTS_DIR / "xai_shap_global.csv"
    shap_s = REPORTS_DIR / "xai_shap_by_season.csv"
    lime_p = REPORTS_DIR / "xai_lime_peak_sample.csv"
    if shap_g.exists():
        xs1, xs2 = st.columns(2)
        with xs1:
            df_sg = pd.read_csv(shap_g).head(12)
            st.plotly_chart(px.bar(df_sg.iloc[::-1], x="mean_abs_shap_occ", y="feature", orientation="h", title="Global TreeSHAP Top Drivers (Occurrence)"), width="stretch")
        with xs2:
            if lime_p.exists():
                df_lm = pd.read_csv(lime_p).head(10)
                st.plotly_chart(px.bar(df_lm.iloc[::-1], x="lime_weight", y="rule", orientation="h", title="LIME Local Rules — Peak 254mm Monsoon Event"), width="stretch")
    if shap_s.exists():
        st.markdown("**Season-wise SHAP Feature Importance (Occurrence):**")
        st.dataframe(pd.read_csv(shap_s), width="stretch", hide_index=True)

with benchtab:
    st.subheader("Scientific Experiment Results & Multi-Axis Validation (2024 Independent Test Year)")
    tables = [
        ("1. Baseline Reproduction & Incremental Improvements (Step 2)", REPORTS_DIR / "step2_transformer_improvements.csv"),
        ("2. Transformer Architectures vs Traditional ML & LSTM (Steps 3–4)", REPORTS_DIR / "all_models_30d_comparison.csv"),
        ("3. Historical Lookback Window (7d–365d) & Multi-Scale Learning (Step 5)", REPORTS_DIR / "step5_lookback_and_multiscale.csv"),
        ("4. Extreme Rainfall (>=35.6mm / >=64.5mm) & Dry/Rainy Separation (Step 7)", REPORTS_DIR / "step7_extreme_and_dry_rainy.csv"),
    ]
    for title, path in tables:
        if path.exists():
            st.markdown(f"**{title}**")
            st.dataframe(pd.read_csv(path), width="stretch", hide_index=True)

    st.markdown("**5. Multi-Axis Validation Breakdown (Improved Enc-Dec Transformer on 2024 Test Year)**")
    v_tabs = st.tabs(["Station-wise", "Season-wise", "Monsoon vs Non-Monsoon", "Horizon (Day 1–7)"])
    for vt, slug in zip(v_tabs, ["by_station", "by_season", "monsoon_vs_non_monsoon", "by_horizon"]):
        vp = REPORTS_DIR / f"val_improved_encdec_transformer_{slug}.csv"
        if vp.exists():
            vt.dataframe(pd.read_csv(vp), width="stretch", hide_index=True)

st.divider()
st.caption("Weather source: Open-Meteo Forecast API & Historical Forecast API. Research prototype; not an official IMD warning service.")
