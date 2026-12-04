from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import torch

from src.map_3d import (
    MAP_STYLES,
    METRIC_SPECS,
    build_3d_station_deck,
    build_network_snapshot,
    prepare_map_layers_data,
)
from src.model import LiveWeatherRainfallTransformer
from src.weather_api import current_snapshot, daily_frame, fetch_live_weather

ROOT = Path(__file__).resolve().parents[1]
STATIONS = pd.read_csv(ROOT / "data" / "station_metadata.csv", dtype={"station_id": str})
CKPT = ROOT / "models" / "v3_live_weather_transformer.pt"
METEO = [
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "dew_point_2m_mean",
    "pressure_msl_mean",
    "wind_speed_10m_mean",
    "cloud_cover_mean",
    "precipitation_probability_max",
]
HISTORY = 30
HORIZON = 7

st.set_page_config(page_title="Rainfall AI V3", page_icon="🌧️", layout="wide")


@st.cache_data(ttl=900, show_spinner=False)
def live_data(lat, lon, refresh_key):
    return fetch_live_weather(lat, lon, forecast_days=7)


@st.cache_resource
def load_model():
    ck = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = LiveWeatherRainfallTransformer(
        n_stations=len(ck["station_ids"]),
        history_len=ck["history_len"],
        horizon=ck["horizon"],
        history_features=ck["history_features"],
        future_features=ck["future_features"],
    )
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return ck, model


def cyc(dates):
    d = pd.DatetimeIndex(dates)
    return np.column_stack(
        [
            np.sin(2 * np.pi * d.day_of_year / 365.25),
            np.cos(2 * np.pi * d.day_of_year / 365.25),
            np.sin(2 * np.pi * d.month / 12),
            np.cos(2 * np.pi * d.month / 12),
        ]
    ).astype(np.float32)


def make_live_tensors(payload, station_id, ck):
    daily = daily_frame(payload)
    if daily.empty:
        raise ValueError("Weather API returned no daily records.")
    today = pd.Timestamp.now(tz="Asia/Kolkata").date()
    # Use the 30 completed days before today as history; today's and later dates are future inputs.
    hist = daily[daily["date"].dt.date < today].tail(HISTORY).copy()
    fut = daily[daily["date"].dt.date >= today].head(HORIZON).copy()
    if len(hist) < HISTORY:
        raise ValueError(f"Only {len(hist)} completed history days returned; need {HISTORY}.")
    if len(fut) < HORIZON:
        raise ValueError(f"Only {len(fut)} forecast days returned; need {HORIZON}.")
    if "precipitation_sum" not in hist:
        raise ValueError("Recent daily precipitation history is missing.")
    h_rain = pd.to_numeric(hist["precipitation_sum"], errors="coerce").to_numpy(float)
    h_met = hist[METEO].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    f_met = fut[METEO].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    if not np.isfinite(h_met).all() or not np.isfinite(f_met).all() or not np.isfinite(h_rain).all():
        raise ValueError("Weather API returned missing required features; refresh later.")
    h = np.column_stack([np.log1p(np.clip(h_rain, 0, None)), np.ones(HISTORY), h_met, cyc(hist.date)])
    f = np.column_stack([f_met, cyc(fut.date)])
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
def cached_network_snapshot(refresh_key: int) -> pd.DataFrame:
    """Fetch network-wide live weather and V3 AI predictions for the 3D map."""
    ck_obj, model_obj = load_model() if CKPT.exists() else (None, None)
    return build_network_snapshot(STATIONS, ck_obj, model_obj, make_live_tensors)


def integrated_gradients(model, hist, future, station, steps=20):
    # Attribute first forecast-day outputs to historical and future input features.
    hb = torch.zeros_like(hist)
    fb = torch.zeros_like(future)
    total_ho = torch.zeros_like(hist)
    total_fo = torch.zeros_like(future)
    total_ha = torch.zeros_like(hist)
    total_fa = torch.zeros_like(future)
    for alpha in torch.linspace(0, 1, steps):
        h = (hb + alpha * (hist - hb)).detach().requires_grad_(True)
        f = (fb + alpha * (future - fb)).detach().requires_grad_(True)
        logits, amount = model(h, f, station)
        goh, gof = torch.autograd.grad(logits[:, 0].sum(), (h, f), retain_graph=True)
        gah, gaf = torch.autograd.grad(amount[:, 0].sum(), (h, f))
        total_ho += goh.detach()
        total_fo += gof.detach()
        total_ha += gah.detach()
        total_fa += gaf.detach()
    return {
        "occ_hist": ((hist - hb) * total_ho / steps).abs().mean(dim=1).squeeze(0).numpy(),
        "occ_future": ((future - fb) * total_fo / steps).abs().mean(dim=1).squeeze(0).numpy(),
        "amt_hist": ((hist - hb) * total_ha / steps).abs().mean(dim=1).squeeze(0).numpy(),
        "amt_future": ((future - fb) * total_fa / steps).abs().mean(dim=1).squeeze(0).numpy(),
    }


def _sync_map_click_to_station(station_names: dict) -> None:
    """Sync clicks on the 3D PyDeck station pillars to the active station selector."""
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


st.title("🌧️ Explainable Rainfall Intelligence — V3")
st.caption("Live weather • Interactive 3D station map • Multivariate encoder-decoder Transformer • Integrated Gradients")

station_names = {f"{r.station_name} ({r.station_id})": r for r in STATIONS.itertuples()}
station_labels = list(station_names.keys())
if "selected_station" not in st.session_state or st.session_state["selected_station"] not in station_names:
    st.session_state["selected_station"] = station_labels[0]

_sync_map_click_to_station(station_names)

ctrl_left, ctrl_right = st.columns([4, 1])
with ctrl_left:
    selected = st.selectbox("Select monitoring station", station_labels, key="selected_station")
with ctrl_right:
    st.write("")
    if st.button("🔄 Refresh live data", key="refresh_global", width="stretch"):
        st.session_state["refresh_key"] = st.session_state.get("refresh_key", 0) + 1
        live_data.clear()
        cached_network_snapshot.clear()
        st.rerun()

row = station_names[selected]
refresh_key = st.session_state.get("refresh_key", 0)

with st.spinner("Retrieving recent and forecast weather-model data..."):
    try:
        payload = live_data(float(row.latitude), float(row.longitude), refresh_key)
        api_error = None
    except Exception as e:
        payload = None
        api_error = str(e)

maptab, livetab, modeltab = st.tabs(["🌐 3D Station Map", "🌤️ Live Weather", "🤖 AI Rainfall Forecast"])

with maptab:
    st.subheader("Interactive 3D Rainfall & AI Telemetry Map")
    st.caption(
        "3D extruded pillars represent live meteorological conditions and V3 Transformer AI rainfall predictions across all stations. "
        "Pins use the coordinates in your supplied rainfall dataset; weather values are gridded model estimates."
    )

    with st.spinner("Loading 3D station network telemetry..."):
        network_df = cached_network_snapshot(refresh_key)

    c1, c2, c3 = st.columns([2.2, 1.5, 1.5])
    with c1:
        metric_name = st.selectbox("3D Pillar Height & Color Metric", list(METRIC_SPECS.keys()), index=0)
    with c2:
        map_style_name = st.selectbox("3D Basemap Theme", list(MAP_STYLES.keys()), index=0)
    with c3:
        camera_focus = st.selectbox("Camera Focus", ["All Stations Overview", "Focus Selected Station"], index=0)

    s1, s2, s3 = st.columns(3)
    with s1:
        pitch = st.slider("3D Tilt (Pitch °)", min_value=0, max_value=65, value=50, step=5)
    with s2:
        bearing = st.slider("3D Rotation (Bearing °)", min_value=-180, max_value=180, value=-15, step=5)
    with s3:
        elevation_scale = st.slider("3D Pillar Height Scale", min_value=0.4, max_value=2.5, value=1.1, step=0.1)

    t1, t2, t3, t4, t5 = st.columns(5)
    with t1:
        show_columns = st.checkbox("3D Pillars", value=True)
    with t2:
        show_halos = st.checkbox("Station Halos", value=True)
    with t3:
        show_arcs = st.checkbox("3D Network Arcs", value=True)
    with t4:
        show_heatmap = st.checkbox("Density Heatmap", value=False)
    with t5:
        show_labels = st.checkbox("Floating Labels", value=True)

    map_df, arcs_df, spec = prepare_map_layers_data(
        network_df,
        selected_station_id=str(row.station_id),
        metric_name=metric_name,
        elevation_scale=elevation_scale,
    )

    sel_row = map_df[map_df["station_id"].astype(str) == str(row.station_id)].iloc[0]
    peak_idx = int(map_df["metric_value"].idxmax())
    peak_row = map_df.iloc[peak_idx]
    active_ai_count = int((map_df["ai_status"] == "Active V3 AI").sum())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Selected Station", row.station_name, sel_row["ai_status"])
    k2.metric(
        f"Selected {spec.label}",
        f"{sel_row['metric_value']:.0f} {spec.unit}" if spec.column == "observations" else f"{sel_row['metric_value']:.1f} {spec.unit}",
    )
    k3.metric(
        f"Network Peak ({spec.label})",
        f"{peak_row['metric_value']:.0f} {spec.unit}" if spec.column == "observations" else f"{peak_row['metric_value']:.1f} {spec.unit}",
        peak_row["station_name"],
    )
    k4.metric("V3 Transformer Coverage", f"{active_ai_count} / {len(map_df)} stations")

    deck = build_3d_station_deck(
        map_df=map_df,
        arcs_df=arcs_df,
        selected_station_id=str(row.station_id),
        map_style_name=map_style_name,
        pitch=pitch,
        bearing=bearing,
        camera_focus=camera_focus,
        show_columns=show_columns,
        show_halos=show_halos,
        show_arcs=show_arcs,
        show_heatmap=show_heatmap,
        show_labels=show_labels,
    )
    st.pydeck_chart(
        deck,
        width="stretch",
        height=580,
        on_select="rerun",
        selection_mode="single-object",
        key="station_3d_map",
    )
    st.caption(
        "Controls: Drag to pan • Right-drag or Ctrl+drag to rotate & tilt in 3D • Scroll to zoom • "
        "Hover any pillar for live & AI telemetry • Click any 3D pillar to switch the active station."
    )

    display_cols = [
        "station_name",
        "station_id",
        "ai_status",
        "ai_next_prob_pct",
        "ai_7d_expected_mm",
        "provider_7d_rain_mm",
        "temperature_c",
        "humidity_pct",
        "cloud_cover_pct",
        "observations",
        "first_record",
        "last_record",
    ]
    table_df = network_df[display_cols].rename(
        columns={
            "station_name": "Station",
            "station_id": "ID",
            "ai_status": "V3 AI Status",
            "ai_next_prob_pct": "AI Next-Day Prob (%)",
            "ai_7d_expected_mm": "AI 7d Expected (mm)",
            "provider_7d_rain_mm": "Provider 7d Rain (mm)",
            "temperature_c": "Temp (°C)",
            "humidity_pct": "Humidity (%)",
            "cloud_cover_pct": "Cloud (%)",
            "observations": "Observations",
            "first_record": "First Record",
            "last_record": "Last Record",
        }
    )
    st.dataframe(table_df, width="stretch", hide_index=True)

with livetab:
    st.subheader(f"Live weather — {row.station_name}")
    if api_error:
        st.error(f"Weather service unavailable: {api_error}")
    else:
        cur = current_snapshot(payload)
        st.caption(f"Weather-model current conditions valid at {cur['time']} (Asia/Kolkata). These are not a physical station sensor feed.")
        cols = st.columns(4)
        for col, (label, key) in zip(
            cols,
            [("Temperature", "temperature"), ("Humidity", "humidity"), ("Precipitation", "precipitation"), ("Pressure", "pressure")],
        ):
            val, unit = cur[key]
            col.metric(label, "N/A" if val is None else f"{val} {unit}")
        cols2 = st.columns(3)
        for col, (label, key) in zip(cols2, [("Wind", "wind"), ("Cloud cover", "cloud"), ("Weather code", "weather_code")]):
            if key == "weather_code":
                col.metric(label, str(cur[key]))
            else:
                val, unit = cur[key]
                col.metric(label, "N/A" if val is None else f"{val} {unit}")
        daily = daily_frame(payload)
        st.subheader("Live provider forecast")
        if not daily.empty:
            future = daily[daily.date.dt.date >= pd.Timestamp.now(tz="Asia/Kolkata").date()].head(7)
            fig = go.Figure()
            fig.add_trace(go.Bar(x=future.date, y=future.get("precipitation_sum"), name="Provider precipitation (mm)", yaxis="y"))
            fig.add_trace(
                go.Scatter(
                    x=future.date,
                    y=future.get("precipitation_probability_max"),
                    name="Precipitation probability (%)",
                    yaxis="y2",
                    mode="lines+markers",
                )
            )
            fig.update_layout(
                title="Open-Meteo forecast (provider output)",
                yaxis={"title": "Precipitation (mm)"},
                yaxis2={"title": "Probability (%)", "overlaying": "y", "side": "right", "range": [0, 100]},
            )
            st.plotly_chart(fig, width="stretch")
            st.dataframe(future, width="stretch", hide_index=True)
        st.caption("Provider forecast and AI forecast are distinct outputs. Provider precipitation is not the V3 Transformer prediction.")

with modeltab:
    st.subheader("AI rainfall forecast — next 7 days")
    if not CKPT.exists():
        st.warning("V3 Transformer has not been trained yet. Run setup.bat, then train.bat. Live weather and station map work without training.")
    elif payload is None:
        st.warning("Live weather inputs are unavailable. Retry when the weather API is reachable.")
    else:
        try:
            ck, model = load_model()
            sid_map = {str(k): int(v) for k, v in ck["station_ids"].items()}
            if str(row.station_id) not in sid_map:
                st.info(
                    f"{row.station_name} ({row.station_id}) has observed records from {row.first_record} to {row.last_record}, "
                    "which ended before the 2022 Open-Meteo historical forecast archive, so it is not included in the trained V3 Transformer checkpoint. "
                    "Select one of the 7 active V3 stations (e.g., RAISEN (AWS), BARELI, UDAIPURA, SALWANI, BERASIA, BEGUMGANJ, GHAIRATGANJ) for AI forecasts and Explainable AI."
                )
            else:
                hist, future, station, fut_dates = make_live_tensors(payload, str(row.station_id), ck)
                with torch.no_grad():
                    logits, amount = model(hist, future, station)
                    probs = torch.sigmoid(logits).numpy().ravel()
                    conditional = np.expm1(np.maximum(0, amount.numpy().ravel()))
                    expected = probs * conditional
                forecast = pd.DataFrame(
                    {
                        "Date": fut_dates.date.values,
                        "Rain probability (%)": np.round(probs * 100, 1),
                        "Rain likely": probs >= 0.5,
                        "Conditional amount (mm)": np.round(conditional, 2),
                        "Expected rainfall (mm)": np.round(expected, 2),
                    }
                )
                a, b, c = st.columns(3)
                a.metric("Next-day rain probability", f"{probs[0]*100:.1f}%")
                b.metric("Next-day conditional amount", f"{conditional[0]:.2f} mm")
                c.metric("Next-day expected rainfall", f"{expected[0]:.2f} mm")
                st.dataframe(forecast, width="stretch", hide_index=True)
                chart = go.Figure()
                chart.add_trace(go.Bar(x=forecast["Date"], y=forecast["Expected rainfall (mm)"], name="V3 expected rainfall"))
                chart.add_trace(
                    go.Scatter(
                        x=forecast["Date"],
                        y=forecast["Rain probability (%)"],
                        name="Rain probability (%)",
                        yaxis="y2",
                        mode="lines+markers",
                    )
                )
                chart.update_layout(
                    title="V3 AI forecast",
                    yaxis={"title": "Expected rainfall (mm)"},
                    yaxis2={"title": "Probability (%)", "overlaying": "y", "side": "right", "range": [0, 100]},
                )
                st.plotly_chart(chart, width="stretch")

                st.subheader("Why did the model make its next-day prediction?")
                attrs = integrated_gradients(model, hist, future, station)
                hist_names = (
                    ["Past precipitation proxy", "History available"]
                    + METEO
                    + ["Day-of-year sin", "Day-of-year cos", "Month sin", "Month cos"]
                )
                fut_names = METEO + ["Day-of-year sin", "Day-of-year cos", "Month sin", "Month cos"]
                left, right = st.columns(2)
                with left:
                    st.markdown("**Rain occurrence attribution**")
                    summary = pd.DataFrame({"Feature": hist_names, "Attribution": attrs["occ_hist"]})
                    future_summary = pd.DataFrame(
                        {"Feature": ["Future " + x for x in fut_names], "Attribution": attrs["occ_future"]}
                    )
                    summary = pd.concat([summary, future_summary]).sort_values("Attribution")
                    figx = go.Figure(go.Bar(x=summary.Attribution, y=summary.Feature, orientation="h"))
                    figx.update_layout(xaxis_title="Absolute Integrated Gradients attribution")
                    st.plotly_chart(figx, width="stretch")
                with right:
                    st.markdown("**Conditional amount attribution**")
                    summary2 = pd.DataFrame({"Feature": hist_names, "Attribution": attrs["amt_hist"]})
                    future_summary2 = pd.DataFrame(
                        {"Feature": ["Future " + x for x in fut_names], "Attribution": attrs["amt_future"]}
                    )
                    summary2 = pd.concat([summary2, future_summary2]).sort_values("Attribution")
                    figy = go.Figure(go.Bar(x=summary2.Attribution, y=summary2.Feature, orientation="h"))
                    figy.update_layout(xaxis_title="Absolute Integrated Gradients attribution")
                    st.plotly_chart(figy, width="stretch")
                st.caption(
                    "Integrated Gradients measures model attribution, not causation. The historical precipitation input is a gridded provider estimate, "
                    "while the training target is the supplied station rainfall observation."
                )
                st.subheader("Validation metrics")
                st.json(ck["metrics"])
                st.caption(
                    f"Training samples: {ck['train_windows']} | Validation samples: {ck['validation_windows']} | "
                    f"Validation period: {ck['validation_start']} to {ck['validation_end']}"
                )
        except Exception as e:
            st.error(f"V3 AI inference could not be completed: {e}")
            st.exception(e)

st.divider()
st.caption(
    "Weather source: Open-Meteo Forecast API and Historical Forecast API. "
    "Check provider terms and attribution requirements before commercial deployment. "
    "Research prototype only; not an official warning service."
)
