from datetime import datetime
import requests
import pandas as pd

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
TIMEOUT = 25

def fetch_live_weather(latitude, longitude, forecast_days=7):
    params = {
        "latitude": float(latitude),
        "longitude": float(longitude),
        "current": ",".join([
            "temperature_2m","relative_humidity_2m","apparent_temperature",
            "is_day","precipitation","rain","showers","weather_code",
            "cloud_cover","pressure_msl","surface_pressure","wind_speed_10m",
            "wind_direction_10m","wind_gusts_10m"
        ]),
        "hourly": ",".join([
            "temperature_2m","relative_humidity_2m","dew_point_2m",
            "precipitation_probability","precipitation","rain","pressure_msl",
            "wind_speed_10m","wind_direction_10m","cloud_cover"
        ]),
        "daily": ",".join([
            "weather_code","temperature_2m_max","temperature_2m_min",
            "temperature_2m_mean","relative_humidity_2m_mean","dew_point_2m_mean",
            "pressure_msl_mean","wind_speed_10m_max","wind_speed_10m_mean",
            "cloud_cover_mean","precipitation_sum","rain_sum",
            "precipitation_probability_max","precipitation_probability_mean","sunrise","sunset"
        ]),
        "forecast_days": int(forecast_days),
        "past_days": 30,
        "timezone": "Asia/Kolkata",
        "temperature_unit": "celsius",
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm"
    }
    response=requests.get(FORECAST_URL,params=params,timeout=TIMEOUT,verify=True)
    response.raise_for_status()
    payload=response.json()
    if payload.get("error"):
        raise RuntimeError(payload.get("reason","Weather API returned an error"))
    return payload

def daily_frame(payload):
    daily=payload.get("daily",{})
    if not daily or "time" not in daily:
        return pd.DataFrame()
    return pd.DataFrame(daily).rename(columns={"time":"date"}).assign(
        date=lambda d:pd.to_datetime(d["date"])
    )

def current_snapshot(payload):
    current=payload.get("current",{})
    units=payload.get("current_units",{})
    return {
        "time":current.get("time"),
        "temperature":(current.get("temperature_2m"),units.get("temperature_2m","°C")),
        "humidity":(current.get("relative_humidity_2m"),units.get("relative_humidity_2m","%")),
        "precipitation":(current.get("precipitation"),units.get("precipitation","mm")),
        "pressure":(current.get("pressure_msl"),units.get("pressure_msl","hPa")),
        "wind":(current.get("wind_speed_10m"),units.get("wind_speed_10m","km/h")),
        "cloud":(current.get("cloud_cover"),units.get("cloud_cover","%")),
        "weather_code":current.get("weather_code")
    }
