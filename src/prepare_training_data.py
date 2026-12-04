"""
Download archived weather forecasts for the historical rainfall station coordinates.
This is intentionally forecast-archive data, not reanalysis: model inputs must resemble
weather forecasts that could have been available at prediction time.
"""
from pathlib import Path
import time, logging
import pandas as pd
import requests

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"
RAIN=DATA/"rainfall_daily_long.csv"
OUT=DATA/"v3_training_daily.csv"
URL="https://historical-forecast-api.open-meteo.com/v1/forecast"
DAILY=[
    "temperature_2m_mean","relative_humidity_2m_mean","dew_point_2m_mean",
    "pressure_msl_mean","wind_speed_10m_mean","cloud_cover_mean",
    "precipitation_probability_max","precipitation_sum"
]

def main():
    (ROOT/"logs").mkdir(parents=True,exist_ok=True)
    logging.basicConfig(filename=ROOT/"logs"/"v3_data_preparation.log",level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    rain=pd.read_csv(RAIN,parse_dates=["date"],dtype={"station_id":str})
    stations=rain.groupby(["station_id","station_name"],as_index=False).agg(
        latitude=("latitude","first"),longitude=("longitude","first"),
        first_date=("date","min"),last_date=("date","max"))
    all_weather=[]
    for i,row in stations.iterrows():
        sid=str(row.station_id)
        # Forecast archive begins around 2022; keep the historical observed-rainfall labels.
        start=max(pd.Timestamp(row.first_date),pd.Timestamp("2022-01-01"))
        end=min(pd.Timestamp(row.last_date),pd.Timestamp("2024-12-31"))
        if start>end: continue
        params={
            "latitude":float(row.latitude),"longitude":float(row.longitude),
            "start_date":start.strftime("%Y-%m-%d"),"end_date":end.strftime("%Y-%m-%d"),
            "daily":",".join(DAILY),"timezone":"Asia/Kolkata",
            "temperature_unit":"celsius","wind_speed_unit":"kmh","precipitation_unit":"mm"
        }
        logging.info("Downloading archived forecasts station=%s dates=%s..%s",sid,start,end)
        r=requests.get(URL,params=params,timeout=90)
        if not r.ok:
            raise RuntimeError(f"Historical Forecast API failed for {row.station_name} ({sid}): HTTP {r.status_code}: {r.text[:500]}")
        obj=r.json()
        if obj.get("error"):
            raise RuntimeError(f"Historical Forecast API error for {sid}: {obj.get('reason')}")
        daily=obj.get("daily",{})
        if not daily or "time" not in daily:
            raise RuntimeError(f"No daily forecast archive returned for station {sid}.")
        d=pd.DataFrame(daily).rename(columns={"time":"date"})
        d["date"]=pd.to_datetime(d["date"])
        d["station_id"]=sid
        d["station_name"]=row.station_name
        d["latitude"]=float(row.latitude); d["longitude"]=float(row.longitude)
        all_weather.append(d)
        print(f"[{i+1}/{len(stations)}] Downloaded {row.station_name}: {len(d)} days")
        time.sleep(1.0)
    if not all_weather:
        raise RuntimeError("No historical forecast data were downloaded.")
    weather=pd.concat(all_weather,ignore_index=True)
    # Rainfall labels come only from the user's supplied station observations.
    rain["station_id"]=rain["station_id"].astype(str)
    merged=weather.merge(
        rain[["station_id","date","rainfall_mm"]],
        on=["station_id","date"],how="left",validate="one_to_one"
    )
    merged=merged.sort_values(["station_id","date"])
    merged.to_csv(OUT,index=False)
    print(f"Saved {len(merged):,} rows to {OUT}")
    print("Coverage:",merged.date.min().date(),"to",merged.date.max().date())
    print("Stations:",merged.station_id.nunique())
    print("Rainfall label coverage:",f"{merged.rainfall_mm.notna().mean()*100:.1f}%")
    print("Note: Historical forecast archive is only available from around 2022; sample size is shorter than V2.")

if __name__=="__main__": main()
