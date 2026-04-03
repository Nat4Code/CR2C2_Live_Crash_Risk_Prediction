#!/usr/bin/env python3
"""
build_county_hotspot_4hour_panel.py

Build a county-hotspot-4hour panel for one county from TITAN crash data.

Rows:
    one row per (time_bin_4h, hotspot_id)

Labels:
    has_crash
    has_serious_crash   # injury or fatality occurred in any crash in the bin

Hotspots:
    fitted via MiniBatchKMeans on training crashes only (years <= train_end_year)

Weather:
    fetched hourly once for county centroid from Open-Meteo historical API
    then aggregated to 4-hour bins

Run:
  python3 build_county_hotspot_4hour_panel.py \
    --collision collision_rural_county.csv \
    --out county_hotspot_4h_panel_blount.parquet \
    --county-code 09 \
    --county-name "Blount"
"""

from __future__ import annotations

import argparse
import numpy as np
import pandas as pd
import requests
from sklearn.cluster import MiniBatchKMeans


OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000.0
    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
    return R * c


def four_hour_block(hour: int) -> str:
    if pd.isna(hour):
        return "unknown"
    hour = int(hour)
    lo = (hour // 4) * 4
    hi = lo + 3
    return f"{lo:02d}-{hi:02d}"


def season_from_month(m):
    if pd.isna(m):
        return "unknown"
    m = int(m)
    if m in [12, 1, 2]:
        return "winter"
    if m in [3, 4, 5]:
        return "spring"
    if m in [6, 7, 8]:
        return "summer"
    return "fall"


def weather_condition_code(weather_code: float) -> int:
    """
    Numeric weather condition buckets from Open-Meteo / WMO style codes.
    0 clear
    1 cloudy
    2 fog
    3 drizzle
    4 rain
    5 snow
    6 shower
    7 thunder
    8 other
    """
    if pd.isna(weather_code):
        return 8
    c = int(weather_code)
    if c == 0:
        return 0
    if c in [1, 2, 3]:
        return 1
    if c in [45, 48]:
        return 2
    if c in [51, 53, 55, 56, 57]:
        return 3
    if c in [61, 63, 65, 66, 67]:
        return 4
    if c in [71, 73, 75, 77, 85, 86]:
        return 5
    if c in [80, 81, 82]:
        return 6
    if c in [95, 96, 99]:
        return 7
    return 8


def light_period_code(hour: float) -> int:
    """
    Approximate light period from local hour.
    0 night
    1 twilight
    2 daylight
    """
    if pd.isna(hour):
        return 0
    h = int(hour)
    if 6 <= h <= 7 or 18 <= h <= 19:
        return 1
    if 8 <= h <= 17:
        return 2
    return 0


def visibility_context_code(light_code: int, weather_cond_code: int) -> int:
    """
    Combined numeric visibility/light context:
    0 night_clearish
    1 twilight_clearish
    2 daylight_clearish
    3 cloudy
    4 fog
    5 precip
    6 storm
    7 unknown/other
    """
    if weather_cond_code == 2:
        return 4
    if weather_cond_code in [3, 4, 5, 6]:
        return 5
    if weather_cond_code == 7:
        return 6
    if weather_cond_code == 1:
        return 3
    if weather_cond_code == 0:
        if light_code == 0:
            return 0
        if light_code == 1:
            return 1
        if light_code == 2:
            return 2
    return 7


def fetch_open_meteo_hourly(lat: float, lon: float, start_date: str, end_date: str) -> pd.DataFrame:
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "timezone": "America/New_York",
        "hourly": ",".join([
            "temperature_2m",
            "relative_humidity_2m",
            "dew_point_2m",
            "apparent_temperature",
            "precipitation",
            "rain",
            "snowfall",
            "snow_depth",
            "weather_code",
            "surface_pressure",
            "cloud_cover",
            "wind_speed_10m",
            "wind_direction_10m",
            "wind_gusts_10m",
        ]),
    }
    r = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=120)
    r.raise_for_status()
    js = r.json()
    hourly = js["hourly"]
    out = pd.DataFrame(hourly)
    out["ts_hour"] = pd.to_datetime(out["time"])
    out = out.drop(columns=["time"])
    return out


def aggregate_weather_to_4h(hourly_weather: pd.DataFrame) -> pd.DataFrame:
    w = hourly_weather.copy()
    w["ts_bin"] = w["ts_hour"].dt.floor("4h")
    w["hour"] = w["ts_hour"].dt.hour

    w["weather_condition_code_hour"] = w["weather_code"].apply(weather_condition_code)
    w["light_period_code_hour"] = w["hour"].apply(light_period_code)
    w["visibility_context_code_hour"] = [
        visibility_context_code(lc, wc)
        for lc, wc in zip(w["light_period_code_hour"], w["weather_condition_code_hour"])
    ]

    agg = (
        w.groupby("ts_bin", as_index=False)
        .agg(
            temperature_2m=("temperature_2m", "mean"),
            relative_humidity_2m=("relative_humidity_2m", "mean"),
            dew_point_2m=("dew_point_2m", "mean"),
            apparent_temperature=("apparent_temperature", "mean"),
            precipitation=("precipitation", "sum"),
            rain=("rain", "sum"),
            snowfall=("snowfall", "sum"),
            snow_depth=("snow_depth", "max"),
            weather_code=("weather_code", "median"),
            surface_pressure=("surface_pressure", "mean"),
            cloud_cover=("cloud_cover", "mean"),
            wind_speed_10m=("wind_speed_10m", "mean"),
            wind_direction_10m=("wind_direction_10m", "mean"),
            wind_gusts_10m=("wind_gusts_10m", "max"),
            weather_condition_code=("weather_condition_code_hour", lambda s: s.mode().iloc[0] if len(s.mode()) else 8),
            light_period_code=("light_period_code_hour", lambda s: s.mode().iloc[0] if len(s.mode()) else 0),
            visibility_context_code=("visibility_context_code_hour", lambda s: s.mode().iloc[0] if len(s.mode()) else 7),
        )
    )
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--collision", default="collision_rural_county.csv")
    ap.add_argument("--out", default="county_hotspot_4h_panel_blount.parquet")
    ap.add_argument("--county-code", default="09")
    ap.add_argument("--county-name", default="Blount")
    ap.add_argument("--train-end-year", type=int, default=2023)
    ap.add_argument("--hotspot-k", type=int, default=20)
    ap.add_argument("--min-hotspot-crashes", type=int, default=10)
    args = ap.parse_args()

    df = pd.read_csv(args.collision, dtype=str)
    df["CountyStateCde"] = df["CountyStateCde"].astype(str).str.strip()
    df["CollisionDte"] = pd.to_datetime(df["CollisionDte"], errors="coerce")
    df["NbrInjuredNmb"] = pd.to_numeric(df.get("NbrInjuredNmb"), errors="coerce").fillna(0)
    df["NbrFatalitiesNmb"] = pd.to_numeric(df.get("NbrFatalitiesNmb"), errors="coerce").fillna(0)
    df["LatDecimalNmb"] = pd.to_numeric(df.get("LatDecimalNmb"), errors="coerce")
    df["LongDecimalNmb"] = pd.to_numeric(df.get("LongDecimalNmb"), errors="coerce")

    county_df = df[df["CountyStateCde"] == str(args.county_code)].copy()
    if county_df.empty:
        raise ValueError(f"No rows found for CountyStateCde={args.county_code}.")

    county_df["year"] = county_df["CollisionDte"].dt.year
    county_df["ts_bin"] = county_df["CollisionDte"].dt.floor("4h")

    coords_all = county_df[["LatDecimalNmb", "LongDecimalNmb"]].dropna()
    county_centroid_lat = coords_all["LatDecimalNmb"].mean()
    county_centroid_lon = coords_all["LongDecimalNmb"].mean()

    train_crashes = county_df[county_df["year"] <= args.train_end_year].dropna(
        subset=["LatDecimalNmb", "LongDecimalNmb"]
    ).copy()

    if len(train_crashes) < max(args.hotspot_k, args.min_hotspot_crashes):
        raise ValueError(
            f"Not enough training crashes with coordinates in county {args.county_name} "
            f"to fit {args.hotspot_k} hotspots."
        )

    km = MiniBatchKMeans(
        n_clusters=args.hotspot_k,
        random_state=0,
        batch_size=1000,
        n_init="auto",
        reassignment_ratio=0.01,
    )
    km.fit(train_crashes[["LatDecimalNmb", "LongDecimalNmb"]].to_numpy())

    county_with_coords = county_df.dropna(subset=["LatDecimalNmb", "LongDecimalNmb"]).copy()
    county_with_coords["hotspot_id"] = km.predict(
        county_with_coords[["LatDecimalNmb", "LongDecimalNmb"]].to_numpy()
    )

    train_hotspots = county_with_coords[county_with_coords["year"] <= args.train_end_year].copy()
    hotspot_counts = train_hotspots["hotspot_id"].value_counts().sort_values(ascending=False)

    hotspot_meta = pd.DataFrame({
        "hotspot_id": np.arange(args.hotspot_k, dtype=int),
        "hotspot_center_lat": km.cluster_centers_[:, 0],
        "hotspot_center_lon": km.cluster_centers_[:, 1],
    })
    hotspot_meta["hotspot_n_crashes_train"] = hotspot_meta["hotspot_id"].map(hotspot_counts).fillna(0).astype(int)
    total_train_hotspot_crashes = max(int(hotspot_meta["hotspot_n_crashes_train"].sum()), 1)
    hotspot_meta["hotspot_share_train"] = hotspot_meta["hotspot_n_crashes_train"] / total_train_hotspot_crashes
    hotspot_meta = hotspot_meta.sort_values("hotspot_n_crashes_train", ascending=False).reset_index(drop=True)
    hotspot_meta["hotspot_rank_train"] = np.arange(1, len(hotspot_meta) + 1)
    hotspot_meta["dist_hotspot_to_county_centroid_m"] = haversine_m(
        hotspot_meta["hotspot_center_lat"].to_numpy(),
        hotspot_meta["hotspot_center_lon"].to_numpy(),
        county_centroid_lat,
        county_centroid_lon,
    ).astype(np.float32)

    county_with_coords["has_crash"] = 1
    county_with_coords["has_serious_crash"] = (
        (county_with_coords["NbrInjuredNmb"] > 0) | (county_with_coords["NbrFatalitiesNmb"] > 0)
    ).astype(int)

    hotspot_bin = (
        county_with_coords.groupby(["ts_bin", "hotspot_id"], as_index=False)
        .agg(
            has_crash=("has_crash", "max"),
            has_serious_crash=("has_serious_crash", "max"),
            n_crashes=("MstrRecNbrTxt", "count"),
            n_serious=("has_serious_crash", "sum"),
        )
    )

    start_ts = county_df["ts_bin"].min()
    end_ts = county_df["ts_bin"].max()
    bin_grid = pd.DataFrame({"ts_bin": pd.date_range(start_ts, end_ts, freq="4h")})
    hotspot_grid = pd.DataFrame({"hotspot_id": np.arange(args.hotspot_k, dtype=int)})

    panel = bin_grid.merge(hotspot_grid, how="cross")
    panel = panel.merge(hotspot_bin, on=["ts_bin", "hotspot_id"], how="left")

    for c in ["has_crash", "has_serious_crash", "n_crashes", "n_serious"]:
        panel[c] = panel[c].fillna(0)

    weather_hourly = fetch_open_meteo_hourly(
        county_centroid_lat,
        county_centroid_lon,
        start_date=panel["ts_bin"].min().date().isoformat(),
        end_date=panel["ts_bin"].max().date().isoformat(),
    )
    weather_4h = aggregate_weather_to_4h(weather_hourly)
    panel = panel.merge(weather_4h, on="ts_bin", how="left")

    panel["year"] = panel["ts_bin"].dt.year
    panel["month"] = panel["ts_bin"].dt.month
    panel["dow"] = panel["ts_bin"].dt.dayofweek
    panel["hour"] = panel["ts_bin"].dt.hour
    panel["is_weekend"] = panel["dow"].isin([5, 6]).astype(int)
    panel["time_block"] = panel["hour"].apply(four_hour_block)
    panel["is_am_peak"] = panel["time_block"].isin(["08-11"]).astype(int)
    panel["is_pm_peak"] = panel["time_block"].isin(["16-19"]).astype(int)
    panel["season"] = panel["month"].apply(season_from_month)

    panel = panel.merge(hotspot_meta, on="hotspot_id", how="left")
    panel["county_name"] = args.county_name
    panel["county_code"] = str(args.county_code)
    panel["county_centroid_lat"] = county_centroid_lat
    panel["county_centroid_lon"] = county_centroid_lon

    panel.to_parquet(args.out, index=False)
    print(f"[ok] wrote {args.out}")
    print(panel.head())
    print(panel[["has_crash", "has_serious_crash"]].mean())


if __name__ == "__main__":
    main()