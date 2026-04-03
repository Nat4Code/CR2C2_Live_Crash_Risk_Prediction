#!/usr/bin/env python3
"""
build_environment_features.py

Goal:
  Create a crash-level dataframe (1 row per MstrRecNbrTxt) that contains ONLY
  environment-like features:
    - time (hour, day of week, month, weekend, etc.)
    - weather/light conditions
    - geography (lat/lon + optional coarse bins)
    - roadway/trafficway/workzone-related coded fields (as proxies for environment)

Inputs (expected):
  - ./collision_rural_county.csv   (comma-separated)
  - ./primary/*.txt               (pipe-delimited, quoted)
  - ./support/*.txt               (pipe-delimited, quoted)
  - ./lookup/*.txt                (pipe-delimited, quoted; optional decoding)

Outputs:
  - ./environment_features.parquet
  - ./environment_features.csv

Notes:
  - This script intentionally keeps EVERYTHING at crash-level to avoid unit/person
    multiplication.
  - Supporting tables are aggregated to crash-level by making "has_*" flags and
    count features for coded columns.

Run:
  python3 build_environment_features.py

Optional environment variables:
  PRIMARY_DIR=primary SUPPORT_DIR=support LOOKUP_DIR=lookup
"""

from __future__ import annotations

import os
import re
import glob
import json
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ----------------------------
# Config
# ----------------------------

PRIMARY_DIR = os.getenv("PRIMARY_DIR", "primary")
SUPPORT_DIR = os.getenv("SUPPORT_DIR", "support")
LOOKUP_DIR  = os.getenv("LOOKUP_DIR", "lookup")
COLLISION_CSV = "collision_rural_county.csv"

OUT_PARQUET = "environment_features.parquet"
OUT_CSV = "environment_features.csv"

# For factor-like tables, one-hot can explode. Keep only top-K most frequent codes per column.
TOPK_PER_CODE_COL = 50

# Coarse geo bins (approx). Adjust if desired.
LAT_BIN_DEG = 0.05
LON_BIN_DEG = 0.05

# Columns we consider "targets" (not used as features, but we keep them for your modeling)
TARGET_COLS = [
    "NbrFatalitiesNmb",
    "NbrInjuredNmb",
    "NbrNonInjuredNmb",
    "FatalitiesInd",
    "InjuredTransInd",
    "HitRunInd",
]


# ----------------------------
# I/O helpers
# ----------------------------

def read_pipe_table(path: str) -> pd.DataFrame:
    """
    TITAN .txt files appear to be pipe-delimited with quotes around many fields.
    """
    return pd.read_csv(
        path,
        sep="|",
        engine="python",
        dtype=str,          # keep as str first; we cast later
        na_values=["", " ", "  ", "   ", "NULL", "null"],
        keep_default_na=True,
    )

def safe_to_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")

def normalize_colname(c: str) -> str:
    return c.strip()

def list_txt_files(folder: str) -> List[str]:
    if not os.path.isdir(folder):
        return []
    return sorted(glob.glob(os.path.join(folder, "*.txt")))


# ----------------------------
# Environment column logic
# ----------------------------

def pick_environment_columns_collision(df: pd.DataFrame) -> List[str]:
    """
    From collision table / collision_rural_county.csv pick columns that plausibly
    describe environment at crash time:
      - time/date
      - location
      - weather/light
      - roadway/trafficway/workzone/construction/area
    """
    candidates = []
    # strong signals by name pattern
    patterns = [
        r"CollisionDte",
        r"CollisionTime",
        r"NotifiedDte",
        r"ArrivedDte",
        r"LatDecimalNmb",
        r"LongDecimalNmb",
        r"WeatherCde",
        r"LightConditionCde",
        r"AreaDesignationCde",
        r"TrafficwayTypeCde",
        r"SurfCond",              # sometimes "SurfCondCde"
        r"Road",                  # broad: "RelationToRoadCde", "Rdwy..."
        r"Rdwy",
        r"RouteSigningCde",
        r"WorkZone",
        r"WorkersPresentCde",
        r"ConstructionMaintZone",
        r"IntersectionInd",
        r"RelationToJunctionCde",
        r"RelationToRoadCde",
        r"MileMarkNmb",
        r"MilesFeetCde",
        r"CountyStateCde",
        r"CityCde",
    ]
    rx = re.compile("|".join(patterns), re.IGNORECASE)
    for c in df.columns:
        if rx.search(c):
            candidates.append(c)

    # Keep identifiers + targets handled elsewhere
    candidates = [c for c in candidates if c != "MstrRecNbrTxt"]
    # Ensure unique, stable ordering
    return sorted(set(candidates), key=lambda x: list(df.columns).index(x))


def is_environmentish_column(col: str) -> bool:
    """
    For supporting tables: choose columns that likely refer to environment rather than driver behavior.
    We err on the side of including roadway/condition-related coded fields and indicators.
    """
    c = col.lower()
    # always ignore IDs (handled separately)
    if c in {"mstrrecnbrtxt", "unitidnmb", "personidnmb"}:
        return False

    # typical "coded field" suffixes
    if c.endswith("cde") or c.endswith("ind"):
        # filter out clearly non-environment personal/behavioral buckets
        bad = [
            "alcohol", "drug", "violation", "speed", "aggressive", "distract",
            "seatbelt", "restraint", "helmet", "license", "fault", "charge",
        ]
        if any(b in c for b in bad):
            return False

        good = [
            "weather", "light", "road", "rdwy", "surface", "surf", "alignment",
            "junction", "intersection", "trafficway", "workzone", "construction",
            "zone", "signal", "sign", "route", "shoulder", "median", "curve",
            "grade", "lane", "bridge", "rail", "animal", "debris", "ice", "snow",
            "fog", "rain", "wind",
        ]
        return any(g in c for g in good)

    # also allow some non-coded numeric environment columns
    good_numeric = ["lat", "long", "mile", "mm", "dist", "speedlimit"]
    return any(g in c for g in good_numeric)


def derive_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive hour, day-of-week, month, weekend, and "night-ish" flags from CollisionDte/CollisionTimeTxt.
    Uses CollisionDte if parseable; otherwise tries CollisionTimeTxt.
    """
    out = df.copy()

    # parse datetime from CollisionDte if available
    if "CollisionDte" in out.columns:
        out["CollisionDte_parsed"] = pd.to_datetime(out["CollisionDte"], errors="coerce")
    else:
        out["CollisionDte_parsed"] = pd.NaT

    # if CollisionDte missing but time exists, we still can parse hour
    if "CollisionTimeTxt" in out.columns:
        # CollisionTimeTxt looks like "06:27"
        hh = out["CollisionTimeTxt"].astype(str).str.extract(r"^\s*(\d{1,2})\s*:", expand=False)
        out["time_hour_from_txt"] = pd.to_numeric(hh, errors="coerce")
    else:
        out["time_hour_from_txt"] = np.nan

    out["env_hour"] = out["CollisionDte_parsed"].dt.hour
    out["env_dow"]  = out["CollisionDte_parsed"].dt.dayofweek  # Mon=0
    out["env_month"] = out["CollisionDte_parsed"].dt.month
    out["env_year"]  = out["CollisionDte_parsed"].dt.year

    # fill env_hour if datetime missing but time text present
    out["env_hour"] = out["env_hour"].fillna(out["time_hour_from_txt"])

    out["env_is_weekend"] = out["env_dow"].isin([5, 6]).astype("Int64")

    # crude "night" flag (adjust as you like)
    out["env_is_night"] = (
        (out["env_hour"] >= 20) | (out["env_hour"] <= 5)
    ).astype("Int64")

    # drop helper
    out = out.drop(columns=[c for c in ["time_hour_from_txt"] if c in out.columns])
    return out


def derive_geo_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "LatDecimalNmb" in out.columns:
        out["LatDecimalNmb"] = safe_to_numeric(out["LatDecimalNmb"])
    if "LongDecimalNmb" in out.columns:
        out["LongDecimalNmb"] = safe_to_numeric(out["LongDecimalNmb"])

    if "LatDecimalNmb" in out.columns and "LongDecimalNmb" in out.columns:
        out["env_lat_bin"] = (np.floor(out["LatDecimalNmb"] / LAT_BIN_DEG) * LAT_BIN_DEG).round(4)
        out["env_lon_bin"] = (np.floor(out["LongDecimalNmb"] / LON_BIN_DEG) * LON_BIN_DEG).round(4)

        # Optional: simple geohash-like string bin
        out["env_geo_cell"] = (
            out["env_lat_bin"].astype(str) + "_" + out["env_lon_bin"].astype(str)
        )

    return out


# ----------------------------
# Lookup decoding (best-effort)
# ----------------------------

def load_lookup_tables(lookup_dir: str) -> Dict[str, pd.DataFrame]:
    """
    Loads all lookup txt files into a dict keyed by filename stem.
    Script does not assume exact schema—decoding is "best-effort".
    """
    lookups = {}
    for p in list_txt_files(lookup_dir):
        stem = os.path.splitext(os.path.basename(p))[0]
        try:
            df = read_pipe_table(p)
            df.columns = [normalize_colname(c) for c in df.columns]
            lookups[stem] = df
        except Exception:
            continue
    return lookups


def best_effort_decode_codes(df: pd.DataFrame, lookups: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Attempts to decode common coded columns using any lookup table that contains:
      - a column that looks like the code column (exact match), and
      - a "description/name" column.
    If it can’t confidently decode, it leaves the original code.
    """
    out = df.copy()

    # candidate description column names in lookups
    desc_candidates = ["DescTxt", "DescriptionTxt", "NameTxt", "LongDescTxt", "ShortDescTxt", "CodeDescTxt"]

    # build an index of lookup tables by the set of their columns
    lookup_items = list(lookups.items())

    for col in out.columns:
        if not (col.endswith("Cde") or col.endswith("Ind")):
            continue
        # don't decode indicators (Y/N) generally
        if col.endswith("Ind"):
            continue

        # try to find a lookup that has this code column
        decoded = False
        for stem, lk in lookup_items:
            if col not in lk.columns:
                continue
            desc_col = None
            for dc in desc_candidates:
                if dc in lk.columns:
                    desc_col = dc
                    break
            # also accept anything ending with "NameTxt" or "DescTxt"
            if desc_col is None:
                for c2 in lk.columns:
                    if c2.lower().endswith("nametxt") or c2.lower().endswith("desctxt"):
                        desc_col = c2
                        break
            if desc_col is None:
                continue

            # merge decode
            key = col
            lk_small = lk[[key, desc_col]].drop_duplicates()
            lk_small = lk_small.rename(columns={desc_col: f"{col}_desc"})
            out = out.merge(lk_small, how="left", on=key)
            decoded = True
            break

        # if no decode found, do nothing
        _ = decoded

    return out


# ----------------------------
# Supporting tables aggregation
# ----------------------------

def aggregate_support_table_to_crash_level(path: str) -> Optional[pd.DataFrame]:
    """
    Read a supporting table and aggregate environment-ish columns to 1 row per crash:
      - For indicator columns: create has_{col} = any(value not null/blank/0)
      - For coded columns: create multi-hot for top-K codes and also n_unique_{col}
    """
    try:
        raw = read_pipe_table(path)
    except Exception:
        return None

    raw.columns = [normalize_colname(c) for c in raw.columns]
    if "MstrRecNbrTxt" not in raw.columns:
        return None

    # Keep only environment-ish columns
    env_cols = [c for c in raw.columns if is_environmentish_column(c)]
    if not env_cols:
        # still return a presence flag for the table
        base = raw[["MstrRecNbrTxt"]].drop_duplicates()
        stem = os.path.splitext(os.path.basename(path))[0]
        base[f"has_table_{stem}"] = 1
        return base

    df = raw[["MstrRecNbrTxt"] + env_cols].copy()

    # normalize blanks
    for c in env_cols:
        df[c] = df[c].astype(str).str.strip()
        df.loc[df[c].isin(["", "nan", "None", "NULL", "null"]), c] = np.nan

    groups = []
    stem = os.path.splitext(os.path.basename(path))[0]

    # a flag that this table had at least one row for the crash
    gsize = df.groupby("MstrRecNbrTxt", dropna=False).size().rename(f"{stem}_n_rows").reset_index()
    groups.append(gsize)

    # indicator-style columns
    ind_cols = [c for c in env_cols if c.endswith("Ind")]
    if ind_cols:
        tmp = df[["MstrRecNbrTxt"] + ind_cols].copy()
        for c in ind_cols:
            # treat any non-null as "present"
            tmp[f"{stem}_has_{c}"] = tmp[c].notna().astype(int)
        agg = tmp.groupby("MstrRecNbrTxt")[[f"{stem}_has_{c}" for c in ind_cols]].max().reset_index()
        groups.append(agg)

    # coded columns (Cde)
    cde_cols = [c for c in env_cols if c.endswith("Cde")]
    for c in cde_cols:
        sub = df[["MstrRecNbrTxt", c]].dropna()
        if sub.empty:
            continue

        # unique count per crash
        nunq = sub.groupby("MstrRecNbrTxt")[c].nunique().rename(f"{stem}_n_unique_{c}").reset_index()
        groups.append(nunq)

        # top-K codes global, then multi-hot per crash
        top_codes = (
            sub[c].value_counts(dropna=True).head(TOPK_PER_CODE_COL).index.tolist()
        )
        sub2 = sub[sub[c].isin(top_codes)].copy()
        if sub2.empty:
            continue
        sub2["val"] = 1
        pivot = (
            sub2.pivot_table(index="MstrRecNbrTxt", columns=c, values="val", aggfunc="max", fill_value=0)
        )
        pivot.columns = [f"{stem}_{c}__{str(code)}" for code in pivot.columns]
        pivot = pivot.reset_index()
        groups.append(pivot)

    if not groups:
        return None

    # merge all group frames on crash id
    out = groups[0]
    for g in groups[1:]:
        out = out.merge(g, on="MstrRecNbrTxt", how="outer")

    # ensure numeric columns are numeric where appropriate
    for c in out.columns:
        if c == "MstrRecNbrTxt":
            continue
        if out[c].dtype == object:
            s = out[c]
            # If most values look numeric, convert; else leave as-is
            sample = pd.to_numeric(s.dropna().head(200), errors="coerce")
            if len(sample) > 0 and (sample.notna().mean() > 0.90):
                out[c] = pd.to_numeric(s, errors="coerce")
        else:
            out[c] = pd.to_numeric(out[c], errors="coerce")

    return out


# ----------------------------
# Main
# ----------------------------

def main() -> None:
    if not os.path.exists(COLLISION_CSV):
        raise FileNotFoundError(f"Missing {COLLISION_CSV} in current directory.")

    # 1) Load crash-level collision file (already rural filtered)
    collision = pd.read_csv(COLLISION_CSV, dtype=str)
    collision.columns = [normalize_colname(c) for c in collision.columns]

    if "MstrRecNbrTxt" not in collision.columns:
        raise ValueError("collision_rural_county.csv must contain MstrRecNbrTxt")

    # 2) Select environment-ish columns from collision + keep targets
    env_cols_collision = pick_environment_columns_collision(collision)
    keep_cols = ["MstrRecNbrTxt"] + env_cols_collision
    for t in TARGET_COLS:
        if t in collision.columns and t not in keep_cols:
            keep_cols.append(t)

    base = collision[keep_cols].copy()

    # 3) Cast obvious numeric targets where possible
    for t in TARGET_COLS:
        if t in base.columns:
            base[t] = safe_to_numeric(base[t])

    # 4) Derived time + geo features
    base = derive_time_features(base)
    base = derive_geo_features(base)

    # 5) Aggregate environment-ish fields from supporting tables
    support_files = list_txt_files(SUPPORT_DIR)
    support_aggs = []
    for p in support_files:
        agg = aggregate_support_table_to_crash_level(p)
        if agg is not None:
            support_aggs.append(agg)

    # merge all support aggregates into base
    df = base.drop_duplicates(subset=["MstrRecNbrTxt"]).copy()
    for agg in support_aggs:
        df = df.merge(agg, on="MstrRecNbrTxt", how="left")

    # 6) Optional: best-effort decoding using lookup tables (adds *_desc columns)
    lookups = load_lookup_tables(LOOKUP_DIR)
    if lookups:
        df = best_effort_decode_codes(df, lookups)

    # 7) Final: keep ONLY environment features + targets + crash id
    # Environment features are everything except targets and non-env administrative IDs.
    # We *intentionally* drop agency tracking, etc. If you want them, comment out the drop list.
    drop_non_env_admin = [c for c in df.columns if c.lower().startswith("agency")]
    drop_non_env_admin += [c for c in df.columns if c.lower().endswith("uid")]  # e.g. CollisionUID
    drop_non_env_admin = [c for c in drop_non_env_admin if c in df.columns]

    df = df.drop(columns=drop_non_env_admin, errors="ignore")

    # reorder: id, targets, then features
    cols = ["MstrRecNbrTxt"] + [c for c in TARGET_COLS if c in df.columns]
    cols += [c for c in df.columns if c not in cols]
    df = df[cols]

    # 8) Save
    df.to_parquet(OUT_PARQUET, index=False)
    df.to_csv(OUT_CSV, index=False)

    print(f"[ok] rows={len(df):,} cols={df.shape[1]:,}")
    print(f"[ok] wrote: {OUT_PARQUET}")
    print(f"[ok] wrote: {OUT_CSV}")

    # small schema summary
    summary = {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "targets_present": [c for c in TARGET_COLS if c in df.columns],
        "example_columns": df.columns[:40].tolist(),
    }
    print("[info] schema:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()