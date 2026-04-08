#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_auc_score

ID_COL = "MstrRecNbrTxt"
FATAL_COUNT_COL = "NbrFatalitiesNmb"
INJ_COUNT_COL = "NbrInjuredNmb"
DATE_COL = "CollisionDte"
TIME_COL = "CollisionTimeTxt"
COUNTY_COL = "CountyStateCde"

USE_COLS = [
    ID_COL,
    COUNTY_COL,
    DATE_COL,
    TIME_COL,
    FATAL_COUNT_COL,
    INJ_COUNT_COL,
    "WeatherCde",
    "LightConditionCde",
    "TrafficwayTypeCde",
    "RelationToRoadCde",
    "RelationToJunctionCde",
    "IntersectionInd",
    "RouteSigningCde",
    "AreaDesignationCde",
    "CrashTypeCde",
    "MannerCollisionCde",
    "FirstHarmfulEventCde",
    "ConstructionMaintZoneCde",
    "ConstructionMaintZoneLocationCde",
    "WorkZoneTypeCde",
    "WorkersPresentCde",
    "CommercialInd",
    "SchoolBusCde",
    "HazMatInd",
    "HitRunInd",
    "InterchangeRelatedInd",
    "RolloverInd",
    "RoadSurfaceConditionCde",
]

CAT_BASE = [
    COUNTY_COL,
    "WeatherCde",
    "LightConditionCde",
    "TrafficwayTypeCde",
    "RelationToRoadCde",
    "RelationToJunctionCde",
    "IntersectionInd",
    "RouteSigningCde",
    "AreaDesignationCde",
    "CrashTypeCde",
    "MannerCollisionCde",
    "FirstHarmfulEventCde",
    "ConstructionMaintZoneCde",
    "ConstructionMaintZoneLocationCde",
    "WorkZoneTypeCde",
    "WorkersPresentCde",
    "CommercialInd",
    "SchoolBusCde",
    "HazMatInd",
    "HitRunInd",
    "InterchangeRelatedInd",
    "RolloverInd",
    "RoadSurfaceConditionCde",
    "season",
]

NUM_BASE = [
    "env_month",
    "env_dow",
    "env_hour",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_night",
    "is_peak",
]


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    dt = pd.to_datetime(out.get(DATE_COL), errors="coerce")
    hh = dt.dt.hour
    if TIME_COL in out.columns:
        hh2 = out[TIME_COL].astype(str).str.extract(r"^\s*(\d{1,2})\s*:", expand=False)
        hh2 = pd.to_numeric(hh2, errors="coerce")
        hh = hh2.fillna(hh)

    out["env_year"] = dt.dt.year.astype("Int64")
    out["env_month"] = dt.dt.month.astype("float32")
    out["env_dow"] = dt.dt.dayofweek.astype("float32")
    out["env_hour"] = hh.astype("float32")
    out["is_weekend"] = out["env_dow"].isin([5, 6]).astype("float32")
    out["hour_sin"] = np.sin(2 * np.pi * out["env_hour"].fillna(0) / 24.0).astype("float32")
    out["hour_cos"] = np.cos(2 * np.pi * out["env_hour"].fillna(0) / 24.0).astype("float32")
    out["dow_sin"] = np.sin(2 * np.pi * out["env_dow"].fillna(0) / 7.0).astype("float32")
    out["dow_cos"] = np.cos(2 * np.pi * out["env_dow"].fillna(0) / 7.0).astype("float32")
    out["is_night"] = ((out["env_hour"] <= 5) | (out["env_hour"] >= 20)).fillna(False).astype("float32")
    out["is_peak"] = (((out["env_hour"] >= 7) & (out["env_hour"] <= 9)) | ((out["env_hour"] >= 16) & (out["env_hour"] <= 18))).fillna(False).astype("float32")

    m = out["env_month"]
    out["season"] = np.select(
        [m.isin([12, 1, 2]), m.isin([3, 4, 5]), m.isin([6, 7, 8])],
        ["winter", "spring", "summer"],
        default="fall",
    )
    out.loc[m.isna(), "season"] = "unknown"
    return out


def make_target(df: pd.DataFrame) -> pd.Series:
    fat = pd.to_numeric(df.get(FATAL_COUNT_COL, 0), errors="coerce").fillna(0)
    inj = pd.to_numeric(df.get(INJ_COUNT_COL, 0), errors="coerce").fillna(0)
    return pd.Series(np.where(fat > 0, 2, np.where(inj > 0, 1, 0)), index=df.index, name="severity_target")


def read_data(path: str) -> pd.DataFrame:
    if path.endswith(".parquet"):
        try:
            return pd.read_parquet(path, columns=USE_COLS)
        except Exception:
            return pd.read_parquet(path)
    use = None
    try:
        use = USE_COLS
        return pd.read_csv(path, low_memory=False, usecols=lambda c: c in set(USE_COLS))
    except Exception:
        return pd.read_csv(path, low_memory=False)


def build_dataset(path: str, county_code: str | None = None, max_rows: int | None = None) -> pd.DataFrame:
    df = read_data(path)
    if county_code is not None and COUNTY_COL in df.columns:
        df = df[df[COUNTY_COL].astype(str).str.strip() == str(county_code)].copy()
    if max_rows is not None and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=42)

    df = add_time_features(df)
    df["severity_target"] = make_target(df)
    keep = [c for c in (CAT_BASE + NUM_BASE + ["env_year", "severity_target"]) if c in df.columns]
    df = df[keep].copy()

    # Keep only rows with a usable year and target.
    df = df[df["env_year"].notna()].copy()
    return df


def split_years(df: pd.DataFrame):
    years = sorted(int(y) for y in df["env_year"].dropna().unique())
    if len(years) < 3:
        raise ValueError(f"Need at least 3 distinct years, found {years}")
    train_years = years[:-2]
    val_year = years[-2]
    test_year = years[-1]
    return (
        df[df["env_year"].isin(train_years)].copy(),
        df[df["env_year"] == val_year].copy(),
        df[df["env_year"] == test_year].copy(),
        years,
    )


def downsample_training(train_df: pd.DataFrame, cap_rows: int) -> pd.DataFrame:
    if len(train_df) <= cap_rows:
        return train_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    parts = []
    classes = sorted(train_df["severity_target"].unique())
    per_class = max(cap_rows // max(1, len(classes)), 1)
    for cls in classes:
        g = train_df[train_df["severity_target"] == cls]
        n = min(len(g), per_class)
        parts.append(g.sample(n=n, random_state=42 + int(cls)))
    out = pd.concat(parts, ignore_index=True)
    if len(out) > cap_rows:
        out = out.sample(n=cap_rows, random_state=42)
    return out.sample(frac=1.0, random_state=42).reset_index(drop=True)


def fit_category_maps(train_df: pd.DataFrame, cat_cols: list[str]) -> dict[str, dict[str, int]]:
    maps: dict[str, dict[str, int]] = {}
    for c in cat_cols:
        vals = train_df[c].astype(str).fillna("NA").str.strip()
        counts = vals.value_counts(dropna=False)
        # collapse very rare values to reduce width and noise
        keep = set(counts[counts >= max(20, int(0.001 * len(train_df)))].index.tolist())
        uniq = [v for v in vals.unique().tolist() if v in keep]
        maps[c] = {v: i + 1 for i, v in enumerate(uniq)}
    return maps


def transform_frame(df: pd.DataFrame, cat_cols: list[str], num_cols: list[str], maps: dict[str, dict[str, int]], medians: dict[str, float]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for c in num_cols:
        s = pd.to_numeric(df[c], errors="coerce") if c in df.columns else pd.Series(np.nan, index=df.index)
        out[c] = s.fillna(medians.get(c, 0.0)).astype("float32")
    for c in cat_cols:
        s = df[c].astype(str).fillna("NA").str.strip() if c in df.columns else pd.Series("NA", index=df.index)
        m = maps[c]
        out[c] = s.map(m).fillna(0).astype("int32")
    return out


def metrics_block(y_true: np.ndarray, proba: np.ndarray, pred: np.ndarray) -> dict:
    out = {
        "macro_f1": float(f1_score(y_true, pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, pred, average="weighted")),
    }
    try:
        out["ovr_auc_macro"] = float(roc_auc_score(y_true, proba, multi_class="ovr", average="macro"))
    except Exception:
        out["ovr_auc_macro"] = None
    try:
        out["serious_auc"] = float(roc_auc_score((y_true >= 1).astype(int), proba[:, 1] + proba[:, 2]))
    except Exception:
        out["serious_auc"] = None
    try:
        out["fatal_auc"] = float(roc_auc_score((y_true == 2).astype(int), proba[:, 2]))
    except Exception:
        out["fatal_auc"] = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--outdir", default="severity_artifacts_fast_v2")
    ap.add_argument("--county-code", default=None)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--train-cap", type=int, default=120000)
    ap.add_argument("--n-estimators", type=int, default=220)
    ap.add_argument("--max-depth", type=int, default=18)
    ap.add_argument("--min-samples-leaf", type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = build_dataset(args.data, county_code=args.county_code, max_rows=args.max_rows)
    train_df, val_df, test_df, years = split_years(df)
    train_df = downsample_training(train_df, args.train_cap)

    feature_cols = [c for c in train_df.columns if c not in {"severity_target", "env_year"}]
    cat_cols = [c for c in CAT_BASE if c in feature_cols]
    num_cols = [c for c in NUM_BASE if c in feature_cols]

    medians = {c: float(pd.to_numeric(train_df[c], errors="coerce").median()) for c in num_cols}
    maps = fit_category_maps(train_df, cat_cols)

    X_train = transform_frame(train_df, cat_cols, num_cols, maps, medians)
    X_val = transform_frame(val_df, cat_cols, num_cols, maps, medians)
    X_test = transform_frame(test_df, cat_cols, num_cols, maps, medians)
    y_train = train_df["severity_target"].astype(int).to_numpy()
    y_val = val_df["severity_target"].astype(int).to_numpy()
    y_test = test_df["severity_target"].astype(int).to_numpy()

    clf = ExtraTreesClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        min_samples_leaf=args.min_samples_leaf,
        n_jobs=-1,
        random_state=42,
        class_weight="balanced_subsample",
    )
    clf.fit(X_train, y_train)

    val_proba = clf.predict_proba(X_val)
    test_proba = clf.predict_proba(X_test)
    val_pred = val_proba.argmax(axis=1)
    test_pred = test_proba.argmax(axis=1)

    metrics = {
        "years": years,
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "runtime_sec": round(time.time() - t0, 2),
        "feature_count": int(len(feature_cols)),
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "val": metrics_block(y_val, val_proba, val_pred),
        "test": metrics_block(y_test, test_proba, test_pred),
    }

    (outdir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.DataFrame(confusion_matrix(y_val, val_pred, labels=[0, 1, 2]), index=["PDO", "INJURY", "FATAL"], columns=["PDO", "INJURY", "FATAL"]).to_csv(outdir / "cm_val.csv")
    pd.DataFrame(confusion_matrix(y_test, test_pred, labels=[0, 1, 2]), index=["PDO", "INJURY", "FATAL"], columns=["PDO", "INJURY", "FATAL"]).to_csv(outdir / "cm_test.csv")

    for frame_df, proba, pred, name in [
        (val_df[["severity_target"]].copy(), val_proba, val_pred, "val_predictions.csv"),
        (test_df[["severity_target"]].copy(), test_proba, test_pred, "test_predictions.csv"),
    ]:
        frame_df["pred_class"] = pred
        frame_df["p_pdo"] = proba[:, 0]
        frame_df["p_injury"] = proba[:, 1]
        frame_df["p_fatal"] = proba[:, 2]
        frame_df.to_csv(outdir / name, index=False)

    (outdir / "classification_report_val.txt").write_text(classification_report(y_val, val_pred, target_names=["PDO", "INJURY", "FATAL"], digits=4))
    (outdir / "classification_report_test.txt").write_text(classification_report(y_test, test_pred, target_names=["PDO", "INJURY", "FATAL"], digits=4))

    print(json.dumps(metrics, indent=2))
    print(f"[ok] wrote artifacts to {outdir.resolve()}")


if __name__ == "__main__":
    main()
