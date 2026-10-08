# CR2C2 Crash-Risk Prediction

**Four-hour hotspot risk modeling, crash-severity classification, and interactive maps for rural Tennessee.**

Developed for the [2026 Data Competition for an Efficient Transportation Design at the University of Tennessee, Knoxville](https://ctr.utk.edu/2026-data-competition/), organized by the Center for Regional and Rural Connected Communities (CR2C2) with support from Honda.

The project asks a practical question: **where and when should limited road-safety resources receive closer attention?** It combines historical crash records, weather, spatial clustering, and time-dependent features to estimate risk and present the results in a format people can inspect.

The repository contains two distinct modeling tasks:

- **Hotspot risk:** estimate whether a crash, or an injury/fatality crash, occurs within a geographic hotspot during a four-hour window.
- **Crash severity:** classify an observed crash as property-damage-only, injury, or fatal using the available crash-record attributes.

The current implementation is a historical research prototype. The repository name reflects the intended live-risk application; the code does not yet provide an operational real-time feed or prediction service.

## Technical highlights

- **229,970 hotspot/time observations:** the final Carroll County notebook builds a complete four-hour panel across **10 hotspots**, including windows with no recorded crashes.
- **174 model features:** 14 categorical and 160 numerical inputs covering weather, cyclic time, lagged crash activity, rolling histories, spatial relationships, and optional calendar/road context.
- **0.705 test ROC-AUC for any-crash risk:** the recorded 2025 Carroll test slice achieves average precision of **0.0558**, approximately **2.61 times its 0.0213 positive-class prevalence**. This is an AP-to-prevalence comparison, not a top-k capture rate or a comparison against every competing model.
- **Temporal model selection:** expanding-year CatBoost backtests, recency weighting, an ensemble of three parameter settings across three random seeds, and validation-based isotonic calibration.
- **Inspectable outputs:** prediction tables, animated hotspot and density maps, a Folium time-slider export, and countywide risk timelines.
- **A separate severity track:** the saved severity notebook reports **0.826 ROC-AUC for injury-or-fatality classification** on 325,528 test crash records. See the provenance note below before comparing or quoting that result.

## Recorded results

These figures come from notebook outputs at repository revision [`818c45f`](https://github.com/Nat4Code/CR2C2_Live_Crash_Risk_Prediction/tree/818c45f1196b18d272bd634a0ab5bc22b11a044c). They have not been independently reproduced from raw data in this documentation update.

### Carroll County: hotspot risk

Source: [`forecasting_competition_carroll_final.ipynb`](forecasting_competition_carroll_final.ipynb).

The saved run uses 5,509 crash records, with 4,728 pre-2024 crashes used to fit the hotspot clusters. Its panel contains 197,180 training rows through 2023, 21,960 validation rows from 2024, and 10,830 test rows from the available portion of 2025. A row represents one hotspot and one four-hour interval; these are not counts of individual crashes.

| Target | Split | ROC-AUC | Average precision | F1 | Event prevalence |
| --- | --- | ---: | ---: | ---: | ---: |
| Any crash | 2024 validation | 0.7516 | 0.0734 | 0.1398 | 2.3862% |
| Any crash | 2025 test slice | **0.7046** | **0.0558** | 0.1193 | 2.1330% |
| Injury or fatality crash | 2024 validation | 0.7281 | 0.0191 | 0.0602 | 0.6512% |
| Injury or fatality crash | 2025 test slice | **0.6285** | **0.0098** | 0.0216 | 0.5355% |

The two F1 decision thresholds are chosen on validation data and then applied to the test slice. The 2024 slice is also used for early stopping and calibration, so its scores are tuning results. The 2025 slice is the more useful measure of subsequent-period performance.

In the code, `has_serious_crash` means **any recorded injury or fatality**. It does not isolate a formal serious-injury category. Low event prevalence makes average precision and operational alert volume important alongside ROC-AUC; the recorded F1 values show that selecting individual rare events remains difficult.

### Observed crashes: severity classification

Source: saved outputs in [`crash_severity_workflow_fast.ipynb`](crash_severity_workflow_fast.ipynb).

| Metric | Recorded test value |
| --- | ---: |
| Multiclass macro one-vs-rest ROC-AUC | 0.8106 |
| Injury-or-fatality ROC-AUC | **0.8263** |
| Fatal-crash ROC-AUC | **0.8064** |
| Weighted F1 | 0.7072 |
| Macro F1 | 0.4321 |
| Test crash records | 325,528 |

**Provenance:** the notebook's saved run invokes `crash_severity_pipeline_fast_v2.py`, which is not included under that name. The repository contains `crash_severity_pipeline_fast.py`. The table documents the historical notebook output, not a verified rerun of the currently committed script. Runtime is omitted because the execution hardware is not recorded.

Severity scores describe outcomes **conditional on a crash being recorded**. They must not be presented as the accuracy of predicting future crashes. Some available record fields, such as collision characteristics and hit-and-run status, would not be available before a crash.

## Repository guide

| File | Purpose |
| --- | --- |
| [`forecasting_competition_carroll_final.ipynb`](forecasting_competition_carroll_final.ipynb) | Main Carroll workflow: panel construction, feature engineering, model tuning, evaluation, and maps. Start here. |
| [`forecasting_competition_workbook.ipynb`](forecasting_competition_workbook.ipynb) | Earlier experimentation workbook with additional baseline runs and legacy county labels. |
| [`build_county_hotspot_4hour_panel.py`](build_county_hotspot_4hour_panel.py) | Earlier standalone panel builder. Its defaults and timezone differ from the final Carroll notebook. |
| [`getEnvData.py`](getEnvData.py) | Builds crash-level environment features and joins aggregated supporting tables. |
| [`crash_severity_pipeline_fast.py`](crash_severity_pipeline_fast.py) | ExtraTrees severity classifier with year-based splits, training subsampling, and evaluation exports. |
| [`crash_severity_workflow_fast.ipynb`](crash_severity_workflow_fast.ipynb) | Severity result inspection and plots; update its script filename before rerunning. |
| [`list_features.py`](list_features.py) | Small feature-inspection utility. |

## Setup

Use **Python 3.10 or newer**. The commands below create an isolated environment; the repository does not currently include a pinned dependency lockfile.

```bash
git clone https://github.com/Nat4Code/CR2C2_Live_Crash_Risk_Prediction.git
cd CR2C2_Live_Crash_Risk_Prediction

# Ubuntu/Debian, if Python environment support is not installed:
sudo apt update
sudo apt install -y python3 python3-venv python3-pip

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install \
  jupyterlab ipykernel numpy pandas scipy 'scikit-learn>=1.2' \
  requests pyarrow catboost matplotlib plotly folium branca holidays

python -m ipykernel install --user \
  --name county-hotspot \
  --display-name 'Python (county-hotspot)'
```

Optional dependencies for additional model tracks or OpenStreetMap enrichment:

```bash
python -m pip install xgboost imbalanced-learn osmnx geopandas shapely pyproj
```

CatBoost is the enabled model in the final notebook. Install the relevant optional package before enabling another track.

## Data requirements

The raw crash dataset and generated panel files are **not included**. Place your authorized `collision_rural_county.csv` export in the repository root. The main workflow expects these fields:

| Field | Use |
| --- | --- |
| `CountyStateCde` | Internal county code used to select records. |
| `CollisionDte` | Crash timestamp used to form four-hour intervals. |
| `LatDecimalNmb`, `LongDecimalNmb` | Crash coordinates for hotspot fitting and assignment. |
| `NbrInjuredNmb`, `NbrFatalitiesNmb` | Injury/fatality target construction. |
| `MstrRecNbrTxt` | Crash identifier; recommended for counting and required by the environment-feature workflow. |

The panel builder reads the hour from `CollisionDte`. If an export stores the date and time separately, combine them correctly before building the panel. Verify county-code conventions and local timestamps against your export.

For the final notebook, the recorded configuration maps internal code `09` to **Carroll County** and requests weather in `America/Chicago`. The earlier command pairing `09` with `Blount` is inconsistent with this final workflow. Changing a display label does not change the records selected.

Historical weather is downloaded from the Open-Meteo archive API during panel construction, so the first build needs network access. Subsequent model experiments can reuse the generated Parquet panel.

Optional school/event calendars and road/intersection point files are not distributed. Leave them absent for the default workflow; the code supplies neutral or missing features. These enrichment paths need separate validation with your own data.

## Run the main Carroll workflow

```bash
source .venv/bin/activate
jupyter lab forecasting_competition_carroll_final.ipynb
```

Select **Python (county-hotspot)**, review the configuration cell, and run the notebook in order. The committed defaults are:

```python
COUNTY_INTERNAL_CODE = "09"
COUNTY_DISPLAY_NAME = "Carroll"
COUNTY_DISPLAY_CODE = "09"

RAW_CRASH_DATA_PATH = Path("collision_rural_county.csv")
DATA_PATH = Path("county_hotspot_4h_panel_carroll.parquet")
OUTDIR = Path("county_hotspot_notebook_outputs_carroll_v3")

TRAIN_END_YEAR = 2023
VAL_YEAR = 2024
TEST_YEAR = 2025
HOTSPOT_K = 10
RUN_BUILD_PANEL = True
RUN_CATBOOST = True
RUN_TUNED_CATBOOST = True
```

The notebook contains its own corrected panel builder. Use it for the reported Carroll experiment. After building and checking the panel, set `RUN_BUILD_PANEL = False` to reuse it.

The tuned run evaluates five parameter settings across four year-based folds and fits a nine-model ensemble per target. For a shorter development run, set `RUN_TUNED_CATBOOST = False`; that changes the experiment and will not reproduce the tuned results above.

Other supported tracks include one-hot logistic regression, feature-hashed logistic regression, hashing plus TruncatedSVD, XGBoost, balanced random forests, and Poisson count models. Enable them with the notebook's `RUN_*` switches. Their availability does not imply that all were run in the final saved experiment.

### Main outputs

The notebook writes:

- `county_hotspot_4h_panel_carroll.parquet`
- `county_hotspot_notebook_outputs_carroll_v3/model_comparison_results.csv`
- `county_hotspot_notebook_outputs_carroll_v3/preferred_model_test_predictions.parquet`
- `county_hotspot_notebook_outputs_carroll_v3/preferred_model_test_predictions.csv`
- `county_hotspot_notebook_outputs_carroll_v3/carroll_hotspot_timestamped_map_weather_scale.html`

Plotly maps and timelines also display inside the notebook. The map's `risk_for_map` is a visualization transformation; use `pred_has_crash` and `pred_has_serious_crash` for model probabilities. The workflow exports predictions and metrics; it does not currently serialize a complete deployable model-and-preprocessing bundle.

## Run the severity workflow

First build the crash-level environment table:

```bash
python getEnvData.py
```

This reads `collision_rural_county.csv`, optionally aggregates `support/*.txt`, and optionally decodes codes with `lookup/*.txt`. It writes `environment_features.parquet` and `environment_features.csv`.

Then run the script that is actually present:

```bash
python crash_severity_pipeline_fast.py \
  --data environment_features.parquet \
  --outdir severity_artifacts_fast_v2 \
  --train-cap 250000
```

The script trains on all years except the latest two, uses the penultimate year for validation, and the latest year for testing. It writes `metrics.json`, validation/test confusion matrices, prediction CSVs, and classification reports. All three severity classes should be represented in the training data; very narrow county subsets may not satisfy that assumption.

For the accompanying notebook, change its configuration to:

```python
PIPELINE_SCRIPT = "crash_severity_pipeline_fast.py"
```

Keep its `DATA_PATH`, `OUTDIR`, and `TRAIN_CAP` consistent with your intended run. Its existing output cells reflect an earlier execution and should be regenerated.

## Evaluation scope and current limits

- **Historical weather is not a forecast feed.** The risk model uses weather observed during the target window. A prospective evaluation must substitute weather forecasts available at the prediction time and account for crash-reporting delays in lagged features.
- **Time splitting is useful, but does not make every preprocessing step causal.** The final hotspot fit uses crashes through 2023, while the county centroid uses the available county coordinates. Inner backtests reuse the prepared spatial features. Strict evaluation at each forecast origin should refit every data-derived spatial feature using only information available then.
- **Calibration uses the validation year.** Keep a later test period for assessment and report how probabilities behave when the county or year changes.
- **Optional enrichment is experimental.** In particular, the event-calendar loader's masked assignment should be checked before supplying a populated event file. The default run without that file bypasses this path.
- **The standalone builder is an earlier implementation.** It defaults to a Blount label, 20 clusters, and Eastern Time, and clusters latitude/longitude directly. It does not reproduce the final notebook's Carroll configuration, Central Time weather alignment, or local-coordinate clustering.
- **Reproducibility still needs packaging.** Raw inputs, a dependency lockfile, a persisted inference bundle, and an automated test suite are not included.

## Author and competition context

Nathaniel Sheets — [GitHub](https://github.com/Nat4Code) · [LinkedIn](https://www.linkedin.com/in/nathaniel-sheets-362a8618a/)

This repository was developed as a competition submission. The highlights above describe implementation and recorded modeling results. Competition context and participant recognition are documented in the [UT Knoxville Center for Transportation Research announcement](https://ctr.utk.edu/2026-data-competition/).
