How to Run Code:
======================================================

Build Hotspot 4 Hour Panel:
python3 build_county_hotspot_4hour_panel.py \
  --collision collision_rural_county.csv \
  --out county_hotspot_4h_panel_blount.parquet \
  --county-code 09 \
  --county-name "Blount"

Run kernel:
sudo apt update
sudo apt install -y python3-full python3-venv python3-pip

python3 -m venv ~/venvs/county-hotspot
source ~/venvs/county-hotspot/bin/activate

python -m pip install --upgrade pip setuptools wheel
pip install notebook jupyterlab ipykernel \
    numpy pandas scipy scikit-learn statsmodels \
    lightgbm xgboost catboost imbalanced-learn \
    matplotlib plotly folium branca ipywidgets holidays pyarrow

python -m ipykernel install --user --name county-hotspot --display-name "Python (county-hotspot)"
jupyter lab