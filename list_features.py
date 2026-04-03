import re
import pandas as pd

DATA = "environment_features.parquet"

TARGET_COLS = {"NbrFatalitiesNmb","NbrInjuredNmb","NbrNonInjuredNmb","FatalitiesInd"}
DROP_ADMIN_PATTERNS = [r"^agency", r"tracking", r"badge", r"uid$"]
drop_admin = re.compile("|".join(DROP_ADMIN_PATTERNS), re.IGNORECASE)

df = pd.read_parquet(DATA)

feature_cols = [
    c for c in df.columns
    if c != "MstrRecNbrTxt"
    and c not in TARGET_COLS
    and not drop_admin.search(c.lower())
]

print("n_features =", len(feature_cols))
for c in feature_cols:
    print(c)