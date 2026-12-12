import pandas as pd

# Discharge codes for died/hospice (verify against IDS_mapping.csv)
EXCLUDE_DISCHARGE = [11, 13, 14, 19, 20, 21]

CAT_FILL_COLS = ["race", "payer_code", "medical_specialty", "diag_1", "diag_2", "diag_3"]


def load_raw(path):
    # Only "?" counts as missing; the text "None" stays a real category
    return pd.read_csv(path, na_values="?", keep_default_na=False, low_memory=False)


def clean(df):
    df = df.copy()

    # 1. Remove patients who can't be readmitted (died / hospice)
    df = df[~df["discharge_disposition_id"].isin(EXCLUDE_DISCHARGE)]

    # 2. Remove the few rows with invalid gender
    df = df[df["gender"] != "Unknown/Invalid"]

    # 3. Binary target: 1 = readmitted within 30 days
    df["target"] = (df["readmitted"] == "<30").astype(int)

    # 4. Drop columns we won't use
    df = df.drop(columns=["weight", "readmitted", "encounter_id"])

    # 5. Fill missing categories before dropping constants. Otherwise a
    # categorical column that is constant in a small sample can be dropped
    # and then referenced by the fill loop below.
    for col in CAT_FILL_COLS:
        if col in df:
            df[col] = df[col].fillna("Unknown")

    # 6. Drop columns with only one value (they carry no information)
    constant_cols = [c for c in df.columns if df[c].nunique() == 1]
    df = df.drop(columns=constant_cols)

    return df.reset_index(drop=True)
