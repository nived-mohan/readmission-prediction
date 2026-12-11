import pandas as pd

MED_COLS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
    "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
    "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
    "insulin", "glyburide-metformin", "glipizide-metformin",
    "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone",
]


def icd9_group(code):
    """Collapse hundreds of ICD-9 diagnosis codes into ~9 broad groups."""
    if code == "Unknown":
        return "Unknown"
    if code[0] in "VE":
        return "Other"
    if code.startswith("250"):
        return "Diabetes"
    n = float(code)
    if 390 <= n < 460 or int(n) == 785:
        return "Circulatory"
    if 460 <= n < 520 or int(n) == 786:
        return "Respiratory"
    if 520 <= n < 580 or int(n) == 787:
        return "Digestive"
    if 580 <= n < 630 or int(n) == 788:
        return "Genitourinary"
    if 140 <= n < 240:
        return "Neoplasms"
    if 710 <= n < 740:
        return "Musculoskeletal"
    if 800 <= n < 1000:
        return "Injury"
    return "Other"


def add_features(df):
    df = df.copy()

    # Age bracket "[50-60)" -> midpoint 55
    df["age_num"] = df["age"].str.extract(r"\[(\d+)-")[0].astype(int) + 5

    # Prior-year utilisation
    df["total_prior_visits"] = (
        df["number_outpatient"] + df["number_emergency"] + df["number_inpatient"]
    )

    # Medication activity (only columns that survived cleaning)
    meds = [c for c in MED_COLS if c in df.columns]
    df["n_meds_changed"] = df[meds].isin(["Up", "Down"]).sum(axis=1)
    df["n_meds_taken"] = (df[meds] != "No").sum(axis=1)

    # Was the lab test ordered at all?
    df["a1c_tested"] = (df["A1Cresult"] != "None").astype(int)
    df["glu_tested"] = (df["max_glu_serum"] != "None").astype(int)

    # Diagnosis groups replace the raw codes
    for c in ["diag_1", "diag_2", "diag_3"]:
        df[c + "_grp"] = df[c].map(icd9_group)
    df = df.drop(columns=["diag_1", "diag_2", "diag_3"])

    return df