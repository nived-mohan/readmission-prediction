"""Save the trained model as demo/model.js, so a browser can run it.

Run: python -m src.export_demo
It also saves demo/parity.json: made-up patients with Python's answers, which
demo/parity.test.mjs uses to check that the browser gives the same ones.
"""

import json
import math

import joblib
import numpy as np
import pandas as pd

from src.cleaning import clean, load_raw
from src.features import add_features
from src.modeling import ID_COLS, MODELS, RAW_CSV, ROOT, calibrate, load_split

DEMO = ROOT.parent / "demo"


def flatten(tree, scales, age):
    """One tree as a list of [column, threshold, left, right] and leaf numbers.

    Every input is a whole number, so thresholds are too: go left if the value
    is at or below it. One-hot columns are 0 or 1, so their threshold is 0.
    """
    nodes = []

    def visit(node):
        if "leaf_value" in node:
            nodes.append(round(node["leaf_value"], 6))
            return len(nodes) - 1
        column, threshold = node["split_feature"], node["threshold"]
        mean, scale = scales.get(column, (0.0, 1.0))
        raw = threshold * scale + mean
        if column in scales and column != age:
            assert abs(raw - round(raw)) > 1e-6, "threshold too close to a whole number"
        here = len(nodes)
        nodes.append(None)
        nodes[here] = [column, math.floor(raw), visit(node["left_child"]), visit(node["right_child"])]
        return here

    visit(tree["tree_structure"])
    return nodes


def main():
    model = joblib.load(MODELS / "lgbm_pipeline.joblib")
    meta = json.loads((MODELS / "meta.json").read_text())
    prep, booster = model.named_steps["prep"], model.named_steps["clf"].booster_
    (_, encoder, categorical), (_, scaler, numeric) = prep.transformers_[:2]

    # Which column each category lights up. Rare ones share the last column.
    onehot, start = {}, 0
    for name, values, rare in zip(categorical, encoder.categories_, encoder.infrequent_categories_):
        rare = set() if rare is None else set(rare)
        common = [v for v in values if v not in rare]
        onehot[name] = {v: start + i for i, v in enumerate(common)}
        onehot[name].update({v: start + len(common) for v in rare})
        start += len(common) + bool(rare)
    columns = {name: start + i for i, name in enumerate(numeric)}
    scales = {start + i: (m, s) for i, (m, s) in enumerate(zip(scaler.mean_, scaler.scale_))}

    # A typical visit: the most common category and the middle number.
    (X, _, _), _ = load_split()
    raw = clean(load_raw(RAW_CSV)).loc[X.index, meta["input_columns"]]
    typical = {c: int(raw[c].median()) if c not in ID_COLS and pd.api.types.is_numeric_dtype(raw[c])
               else str(raw[c].mode()[0]) for c in raw}

    data = {
        "trees": [flatten(t, scales, columns["age_num"]) for t in booster.dump_model()["tree_info"]],
        "onehot": onehot, "columns": columns, "size": start + len(numeric), "typical": typical,
        "calibration": meta["calibration"], "threshold": meta["threshold"],
        "baseRate": meta["base_rate"],
    }
    DEMO.mkdir(exist_ok=True)
    (DEMO / "model.js").write_text(
        "// Made by src/export_demo.py. This is the trained LightGBM model.\n"
        f"globalThis.MODEL = {json.dumps(data, separators=(',', ':'))};\n")

    # Made-up patients: every input is drawn separately, so no row is a real visit.
    rng = np.random.default_rng(0)
    fake = pd.DataFrame({c: rng.choice(raw[c].to_numpy(), 200) for c in raw})
    fake[ID_COLS] = fake[ID_COLS].astype(str)
    scores = model.predict_proba(add_features(fake)[meta["model_columns"]])[:, 1]
    answers = calibrate(scores, meta["calibration"])
    cases = [{"record": r, "probability": round(float(p), 6)}
             for r, p in zip(json.loads(fake.to_json(orient="records")), answers)]
    (DEMO / "parity.json").write_text(json.dumps(cases, separators=(",", ":")) + "\n")
    print(f"Saved the demo model ({(DEMO / 'model.js').stat().st_size / 1000:.0f} KB).")


if __name__ == "__main__":
    main()
