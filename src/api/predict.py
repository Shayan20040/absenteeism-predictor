"""
predict.py
----------
Inference logic for the Absenteeism Predictor API.

This is a clean, API-friendly refactor of the original ``absenteeism_model``
class from your module file. The core logic is identical — load model + scaler,
preprocess raw input the same way as training, predict probability and category.
"""

import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.preprocess import (
    COLUMNS_TO_DROP,
    COLUMNS_TO_OMIT,
    CustomScaler,
    engineer_date_features,
    load_and_encode_reasons,
    clean_and_finalise,
    load_scaler,
)
from src.models.train import load_model

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Model + scaler singletons (loaded once at startup)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_model():
    """Load and cache the trained LogisticRegression."""
    return load_model()


@lru_cache(maxsize=1)
def get_scaler() -> CustomScaler:
    """Load and cache the fitted CustomScaler."""
    return load_scaler()


# ---------------------------------------------------------------------------
# Input → raw CSV row converter
# (mirrors absenteeism_model.load_and_clean_data)
# ---------------------------------------------------------------------------

def _record_to_dataframe(record: dict) -> pd.DataFrame:
    """
    Convert a single API request dict into the raw-format DataFrame
    that matches what your preprocessing functions expect.

    The column names and dtypes deliberately mirror the original CSV schema.
    """
    row = {
        "ID":                        0,          # placeholder; gets dropped
        "Reason for Absence":        record["reason_for_absence"],
        "Date":                      record["date"],
        "Transportation Expense":    record["transportation_expense"],
        "Distance to Work":          record["distance_to_work"],
        "Age":                       record["age"],
        "Daily Work Load Average":   record["daily_work_load_average"],
        "Body Mass Index":           record["body_mass_index"],
        "Education":                 record["education"],
        "Children":                  record["children"],
        "Pet":                       record["pet"],
        "Absenteeism Time in Hours": np.nan,     # unknown at prediction time
    }
    return pd.DataFrame([row])


def _preprocess_records(records: list[dict]) -> pd.DataFrame:
    """
    Run the same preprocessing pipeline used at training time on
    one or more raw record dicts.

    Steps (identical to notebook + preprocess.py):
      1. Encode 'Reason for Absence' into 4 binary groups
      2. Parse Date → Month Value + Day of the Week
      3. Map Education, fill NaNs, drop low-weight columns
      4. Scale with the saved CustomScaler
    """
    # Build a mini raw DataFrame (one row per record)
    raw_rows = [_record_to_dataframe(r) for r in records]
    raw_df   = pd.concat(raw_rows, ignore_index=True)

    # Save to a temp CSV so we can reuse existing preprocess functions
    # (which read from file, matching the original module's interface)
    tmp_path = PROJECT_ROOT / "data" / "processed" / "_tmp_api_input.csv"
    raw_df.to_csv(tmp_path, index=False)

    # Step 1: reason encoding
    df = load_and_encode_reasons(tmp_path)

    # Step 2: date features
    df = engineer_date_features(df)

    # Step 3: education map, fillna, drop columns
    df = clean_and_finalise(df)

    tmp_path.unlink(missing_ok=True)   # clean up temp file

    # Step 4: scale
    scaler        = get_scaler()
    scaled_inputs = scaler.transform(df)

    return scaled_inputs


# ---------------------------------------------------------------------------
# Public inference functions (used by FastAPI routes)
# ---------------------------------------------------------------------------

def predict_single(record: dict) -> dict:
    """
    Predict excessive absenteeism for one employee record.

    Parameters
    ----------
    record : dict
        Validated API request fields.

    Returns
    -------
    dict
        Keys: excessive_absenteeism (bool), probability (float), risk_label (str).
    """
    model        = get_model()
    scaled       = _preprocess_records([record])

    probability  = float(model.predict_proba(scaled)[:, 1][0])   # prob of class 1
    prediction   = int(model.predict(scaled)[0])                  # 0 or 1

    return {
        "excessive_absenteeism": bool(prediction),
        "probability":           round(probability, 4),
        "risk_label":            "High Risk" if prediction == 1 else "Low Risk",
    }


def predict_batch(records: list[dict]) -> list[dict]:
    """
    Predict excessive absenteeism for a batch of employee records.

    Parameters
    ----------
    records : list[dict]

    Returns
    -------
    list[dict]
        One result dict per input record.
    """
    model        = get_model()
    scaled       = _preprocess_records(records)

    probabilities = model.predict_proba(scaled)[:, 1]   # prob of class 1
    predictions   = model.predict(scaled)               # 0 or 1

    results = []
    for prob, pred in zip(probabilities, predictions):
        results.append({
            "excessive_absenteeism": bool(pred),
            "probability":           round(float(prob), 4),
            "risk_label":            "High Risk" if pred == 1 else "Low Risk",
        })

    return results
