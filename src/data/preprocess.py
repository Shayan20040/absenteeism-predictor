"""
preprocess.py
-------------
Data cleaning and feature engineering for the Absenteeism Predictor.

Converts the raw Absenteeism_data.csv into a model-ready DataFrame.
This module mirrors the preprocessing steps from the original notebook,
reorganised into reusable functions so both training and the API share
exactly the same pipeline.

Original steps preserved:
  1. Drop 'ID'
  2. One-hot encode 'Reason for Absence' -> 4 grouped reason types
  3. Parse 'Date' -> extract Month Value and Day of the Week
  4. Binary-encode 'Education' (1 -> 0, higher -> 1)
  5. Create binary target: Excessive Absenteeism (above median hours)
  6. Drop columns not used by the final model
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Column name constants  (single source of truth)
# ---------------------------------------------------------------------------

COLUMN_NAMES = [
    "Date", "Transportation Expense", "Distance to Work", "Age",
    "Daily Work Load Average", "Body Mass Index", "Education",
    "Children", "Pets", "Absenteeism Time in Hours",
    "Reason_1", "Reason_2", "Reason_3", "Reason_4",
]

COLUMN_NAMES_REORDERED = [
    "Reason_1", "Reason_2", "Reason_3", "Reason_4",
    "Date", "Transportation Expense", "Distance to Work", "Age",
    "Daily Work Load Average", "Body Mass Index", "Education",
    "Children", "Pets", "Absenteeism Time in Hours",
]

COLUMN_NAMES_WITH_DATE_FEATURES = [
    "Reason_1", "Reason_2", "Reason_3", "Reason_4",
    "Month Value", "Day of the Week",
    "Transportation Expense", "Distance to Work", "Age",
    "Daily Work Load Average", "Body Mass Index", "Education",
    "Children", "Pets", "Absenteeism Time in Hours",
]

# Columns dropped before modelling (low predictive weight from logistic regression)
COLUMNS_TO_DROP_FINAL = ["Day of the Week", "Daily Work Load Average", "Distance to Work"]

# Columns NOT scaled (binary / dummy variables)
COLUMNS_TO_OMIT_FROM_SCALING = ["Reason_1", "Reason_2", "Reason_3", "Reason_4", "Education"]


# ---------------------------------------------------------------------------
# Step-by-step preprocessing functions
# ---------------------------------------------------------------------------

def drop_id(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the 'ID' column -- it carries no predictive information."""
    return df.drop(["ID"], axis=1)


def encode_reasons(df: pd.DataFrame) -> pd.DataFrame:
    """
    One-hot encode 'Reason for Absence' and group into 4 medical categories.

    Groups
    ------
    Reason_1 : codes  1-14  (diseases)
    Reason_2 : codes 15-17  (pregnancy / perinatal)
    Reason_3 : codes 18-21  (external causes / injuries)
    Reason_4 : codes 22+    (non-disease / administrative)
    """
    reason_columns = pd.get_dummies(df["Reason for Absence"], drop_first=True)

    reason_type_1 = reason_columns.loc[:, 1:14].max(axis=1)
    reason_type_2 = reason_columns.loc[:, 15:17].max(axis=1)
    reason_type_3 = reason_columns.loc[:, 18:21].max(axis=1)
    reason_type_4 = reason_columns.loc[:, 22:].max(axis=1)

    df = df.drop(["Reason for Absence"], axis=1)
    df = pd.concat([df, reason_type_1, reason_type_2, reason_type_3, reason_type_4], axis=1)
    df.columns = COLUMN_NAMES
    df = df[COLUMN_NAMES_REORDERED]

    return df


def extract_date_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse 'Date' and extract Month Value and Day of the Week, then drop 'Date'.
    """
    df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y")

    list_months = []
    for i in range(df.shape[0]):
        list_months.append(df["Date"][i].month)
    df["Month Value"] = list_months

    df["Day of the Week"] = df["Date"].apply(lambda x: x.weekday())

    df = df.drop(["Date"], axis=1)
    df = df[COLUMN_NAMES_WITH_DATE_FEATURES]

    return df


def encode_education(df: pd.DataFrame) -> pd.DataFrame:
    """Binary-encode Education: high-school (1) -> 0, higher levels -> 1."""
    df["Education"] = df["Education"].map({1: 0, 2: 1, 3: 1, 4: 1})
    return df


def create_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create binary target 'Excessive Absenteeism'.

    Employees with absenteeism hours above the dataset median are labelled 1.
    Using the median as the threshold keeps the classes balanced without
    requiring an arbitrary cut-off value.
    """
    median_hours = df["Absenteeism Time in Hours"].median()
    df["Excessive Absenteeism"] = np.where(
        df["Absenteeism Time in Hours"] > median_hours, 1, 0
    )
    logger.info(
        "Target created. Median=%.1f hrs | Positive rate=%.1f%%",
        median_hours,
        df["Excessive Absenteeism"].mean() * 100,
    )
    return df


def drop_unused_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop 'Absenteeism Time in Hours' (replaced by binary target) and the
    three low-weight features identified during logistic regression analysis.
    """
    cols_to_drop = ["Absenteeism Time in Hours"] + COLUMNS_TO_DROP_FINAL
    return df.drop(cols_to_drop, axis=1)


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def preprocess(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Run the complete preprocessing pipeline on the raw DataFrame.

    Parameters
    ----------
    raw_df : pd.DataFrame
        Raw data loaded directly from Absenteeism_data.csv.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with target 'Excessive Absenteeism'.
        Ready to be split into X / y for training.
    """
    df = raw_df.copy()
    df = drop_id(df)
    df = encode_reasons(df)
    df = extract_date_features(df)
    df = encode_education(df)
    df = df.fillna(value=0)
    df = create_target(df)
    df = drop_unused_columns(df)
    logger.info("Preprocessing complete. Shape: %s", df.shape)
    return df


def load_and_preprocess(filepath) -> pd.DataFrame:
    """Convenience wrapper: read CSV and run the full pipeline."""
    raw = pd.read_csv(filepath)
    logger.info("Loaded %d rows from %s", len(raw), Path(filepath).name)
    return preprocess(raw)
