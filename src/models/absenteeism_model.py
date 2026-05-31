"""
absenteeism_model.py
--------------------
AbsenteeismModel class -- a cleaned, production-ready version of the
original absenteeism_module.py (Document 2).

The public interface is kept identical to the original so any existing
code that calls load_and_clean_data / predicted_outputs still works.
Internal improvements:
  - Proper docstrings and type hints
  - Uses pathlib instead of bare string filenames
  - CustomScaler and preprocessing constants imported from their own modules
  - predict() added as a single-record convenience method for the API
"""

import logging
import pickle
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.data.preprocess import (
    COLUMNS_TO_OMIT_FROM_SCALING,
    COLUMN_NAMES,
    COLUMN_NAMES_REORDERED,
    COLUMN_NAMES_WITH_DATE_FEATURES,
    COLUMNS_TO_DROP_FINAL,
    drop_id,
    encode_reasons,
    extract_date_features,
    encode_education,
)
from src.models.custom_scaler import CustomScaler

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH  = PROJECT_ROOT / "data" / "processed" / "model"
DEFAULT_SCALER_PATH = PROJECT_ROOT / "data" / "processed" / "scaler"


class AbsenteeismModel:
    """
    End-to-end absenteeism prediction model.

    Wraps the trained LogisticRegression + CustomScaler and exposes
    methods for loading new data, preprocessing it, and producing
    predictions -- matching the original module's interface.

    Parameters
    ----------
    model_path  : str | Path  path to the pickled LogisticRegression
    scaler_path : str | Path  path to the pickled CustomScaler
    """

    def __init__(
        self,
        model_path:  str | Path = DEFAULT_MODEL_PATH,
        scaler_path: str | Path = DEFAULT_SCALER_PATH,
    ):
        with open(model_path,  "rb") as model_file, \
             open(scaler_path, "rb") as scaler_file:
            self.reg    = pickle.load(model_file)
            self.scaler = pickle.load(scaler_file)

        self.data: np.ndarray | None = None
        self.preprocessed_data: pd.DataFrame | None = None
        self.df_with_predictions: pd.DataFrame | None = None

    # ------------------------------------------------------------------
    # Original public interface (preserved from absenteeism_module.py)
    # ------------------------------------------------------------------

    def load_and_clean_data(self, data_file: str | Path) -> None:
        """
        Load a CSV file and preprocess it, ready for prediction.

        This method mirrors the original load_and_clean_data exactly.
        A placeholder 'Absenteeism Time in Hours' column of NaN strings
        is added so the same column-renaming logic works on data that
        does not yet have a target variable.

        Parameters
        ----------
        data_file : str | Path
            Path to a CSV with the same schema as Absenteeism_data.csv
            (minus the target column, which is not needed for inference).
        """
        df = pd.read_csv(data_file, delimiter=",")

        # Store a copy with original values for later annotation
        self.df_with_predictions = df.copy()

        df = df.drop(["ID"], axis=1)

        # Add placeholder target column so column-renaming works
        df["Absenteeism Time in Hours"] = "NaN"

        # Encode reasons into 4 groups
        reason_columns = pd.get_dummies(df["Reason for Absence"], drop_first=True)
        reason_type_1  = reason_columns.loc[:, 1:14].max(axis=1)
        reason_type_2  = reason_columns.loc[:, 15:17].max(axis=1)
        reason_type_3  = reason_columns.loc[:, 18:21].max(axis=1)
        reason_type_4  = reason_columns.loc[:, 22:].max(axis=1)

        df = df.drop(["Reason for Absence"], axis=1)
        df = pd.concat([df, reason_type_1, reason_type_2, reason_type_3, reason_type_4], axis=1)
        df.columns = COLUMN_NAMES
        df = df[COLUMN_NAMES_REORDERED]

        # Date features
        df["Date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y")

        list_months = []
        for i in range(df.shape[0]):
            list_months.append(df["Date"][i].month)
        df["Month Value"] = list_months

        df["Day of the Week"] = df["Date"].apply(lambda x: x.weekday())
        df = df.drop(["Date"], axis=1)
        df = df[COLUMN_NAMES_WITH_DATE_FEATURES]

        # Education encoding
        df["Education"] = df["Education"].map({1: 0, 2: 1, 3: 1, 4: 1})

        # Fill NaN and drop placeholder target
        df = df.fillna(value=0)
        df = df.drop(["Absenteeism Time in Hours"], axis=1)

        # Drop low-weight features (same as training)
        df = df.drop(COLUMNS_TO_DROP_FINAL, axis=1)

        self.preprocessed_data = df.copy()
        self.data = self.scaler.transform(df)

    def predicted_probability(self) -> np.ndarray | None:
        """Return the probability of class 1 (excessive absence) for each record."""
        if self.data is not None:
            return self.reg.predict_proba(self.data)[:, 1]

    def predicted_output_category(self) -> np.ndarray | None:
        """Return 0/1 predictions for each record."""
        if self.data is not None:
            return self.reg.predict(self.data)

    def predicted_outputs(self) -> pd.DataFrame | None:
        """
        Return the preprocessed DataFrame annotated with Probability and Prediction columns.

        This matches the original method's return value exactly.
        """
        if self.data is not None:
            self.preprocessed_data["Probability"]  = self.reg.predict_proba(self.data)[:, 1]
            self.preprocessed_data["Prediction"]   = self.reg.predict(self.data)
            return self.preprocessed_data

    # ------------------------------------------------------------------
    # New convenience method for the API (single-record inference)
    # ------------------------------------------------------------------

    def predict_single(self, record: dict) -> dict:
        """
        Predict absenteeism risk for one employee record.

        Parameters
        ----------
        record : dict
            A dictionary matching the raw CSV schema (all fields except ID
            and Absenteeism Time in Hours).

        Returns
        -------
        dict
            Keys: ``probability`` (float), ``prediction`` (int 0/1),
            ``risk_label`` ('Low Risk' / 'High Risk').
        """
        df = pd.DataFrame([record])

        # Minimal preprocessing for a single record (reuse module functions)
        df = encode_reasons(df.copy())
        df = extract_date_features(df)
        df = encode_education(df)
        df = df.fillna(0)

        # Drop placeholder absenteeism column if present
        if "Absenteeism Time in Hours" in df.columns:
            df = df.drop(["Absenteeism Time in Hours"], axis=1)

        df = df.drop(
            [c for c in COLUMNS_TO_DROP_FINAL if c in df.columns],
            axis=1,
        )

        scaled = self.scaler.transform(df)
        probability = float(self.reg.predict_proba(scaled)[0, 1])
        prediction  = int(self.reg.predict(scaled)[0])

        return {
            "probability": round(probability, 4),
            "prediction":  prediction,
            "risk_label":  "High Risk" if prediction == 1 else "Low Risk",
        }


# ---------------------------------------------------------------------------
# Singleton loader for the API
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def get_model() -> AbsenteeismModel:
    """Load and cache the AbsenteeismModel (called once at API startup)."""
    logger.info("Loading AbsenteeismModel ...")
    return AbsenteeismModel()
