"""
train.py
--------
Training pipeline for the Absenteeism Predictor.

Mirrors the logistic regression training notebook (Document 3) as a
clean, runnable script. Trains a LogisticRegression on the preprocessed
data and saves both the model and the scaler with pickle -- exactly as
in the original notebook, so the saved files are fully compatible.

Run:
    python -m src.models.train
"""

import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn import metrics
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from src.data.preprocess import (
    COLUMNS_TO_OMIT_FROM_SCALING,
    load_and_preprocess,
)
from src.models.custom_scaler import CustomScaler

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA     = PROJECT_ROOT / "data" / "raw"  / "Absenteeism_data.csv"
MODEL_PATH   = PROJECT_ROOT / "data" / "processed" / "model"
SCALER_PATH  = PROJECT_ROOT / "data" / "processed" / "scaler"


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def get_features_and_target(df: pd.DataFrame):
    """
    Split the preprocessed DataFrame into inputs (X) and target (y).

    The target is always the last column ('Excessive Absenteeism').
    Inputs are everything before it -- matching the original notebook's
    ``data_with_targets.iloc[:,:-1]`` slice.
    """
    unscaled_inputs = df.iloc[:, :-1]
    targets         = df["Excessive Absenteeism"].values
    return unscaled_inputs, targets


def build_scaler(unscaled_inputs: pd.DataFrame) -> CustomScaler:
    """
    Instantiate and fit the CustomScaler on the training inputs.

    Binary/dummy columns (Reason_1-4 and Education) are excluded from
    scaling -- exactly as in the original notebook.
    """
    columns_to_scale = [
        col for col in unscaled_inputs.columns
        if col not in COLUMNS_TO_OMIT_FROM_SCALING
    ]
    scaler = CustomScaler(columns_to_scale)
    scaler.fit(unscaled_inputs)
    logger.info("Scaler fitted on columns: %s", columns_to_scale)
    return scaler


def train(
    unscaled_inputs: pd.DataFrame,
    targets: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 20,
) -> tuple:
    """
    Scale inputs, split into train/test, fit LogisticRegression, evaluate.

    Parameters
    ----------
    unscaled_inputs : pd.DataFrame
    targets         : np.ndarray  binary (0/1)
    test_size       : float       fraction held out for evaluation
    random_state    : int         seed -- kept as 20 to match original notebook

    Returns
    -------
    reg    : LogisticRegression   fitted model
    scaler : CustomScaler         fitted scaler
    metrics_dict : dict           train / test accuracy + summary table
    """
    scaler        = build_scaler(unscaled_inputs)
    scaled_inputs = scaler.transform(unscaled_inputs)

    x_train, x_test, y_train, y_test = train_test_split(
        scaled_inputs, targets,
        test_size=test_size,
        random_state=random_state,
    )
    logger.info("Train: %s  |  Test: %s", x_train.shape, x_test.shape)

    reg = LogisticRegression()
    reg.fit(x_train, y_train)

    train_accuracy = reg.score(x_train, y_train)
    test_accuracy  = reg.score(x_test,  y_test)
    logger.info("Train accuracy: %.4f", train_accuracy)
    logger.info("Test  accuracy: %.4f", test_accuracy)

    # Feature importance summary table (same as in notebook)
    feature_names = unscaled_inputs.columns.values
    summary_table = pd.DataFrame(columns=["Feature name"], data=feature_names)
    summary_table["Coefficient"] = np.transpose(reg.coef_)
    summary_table.index          = summary_table.index + 1
    summary_table.loc[0]         = ["Intercept", reg.intercept_[0]]
    summary_table                = summary_table.sort_index()
    summary_table["Odds_ratio"]  = np.exp(summary_table["Coefficient"])
    summary_table                = summary_table.sort_values("Odds_ratio", ascending=False)

    metrics_dict = {
        "train_accuracy": round(train_accuracy, 4),
        "test_accuracy":  round(test_accuracy,  4),
        "summary_table":  summary_table,
    }

    return reg, scaler, metrics_dict


# ---------------------------------------------------------------------------
# Persistence  (same format as original notebook pickle calls)
# ---------------------------------------------------------------------------

def save_artifacts(reg: LogisticRegression, scaler: CustomScaler) -> None:
    """Pickle model and scaler to data/processed/ -- compatible with original module."""
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(reg, f)
    logger.info("Model saved   -> %s", MODEL_PATH)

    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    logger.info("Scaler saved  -> %s", SCALER_PATH)


def load_artifacts() -> tuple:
    """Load model and scaler from data/processed/."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No model found at {MODEL_PATH}. Run `python -m src.models.train` first."
        )
    with open(MODEL_PATH,  "rb") as model_file, \
         open(SCALER_PATH, "rb") as scaler_file:
        reg    = pickle.load(model_file)
        scaler = pickle.load(scaler_file)
    logger.info("Artifacts loaded from %s", MODEL_PATH.parent)
    return reg, scaler


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    logger.info("Loading and preprocessing data ...")
    df = load_and_preprocess(RAW_DATA)

    unscaled_inputs, targets = get_features_and_target(df)
    logger.info("Class balance: %.1f%% excessive absences", targets.mean() * 100)

    logger.info("Training model ...")
    reg, scaler, results = train(unscaled_inputs, targets)

    logger.info("\n%s", results["summary_table"].to_string())
    logger.info(
        "Final results  |  Train: %.4f  |  Test: %.4f",
        results["train_accuracy"],
        results["test_accuracy"],
    )

    save_artifacts(reg, scaler)
    logger.info("Done.")
