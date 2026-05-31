"""
custom_scaler.py
----------------
CustomScaler: an sklearn-compatible transformer that scales only a
selected subset of columns, leaving the rest (binary/dummy features)
unchanged.

This is your original CustomScaler class from absenteeism_module.py,
extracted into its own file so it can be imported cleanly by both the
training script and the inference module without circular dependencies.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler


class CustomScaler(BaseEstimator, TransformerMixin):
    """
    A column-selective StandardScaler.

    Wraps sklearn's StandardScaler but applies it only to the columns
    specified at initialisation, leaving all other columns untouched.
    This is useful when a DataFrame contains a mix of continuous features
    (which should be standardised) and binary/dummy features (which should not).

    Parameters
    ----------
    columns : list[str]
        Names of the columns to scale.
    copy : bool
        Whether to copy X before transforming. Default True.
    with_mean : bool
        Whether to centre the data before scaling. Default True.
    with_std : bool
        Whether to scale to unit variance. Default True.
    """

    def __init__(self, columns: list, copy: bool = True,
                 with_mean: bool = True, with_std: bool = True):
        self.scaler = StandardScaler(copy=copy, with_mean=with_mean, with_std=with_std)
        self.columns = columns
        self.mean_ = None
        self.var_ = None

    def fit(self, X: pd.DataFrame, y=None):
        """
        Compute mean and std on the selected columns.

        Parameters
        ----------
        X : pd.DataFrame
            Training data.
        y : ignored

        Returns
        -------
        self
        """
        self.scaler.fit(X[self.columns], y)
        self.mean_ = np.mean(X[self.columns])
        self.var_  = np.var(X[self.columns])
        return self

    def transform(self, X: pd.DataFrame, y=None, copy=None) -> pd.DataFrame:
        """
        Scale the selected columns; preserve original column order.

        Parameters
        ----------
        X : pd.DataFrame
            Data to transform.

        Returns
        -------
        pd.DataFrame
            DataFrame with scaled columns in the original column order.
        """
        # Preserve original column order so downstream code is not surprised
        init_col_order = X.columns

        X_scaled     = pd.DataFrame(
            self.scaler.transform(X[self.columns]),
            columns=self.columns,
            index=X.index,
        )
        X_not_scaled = X.loc[:, ~X.columns.isin(self.columns)]

        return pd.concat([X_not_scaled, X_scaled], axis=1)[init_col_order]
