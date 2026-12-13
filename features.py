"""Custom preprocessing step, saved inside the pipeline so the API can accept RAW inputs."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]


class DiabetesFeatureBuilder(BaseEstimator, TransformerMixin):
    """1) Turn impossible zeros into NaN  2) add engineered features.
    Uses fixed clinical thresholds only (no statistics learned from data -> no leakage)."""

    def fit(self, X, y=None):
        self.feature_names_in_ = list(X.columns)
        return self

    def transform(self, X):
        X = X.copy()
        X[ZERO_AS_MISSING] = X[ZERO_AS_MISSING].replace(0, np.nan)
        X["Insulin_Missing"] = X["Insulin"].isna().astype(int)
        X["Glucose_Level"] = pd.cut(X["Glucose"], [-np.inf, 100, 126, np.inf],
                                    labels=False, right=False)      # 0 normal, 1 pre, 2 high
        X["BMI_Obese"] = np.where(X["BMI"].isna(), np.nan, (X["BMI"] >= 30).astype(float))
        X["Age_Group"] = pd.cut(X["Age"], [-np.inf, 30, 45, np.inf],
                                labels=False, right=False)          # 0 <30, 1 30-44, 2 45+
        return X
