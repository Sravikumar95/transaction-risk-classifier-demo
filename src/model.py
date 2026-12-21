"""Training and evaluation helpers for the educational demo."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import FEATURES, TARGET

NUMERIC = ["amount", "account_age_days", "hour", "device_mismatch", "country_mismatch", "card_present"]
CATEGORICAL = ["channel"]


@dataclass
class TrainingResult:
    name: str
    pipeline: Pipeline
    metrics: dict[str, float]
    matrix: np.ndarray
    test_rows: pd.DataFrame


def _preprocessor(scale_numeric: bool) -> ColumnTransformer:
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    numeric_pipe = Pipeline(numeric_steps)
    categorical_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [("numeric", numeric_pipe, NUMERIC), ("categorical", categorical_pipe, CATEGORICAL)]
    )


def train_models(frame: pd.DataFrame, random_state: int = 197) -> list[TrainingResult]:
    X = frame[FEATURES]
    y = frame[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=random_state, stratify=y
    )
    candidates = [
        (
            "Logistic regression",
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state),
            True,
        ),
        (
            "Random forest",
            RandomForestClassifier(
                n_estimators=180,
                min_samples_leaf=3,
                class_weight="balanced_subsample",
                random_state=random_state,
                n_jobs=-1,
            ),
            False,
        ),
    ]
    results = []
    for name, estimator, scale in candidates:
        pipeline = Pipeline([("prep", _preprocessor(scale)), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        # The illustrative threshold stays fixed at 0.50 for comparison.
        predictions = (probabilities >= 0.50).astype(int)
        metrics = {
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1": f1_score(y_test, predictions, zero_division=0),
            "Average precision": average_precision_score(y_test, probabilities),
        }
        results.append(
            TrainingResult(
                name=name,
                pipeline=pipeline,
                metrics=metrics,
                matrix=confusion_matrix(y_test, predictions, labels=[0, 1]),
                test_rows=X_test.assign(actual=y_test.to_numpy(), score=probabilities).reset_index(drop=True),
            )
        )
    return results


def explain_prediction(pipeline: Pipeline, row: pd.DataFrame) -> pd.DataFrame:
    """Return transparent local changes from a neutral reference prediction.

    For each feature, replace that one value with a typical reference value and
    show how the model probability changes. This is a simple teaching aid, not a
    causal explanation or a formal SHAP value.
    """
    base_probability = float(pipeline.predict_proba(row[FEATURES])[:, 1][0])
    reference = row[FEATURES].copy()
    for column in NUMERIC:
        reference.loc[:, column] = 0 if column.endswith("mismatch") or column == "card_present" else 0
    reference.loc[:, "channel"] = "mobile"
    changes = []
    for feature in FEATURES:
        comparison = row[FEATURES].copy()
        comparison.loc[:, feature] = reference.iloc[0][feature]
        reference_probability = float(pipeline.predict_proba(comparison)[:, 1][0])
        changes.append(
            {
                "Feature": feature,
                "Observed value": str(row.iloc[0][feature]),
                "Reference value": str(reference.iloc[0][feature]),
                "Change vs. reference (pp)": round((base_probability - reference_probability) * 100, 2),
            }
        )
    return pd.DataFrame(changes).sort_values("Change vs. reference (pp)", ascending=False)
