"""P(scores) and P(concedes) estimators: gradient boosting on game states.

Two window conventions (see vaep.values for why both are needed):
  incl: goal in actions i..i+k-1 (the action's own goal counts)
  excl: goal in actions i+1..i+k
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

LABELS = ["scores_incl", "scores_excl", "concedes_incl", "concedes_excl"]


def positive_class_proba(clf, X) -> np.ndarray:
    """P(y = 1) from a fitted classifier, single-class safe.

    A classifier trained on one class may still return two
    probability columns with the sole class first, so column 1 is
    not always P(y = 1). Locate the positive class in ``classes_``
    instead; wrappers without ``classes_`` return
    [P(y = 0), P(y = 1)] by construction.
    """
    proba = np.asarray(clf.predict_proba(X), dtype=float)
    classes = getattr(clf, "classes_", None)
    if classes is None:
        return proba[:, 1]
    classes = list(classes)
    if 1 not in classes:
        return np.zeros(proba.shape[0], dtype=float)
    return proba[:, classes.index(1)]


def train_goal_models(
    frames: list[pd.DataFrame], seed: int = 0
) -> dict:
    """Train on pooled action frames. Returns {label: clf} + columns."""
    from effc.vaep.features import design_matrix

    df = pd.concat(frames, ignore_index=True)
    X = design_matrix(df)
    models: dict = {}
    for label in LABELS:
        y = df[label].to_numpy()
        clf = HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.06,
            max_leaf_nodes=31,
            min_samples_leaf=50,
            l2_regularization=1.0,
            random_state=seed,
        )
        clf.fit(X, y)
        models[label] = clf
    models["columns"] = list(X.columns)
    return models


def attach_bundle_strengths(models: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Attach a bundle's frozen Dixon-Coles strengths, match by match.

    Pure inference: the strengths were fit on training matches only
    and nothing is fit here. Attachment is match-aware, so a frame
    spanning many matches scores exactly as its matches scored one
    at a time; bundles without strengths return the frame unchanged.
    """
    if "strengths" not in models:
        return df
    from effc.vaep.team_strength import attach_strength_features_batch

    return attach_strength_features_batch(
        df, models["strengths"], models.get("home_team_by_match", {})
    )


def predict_proba(models: dict, df: pd.DataFrame) -> dict[str, np.ndarray]:
    from effc.vaep.features import design_matrix

    df = attach_bundle_strengths(models, df)
    X = design_matrix(df).reindex(columns=models["columns"], fill_value=0.0)
    return {label: positive_class_proba(models[label], X) for label in LABELS}


def brier_score(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((y - p) ** 2))
