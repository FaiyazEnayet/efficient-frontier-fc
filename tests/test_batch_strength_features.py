"""Batch scoring must equal per-match scoring for strength bundles.

predict_proba and raw_predict attached Dixon-Coles strengths by
reading the home team from the first row of the frame and treating
the whole frame as one match. Concatenating matches, the natural
way to score a season, therefore either zeroed every strength
feature (three or more distinct teams in the frame) or applied the
first match's home team to every match. The pipeline's in-sample
scores under a strength config were computed on exactly such a
concatenated frame, evaluating the model off its training
distribution. Strength attachment is now match-aware, and batch
predictions equal per-match predictions row for row.
"""

import numpy as np
import pandas as pd

from effc.vaep.features import FEATURE_COLS, design_matrix
from effc.vaep.improved import raw_predict
from effc.vaep.models import LABELS, predict_proba
from effc.vaep.team_strength import DixonColes, attach_strength_features


class _StrengthStub:
    """Classifier whose probability depends only on st_lam_for."""

    classes_ = np.array([0, 1])

    def predict_proba(self, X):
        lam = X["st_lam_for"].to_numpy(dtype=float)
        p = 1.0 / (1.0 + np.exp(-(lam - 1.0)))
        return np.column_stack([1.0 - p, p])


def _frame(mid, home, away, n=6):
    df = pd.DataFrame(
        {
            "match_id": [mid] * n,
            "team": [home, away] * (n // 2),
            "action": ["Pass"] * n,
            "prev_action": ["Pass"] * n,
        }
    )
    for c in FEATURE_COLS:
        df[c] = 0.5
    return df


def _bundle():
    dc = DixonColes(
        attack={"Strong": 0.8, "Weak": -0.8, "Mid1": 0.2, "Mid2": -0.2},
        defence={"Strong": 0.6, "Weak": -0.6, "Mid1": 0.1, "Mid2": -0.1},
        mu=0.1,
        home_adv=0.3,
    )
    columns = list(design_matrix(_frame(1, "Strong", "Weak")).columns)
    models = {label: _StrengthStub() for label in LABELS}
    models["columns"] = columns
    models["strengths"] = dc
    models["home_team_by_match"] = {1: "Strong", 2: "Mid2", 3: "Weak"}
    return models


def _per_match(models, frames):
    parts = [predict_proba(models, f) for f in frames]
    return {
        label: np.concatenate([p[label] for p in parts]) for label in LABELS
    }


def test_batch_matches_per_match_distinct_teams():
    models = _bundle()
    frames = [_frame(1, "Strong", "Weak"), _frame(2, "Mid2", "Mid1")]
    batch = pd.concat(frames, ignore_index=True)
    got = predict_proba(models, batch)
    want = _per_match(models, frames)
    for label in LABELS:
        np.testing.assert_allclose(got[label], want[label], atol=1e-12)
    # Strengths are actually attached, not silently zeroed: the
    # stub probability varies across rows.
    assert np.std(got["scores_incl"]) > 0.05


def test_batch_matches_per_match_swapped_home():
    models = _bundle()
    # Same two teams, home side swapped in the second match.
    frames = [_frame(1, "Strong", "Weak"), _frame(3, "Weak", "Strong")]
    batch = pd.concat(frames, ignore_index=True)
    got = predict_proba(models, batch)
    want = _per_match(models, frames)
    for label in LABELS:
        np.testing.assert_allclose(got[label], want[label], atol=1e-12)


def test_batch_preserves_row_order_and_index():
    models = _bundle()
    frames = [_frame(1, "Strong", "Weak"), _frame(2, "Mid2", "Mid1")]
    batch = pd.concat(frames, ignore_index=True)
    shuffled = batch.sample(frac=1.0, random_state=7)
    got = predict_proba(models, shuffled)
    want = predict_proba(models, batch)
    pos = [batch.index.get_loc(i) for i in shuffled.index]
    for label in LABELS:
        np.testing.assert_allclose(
            got[label], want[label][pos], atol=1e-12
        )


def test_raw_predict_batch_matches_per_match():
    models = _bundle()
    frames = [_frame(1, "Strong", "Weak"), _frame(2, "Mid2", "Mid1")]
    batch = pd.concat(frames, ignore_index=True)
    got = raw_predict(models, batch)
    want = _per_match(models, frames)
    for label in LABELS:
        np.testing.assert_allclose(got[label], want[label], atol=1e-12)


def test_single_match_attachment_unchanged():
    models = _bundle()
    frame = _frame(1, "Strong", "Weak")
    direct = attach_strength_features(frame, models["strengths"], "Strong")
    got = predict_proba(models, frame)
    lam = direct["st_lam_for"].to_numpy(dtype=float)
    want = 1.0 / (1.0 + np.exp(-(lam - 1.0)))
    np.testing.assert_allclose(got["scores_incl"], want, atol=1e-12)
