"""Single-class VAEP training labels must not invert probabilities.

HistGradientBoostingClassifier fitted on one class still returns two
probability columns, with the first column holding the probability of
that sole class. Reading column 1 unconditionally therefore reports
P(goal) near 0 for a model trained only on goals.
"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from effc.vaep import improved as imp
from effc.vaep.models import LABELS, predict_proba, train_goal_models
from tests.test_team_strength import league


def _frames_with_constant_labels(value):
    frames, _meta = league()
    out = []
    for frame in frames[:3]:
        frame = frame.copy()
        for label in LABELS:
            frame[label] = value
        out.append(frame)
    return out


def test_all_goal_training_predicts_goal_probability_near_one():
    frames = _frames_with_constant_labels(1)
    models = train_goal_models(frames, seed=0)
    preds = predict_proba(models, frames[0])
    for label in LABELS:
        assert np.all(preds[label] > 0.99), label


def test_no_goal_training_predicts_goal_probability_near_zero():
    frames = _frames_with_constant_labels(0)
    models = train_goal_models(frames, seed=0)
    preds = predict_proba(models, frames[0])
    for label in LABELS:
        assert np.all(preds[label] < 0.01), label


def test_calibrated_model_wrapping_single_class_classifier():
    rng = np.random.RandomState(0)
    X = rng.randn(60, 3)
    clf = HistGradientBoostingClassifier(max_iter=5, random_state=0)
    clf.fit(X, np.ones(60, dtype=int))
    model = imp.CalibratedGoalModel(clf, blend_w=0.0, base_rate=1.0)
    out = model.predict_proba(X)[:, 1]
    assert np.all(out > 0.99)
