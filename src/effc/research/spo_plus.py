"""SPO+ structured loss for Stage 3 U09 (part 2).

Part 1 fitted a pairwise ranking loss, which learns from hundreds of
within-group player pairs per episode. A structured
predict-then-optimize loss is different: it learns from whole
decisions. SPO+ (Elmachtoub and Grigas) trains the cost forecast
directly against the regret of the decision it induces, instead of
against a per-player error. For a predicted cost vector ``c_hat``
and true costs ``c`` over a feasible set ``S``:

    l_SPO+(c_hat, c) = max_{w in S} (c - 2 c_hat)^T w
                       + 2 c_hat^T w*(c) - c^T w*(c)

where ``w*(c)`` is the cost-minimising decision. The loss is convex
in ``c_hat`` and upper-bounds the true SPO loss
``c^T w*(c_hat) - c^T w*(c)``, with a subgradient
``2 (w*(c) - w*(2 c_hat - c))`` that needs only two solves of the
decision problem per instance.

In this repo a decision is a squad: the feasible set is the exact
MILP (same eligible set, budget and quotas as the oracle), costs are
negated realised totals (the MILP maximises value, so minimising
cost is maximising realised value), and predicted costs come from a
linear model over the same three pre-decision features the pairwise
ranker uses.

The data-sufficiency gate is the point of this module. One SPO+
loss term exists per decision instance, so with two training
episodes and two budgets there are four training instances for a
three-feature model: the weights are unidentified and any test
"win" would be noise. ``assess_spo_data_sufficiency`` refuses that
fit, and ``SpoPlusLearner.fit`` enforces the refusal, so the
structured-loss comparison is not run on the frozen episodes. The
trainer itself is implemented and verified on synthetic decision
instances, so the comparison can run once more episodes exist.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from effc.research import decision_aware_trainer as trainer
from effc.research import decision_regret as regret_mod

#: A structured loss is fitted one loss term per decision instance,
#: so the gate counts decision instances (episode x budget), not
#: players or pairs. Ten instances is the floor: below it a model
#: with any real feature count is fitting noise.
MIN_TRAIN_DECISIONS = 10
#: At least three decision instances per fitted feature, so the
#: weights are not determined by a single episode.
MIN_DECISIONS_PER_FEATURE = 3
SPO_PLUS_STEPS = 400
SPO_PLUS_LR = 0.05


def _solve_costs(solve, costs):
    """Normalise a solver return to a 0/1 selection and objective."""
    selection, objective = solve(np.asarray(costs, dtype=float))
    selection = np.asarray(selection, dtype=float)
    if selection.ndim != 1 or len(selection) != len(costs):
        raise ValueError("solver must return one selection entry per cost")
    if not np.all(np.isin(selection, [0.0, 1.0])):
        raise ValueError("solver selection must be 0/1")
    return selection, float(objective)


def spo_loss(predicted_costs, true_costs, solve) -> float:
    """True SPO loss: cost of the predicted decision minus optimal.

    ``solve(costs)`` returns the cost-minimising selection and its
    objective. The loss is zero when the predicted costs induce an
    optimal decision, positive otherwise, and never negative.
    """
    predicted = np.asarray(predicted_costs, dtype=float)
    true = np.asarray(true_costs, dtype=float)
    if predicted.shape != true.shape:
        raise ValueError("predicted and true costs must share a shape")
    w_pred, _ = _solve_costs(solve, predicted)
    _, obj_star = _solve_costs(solve, true)
    return float(true @ w_pred - obj_star)


def spo_plus_loss(predicted_costs, true_costs, solve) -> float:
    """SPO+ surrogate loss (Elmachtoub and Grigas).

    Equals ``-min_w (2 c_hat - c)^T w + 2 c_hat^T w*(c) - c^T w*(c)``.
    Convex in the predicted costs, zero when the prediction equals
    the true costs, and an upper bound on the true SPO loss.
    """
    predicted = np.asarray(predicted_costs, dtype=float)
    true = np.asarray(true_costs, dtype=float)
    if predicted.shape != true.shape:
        raise ValueError("predicted and true costs must share a shape")
    w_star, obj_star = _solve_costs(solve, true)
    _, obj_perturbed = _solve_costs(solve, 2.0 * predicted - true)
    return float(
        -obj_perturbed + 2.0 * predicted @ w_star - true @ w_star
    )


def spo_plus_subgradient(predicted_costs, true_costs, solve) -> np.ndarray:
    """Subgradient of the SPO+ loss with respect to predicted costs.

    ``2 (w*(c) - w*(2 c_hat - c))``: two solves, no differentiation
    through the optimiser. Zero when the perturbed decision agrees
    with the optimal one.
    """
    predicted = np.asarray(predicted_costs, dtype=float)
    true = np.asarray(true_costs, dtype=float)
    if predicted.shape != true.shape:
        raise ValueError("predicted and true costs must share a shape")
    w_star, _ = _solve_costs(solve, true)
    w_perturbed, _ = _solve_costs(solve, 2.0 * predicted - true)
    return 2.0 * (w_star - w_perturbed)


def fit_linear_spo_plus(instances, steps: int = SPO_PLUS_STEPS,
                        lr: float = SPO_PLUS_LR) -> dict:
    """Fit a linear cost model by SPO+ subgradient descent.

    ``instances`` is a list of ``(X, true_costs, solve)`` triples:
    ``X`` is the per-player feature matrix, ``true_costs`` the true
    cost vector in the same player order, and ``solve`` the
    cost-minimising decision oracle for that instance. Features are
    standardised on the pooled training instances, the weights start
    at zero, and a fixed number of full-batch subgradient steps run,
    so the fit is deterministic. Returns the weights, the
    standardisation, and the per-step mean SPO+ loss.
    """
    if not instances:
        raise ValueError("SPO+ fitting needs at least one instance")
    raw = [np.asarray(x, dtype=float) for x, _, _ in instances]
    pooled = np.vstack(raw)
    if pooled.ndim != 2 or pooled.shape[1] == 0:
        raise ValueError("SPO+ instances need a non-empty feature matrix")
    mean = pooled.mean(axis=0)
    scale = pooled.std(axis=0)
    scale[scale == 0] = 1.0
    standardised = [(x - mean) / scale for x in raw]
    weights = np.zeros(pooled.shape[1])
    history = []
    for _ in range(int(steps)):
        grads = []
        losses = []
        for (x, true_costs, solve), xs in zip(instances, standardised):
            predicted = xs @ weights
            losses.append(spo_plus_loss(predicted, true_costs, solve))
            sub = spo_plus_subgradient(predicted, true_costs, solve)
            grads.append(xs.T @ sub)
        history.append(float(np.mean(losses)))
        weights = weights - float(lr) * np.mean(grads, axis=0)
    return {
        "weights": weights,
        "feature_mean": mean,
        "feature_scale": scale,
        "loss_history": history,
        "n_instances": len(instances),
    }


def assess_spo_data_sufficiency(n_train_decisions: int,
                                n_features: int) -> dict:
    """Gate the structured-loss comparison on decision-instance count.

    A pairwise ranker learns from hundreds of player pairs per
    episode; SPO+ learns one loss term per whole decision. The gate
    therefore counts decisions (episodes x budgets) against the
    feature count: at least ten training decisions and at least
    three decisions per feature. Returns the verdict, the counts and
    the reasons, so a refusal is auditable rather than a bare no.
    """
    n_train_decisions = int(n_train_decisions)
    n_features = int(n_features)
    reasons = []
    if n_train_decisions < MIN_TRAIN_DECISIONS:
        reasons.append(
            f"only {n_train_decisions} training decisions, need at "
            f"least {MIN_TRAIN_DECISIONS}"
        )
    needed = MIN_DECISIONS_PER_FEATURE * max(n_features, 1)
    if n_train_decisions < needed:
        reasons.append(
            f"only {n_train_decisions} training decisions for "
            f"{n_features} features, need at least {needed} "
            f"({MIN_DECISIONS_PER_FEATURE} per feature)"
        )
    return {
        "sufficient": not reasons,
        "n_train_decisions": n_train_decisions,
        "n_features": n_features,
        "min_train_decisions": MIN_TRAIN_DECISIONS,
        "min_decisions_per_feature": MIN_DECISIONS_PER_FEATURE,
        "reasons": reasons,
    }


class SpoPlusLearner:
    """Linear SPO+ cost model over pre-decision player features.

    Same three features as the pairwise ranker (forecast per-90, log
    training minutes, deviation from the group target), fitted by the
    SPO+ subgradient on earlier episodes only. ``fit`` enforces the
    data-sufficiency gate: on the frozen U09 episodes it refuses,
    because two training episodes cannot identify a structured loss.
    ``adjust`` feeds the model's own predicted totals to the MILP
    directly (no rerank): the point of a structured loss is that the
    forecast itself is trained for the decision, so its scale is the
    model's, not the incumbent's.
    """

    name = "spo_plus"

    def __init__(self, steps: int = SPO_PLUS_STEPS, lr: float = SPO_PLUS_LR):
        self.steps = int(steps)
        self.lr = float(lr)
        self.weights_: np.ndarray | None = None
        self.feature_mean_: np.ndarray | None = None
        self.feature_scale_: np.ndarray | None = None
        self.gate_: dict | None = None

    def _episode_solve(self, episode, budget, order):
        """Cost-minimising squad solve for one episode and budget.

        Costs are negated values: minimising costs maximises the
        predicted total under the episode constraints. Returns a
        solver taking a cost vector in ``order`` (player ids), the
        same order the feature matrix rows use, so the selection
        mask lines up with the costs by construction.
        """
        order = pd.Index(order, name="player_id")

        def solve(costs):
            values = pd.Series(
                -np.asarray(costs, dtype=float), index=order
            )
            squad, _ = regret_mod.select_with_values(
                episode, values, float(budget)
            )
            selected = set(int(i) for i in squad["player_id"].tolist())
            mask = np.array(
                [1.0 if int(pid) in selected else 0.0 for pid in order]
            )
            return mask, float(np.asarray(costs, dtype=float) @ mask)

        return solve

    def fit(self, episodes, budgets=None) -> "SpoPlusLearner":
        episodes = list(episodes)
        if not episodes:
            raise ValueError("SPO+ learner needs at least one fit episode")
        budgets = list(budgets) if budgets is not None else list(
            episodes[0].budgets
        )
        n_features = 3
        gate = assess_spo_data_sufficiency(
            len(episodes) * len(budgets), n_features
        )
        self.gate_ = gate
        if not gate["sufficient"]:
            raise ValueError(
                "SPO+ data gate fails: " + "; ".join(gate["reasons"])
                + ". The structured-loss comparison is not run on "
                "these episodes."
            )
        instances = []
        for episode in episodes:
            forecast = trainer.build_base_forecast(episode)
            frame = trainer.PairwiseRanker._features(episode, forecast)
            realised = regret_mod.realized_totals(episode)
            common = sorted(
                set(frame.index.tolist()) & set(realised.index.tolist())
            )
            x = frame.loc[common].to_numpy(dtype=float)
            true_costs = -realised.loc[common].to_numpy(dtype=float)
            for budget in budgets:
                instances.append(
                    (x, true_costs,
                     self._episode_solve(episode, budget, common))
                )
        fitted = fit_linear_spo_plus(instances, steps=self.steps, lr=self.lr)
        self.weights_ = fitted["weights"]
        self.feature_mean_ = fitted["feature_mean"]
        self.feature_scale_ = fitted["feature_scale"]
        self.loss_history_ = fitted["loss_history"]
        return self

    def _predicted_totals(self, episode, forecast: dict) -> pd.Series:
        if self.weights_ is None:
            raise ValueError("SPO+ learner is not fitted yet")
        frame = trainer.PairwiseRanker._features(episode, forecast)
        xs = (frame.to_numpy(dtype=float) - self.feature_mean_) / self.feature_scale_
        costs = xs @ self.weights_
        return pd.Series(
            -costs, index=frame.index, name="expected_total"
        )

    def adjust(self, episode, forecast: dict) -> pd.Series:
        return self._predicted_totals(episode, forecast)

    def predicted_per90(self, episode, forecast: dict) -> pd.Series:
        """Per-90 behind the SPO+ totals, for the tradeoff table."""
        totals = self._predicted_totals(episode, forecast)
        minutes = forecast["pred_minutes"].reindex(totals.index)
        per90 = totals / minutes.where(minutes > 0) * 90.0
        return per90.rename("per90")
