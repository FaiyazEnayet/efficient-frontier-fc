"""Independent oracle for Stage 3 U08 (part 1).

Scores player-value forecasts against held-forward reality, using
nothing but the predicted ratings and the realized later period. The
oracle never touches the shipped rating code: it recomputes realized
per-90, totals and minutes from raw later-period frames, so a bug in
the rating path cannot flatter its own score.

The frozen test split is never scored in part 1: baseline capture
scores the validation split only.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from effc.models import player_value as contract
from effc.ratings.ratings import build_ratings


class SplitRegistry:
    """Frozen train/validation/test split, recorded by match ID.

    The three sets are disjoint by construction (overlap raises) and
    the digest binds the exact split, so a later run cannot silently
    resplit. Matches are ordered by date: training is strictly
    earlier than validation, which is strictly earlier than test.
    """

    def __init__(self, train_ids, validation_ids, test_ids):
        self.train_ids = sorted({int(i) for i in train_ids})
        self.validation_ids = sorted({int(i) for i in validation_ids})
        self.test_ids = sorted({int(i) for i in test_ids})
        overlap = (set(self.train_ids) & set(self.validation_ids)
                   | set(self.train_ids) & set(self.test_ids)
                   | set(self.validation_ids) & set(self.test_ids))
        if overlap:
            raise ValueError(
                f"split overlap on match IDs {sorted(overlap)}; train, "
                "validation and test must be disjoint"
            )

    @property
    def digest(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:16]

    def to_dict(self) -> dict:
        return {"train_ids": self.train_ids,
                "validation_ids": self.validation_ids,
                "test_ids": self.test_ids}


def held_forward_errors(predicted_per90, realized_per90) -> dict:
    """Per-player squared and absolute error of a per-90 forecast.

    Both inputs are per-player Series indexed by player_id. Only
    players present in both are scored; players with no later
    appearance are reported separately by missing_later_appearances,
    never silently scored as zero.
    """
    joined = pd.DataFrame({"pred": predicted_per90,
                           "real": realized_per90}).dropna()
    err = joined["pred"] - joined["real"]
    return {
        "n_scored": int(len(joined)),
        "mse": float(np.mean(err.to_numpy() ** 2)) if len(err) else 0.0,
        "mae": float(np.mean(np.abs(err.to_numpy()))) if len(err) else 0.0,
        "bias": float(np.mean(err.to_numpy())) if len(err) else 0.0,
    }


def minutes_prediction_quality(predicted_minutes, realized_minutes) -> dict:
    """How well predicted future minutes match realized minutes.

    Both inputs are per-player Series indexed by player_id. Players
    with no later appearance count as realized zero minutes: that is
    the availability miss the contract is about, so it is scored
    here and also listed by missing_later_appearances.
    """
    joined = pd.DataFrame({"pred": predicted_minutes,
                           "real": realized_minutes})
    joined["real"] = joined["real"].fillna(0.0)
    joined = joined.dropna(subset=["pred"])
    err = joined["pred"] - joined["real"]
    corr = float(joined["pred"].corr(joined["real"])) \
        if len(joined) > 1 else 0.0
    return {
        "n_scored": int(len(joined)),
        "mae": float(np.mean(np.abs(err.to_numpy()))) if len(err) else 0.0,
        "bias": float(np.mean(err.to_numpy())) if len(err) else 0.0,
        "correlation": corr if np.isfinite(corr) else 0.0,
    }


def rank_correlation(predicted, realized) -> float:
    """Spearman rank correlation between forecast and realized per-90.

    Only players present in both are ranked. Returns 0.0 when fewer
    than two players overlap.
    """
    joined = pd.DataFrame({"pred": predicted,
                           "real": realized}).dropna()
    if len(joined) < 2:
        return 0.0
    rho = spearmanr(joined["pred"], joined["real"]).statistic
    return float(rho) if np.isfinite(rho) else 0.0


def top_k_overlap(predicted, realized, k: int) -> dict:
    """Stability of the top-k by forecast against the top-k realized.

    Returns the overlap count and share, plus both top-k id lists so
    the disagreement is inspectable instead of a bare number.
    """
    pred_top = list(predicted.sort_values(ascending=False).head(k).index)
    real_top = list(realized.sort_values(ascending=False).head(k).index)
    overlap = len(set(pred_top) & set(real_top))
    return {
        "k": int(k),
        "overlap": int(overlap),
        "overlap_share": float(overlap / k) if k else 0.0,
        "predicted_top_k": [int(i) for i in pred_top],
        "realized_top_k": [int(i) for i in real_top],
    }


def squad_value_and_regret(selected_ids, realized_totals,
                           squad_size: int = 11) -> dict:
    """Realized squad total value and regret against the oracle squad.

    realized_totals maps player_id to realized total VAEP in the later
    period. The oracle squad is the top squad_size players by realized
    total, so it upper-bounds the scored quantity by construction and
    regret is never negative.
    """
    totals = pd.Series(realized_totals, dtype=float)
    selected = [i for i in selected_ids if i in totals.index]
    value = float(totals.loc[selected].sum()) if selected else 0.0
    oracle_ids = list(totals.sort_values(ascending=False)
                      .head(squad_size).index)
    oracle_value = float(totals.loc[oracle_ids].sum())
    return {
        "squad_size": int(squad_size),
        "n_selected_scored": int(len(selected)),
        "realized_value": value,
        "oracle_value": oracle_value,
        "regret": float(oracle_value - value),
        "oracle_ids": [int(i) for i in oracle_ids],
    }


def missing_later_appearances(train_ids, later_ids) -> dict:
    """Players rated on the training period who never appear later.

    These players contribute zero realized value and are counted
    explicitly instead of silently dragging a pooled rate.
    """
    missing = sorted(set(train_ids) - set(later_ids))
    return {
        "n_train": int(len(set(train_ids))),
        "n_later": int(len(set(later_ids))),
        "n_missing": int(len(missing)),
        "missing_ids": [int(i) for i in missing],
    }


def errors_by_position(predicted_per90, realized_per90,
                       pos_group: pd.Series) -> dict:
    """Held-forward per-90 errors broken down by position group."""
    joined = pd.DataFrame({"pred": predicted_per90,
                           "real": realized_per90}).dropna()
    joined["pos_group"] = pos_group.reindex(joined.index)
    out = {}
    for group, rows in joined.groupby("pos_group"):
        err = rows["pred"] - rows["real"]
        out[str(group)] = {
            "n": int(len(rows)),
            "mse": float(np.mean(err.to_numpy() ** 2)),
            "mae": float(np.mean(np.abs(err.to_numpy()))),
        }
    return out


def realized_per90(player_match: pd.DataFrame,
                   minutes: pd.DataFrame) -> pd.Series:
    """Realized per-90 from raw later-period frames, recomputed here
    so the oracle never trusts a rating column for its ground truth.
    """
    pm = player_match.merge(
        minutes[["match_id", "player_id", "minutes"]],
        on=["match_id", "player_id"], how="left")
    pm["minutes"] = pm["minutes"].fillna(0.0)
    tot = pm.groupby("player_id").agg(vaep=("vaep", "sum"),
                                      minutes=("minutes", "sum"))
    tot = tot[tot["minutes"] > 0]
    return (tot["vaep"] / tot["minutes"] * 90.0).rename("realized_per90")


def realized_totals(player_match: pd.DataFrame) -> pd.Series:
    """Realized total VAEP per player in the later period."""
    return player_match.groupby("player_id")["vaep"].sum().rename(
        "realized_total")


def realized_minutes(minutes: pd.DataFrame) -> pd.Series:
    """Realized total minutes per player in the later period."""
    return minutes.groupby("player_id")["minutes"].sum().rename(
        "realized_minutes")


def baseline_capture(train_pm: pd.DataFrame, train_minutes: pd.DataFrame,
                     wage_map: pd.DataFrame,
                     validation_pm: pd.DataFrame,
                     validation_minutes: pd.DataFrame,
                     split: SplitRegistry, squad_size: int = 11,
                     top_k: int = 5) -> dict:
    """Capture the frozen original-shrinkage baseline.

    Rates players on the training period only with the shipped fixed
    shrinkage, then scores the validation period with the oracle.
    The frozen test split is never scored here. Selection for the
    squad-value metric is the top squad by expected contribution
    (training minutes times shrunk per-90), the shipped objective.
    """
    contract.validate_no_u08_selection()
    ratings = build_ratings(
        train_pm, train_minutes, wage_map,
        min_minutes=contract.ORIGINAL_MIN_MINUTES,
        shrink_k=contract.ORIGINAL_SHRINK_K,
    )
    pred = ratings.set_index("player_id")["vaep_per90"]
    pos = ratings.set_index("player_id")["pos_group"]
    train_mins = ratings.set_index("player_id")["minutes"]

    real_per90 = realized_per90(validation_pm, validation_minutes)
    real_tot = realized_totals(validation_pm)
    real_mins = realized_minutes(validation_minutes)

    # Stable-exposure baseline: the future per-match rate equals the
    # training per-match rate, scaled to the validation match count.
    # Predicting the raw training total would double-count whenever
    # the periods hold different numbers of matches.
    n_train_matches = int(train_pm["match_id"].nunique())
    n_val_matches = int(validation_pm["match_id"].nunique())
    pred_mins = (train_mins / max(n_train_matches, 1)
                 * n_val_matches).reindex(
        real_mins.index.union(train_mins.index))
    exp_contrib = train_mins * pred / 90.0
    selected = list(exp_contrib.sort_values(ascending=False)
                    .head(squad_size).index)

    return {
        "contract_version": contract.CONTRACT_VERSION,
        "contract_digest": contract.contract_digest(),
        "baseline": "fixed_shrink",
        "shrink_k": contract.ORIGINAL_SHRINK_K,
        "min_minutes": contract.ORIGINAL_MIN_MINUTES,
        "split": split.to_dict(),
        "split_digest": split.digest,
        "n_train_players": int(len(ratings)),
        "n_validation_players": int(real_per90.index.nunique()),
        "per90_errors": held_forward_errors(pred, real_per90),
        "minutes_quality": minutes_prediction_quality(pred_mins, real_mins),
        "rank_correlation": rank_correlation(pred, real_per90),
        "top_k": top_k_overlap(pred, real_per90, top_k),
        "squad": squad_value_and_regret(selected, real_tot, squad_size),
        "missing": missing_later_appearances(
            ratings["player_id"], real_tot.index),
        "errors_by_position": errors_by_position(pred, real_per90, pos),
    }
