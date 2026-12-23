"""
stability.py
------------
Label stability. Between re-estimations, canonical_mapping ties each
segment number to a cluster profile. Between weeks, a cuadrilla only
moves after confirm_weeks consecutive weeks in its new segment:
stabilize_labels applies the rule to a table with many weeks
(evaluation) and stabilize_week to a single new week from the labels
already published (weekly production run).

Author : Ezau Faridh Torres Torres.
Date   : December 2026.
"""
import math
from typing import Dict, List, Optional, Tuple, Sequence
from pyspark.sql import DataFrame, functions as F, Window
from .segmenter import Segmenter


def canonical_mapping(
    scored: DataFrame,
    orientation: Dict[str, float],
    previous: Optional[Segmenter],
) -> Tuple[Dict[int, int], Dict[int, Dict[str, float]]]:
    """
    Maps each k-means cluster to a segment number.

    Without a previous model, clusters are ordered by _severity.
    With a previous model, each new cluster inherits the segment
    of the closest old profile (Hungarian assignment).
    """
    profiles = _cluster_profiles(scored, "prediction", orientation)

    if previous is None:
        sev = _severity(profiles, orientation)
        order = sorted(sev, key=lambda i: sev[i])

        return {pred: seg for seg, pred in enumerate(order)}, profiles

    old = {s: p for s, p in previous.segment_profile.items() if s >= 0}
    any_p = next(iter(profiles.values()))
    cols = [
        c
        for c in orientation
        if c in any_p and c in next(iter(old.values()))
    ]

    stats = {}
    for c in cols:
        vals = [profiles[i][c] for i in profiles] + [old[j][c] for j in old]
        mu = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals)) or 1.0
        stats[c] = (mu, sd)

    preds, segs = sorted(profiles), sorted(old)
    cost = [[
        sum(
            (
                ((profiles[p][c] - stats[c][0]) / stats[c][1])
                - ((old[s][c] - stats[c][0]) / stats[c][1])
            ) ** 2 for c in cols
        )
        for s in segs
    ] for p in preds]
    assign = _hungarian(cost)

    return {preds[i]: segs[assign[i]] for i in range(len(preds))}, profiles


def _cluster_profiles(
    df_scored: DataFrame,
    pred_col: str,
    orientation: Dict[str, float],
) -> Dict[int, Dict[str, float]]:
    """
    Computes the average feature profiles and record counts for
    each cluster. This function groups the scored DataFrame by
    the predicted cluster column, calculates the mean value for
    a subset of features specified in the "orientation" dictionary,
    and counts the size of each cluster. The aggregated results are
    collected and structured into a native Python dictionary for
    easy profiling.
    """
    cols = [c for c in orientation if c in df_scored.columns]
    rows = (
        df_scored
        .groupBy(pred_col)
        .agg(
            *[F.avg(F.col(c).cast("double")).alias(c) for c in cols],
            F.count(F.lit(1)).alias("_n")
        )
        .collect()
    )

    profiles: Dict[int, Dict[str, float]] = {}
    for r in rows:
        d = {
            c:
            (float(r[c]) if r[c] is not None else 0.0)
            for c in cols
        }
        d["_n"] = float(r["_n"])
        profiles[int(r[pred_col])] = d

    return profiles


def _severity(
    profiles: Dict[int, Dict[str, float]],
    orientation: Dict[str, float],
) -> Dict[int, float]:
    """
    Calculates a weighted severity index for each cluster based
    on standardized feature means.

    This function standardizes the feature averages across all
    clusters using standard scores (z-scores) to bring all metrics
    onto a uniform scale. It then applies a weight/direction factor
    from the "orientation" dictionary to each standardized feature
    and aggregates them into a final composite severity score for
    each cluster.
    """

    any_p = next(iter(profiles.values()))
    cols = [c for c in orientation if c in any_p]
    score = {i: 0.0 for i in profiles}

    for c in cols:
        vals = [profiles[i][c] for i in sorted(profiles)]
        mu = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals)) or 1.0
        for i in profiles:
            score[i] += orientation[c] * (profiles[i][c] - mu) / sd

    return score


def _hungarian(cost: Sequence[Sequence[float]]) -> List[int]:
    """
    """
    try:
        from scipy.optimize import linear_sum_assignment
        _, col = linear_sum_assignment(cost)
        return list(col)

    except Exception:
        n = len(cost)
        pairs = sorted(
            (cost[i][j], i, j)
            for i in range(n)
            for j in range(len(cost[0]))
        )
        used_r, used_c, out = set(), set(), [-1] * n
        for _, i, j in pairs:
            if i not in used_r and j not in used_c:
                out[i] = j
                used_r.add(i)
                used_c.add(j)

        return out


def stabilize_labels(df: DataFrame, confirm_weeks: int) -> DataFrame:
    """
    Adds the final segment. A cuadrilla only changes segment after
    'confirm_weeks' consecutive weeks in the new one. The first
    'confirm_weeks' weeks of each cuadrilla are taken as they come.
    """
    w = Window.partitionBy("cuadrilla_id").orderBy("week")

    lags = []
    for i in range(1, confirm_weeks):
        c = f"_lag{i}"
        df = df.withColumn(c, F.lag("segment", i).over(w))
        lags.append(c)

    cond = F.lit(True)
    for c in lags:
        cond = cond & (F.col(c) == F.col("segment"))

    return (
        df
        .withColumn(
            "_conf",
            F.when(
                cond | (F.row_number().over(w) <= F.lit(confirm_weeks)),
                F.col("segment")
            )
        )
        .withColumn(
            "final_segment",
            F.last("_conf", ignorenulls=True).over(
                w.rowsBetween(
                    Window.unboundedPreceding,
                    Window.currentRow
                )
            )
        )
        .drop("_conf", *lags)
    )


def stabilize_week(
    scored: DataFrame,
    history: DataFrame,
    confirm_weeks: int,
) -> DataFrame:
    """
    Adds the final segment to a single new week from each
    cuadrilla's previous rows.

    Parameters
    ----------
    scored : DataFrame
        Rows of the new week, one per cuadrilla, with cuadrilla_id
        and segment.
    history : DataFrame
        Last rows of each cuadrilla before the new week, from
        get_label_history with n_weeks = confirm_weeks: cuadrilla_id,
        segment (weekly label), final_segment (published label) and
        _rn (1 = most recent).
    confirm_weeks : int
        Same value as in stabilize_labels.

    Returns
    -------
    DataFrame
        'scored' with final_segment. The new segment is taken when
        the cuadrilla has fewer than confirm_weeks previous rows or
        when its last confirm_weeks - 1 segments equal the new one;
        otherwise it keeps its previous final_segment. Run week
        after week, this gives the same final_segment as
        stabilize_labels over the whole history. A history row with
        an unknown weekly label (null) never confirms a change.
    """
    lags = [f"_lag{i}" for i in range(1, confirm_weeks)]

    # State of each cuadrilla from its last confirm_weeks rows.
    state = (
        history
        .groupBy("cuadrilla_id")
        .agg(
            F.count(F.lit(1)).alias("_n_prev"),
            F.max(
                F.when(F.col("_rn") == 1, F.col("final_segment"))
            ).alias("_prev_estable"),
            *[
                F.max(
                    F.when(F.col("_rn") == i, F.col("segment"))
                ).alias(c)
                for i, c in enumerate(lags, start=1)
            ],
        )
    )

    # Confirm the new segment or keep the previous one.
    first_rows = F.coalesce(F.col("_n_prev"), F.lit(0)) < confirm_weeks
    same = F.lit(True)
    for c in lags:
        same = same & (F.col(c) == F.col("segment"))

    return (
        scored
        .join(state, on="cuadrilla_id", how="left")
        .withColumn(
            "final_segment",
            F.when(
                first_rows | same,
                F.col("segment")
            ).otherwise(
                F.coalesce(
                    F.col("_prev_estable"),
                    F.col("segment")
                )
            )
        )
        .drop("_n_prev", "_prev_estable", *lags)
    )
