"""
stability.py
------------
Label stability. Between re-estimations, canonical_mapping ties each
segment number to a cluster profile. Between weeks, stabilize_labels
only moves a cuadrilla after confirm_weeks consecutive weeks in its
new segment.

Author : Ezau Faridh Torres Torres.
Date   : December 2026.
"""
import math
from typing import Dict, List, Optional, Tuple
from pyspark.sql import DataFrame, functions as F, Window
from .constants import CONFIRM_WEEKS
from .segmenter import Segmenter


def canonical_mapping(
    scored: DataFrame,
    k: int,
    orientation: Dict[str, float],
    previous: Optional[Segmenter],
) -> Tuple[Dict[int, int], Dict[int, Dict[str, float]]]:
    """
    Maps each k-means cluster (prediction) to a segment number.

    Without a previous model, clusters are ordered by _severity. With
    a previous model, each new cluster inherits the segment of the
    closest old profile (Hungarian assignment).
    """
    profiles = _cluster_profiles(scored, "prediction", orientation)

    if previous is None:
        sev = _severity(profiles, orientation)
        order = sorted(sev, key=lambda i: sev[i])

        return {pred: seg for seg, pred in enumerate(order)}, profiles

    old = {s: p for s, p in previous.segment_profile.items() if s >= 0}
    if len(old) != k:
        raise ValueError(
            f"El modelo previo tiene k={len(old)} y el nuevo k={k}. Con distinto "
            "k no hay continuidad de segmento posible: versiona y comunica el cambio."
        )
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

    Parameters
    ----------
    df_scored : DataFrame
        PySpark DataFrame containing cluster predictions and the
        feature columns to be aggregated.
    pred_col : str
        Name of the column containing the cluster assignments.
    orientation : Dict[str, float]
        Dictionary where keys are feature names and values are
        weights that define the importance and directional impact
        (positive or negative) of each feature on the final severity
        score.

    Returns
    -------
    Dict[int, Dict[str, float]]:
        A nested dictionary where the top-level keys are cluster
        IDs (integers). Each cluster maps to a dictionary containing
        the average value of each feature (floats) and the total
        record count under the key "_n".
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
    clusters using standard scores (Z-scores) to bring all metrics
    onto a uniform scale. It then applies a weight/direction factor
    from the "orientation" dictionary to each standardized feature
    and aggregates them into a final composite severity score for
    each cluster.

    Parameters
    ----------
    profiles : Dict[int, Dict[str, float]]
        Nested dictionary containing the average feature profiles
        for each cluster ID, typically generated by "_cluster_profiles".
    orientation : Dict[str, float]
        Dictionary where keys are feature names and values are
        weights that define the importance and directional impact
        (positive or negative) of each feature on the final severity
        score.

    Returns
    -------
    Dict[int, float]:
        A dictionary mapping each cluster ID (int) to its calculated
        composite severity score (float).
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


def _hungarian(cost: List[List[float]]) -> List[int]:
    """
    Asignación de costo mínimo. Usa scipy si está; si no, greedy.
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


def stabilize_labels(
    df: DataFrame,
    confirm_weeks: int = CONFIRM_WEEKS,
) -> DataFrame:
    """
    Adds segment_estable: a cuadrilla only changes segment after
    confirm_weeks consecutive weeks in the new one. The first
    confirm_weeks weeks of each cuadrilla are taken as they come.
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
            "segment_estable",
            F.last("_conf", ignorenulls=True).over(
                w.rowsBetween(
                    Window.unboundedPreceding,
                    Window.currentRow
                )
            )
        )
        .drop("_conf", *lags)
    )
