"""
labels.py
---------
Segment labels from worst to best (LABELS: Carbon ... Diamante). The
order is learned once at fit time from a weighted sum of business
metrics and frozen in the Segmenter, so a segment keeps its label
every week. score() names each segment by its label.

Author : Ezau Faridh Torres Torres.
Date   : December 2026.
"""
import math
from typing import Dict, Sequence, Tuple
from pyspark.sql import Column, DataFrame, functions as F
from .constants import LABELS, LABEL_METRICS


def fit_labels(
    df_raw: DataFrame,
    scored: DataFrame,
    cluster_to_segment: Dict[int, int],
    metrics: Sequence[Tuple[str, str, str, float]] = LABEL_METRICS,
    labels: Sequence[str] = LABELS,
) -> Tuple[Dict[int, str], Dict[int, float], Dict[int, Dict[str, float]]]:
    """
    Labels each segment from its business metrics on the training rows.

    Parameters
    ----------
    df_raw : DataFrame
        Original ABT (amounts as they come, not deflated).
    scored : DataFrame
        Training rows with cuadrilla_id, week and prediction.
    cluster_to_segment : Dict[int, int]
        Mapping from k-means cluster to segment.
    metrics : Sequence
        (metric, numerator, denominator, weight). Each metric is the
        ratio of the sums of its columns over the rows of the segment.
    labels : Sequence[str]
        Labels from worst to best. There must be one per segment.

    Returns
    -------
    segment_label, segment_score, segment_metrics : Dict
        Label, score and metric values of each segment.
    """
    cols = list(dict.fromkeys(c for _, num, den, _ in metrics for c in (num, den)))
    missing = [c for c in cols if c not in df_raw.columns]
    if missing:
        raise ValueError(f"Faltan columnas para las etiquetas: {missing}.")

    rows = (
        scored
        .select(
            "cuadrilla_id",
            "week",
            lookup(cluster_to_segment, "prediction").alias("segment"),
        )
        .join(
            df_raw.select("cuadrilla_id", "week", *cols),
            on=["cuadrilla_id", "week"],
        )
        .groupBy("segment")
        .agg(*[
            F.sum(F.coalesce(F.col(c).cast("double"), F.lit(0.0))).alias(c)
            for c in cols
        ])
        .collect()
    )

    values: Dict[int, Dict[str, float]] = {}
    for r in rows:
        s = int(r["segment"])
        values[s] = {}
        for name, num, den, _ in metrics:
            if not r[den]:
                raise ValueError(
                    f"El segmento {s} tiene {den} = 0; no se puede calcular {name}."
                )
            values[s][name] = float(r[num]) / float(r[den])

    segment_label, segment_score = rank_segments(values, metrics, labels)

    return segment_label, segment_score, values


def rank_segments(
    values: Dict[int, Dict[str, float]],
    metrics: Sequence[Tuple[str, str, str, float]] = LABEL_METRICS,
    labels: Sequence[str] = LABELS,
) -> Tuple[Dict[int, str], Dict[int, float]]:
    """
    Score of each segment = sum of weight * z-score of each metric,
    with the z-scores taken across segments. The lowest score gets
    labels[0] and the highest labels[-1]; ties break by segment.
    """
    if len(values) != len(labels):
        raise ValueError(
            f"Hay {len(values)} segmentos y {len(labels)} etiquetas; "
            "deben coincidir."
        )
    segments = sorted(values)
    score = {s: 0.0 for s in segments}
    for name, _, _, weight in metrics:
        vals = [values[s][name] for s in segments]
        mu = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals)) or 1.0
        for s in segments:
            score[s] += weight * (values[s][name] - mu) / sd

    order = sorted(segments, key=lambda s: (score[s], s))

    return {s: labels[i] for i, s in enumerate(order)}, score


def lookup(mapping: Dict, col: str) -> Column:
    """
    Column with mapping[col]; null when the value of col is not a key.
    """
    return F.create_map([
        F.lit(x)
        for kv in sorted(mapping.items())
        for x in kv
    ])[F.col(col)]
