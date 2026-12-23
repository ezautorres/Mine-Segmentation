"""
scoring.py
----------
Applies a fitted Segmenter.

Author : Ezau Faridh Torres Torres.
Date   : December 2026.
"""
import math
from typing import Callable, List, Optional, Sequence
from pyspark.sql import (
    SparkSession,
    Column,
    DataFrame,
    functions as F,
    types as T,
)
from .constants import (
    NO_LABEL,
    ORIGIN_MODEL,
    ORIGIN_PARTIAL,
    ORIGIN_FEW_CLIENTS,
    ORIGIN_NO_TENURE,
    ORIGIN_NO_DATA,
)
from .features import (
    add_eligibility,
    build_features,
    apply_caps,
    availability,
)
from .labels import lookup
from .segmenter import Segmenter


def score(df: DataFrame, seg: Segmenter) -> DataFrame:
    """
    Assigns a segment to every (cuadrilla_id, week):
    the label of a k-means cluster. segment_origin says how:
    - MODEL: eligible rows, the model as fitted.
    - PARTIAL, FEW_CLIENTS, NO_TENURE: rows that are not
      eligible, the closest centroid using only the features
      that come from data.
    - NO_DATA: no feature comes from data; segment is NO_LABEL.
    """
    df = add_eligibility(df)
    specs = seg.specs

    # Create features.
    feat, _ = build_features(
        df=df,
        priors=seg.priors,
        specs=specs,
        m=seg.shrink_m,
    )
    feat = apply_caps(feat, seg.caps)

    # Separate cuadrillas.
    eligibles = feat.where(F.col("is_eligible"))
    non_eligibles = feat.where(~F.col("is_eligible"))

    # Process eligibles: apply model.
    eligibles = seg.pipeline_model.transform(eligibles)
    eligibles = (
        eligibles
        .withColumn(
            "segment",
            lookup(seg.cluster_label, "prediction")
        )
    )
    eligibles = _add_centroid_distances(eligibles, seg)

    # Process non-eligibles: apply model.
    non_eligibles = assign_non_eligible(non_eligibles, seg)

    return (
        eligibles
        .withColumn("segment_origin", F.lit(ORIGIN_MODEL))
        .unionByName(non_eligibles, allowMissingColumns=True)
        .drop("features", "_features_raw", "_features_std")
    )


def assign_non_eligible(df: DataFrame, seg: Segmenter) -> DataFrame:
    """
    Label for rows that are not eligible: the closest centroid,
    measuring the distance in the model's space but only over
    the features that come from data. The rest of the features
    of these rows are fill values, not data, so they are left out.
    Adds prediction (cluster, null if no feature has
    data), segment and segment_origin:
    - FEW_CLIENTS: long-time clients, requests and plans, so it is
      not eligible only because it has fewer than MIN_CLIENTS clients.
    - PARTIAL: long-time clients, but no requests or no plans.
    - NO_TENURE: no long-time client; its aggregates use all its
      clients.
    - NO_DATA: nothing could be compared.
    """
    out = seg.pipeline_model.transform(df)
    out = _add_nearest_cluster(
        df=out,
        seg=seg,
        available=availability(seg.features, seg.block_of, seg.specs),
        out="prediction",
    )

    return (
        out
        .withColumn(
            "segment",
            F.coalesce(
                lookup(seg.cluster_label, "prediction"),
                F.lit(NO_LABEL)
            )
        )
        .withColumn(
            "segment_origin",
            F.when(
                F.col("prediction").isNull(),
                F.lit(ORIGIN_NO_DATA)
            ).when(
                (F.col("has_features") == 1)
                & (F.coalesce(F.col("n_reqs"), F.lit(0)) > 0)
                & (F.coalesce(F.col("n_plans"), F.lit(0)) > 0),
                F.lit(ORIGIN_FEW_CLIENTS)
            ).when(
                F.col("has_features") == 1,
                F.lit(ORIGIN_PARTIAL)
            ).otherwise(F.lit(ORIGIN_NO_TENURE))
        )
    )


def _add_nearest_cluster(
    df: DataFrame,
    seg: Segmenter,
    available: Column,
    out: str,
) -> DataFrame:
    """
    Adds the k-means cluster whose centroid is closest to the
    row's feature vector, using only the positions where 'available'
    is true. Null when no position is available.
    """
    centers = [
        [float(x) for x in c]
        for c in seg.kmeans_model.clusterCenters()
    ]
    nearest = F.udf(_nearest_center(centers), T.IntegerType())

    return df.withColumn(out, nearest(F.col("features"), available))


def _nearest_center(
    centers: List[List[float]],
) -> Callable[[Sequence[float], Sequence[bool]], Optional[int]]:
    """
    """
    def nearest(vector, available):
        if vector is None or available is None:
            return None
        x = [float(v) for v in vector]
        dims = [i for i, ok in enumerate(available) if ok]
        if not dims:
            return None
        best, best_d = None, None
        for k, c in enumerate(centers):
            d = sum((x[i] - c[i]) ** 2 for i in dims)
            if best_d is None or d < best_d:
                best, best_d = k, d

        return best

    return nearest


def _add_centroid_distances(df: DataFrame, seg: Segmenter) -> DataFrame:
    """
    Adds dist_own (distance to the centroid of their own cluster)
    and dist_min (distance to the closest centroid).
    """
    centers = [c.tolist() for c in seg.kmeans_model.clusterCenters()]

    @F.udf(T.ArrayType(T.DoubleType()))
    def _d(v):
        if v is None:
            return None
        x = v.toArray().tolist()
        return [
            math.sqrt(sum((a - b) ** 2 for a, b in zip(x, c)))
            for c in centers
        ]

    return (
        df
        .withColumn("_dist_all", _d(F.col("features")))
        .withColumn("dist_own", F.col("_dist_all")[F.col("prediction")])
        .withColumn("dist_min", F.array_min(F.col("_dist_all")))
        .drop("_dist_all")
    )