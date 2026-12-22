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
from .features import add_eligibility, build_features, apply_caps, availability
from .labels import lookup
from .segmenter import Segmenter


def score(df: DataFrame, seg: Segmenter) -> DataFrame:
    """
    Assigns a segment to every (cuadrilla_id, week): the label (one of
    LABELS) of a k-means cluster. segment_origin says how:
    - MODELO: eligible rows, the model as fitted.
    - PARCIAL, POCOS_CLIENTES, SIN_ANTIGUEDAD: rows that are not
      eligible, the closest centroid using only the features that come
      from data (assign_non_eligible).
    - SIN_DATOS: no feature comes from data; segment is NO_LABEL.
    The features are built with the specs, priors, shrinkage and caps
    frozen in seg.
    """
    specs = seg.specs

    # Create features.
    feat, blocks = build_features(
        df=add_eligibility(df),
        priors=seg.priors,
        specs=specs,
        m=seg.shrink_m,
    )
    feat = apply_caps(feat, seg.caps)

    # Separate cuadrillas.
    eligibles = feat.where(F.col("is_eligible"))
    non_eligibles = assign_non_eligible(feat.where(~F.col("is_eligible")), seg)

    # Process eligibles: apply model and name each cluster by its label.
    out = seg.pipeline_model.transform(eligibles)
    out = out.withColumn("segment", lookup(seg.cluster_label, "prediction"))
    out = add_centroid_distances(out, seg)

    # Columns to use.
    feat_cols = [c for cols in blocks.values() for c in cols]


    keep = list(
        dict
        .fromkeys([
            *df.columns,
            *feat_cols,
            *[s.out for s in specs if s.out not in feat_cols],
            *[
                "has_features",
                "is_eligible",
                "segment",
            ]
        ])
    )

    # Select.
    out = (
        out
        .select(*keep, "dist_own", "dist_min", "prediction")
        .withColumn("segment_origin", F.lit(ORIGIN_MODEL))
    )
    non_eligibles = non_eligibles.select(*keep, "prediction", "segment_origin")

    return out.unionByName(non_eligibles, allowMissingColumns=True)


def assign_non_eligible(df: DataFrame, seg: Segmenter) -> DataFrame:
    """
    Label for rows that are not eligible: the closest centroid,
    measuring the distance in the model's space (scaler and block
    weights) but only over the features that come from data. The rest
    of the features of these rows are fill values, not data, so they
    are left out. Adds prediction (cluster, null if no feature has
    data), segment and segment_origin:
    - POCOS_CLIENTES: long-time clients, requests and plans, so it is
      not eligible only because it has fewer than MIN_CLIENTS clients.
    - PARCIAL: long-time clients, but no requests or no plans.
    - SIN_ANTIGUEDAD: no long-time client; its aggregates use all its
      clients.
    - SIN_DATOS: nothing could be compared.
    """
    out = seg.pipeline_model.transform(df)
    out = add_nearest_cluster(
        out,
        seg,
        availability(seg.features, seg.block_of, seg.specs),
    )
    has_reqs_and_plans = (
        (F.coalesce(F.col("n_reqs"), F.lit(0)) > 0)
        & (F.coalesce(F.col("n_plans"), F.lit(0)) > 0)
    )

    return (
        out
        .withColumn(
            "segment",
            F.coalesce(lookup(seg.cluster_label, "prediction"), F.lit(NO_LABEL))
        )
        .withColumn(
            "segment_origin",
            F.when(F.col("prediction").isNull(), F.lit(ORIGIN_NO_DATA))
            .when(
                (F.col("has_features") == 1) & has_reqs_and_plans,
                F.lit(ORIGIN_FEW_CLIENTS)
            )
            .when(F.col("has_features") == 1, F.lit(ORIGIN_PARTIAL))
            .otherwise(F.lit(ORIGIN_NO_TENURE))
        )
    )


def add_nearest_cluster(
    df: DataFrame,
    seg: Segmenter,
    available: Column,
    out: str = "prediction",
) -> DataFrame:
    """
    Adds `out`: the k-means cluster whose centroid is closest to the
    row's feature vector (column features, from the model's pipeline),
    using only the positions where `available` (array of booleans, one
    per feature) is true. Null when no position is available.
    """
    centers = [[float(x) for x in c] for c in seg.kmeans_model.clusterCenters()]
    nearest = F.udf(_nearest_center(centers), T.IntegerType())

    return df.withColumn(out, nearest(F.col("features"), available))


def _nearest_center(
    centers: List[List[float]],
) -> Callable[[Sequence[float], Sequence[bool]], Optional[int]]:
    """
    Plain-Python function behind add_nearest_cluster. It is built
    inside this function so that Spark ships it by value to the
    executors (they do not need to import this module).
    """
    def nearest(vector, available):
        if vector is None or available is None:
            return None
        x = [float(v) for v in vector]
        if len(x) != len(available):
            raise ValueError(
                f"El vector tiene {len(x)} variables y la máscara "
                f"{len(available)}."
            )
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


def add_centroid_distances(df: DataFrame, seg: Segmenter) -> DataFrame:
    """
    Adds dist_own (distance to the centroid of the row's own cluster)
    and dist_min (distance to the closest centroid).
    """
    centers = [c.tolist() for c in seg.kmeans_model.clusterCenters()]
    sc = SparkSession.builder.getOrCreate().sparkContext
    bc = sc.broadcast(centers)

    @F.udf(T.ArrayType(T.DoubleType()))
    def _d(v):
        if v is None:
            return None
        x = list(v)
        return [
            float(math.sqrt(sum((a - b) ** 2 for a, b in zip(x, c))))
            for c in bc.value
        ]

    return (
        df
        .withColumn("_dist_all", _d(F.col("features")))
        .withColumn("dist_own", F.col("_dist_all")[F.col("prediction")])
        .withColumn("dist_min", F.array_min(F.col("_dist_all")))
        .drop("_dist_all")
    )
