"""
scoring.py
----------
Applies a fitted Segmenter. Nothing is learned here: priors, caps,
scaler and centroids come frozen from the fit.

Author : Ezau Faridh Torres Torres.
Date   : December 2026.
"""
import math
from pyspark.sql import DataFrame, functions as F, types as T
from .features import add_eligibility, build_features, apply_caps
from .segmenter import Segmenter


def score(
    df: DataFrame,
    seg: Segmenter,
) -> DataFrame:
    """
    Assigns a segment to every (cuadrilla_id, week). Eligible rows go
    through the model; the rest get segment -1. Both are returned
    together so that no combination is missing. The features are built
    with the specs, priors, shrinkage and caps frozen in seg.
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
    non_eligibles = (
        feat
        .where(~F.col("is_eligible"))
        .withColumn("segment", F.lit(-1))
    )

    # Process eligibles: apply model.
    mapping = F.create_map([
        F.lit(x)
        for kv in sorted(seg.cluster_to_segment.items())
        for x in kv
    ])
    out = seg.pipeline_model.transform(eligibles)
    out = out.withColumn("segment", mapping[F.col("prediction")])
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
    out = out.select(*keep, "dist_own", "dist_min", "prediction")
    non_eligibles = non_eligibles.select(*keep)

    return out.unionByName(non_eligibles, allowMissingColumns=True)


def add_centroid_distances(df: DataFrame, seg: Segmenter) -> DataFrame:
    """
    Adds dist_own (distance to the centroid of the assigned segment)
    and dist_min (distance to the closest centroid).
    """
    inv = {s: c for c, s in seg.cluster_to_segment.items()}
    centers = seg.kmeans_model.clusterCenters()
    ordered = [centers[inv[s]].tolist() for s in range(seg.k)]
    sc = (
        df.sparkSession.sparkContext
        if hasattr(df, "sparkSession")
        else df.sql_ctx.sparkSession.sparkContext
    )
    bc = sc.broadcast(ordered)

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
        .withColumn("dist_own", F.col("_dist_all")[F.col("segment")])
        .withColumn("dist_min", F.array_min(F.col("_dist_all")))
        .drop("_dist_all")
    )
