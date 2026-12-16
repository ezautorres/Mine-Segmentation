"""
training.py
-----------
Training set and fit. Everything the fit learns ends up inside a
Segmenter.

Author : Ezau Faridh Torres Torres.
Date   : December 2026.
"""
from typing import Dict, List, Optional, Sequence
from pyspark.sql import DataFrame, functions as F, Window
from .constants import ORIENTATION, SEED
from .features import (
    add_eligibility,
    compute_priors,
    build_features,
    fit_caps,
    apply_caps,
)
from .pipeline import (
    select_blocks,
    flatten_blocks,
    block_scaling_vector,
    build_pipeline,
)
from .segmenter import Segmenter
from .stability import canonical_mapping


def assert_no_nulls(df: DataFrame, features: Sequence[str]) -> None:
    """
    Fails early if any of the given columns contain nulls.
    This is a useful early check to fail fast rather than
    have the training process fail later due to nulls.
    """
    row = (
        df
        .select([
            F.sum(F.col(c).isNull().cast("int")).alias(c)
            for c in features
        ])
        .collect()[0]
        .asDict()
    )
    bad = {c: v for c, v in row.items() if v}
    if bad:
        raise ValueError(
            f"Nulls before the preprocessing: {bad}."
        )


def disjoint_weeks(df: DataFrame, depth: int) -> List[int]:
    """
    Returns the list of pivot weeks.
    """
    weeks = sorted(
        r[0] for r
        in df.select("week").distinct().collect()
    )
    return weeks[::-1][::depth][::-1]


def add_cuadrilla_weights(df: DataFrame, weight_col: str) -> DataFrame:
    """
    Assigns a normalized weight to each row so that every cuadrilla
    contributes equally.

    Each row receives a weight equal to 1/n, where n is the total
    number of weeks available for that specific "cuadrilla_id".
    Consequently, the sum of weights for any given cuadrilla always
    equals 1.
    """
    return (
        df
        .withColumn(
            weight_col,
            F.lit(1.0) / F.count(F.lit(1)).over(
                Window.partitionBy("cuadrilla_id")
            )
        )
    )


def fit_segmenter(
    df: DataFrame,
    k: int,
    n_depth_weeks: int,
    specs: Sequence,
    disjoint_sampling: bool = False,
    block_weights: Optional[Dict[str, float]] = None,
    previous: Optional[Segmenter] = None,
    orientation: Dict[str, float] = ORIENTATION,
    drop_cols: Sequence[str] = (),
) -> Segmenter:
    """
    Fits the whole model in a single fit: sample, priors, features,
    caps, pipeline and segment mapping. The object that is profiled
    is the one that is returned.
    """
    # Set seeds.
    seed = SEED

    # Adding eligibility.
    df = add_eligibility(df)

    # Create training set.
    if disjoint_sampling:
        weeks = disjoint_weeks(df, n_depth_weeks)
        raw_train = df.where(F.col("week").isin(weeks))
    else:
        weeks = sorted(
            r[0] for r
            in df.select("week").distinct().collect()
        )
        raw_train = df

    # Select eligible set.
    raw_train = raw_train.where(F.col("is_eligible"))
    priors = compute_priors(raw_train, specs)

    # Construye todo.
    feat_train, blocks = build_features(
        df=raw_train,
        priors=priors,
        specs=specs,
    )
    caps = fit_caps(feat_train, blocks["intensity"])
    feat_train = apply_caps(feat_train, caps)

    blocks = select_blocks(blocks, drop_cols)

    features, block_of = flatten_blocks(blocks)
    svec = block_scaling_vector(features, block_of, block_weights)

    weight_col = None
    if not disjoint_sampling:
        weight_col = "w"
        feat_train = add_cuadrilla_weights(feat_train, weight_col)

    assert_no_nulls(feat_train, features)

    feat_train = (
        feat_train
        .repartition(200, "cuadrilla_id")
        .sortWithinPartitions("cuadrilla_id", "week")
        .cache()
    )
    model = build_pipeline(
        features=features,
        scaling_vec=svec,
        k=k,
        seed=seed,
        weight_col=weight_col
    ).fit(feat_train)

    scored = model.transform(feat_train)
    mapping, profiles = canonical_mapping(
        scored=scored,
        k=k,
        orientation=orientation,
        previous=previous,
    )
    segment_profile = {mapping[p]: pr for p, pr in profiles.items()}

    seg = Segmenter(
        pipeline_model=model,
        features=features,
        block_of=block_of,
        scaling_vec=svec,
        cluster_to_segment=mapping,
        segment_profile=segment_profile,
        priors=priors,
        k=k,
        seed=seed,
        train_weeks=weeks,
        caps=caps,
    )
    feat_train.unpersist()

    return seg
