"""
training.py
-----------
Training set and fit. Everything the fit learns ends up inside a
Segmenter.

Author : Ezau Faridh Torres Torres.
Date   : December 2026.
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
from pyspark.sql import DataFrame, functions as F, Window
from .constants import ORIENTATION, SEED, SHRINK_M
from .features import (
    add_eligibility,
    compute_priors,
    build_features,
    fit_caps,
    apply_caps,
)
from .pipeline import (
    validate_block_weights,
    select_blocks,
    flatten_blocks,
    block_scaling_vector,
    build_pipeline,
)
from .segmenter import Segmenter
from .specs import ShrinkSpec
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


@dataclass
class TrainingSet:
    """
    Training sample with its features built, plus what was learned
    from it.
    """
    df: DataFrame
    features: List[str]
    block_of: Dict[str, str]
    scaling_vec: List[float]
    priors: Dict[str, float]
    caps: Dict[str, Tuple[float, float]]
    weeks: List[int]
    weight_col: Optional[str]


def prepare_training_set(
    df: DataFrame,
    n_depth_weeks: int,
    specs: Sequence[ShrinkSpec],
    disjoint_sampling: bool = False,
    block_weights: Optional[Dict[str, float]] = None,
    drop_cols: Sequence[str] = (),
    use_caps: bool = True,
    shrink_m: float = SHRINK_M,
) -> TrainingSet:
    """
    Builds the training set: eligibility, sample weeks, priors on the
    eligible sample, features, caps, feature space and weights.
    fit_segmenter, select_k and feature_analysis all use it.

    Parameters
    ----------
    disjoint_sampling : bool
        True keeps only non-overlapping pivot weeks and does not weight
        the rows. False keeps every week and gives each cuadrilla a
        total weight of 1 (column "w").
    use_caps : bool
        Learns the 1%-99% caps of the intensity block and applies them.
        fit_segmenter uses True; select_k and feature_analysis use False.
    """
    # Adding eligibility.
    df = add_eligibility(df)

    # Sample weeks and eligible rows.
    if disjoint_sampling:
        weeks = disjoint_weeks(df, n_depth_weeks)
        raw = df.where(F.col("week").isin(weeks) & F.col("is_eligible"))
    else:
        weeks = sorted(
            r[0] for r
            in df.select("week").distinct().collect()
        )
        raw = df.where(F.col("is_eligible"))

    # Priors and features.
    priors = compute_priors(raw, specs)
    feat, blocks = build_features(
        df=raw,
        priors=priors,
        specs=specs,
        m=shrink_m,
    )

    # Caps.
    caps: Dict[str, Tuple[float, float]] = {}
    if use_caps:
        caps = fit_caps(feat, blocks["intensity"])
        feat = apply_caps(feat, caps)

    # Feature space.
    validate_block_weights(blocks, block_weights)
    blocks = select_blocks(blocks, drop_cols)
    features, block_of = flatten_blocks(blocks)
    svec = block_scaling_vector(features, block_of, block_weights)

    # Weights.
    weight_col = None
    if not disjoint_sampling:
        weight_col = "w"
        feat = add_cuadrilla_weights(feat, weight_col)

    return TrainingSet(
        df=feat,
        features=features,
        block_of=block_of,
        scaling_vec=svec,
        priors=priors,
        caps=caps,
        weeks=weeks,
        weight_col=weight_col,
    )


def fit_segmenter(
    df: DataFrame,
    k: int,
    n_depth_weeks: int,
    specs: Sequence[ShrinkSpec],
    disjoint_sampling: bool = False,
    block_weights: Optional[Dict[str, float]] = None,
    previous: Optional[Segmenter] = None,
    orientation: Dict[str, float] = ORIENTATION,
    drop_cols: Sequence[str] = (),
    shrink_m: float = SHRINK_M,
) -> Segmenter:
    """
    Fits the whole model in a single fit: training set, pipeline and
    segment mapping. The object that is profiled is the one that is
    returned.
    """
    # Set seeds.
    seed = SEED

    # Training set.
    ts = prepare_training_set(
        df=df,
        n_depth_weeks=n_depth_weeks,
        specs=specs,
        disjoint_sampling=disjoint_sampling,
        block_weights=block_weights,
        drop_cols=drop_cols,
        shrink_m=shrink_m,
    )
    assert_no_nulls(ts.df, ts.features)

    feat_train = (
        ts.df
        .repartition(200, "cuadrilla_id")
        .sortWithinPartitions("cuadrilla_id", "week")
        .cache()
    )
    model = build_pipeline(
        features=ts.features,
        scaling_vec=ts.scaling_vec,
        k=k,
        seed=seed,
        weight_col=ts.weight_col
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
        features=ts.features,
        block_of=ts.block_of,
        scaling_vec=ts.scaling_vec,
        cluster_to_segment=mapping,
        segment_profile=segment_profile,
        priors=ts.priors,
        specs=list(specs),
        shrink_m=shrink_m,
        k=k,
        seed=seed,
        train_weeks=ts.weeks,
        caps=ts.caps,
    )
    feat_train.unpersist()

    return seg
