"""
model_utils.py
--------------

Author : Ezau Faridh Torres Torres.
Date   : December 2026.
"""
import math
from pyspark.sql import DataFrame, functions as F, Window
from typing import Dict, List, Tuple, Sequence, Optional


def flatten_blocks(
    blocks: Dict[str, List[str]],
) -> Tuple[List[str], Dict[str, str]]:
    """
    Flatten a dict mapping block names to lists of features.
    """
    feats = []
    block_of = {}
    for b in sorted(blocks):
        for c in blocks[b]:
            feats.append(c)
            block_of[c] = b

    return feats, block_of


def block_scaling_vector(
    features: Sequence[str],
    block_of: Dict[str, str],
    block_weights: Optional[Dict[str, float]] = None,
) -> List[float]:
    """
    Calculates a scaling vector for the given features and their
    blocks. If no block_weights are given, unit weights are assumed.
    """
    sizes = {}
    for f in features:
        sizes[block_of[f]] = sizes.get(block_of[f], 0) + 1
    w = block_weights or {}
    return [
        math.sqrt(w.get(block_of[f], 1.0) / sizes[block_of[f]])
        for f in features
    ]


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