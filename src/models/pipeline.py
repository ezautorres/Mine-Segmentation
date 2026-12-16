"""
pipeline.py
-----------
Clustering space: which features enter the model, how much each block
weighs and the Spark ML pipeline that is fitted on them.

Author : Ezau Faridh Torres Torres.
Date   : September 2026.
"""
import math
from typing import Dict, List, Optional, Sequence, Tuple
from pyspark.ml import Pipeline
from pyspark.ml.clustering import KMeans
from pyspark.ml.linalg import Vectors
from pyspark.ml.feature import (
    ElementwiseProduct,
    StandardScaler,
    VectorAssembler,
)
from .constants import SEED


def validate_block_weights(
    blocks: Dict[str, List[str]],
    block_weights: Optional[Dict[str, float]],
) -> None:
    """
    Fails if block_weights names a block that build_features does not
    produce. Without this check a misspelled block keeps weight 1.0
    without any warning.
    """
    unknown = sorted(set(block_weights or {}) - set(blocks))
    if unknown:
        raise ValueError(
            f"block_weights tiene bloques que no existen: {unknown}. "
            f"Bloques disponibles: {sorted(blocks)}."
        )


def select_blocks(
    blocks: Dict[str, List[str]],
    drop_cols: Sequence[str] = (),
) -> Dict[str, List[str]]:
    """
    Removes drop_cols from every block and discards the blocks that
    end up empty.
    """
    blocks = {
        b: [c for c in cols if c not in drop_cols]
        for b, cols in blocks.items()
    }
    return {b: cols for b, cols in blocks.items() if cols}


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


def build_pipeline(
    features: Sequence[str],
    scaling_vec: Sequence[float],
    k: int,
    seed: int = SEED,
    weight_col: Optional[str] = None,
    max_iter: int = 300,
    tol: float = 1e-6,
    init_mode: str = "k-means||",
    init_steps: int = 5,
) -> Pipeline:
    """
    Ensambla el pipeline: assembler + scaler + pesos por bloque + kmeans.

    `handleInvalid="error"` es deliberado. Con "keep" un nulo entra al vector
    como NaN, el StandardScaler lo propaga y la asignación sale basura en
    silencio. Prefieres que truene en el momento.

    `tol` chico e `init_mode="k-means||"`: dejar que converja. Un tol grande con
    semilla fija hace que el resultado dependa de la semilla y no de los datos.
    `init_steps` solo aplica a k-means||, es inerte con "random".
    """
    stages = [
        VectorAssembler(
            inputCols=list(features),
            outputCol="_features_raw",
            handleInvalid="error",
        ),
        StandardScaler(
            inputCol="_features_raw",
            outputCol="_features_std",
            withMean=True,
            withStd=True,
        ),
        ElementwiseProduct(
            scalingVec=Vectors.dense([float(x) for x in scaling_vec]),
            inputCol="_features_std",
            outputCol="features",
        ),
    ]
    km = (
        KMeans()
        .setK(k)
        .setSeed(seed)
        .setFeaturesCol("features")
        .setPredictionCol("prediction")
        .setMaxIter(max_iter)
        .setTol(tol)
        .setInitMode(init_mode)
        .setDistanceMeasure("euclidean")
    )

    if init_mode == "k-means||":
        km = km.setInitSteps(init_steps)
    if weight_col:
        km = km.setWeightCol(weight_col)
    stages.append(km)

    return Pipeline().setStages(stages)
