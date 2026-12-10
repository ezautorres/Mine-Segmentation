"""
pipeline.py
-----------

Author : Ezau Faridh Torres Torres.
Date   : September 2026.
"""
from typing import Optional, Sequence
from pyspark.ml import Pipeline
from pyspark.ml.clustering import KMeans
from pyspark.ml.linalg import Vectors
from pyspark.ml.feature import (
    ElementwiseProduct,
    StandardScaler,
    VectorAssembler,
)


def build_pipeline(
    features: Sequence[str],
    scaling_vec: Sequence[float],
    k: int,
    seed: int = 261125,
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