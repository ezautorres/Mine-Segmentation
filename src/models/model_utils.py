"""
model_utils.py
--------------

Author : Ezau Faridh Torres Torres.
Date   : September 2026.
"""
import math
import os
from pyspark.sql import DataFrame, functions as F, Column, Window
from typing import Dict, List, Tuple, Sequence, Optional


def safe_div(num: Column, den: Column) -> Column:
    """
    """
    return F.when(
        den.isNull() | (den == 0),
        F.lit(None).cast("double")
    ).otherwise(num / den)


def flatten_blocks(
    blocks: Dict[str, List[str]]
) -> Tuple[List[str], Dict[str, str]]:
    """
    Aplana los bloques a una lista de features y un índice inverso.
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
    Peso por feature para que cada bloque aporte varianza total = su peso.

    Tras StandardScaler cada feature tiene varianza 1, así que un bloque
    de p columnas aporta varianza p. Multiplicando cada feature del bloque
    por sqrt(w_b / p_b), el bloque aporta exactamente w_b. Sin esto, el
    bloque más ancho manda sobre la distancia euclidiana por accidente de
    conteo.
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
    Falla temprano y diciendo cuál columna, en vez de dentro del assembler.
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
            f"Nulos en features tras el preprocesamiento: {bad}."
        )


def disjoint_weeks(df: DataFrame, depth: int) -> List[int]:
    """
    Returns the list of pivot weeks.
    """
    weeks = sorted(r[0] for r in df.select("week").distinct().collect())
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

def save_csv(df: DataFrame, csv_name: str) -> None:
    """
    """
    abs_path = os.path.abspath(f"{csv_name}")
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    df.toPandas().to_csv(abs_path, index=False)
    print("- [SAVE] CSV saved to:")
    print(f"         {abs_path}")