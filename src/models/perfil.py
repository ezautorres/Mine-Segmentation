"""
perfil.py
---------
"""
from typing import List
from pyspark.sql import DataFrame, functions as F, Window
from .constants import POSTERIOR_METRICS


def perfil_clusters(
    df: DataFrame,
    week: int,
    col: str = "segment_estable",
    metrics: List = POSTERIOR_METRICS,
) -> DataFrame:
    """
    """
    df = df.where((F.col("week") == week) & (F.col(col) >= 0))
    labels = [lab for lab, *_ in metrics]
    cols = _cols_needed(metrics)
    
    t = (
        df
        .rollup(col)
        .agg(
            F.grouping(col).alias("_is_total"),
            F.count(F.lit(1)).alias("_n"),
            *[
                F.sum(
                    F.coalesce(F.col(c).cast("double"), F.lit(0.0))
                ).alias(c)
                for c in cols
            ],
        )
        .withColumn(
            "_n_tot",
            F.max(
                F.when(
                    F.col("_is_total") == 1,
                    F.col("_n")
                )
            ).over(Window.partitionBy())
        )
        .withColumn(
            "_k",
            F.sum(
                F.when(
                    F.col("_is_total") == 1,
                    F.lit(0)
                ).otherwise(F.lit(1))
            ).over(Window.partitionBy())
        )
        .select(
            col,
            "_is_total",
            *[
                _metric(i, tipo, a)
                for i, (_, tipo, a)
                in enumerate(metrics)
            ],
        )
        .withColumn(
            "name",
            F.when(
                F.col("_is_total") == 1,
                F.lit("Mean")
            ).otherwise(F.col(col).cast("string")),
        )
        .cache()
    )

    orden_cols = [
        r["name"]
        for r in t.orderBy("_is_total", col).select("name").collect()
    ]

    return (
        t
        .select(
            "name",
            F.explode(
                F.array(
                    *[
                        F.struct(
                            F.lit(i).alias("_order"),
                            F.lit(lab).alias("metric"),
                            F.col(f"_m{i}").alias("value")
                        )
                    for i, lab in enumerate(labels)
                    ]
                )
            ).alias("x"),
        )
        .select("name", "x.*")
        .groupBy("_order", "metric")
        .pivot("name", orden_cols)
        .agg(F.first("value"))
        .orderBy("_order")
        .drop("_order")
    )


def _cols_needed(metrics: List) -> List[str]:
    cols = set()
    for _, kind, a in metrics:
        if kind == "avg":
            cols.add(a)
        elif kind == "ratio":
            cols.update(a)

    return sorted(cols)


def _div(num, den):
    return F.when(den != 0, num / den)


def _metric(i, kind, a):
    if kind == "share":
        e = _div(F.col("_n").cast("double"), F.col("_n_tot"))
    elif kind == "avg":
        e = _div(F.col(a), F.col("_n").cast("double"))
    else:  # ratio
        e = _div(F.col(a[0]), F.col(a[1]))
    if i == 0:
        e = F.when(
            F.col("_is_total") == 1,
            _div(F.lit(1.0), F.col("_k").cast("double"))
        ).otherwise(e)
        
    return e.cast("double").alias(f"_m{i}")