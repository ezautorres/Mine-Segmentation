"""
evaluation.py
-------------
Reports on scored data: segment sizes per week, segment profile and
roll-forward by segment. Nothing here feeds back into the model.

Author : Ezau Faridh Torres Torres.
Date   : December 2026.
"""
from typing import List
from pyspark.sql import DataFrame, functions as F, Window
from .constants import POSTERIOR_METRICS


def segment_sizes(
    scored: DataFrame,
    col: str = "segment_estable",
) -> DataFrame:
    """
    Share of each segment per week, one column per segment.
    """
    return (
        scored
        .groupBy("week", col)
        .count()
        .withColumn(
            "pct",
            F.col("count") / F.sum("count").over(Window.partitionBy("week"))
        )
        .groupBy("week")
        .pivot(col)
        .agg(F.first("pct"))
        .orderBy("week")
    )


def build_profile_input(df_score: DataFrame, scored: DataFrame) -> DataFrame:
    """
    Joins the raw ABT with the segments of each (cuadrilla_id, week)
    and adds the columns that POSTERIOR_METRICS needs.
    """
    return (
        df_score
        .join(
            scored
            .select(
                "cuadrilla_id",
                "week",
                "segment",
                "segment_estable",
            ),
            on=["cuadrilla_id", "week"]
        )
        .withColumn(
            "n_planes_resueltos",
            F.col("n_CUMPLIDO_status_plan") + F.col("n_INCUMPLIDO_status_plan")
        )
    )


def perfil_clusters(
    df: DataFrame,
    week: int,
    col: str = "segment_estable",
    metrics: List = POSTERIOR_METRICS,
) -> DataFrame:
    """
    Profile of each segment in `week` (one column per segment plus the
    mean), with the metrics defined in POSTERIOR_METRICS.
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


def check_rf(df_rf: DataFrame, df: DataFrame) -> DataFrame:
    """
    Roll-forward and collection metrics by bucket, segment_estable and
    week.
    """
    df = df.select("cuadrilla_id", "week", "segment_estable")

    return (
        df_rf
        .join(df, on=["cuadrilla_id", "week"], how="left")
        .groupBy("bucket", "segment_estable", "week")
        .agg(
            F.sum("n_clients").alias("n_clients"),
            F.sum("n_clients_with_payment").alias("n_clients_with_payment"),
            F.sum("n_clients_rel").alias("n_clients_rel"),
            F.sum("n_clients_vig").alias("n_clients_vig"),
            F.sum("n_roll_forward").alias("n_roll_forward"),
            F.sum("n_rf_eligible").alias("n_rf_eligible"),

            F.sum("collection").alias("collection"),
            F.sum("required_payment").alias("required_payment"),
            F.sum("delay_debt").alias("delay_debt"),
            F.avg("week_delay").alias("avg_week_delay"),
        )
        .where(
            (F.col("segment_estable").isNotNull()) &
            (F.col("segment_estable") >= 0)
        )
        .withColumn(
            "pct_roll_forward",
            F.when(
                F.col("n_rf_eligible") > 0,
                F.col("n_roll_forward") / F.col("n_rf_eligible")
            )
        )
        .withColumn(
            "collection_per_client",
            F.when(
                F.col("n_clients") > 0,
                F.col("collection") / F.col("n_clients")
            )
        )

        .withColumn(
            "pct_clients_with_payment",
            F.when(
                F.col("n_clients") > 0,
                F.col("n_clients_with_payment") / F.col("n_clients")
            )
        )
        .withColumn(
            "pct_clients_rel",
            F.when(
                F.col("n_clients") > 0,
                F.col("n_clients_rel") / F.col("n_clients")
            )
        )
        .withColumn(
            "pct_clients_vig",
            F.when(
                F.col("n_clients") > 0,
                F.col("n_clients_vig") / F.col("n_clients")
            )
        )
        .withColumn(
            "efficiency",
            F.when(
                F.col("required_payment") > 0,
                F.col("collection") / F.col("required_payment")
            )
        )

        .withColumn(
            "delay_debt_per_client",
            F.when(
                F.col("n_clients") > 0,
                F.col("delay_debt") / F.col("n_clients")
            )
        )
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
