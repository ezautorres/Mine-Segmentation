"""
labels_table.py
---------------
Published classification table (ma_bdbaz.ml_cyc_clasificacion_minas).
Each weekly run reads its own past labels from it to stabilize the
new week, and then writes that week.

Author : Ezau Faridh Torres Torres.
Date   : December 2026.
"""
from typing import Sequence
from pyspark.sql import DataFrame, SparkSession, Window, functions as F


def get_label_history(
    spark: SparkSession,
    week: int,
    n_weeks: int,
) -> DataFrame:
    """
    Last n_rows weeks written for each cuadrilla before 'week'.
    """
    return (
        spark.table("ma_bdbaz.ml_cyc_clasificacion_minas")
        .where(
            (F.col("num_periodo_sem") < week)
            & F.col("fiidcuadrilla").isNotNull()
        )
        .select(
            F.col("fiidcuadrilla").alias("cuadrilla_id"),
            F.col("num_periodo_sem").alias("week"),
            F.trim(F.col("sgmto_mina")).alias("final_segment"),
        )
        .withColumn(
            "_rn",
            F.row_number().over(
                Window
                .partitionBy("cuadrilla_id")
                .orderBy(F.col("week").desc())
            )
        )
        .where(F.col("_rn") <= n_weeks)
        .drop("_rn")
    )


def to_labels_table(
    scored: DataFrame,
    columns: Sequence[str],
) -> DataFrame:
    """
    Rows of 'scored' with the published table's columns
    """
    exprs = {
        "num_periodo_sem" : F.col("week").cast("int"),
        "fiidcuadrilla"   : F.col("cuadrilla_id").cast("int"),
        "sgmto_mina"      : F.col("final_segment"),
    }

    return scored.select(*[exprs[c].alias(c) for c in columns])
