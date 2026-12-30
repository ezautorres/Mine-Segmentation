"""
labels_table.py
---------------
Published classification table (ma_bdbaz.ml_cyc_clasificacion_minas).
Each weekly run reads its own past labels from it to stabilize the
new week, and then writes that week.

Author : Ezau Faridh Torres Torres.
Date   : December 2026.
"""
from pyspark.sql import DataFrame, SparkSession, Window, functions as F
from .constants import LABELS_VERSION


def get_label_history(
    spark: SparkSession,
    week: int,
    n_weeks: int,
) -> DataFrame:
    """
    Last n_weeks weeks written by this model for each cuadrilla before
    'week'. Empty in its first official run.
    segment is the weekly label (adicional_2_int) and final_segment the
    stabilized one (sgmto_mina).
    _rn numbers them from the most recent (1); stabilize_week uses it.
    """
    return (
        spark.table("ma_bdbaz.ml_cyc_clasificacion_minas")
        .where(
            (F.col("adicional_3_int") == LABELS_VERSION)
            & (F.col("num_periodo_sem") < week)
            & F.col("fiidcuadrilla").isNotNull()
        )
        .select(
            F.col("fiidcuadrilla").alias("cuadrilla_id"),
            F.col("num_periodo_sem").alias("week"),
            F.col("adicional_2_int").alias("segment"),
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
    )