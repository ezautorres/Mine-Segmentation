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


def _own_rows(spark: SparkSession, week: int) -> DataFrame:
    """
    Rows published by this model before 'week'. adicional_1_int marks
    them, so the labels of the previous process are never read.
    """
    return (
        spark.table("ma_bdbaz.ml_cyc_clasificacion_minas")
        .where(
            (F.col("adicional_1_int") == LABELS_VERSION)
            & (F.col("num_periodo_sem") < week)
            & F.col("fiidcuadrilla").isNotNull()
        )
    )


def count_own_weeks(spark: SparkSession, week: int) -> int:
    """
    Number of weeks published by this model before 'week'.
    """
    row = (
        _own_rows(spark, week)
        .agg(F.countDistinct(F.col("num_periodo_sem")).alias("n_weeks"))
        .first()
    )
    return row.n_weeks if row is not None else 0


def get_label_history(
    spark: SparkSession,
    week: int,
    n_weeks: int,
) -> DataFrame:
    """
    Last n_weeks weeks written by this model for each cuadrilla before
    'week'. Empty in its first official run.
    _rn numbers them from the most recent (1); stabilize_week uses it.
    """
    return (
        _own_rows(spark, week)
        .select(
            F.col("fiidcuadrilla").alias("cuadrilla_id"),
            F.col("num_periodo_sem").alias("week"),
            F.col("fitipo_mina").alias("segment"),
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