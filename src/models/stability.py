"""
stability.py
------------

Author : Ezau Faridh Torres Torres.
Date   : September 2026.
"""
from typing import Sequence
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F
from .features import build_features


def check_rf(df_rf: DataFrame, df: DataFrame) -> DataFrame:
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