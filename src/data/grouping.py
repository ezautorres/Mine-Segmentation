"""
grouping.py
-----------

Author : Ezau Faridh Torres Torres.
Date   : December 2026.
"""
from pyspark.sql import DataFrame, functions as F
from .constants import (
    SEGMS,
    DELAY_BUCKETS,
    SEGM_G,
    BH,
    VENTIL_GROUPS,
    RISK_LEVELS,
    COLORS,
    SUM_COLS,
)


def build_features(df: DataFrame) -> DataFrame:
    """
    """
    df = (
        df
        .withColumn(
            "long_time_flag",
            F.coalesce(F.col("long_time_flag"), F.lit(0))
        )
        .cache()
    )

    coverage = _add_coverage_info(df)
    features = (
        _add_features(df.where(F.col("long_time_flag") == 1))
        .withColumn("has_features", F.lit(1))
    )
    result = (
        coverage
        .join(features, on=["cuadrilla_id", "week"], how="left")
        .withColumn(
            "has_features",
            F.coalesce(F.col("has_features"), F.lit(0))
        )
        .cache()
    )
    result.count()
    df.unpersist()

    return result


def _add_features(df: DataFrame) -> DataFrame:
    """
    """
    return (
        df
        .groupBy("cuadrilla_id", "week")
        .agg(

            #! Total client counts.
            F.count("*").alias("n_total_clients"),

            #! CTEU.
            *[
                F.count(
                    F.when(
                        F.col("segm") == s,
                        F.lit(1)
                    )
                ).alias(f"n_segm_{s}_clients")
                for s in SEGMS
            ],
            *[
                F.count(
                    F.when(
                        F.col("delay_bucket") == b,
                        F.lit(1)
                    )
                ).alias(f"n_bucket_{b}_clients")
                for b in DELAY_BUCKETS
            ],

            #! BHSCORE.
            F.count(
                F.when(
                    F.col("n_finished_orders").isNotNull(),
                    F.lit(1),
                )
            ).alias("n_clients_with_finished_orders"),
            F.count(
                F.when(
                    F.col("segm_g").isNotNull(),
                    F.lit(1),
                )
            ).alias("n_clients_with_g"),
            *[
                F.count(
                    F.when(
                        F.col("segm_g") == g,
                        F.lit(1)
                    )
                ).alias(f"n_{g}_clients")
                for g in SEGM_G
            ],
            F.count(
                F.when(
                    F.col("bh_mark").isNotNull(),
                    F.lit(1),
                )
            ).alias("n_clients_with_bh_mark"),
            *[
                F.count(
                    F.when(
                        F.col("bh_mark") == m,
                        F.lit(1)
                    )
                ).alias(f"n_BH_{m}_clients")
                for m in BH
            ],

            #! RISK.
            F.count(
                F.when(
                    F.col("ventil").isNotNull(),
                    F.lit(1),
                )
            ).alias("n_clients_with_ventil"),
            *[
                F.count(
                    F.when(
                        F.col("ventil").isin(vals),
                        F.lit(1)
                    )
                ).alias(f"n_{g}_ventil_clients")
                for g, vals in VENTIL_GROUPS.items()
            ],

            #! ACTIVE ORDERS.
            F.count(
                F.when(
                    F.col("n_current_orders").isNotNull(),
                    F.lit(1),
                )
            ).alias("n_clients_with_current_orders"),


            #! ORIGIN.
            F.count(
                F.when(
                    F.col("client_color").isNotNull(),
                    F.lit(1),
                )
            ).alias("n_clients_with_color"),
            *[
                F.count(
                    F.when(
                        F.col("client_color") == c,
                        F.lit(1)
                    )
                ).alias(f"n_{c}_clients")
                for c in COLORS
            ],
            F.count(
                F.when(
                    F.col("client_risk").isNotNull(),
                    F.lit(1),
                )
            ).alias("n_clients_with_risk"),
            *[
                F.count(
                    F.when(
                        F.col("client_risk") == r,
                        F.lit(1)
                    )
                ).alias(f"n_risk_{r}_clients")
                for r in RISK_LEVELS
            ],
            F.count(
                F.when(
                    F.col("n_reqs").isNotNull(),
                    F.lit(1),
                )
            ).alias("n_clients_with_reqs"),

            #! PLANS.
            F.count(
                F.when(
                    F.col("n_plans").isNotNull(),
                    F.lit(1),
                )
            ).alias("n_clients_with_plan_info"),

            # Sum cols.
            *[F.sum(c).alias(c) for c in SUM_COLS],
        )
    )


def _add_coverage_info(df: DataFrame) -> DataFrame:
    """
    """
    return (
        df
        .groupBy("cuadrilla_id", "week")
        .agg(F.count("*").alias("n_original_clients"))
    )