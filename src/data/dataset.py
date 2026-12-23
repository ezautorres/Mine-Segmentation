"""
dataset.py
----------

Author : Ezau Faridh Torres Torres.
Date   : December 2026.
"""
import logging
from typing import Optional, overload
from typing_extensions import Literal
from pyspark.sql import SparkSession, DataFrame
from functools import reduce
from .collection import (
    get_cuadrilla_info,
    get_orders_catalog,
    get_week_info,
)
from .dataset_utils import get_weeks_around
from .grouping import build_features


@overload
def get_dataset(
    spark: SparkSession,
    pivot_week: int,
    n_history_weeks: int,
    n_depth_weeks: int,
    min_weeks: int,
    logger: logging.Logger,
    saving_mode: Literal[False] = False,
    table_name: str = ...,
) -> DataFrame: ...


@overload
def get_dataset(
    spark: SparkSession,
    pivot_week: int,
    n_history_weeks: int,
    n_depth_weeks: int,
    min_weeks: int,
    logger: logging.Logger,
    saving_mode: Literal[True],
    table_name: str = ...,
) -> None: ...

def get_dataset(
    spark: SparkSession,
    pivot_week: int,
    n_history_weeks: int,
    n_depth_weeks: int,
    min_weeks: int,
    logger: logging.Logger,
    saving_mode: bool = False,
    table_name: str = "",
) -> Optional[DataFrame]:
    """
    """
    weeks = get_weeks_around(spark, pivot_week, n_history_weeks)
    cuadrilla = get_cuadrilla_info(spark).cache()
    orders_catalog = get_orders_catalog(spark).cache()
    cuadrilla.count()
    orders_catalog.count()

    try:
        if saving_mode:
            for i, w in enumerate(weeks):
                df = get_week_info(
                    spark,
                    w,
                    n_depth_weeks,
                    cuadrilla,
                    orders_catalog,
                    min_weeks,
                )
                df = build_features(df)
                n = df.count()
                if n == 0:
                    raise ValueError(f"Week {w} produced 0 rows")

                mode = "overwrite" if i == 0 else "append"
                df.write.mode(mode).saveAsTable(table_name)
                df.unpersist()
                logger.info(
                    "   - [SAVE] Week %s saved: %s rows (%s/%s)",
                    w, f"{n:,}", i + 1, len(weeks),
                )

            logger.info("   - [SAVE] Table saved as: %s", table_name)

        else:

            df = reduce(
                lambda a, b: a.unionByName(b),
                [
                    get_week_info(
                        spark,
                        w,
                        n_depth_weeks,
                        cuadrilla,
                        orders_catalog,
                        min_weeks
                    )
                    for w in weeks
                ]
            )

            return build_features(df)

    except Exception:
        logger.exception("[ERROR] get_dataset failed.")
        raise

    finally:

        cuadrilla.unpersist()
        orders_catalog.unpersist()