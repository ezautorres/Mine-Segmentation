"""
dataset_utils.py
----------------

Author : Ezau Faridh Torres Torres.
Date   : December 2026.
"""
from typing import List
from pyspark.sql import (
    SparkSession,
    DataFrame,
    functions as F,
    Column,
)
from .constants import STATUS_RULES


def status_plan_col() -> Column:
    """
    Builds a conditional Spark Column expression for the plan status.

    Returns
    -------
    Column:
        A PySpark Column expression representing the evaluated plan
        status.
    """
    expr = None
    for types, code, label in STATUS_RULES:
        cond = (
            F.col("fiidtipoplan").isin(*types)
            & (F.col("fienviadotbco") == code)
        )
        if expr is None:
            expr = F.when(cond, label)
        else:
            expr = expr.when(cond, label)

    return (
        expr.otherwise("OTRO")
        if expr is not None
        else F.lit("OTRO")
    )


def add_week(
    spark: SparkSession,
    df: DataFrame,
    col: str,
) -> DataFrame:
    """
    Adds the corresponding week column in `YYYYWW`
    integer format (e.g., 202605) based on a given
    date column.

    Parameters
    ----------
    spark : SparkSession
        The Spark session.
    df : DataFrame
        Input DataFrame to enrich with the week column.
    col : str
        Name of the date column in `df` (must match the format and
        data type of `nfecha` in the catalog table).

    Returns
    -------
    DataFrame
        A new DataFrame containing the additional `{col}_week`
        integer column.
    """
    df_time = (
        spark.table("rd_baz_bdclientes.rd_cat_tiempo")
        .select(
            F.col("nfecha").alias(col),
            F.concat(
                F.col("nanioekt").cast("string"),
                F.lpad(F.col("nsemanaekt").cast("string"), 2, "0"),
            ).cast("int").alias(f"{col}_week"),
        )
        .distinct()
    )
    return df.join(F.broadcast(df_time), on=col, how="left")


def get_weeks_around(
    spark: SparkSession,
    pivot_week: int,
    n: int,
    forward: bool = False,
) -> List:
    """
    Returns a list of weeks around the pivot week.

    Parameters
    ----------
    spark : SparkSession
        The Spark session.
    pivot_week : int
        The pivot week.
    n : int
        The number of weeks to retrieve.
    forward : bool, optional
        Whether to retrieve the week forward or backward from the
        pivot week. (default = False).

    Returns
    -------
    List
        A list of weeks around the pivot week.
    """
    if n == 0:
        return [pivot_week]

    # Choose filter and ordering direction.
    if forward:
        filter_expr = F.col("week") >= pivot_week + 1
        order_expr = F.col("week").asc()
    else:
        filter_expr = F.col("week") <= pivot_week - 1
        order_expr = F.col("week").desc()

    # Filter, order, limit, and collect the weeks into a list.
    df = (
        spark.table("rd_baz_bdclientes.rd_cat_tiempo")
        .select(
            F.concat(
                F.col("nanioekt"),
                F.lpad(F.col("nsemanaekt"), 2, "0")
            ).cast("int").alias("week")
        )
        .distinct()
        .where(filter_expr)
        .orderBy(order_expr)
        .limit(n)
        .agg(F.collect_list("week").alias("weeks"))
        .first()
    )

    weeks = df.weeks if df and df.weeks else []

    return [pivot_week] + weeks


def count_weeks_between(
    spark: SparkSession,
    start_week: int,
    end_week: int,
) -> int:
    """
    Returns the number of weeks between two weeks, both inclusive.

    Parameters
    ----------
    spark : SparkSession
        The Spark session.
    start_week : int
        The first week, in YYYYWW format.
    end_week : int
        The last week, in YYYYWW format.

    Returns
    -------
    int
        The number of weeks in [start_week, end_week].
    """
    if start_week > end_week:
        raise ValueError(
            f"start_week ({start_week}) must be <= end_week ({end_week})."
        )

    row = (
        spark.table("rd_baz_bdclientes.rd_cat_tiempo")
        .select(
            F.concat(
                F.col("nanioekt"),
                F.lpad(F.col("nsemanaekt"), 2, "0")
            ).cast("int").alias("week")
        )
        .where(F.col("week").between(start_week, end_week))
        .agg(
            F.countDistinct(F.col("week")).alias("n_weeks"),
            F.min(F.col("week")).alias("min_week"),
            F.max(F.col("week")).alias("max_week"),
        )
        .first()
    )

    # Both endpoints must exist; otherwise the count is wrong.
    assert row is not None
    if row.min_week != start_week or row.max_week != end_week:
        raise ValueError(
            f"{start_week} and/or {end_week} not found."
        )

    return row.n_weeks