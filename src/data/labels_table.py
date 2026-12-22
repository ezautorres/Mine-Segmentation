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
from pyspark.sql import (
    DataFrame,
    SparkSession,
    Window,
    functions as F,
    types as T,
)


def read_label_history(
    spark: SparkSession,
    week: int,
    n_rows: int,
    labels: Sequence[str],
) -> DataFrame:
    """
    Last n_rows weeks written for each cuadrilla before `week`, with
    the model's names: cuadrilla_id, week, segment (weekly label) and
    segment_estable (published label).

    Labels are matched to `labels` ignoring case and surrounding
    spaces; any other value raises. The rows are brought to the driver
    (a few per cuadrilla) and rebuilt as a local DataFrame, so writing
    `week` into the same table afterwards does not read from it.
    """
    rows = (
        spark.table("ma_bdbaz.ml_cyc_clasificacion_minas")
        .where(
            (F.col("num_periodo_sem") < week)
            & F.col("fiidcuadrilla").isNotNull()
        )
        .select(
            F.col("fiidcuadrilla").cast("int").alias("cuadrilla_id"),
            F.col("num_periodo_sem").cast("int").alias("week"),
            F.col("sgmto_mina_sem").alias("segment"),
            F.col("sgmto_mina").alias("segment_estable"),
        )
        .withColumn(
            "_rn",
            F.row_number().over(
                Window
                .partitionBy("cuadrilla_id")
                .orderBy(F.col("week").desc())
            )
        )
        .where(F.col("_rn") <= n_rows)
        .drop("_rn")
        .collect()
    )

    canon = {_key(lab): lab for lab in labels}

    def _canon(v):
        return None if v is None else canon[_key(v)]


    return spark.createDataFrame(
        [
            (
                r["cuadrilla_id"],
                r["week"],
                _canon(r["segment"]),
                _canon(r["segment_estable"]),
            )
            for r in rows
        ],
        schema=T.StructType([
            T.StructField("cuadrilla_id", T.IntegerType()),
            T.StructField("week", T.IntegerType()),
            T.StructField("segment", T.StringType()),
            T.StructField("segment_estable", T.StringType()),
        ]),
    )


def to_labels_table(
    scored: DataFrame,
    columns: Sequence[str],
) -> DataFrame:
    """
    Rows of `scored` with the published table's columns, in the order
    of `columns` (from check_labels_table): week, cuadrilla, published
    label (segment_estable), weekly label (segment) and, if the table
    has them, the origin of the weekly label (segment_origin) and the
    audit columns.
    """
    exprs = {
        "num_periodo_sem" : F.col("week").cast("int"),
        "fiidcuadrilla"   : F.col("cuadrilla_id").cast("int"),
        "sgmto_mina"      : F.col("segment_estable"),
        "sgmto_mina_sem"  : F.col("segment"),
    }

    return scored.select(*[exprs[c].alias(c) for c in columns])


def _key(label: str) -> str:
    return label.strip().upper()
