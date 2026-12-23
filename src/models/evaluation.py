"""
evaluation.py
-------------
Reports on scored data: segment sizes per week, segment
profile, roll-forward by segment, label report, week-to-week
label changes and how reliable the labels of non-eligible
cuadrillas are. Nothing here feeds back into the model.

Author : Ezau Faridh Torres Torres.
Date   : December 2026.
"""
from typing import List, Tuple, Any
from pyspark.sql import (
    DataFrame,
    SparkSession,
    Window,
    functions as F,
    types as T,
)
from .constants import POSTERIOR_METRICS, LABELS, NO_LABEL, ORIGIN_MODEL
from .features import availability, feature_denominators
from .labels import lookup
from .scoring import _add_nearest_cluster
from .segmenter import Segmenter


def segment_sizes(
    scored: DataFrame,
    col: str,
    labels: List[str] = [*LABELS, NO_LABEL],
) -> DataFrame:
    """
    Share of each value of 'col' per week, one column per value.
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
        .pivot(col, list(labels))
        .agg(F.first("pct"))
        .orderBy("week")
    )


def build_profile_input(
    df_score: DataFrame,
    scored: DataFrame,
) -> DataFrame:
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
                "final_segment",
            ),
            on=["cuadrilla_id", "week"]
        )
    )


def profile_clusters(
    df: DataFrame,
    week: int,
    col: str = "final_segment",
    metrics: List = POSTERIOR_METRICS,
) -> DataFrame:
    """
    Profile of each segment in `week` (one column per label from worst
    to best, plus the mean), with the metrics in POSTERIOR_METRICS.
    """
    df = df.where((F.col("week") == week) & (F.col(col) != NO_LABEL))
    labels = [lab for lab, *_ in metrics]
    cols = _cols_needed(metrics)

    t = (
        df
        .rollup(col)
        .agg(
            F.when(
                F.col(col).isNull(),
                F.lit(1)
            ).otherwise(F.lit(0)).alias("_is_total"),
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

    present = {r["name"] for r in t.select("name").collect()}
    orden_cols: List[Any] = [lab for lab in LABELS if lab in present] + ["Mean"]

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
    Roll-forward and collection metrics by bucket, final_segment and
    week.
    """
    df = df.select("cuadrilla_id", "week", "final_segment")

    return (
        df_rf
        .join(df, on=["cuadrilla_id", "week"], how="left")
        .groupBy("bucket", "final_segment", "week")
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
            (F.col("final_segment").isNotNull()) &
            (F.col("final_segment") != NO_LABEL)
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


def label_report(rf_info: DataFrame, seg: Segmenter) -> DataFrame:
    """
    One row per label, from worst to best: score, the metrics behind
    the score and two outcomes that are not part of it (roll-forward
    and collection efficiency), to check the order.
    """
    segment_of = {lab: s for s, lab in seg.segment_label.items()}
    names = list(next(iter(seg.segment_metrics.values()), {}))
    score = {lab: seg.segment_score[s] for lab, s in segment_of.items()}
    out = (
        rf_info
        .groupBy(F.col("final_segment").alias("etiqueta"))
        .agg(
            (
                F.sum("n_roll_forward") / F.sum("n_rf_eligible")
            ).alias("pct_roll_forward"),
            (
                F.sum("collection") / F.sum("required_payment")
            ).alias("efficiency"),
        )
        .withColumn("calificacion", lookup(score, "etiqueta"))
    )
    for name in names:
        values = {lab: seg.segment_metrics[s][name] for lab, s in segment_of.items()}
        out = out.withColumn(name, lookup(values, "etiqueta"))

    return (
        out
        .select(
            "etiqueta",
            "calificacion",
            *names,
            "pct_roll_forward",
            "efficiency",
        )
        .orderBy("calificacion")
    )


def stability_report(
    scored: DataFrame,
    labels: List[str] = LABELS,
) -> Tuple[DataFrame, DataFrame]:
    """
    Week-to-week label changes of each cuadrilla. The weekly production
    run sees one week and cannot stabilize, so this shows how much the
    raw label (segment) moves without it.

    Returns
    -------
    cambios : DataFrame
        One row per week plus a Total row, over cuadrillas with a
        label (any origin except SIN_DATOS) in two consecutive weeks
        of the table:
        - n_pares: cuadrillas compared.
        - pct_cambio: share whose segment changed from the previous week.
        - pct_cambio_estable: same, for segment_estable.
        - pct_regresa: of the changes, share that went back to the
          previous label the next week (A -> B -> A).
        - pct_salto_adyacente: of the changes, share that moved one
          level (e.g. PLATA -> ORO).
        - pct_distinto_estable: share whose segment differs from
          segment_estable, i.e. what would change without
          stabilization.
    transiciones : DataFrame
        Share of cuadrillas that go from each label (row, desde) to
        each label (column) the next week.
    """
    rank = {lab: i for i, lab in enumerate(labels)}
    order = {lab: i for i, lab in enumerate([*labels, NO_LABEL])}

    # Consecutive weeks of the table, not of each cuadrilla.
    weeks = (
        scored
        .select("week")
        .distinct()
        .withColumn("_w", F.row_number().over(Window.orderBy("week")))
    )
    w = Window.partitionBy("cuadrilla_id").orderBy("week")
    df = (
        scored
        .select("cuadrilla_id", "week", "segment", "final_segment")
        .join(weeks, on="week")
        .withColumn("_prev_seg", F.lag("segment").over(w))
        .withColumn("_next_seg", F.lead("segment").over(w))
        .withColumn("_prev_est", F.lag("final_segment").over(w))
        .withColumn("_consec_prev", (F.col("_w") - F.lag("_w").over(w)) == 1)
        .withColumn("_consec_next", (F.lead("_w").over(w) - F.col("_w")) == 1)
    )

    # Changes between consecutive weeks with an eligible label in both.
    pairs = df.where(
        F.col("_consec_prev")
        & (F.col("segment") != NO_LABEL)
        & (F.col("_prev_seg") != NO_LABEL)
    )
    changed = F.col("segment") != F.col("_prev_seg")
    with_next = changed & F.coalesce(F.col("_consec_next"), F.lit(False))
    returned = with_next & (F.col("_next_seg") == F.col("_prev_seg"))
    adjacent = changed & (
        F.abs(lookup(rank, "segment") - lookup(rank, "_prev_seg")) == 1
    )
    aggs = [
        F.count(F.lit(1)).alias("n_pares"),
        F.avg(changed.cast("double")).alias("pct_cambio"),
        F.avg(
            (F.col("final_segment") != F.col("_prev_est")).cast("double")
        ).alias("pct_cambio_estable"),
        (
            F.sum(returned.cast("double")) / F.sum(with_next.cast("double"))
        ).alias("pct_regresa"),
        (
            F.sum(adjacent.cast("double")) / F.sum(changed.cast("double"))
        ).alias("pct_salto_adyacente"),
        F.avg(
            (F.col("segment") != F.col("final_segment")).cast("double")
        ).alias("pct_distinto_estable"),
    ]
    by_week = (
        pairs
        .groupBy(F.col("week").cast("string").alias("week"))
        .agg(*aggs)
        .withColumn("_o", F.lit(0))
    )
    total = (
        pairs
        .agg(*aggs)
        .withColumn("week", F.lit("Total"))
        .withColumn("_o", F.lit(1))
    )
    cambios = by_week.unionByName(total).orderBy("_o", "week").drop("_o")

    transiciones = (
        df
        .where(F.col("_consec_prev"))
        .groupBy(F.col("_prev_seg").alias("desde"), F.col("segment").alias("hacia"))
        .count()
        .withColumn(
            "pct",
            F.col("count") / F.sum("count").over(Window.partitionBy("desde"))
        )
        .groupBy("desde")
        .pivot("hacia", [*labels, NO_LABEL])
        .agg(F.first("pct"))
        .withColumn("_o", lookup(order, "desde"))
        .orderBy("_o")
        .drop("_o")
    )

    return cambios, transiciones


def partial_assignment_report(scored: DataFrame, seg: Segmenter) -> DataFrame:
    """
    How reliable the label of a non-eligible cuadrilla is. On the rows
    labeled by the model, hides the features that those cuadrillas
    lack, assigns the closest centroid with the rest (as
    scoring.assign_non_eligible does) and compares with the model.

    One row per set of hidden features (variables_ocultas):
    - ninguna: all the features, as a cuadrilla with few clients
      (POCOS_CLIENTES). Must give 1.0 (or differ only by ties in
      rounding); it checks that the distance is the model's.
    - solicitudes: as a cuadrilla without requests (PARCIAL).
    - planes: as a cuadrilla without plans (PARCIAL).
    - solicitudes_y_planes: both.
    Columns: n (rows compared), pct_misma_etiqueta (same label as the
    model) and pct_a_un_nivel (at most one level apart). SIN_ANTIGUEDAD
    cannot be simulated: the table has no aggregates of the clients
    without tenure of the eligible cuadrillas.
    """
    rank = {lab: i for i, lab in enumerate(LABELS)}
    dens = sorted(set(
        feature_denominators(seg.features, seg.block_of, seg.specs).values()
    ))
    base = (
        seg.pipeline_model.transform(
            scored
            .where(F.col("segment_origin") == ORIGIN_MODEL)
            .drop("prediction", "dist_own", "dist_min")
        )
        .select("features", "segment", *dens)
        .cache()
    )
    patterns = [
        ("ninguna", None),
        ("solicitudes", ("n_reqs",)),
        ("planes", ("n_plans",)),
        ("solicitudes_y_planes", ("n_reqs", "n_plans")),
    ]

    rows = []
    for name, hidden in patterns:
        available = (
            F.array(*[F.lit(True) for _ in seg.features])
            if hidden is None
            else availability(seg.features, seg.block_of, seg.specs, hidden)
        )
        r = (
            _add_nearest_cluster(base, seg, available, out="_pred")
            .withColumn("_label", lookup(seg.cluster_label, "_pred"))
            .agg(
                F.count(F.lit(1)).alias("n"),
                F.avg(
                    (F.col("_label") == F.col("segment")).cast("double")
                ).alias("pct_misma_etiqueta"),
                F.avg(
                    (
                        F.abs(lookup(rank, "_label") - lookup(rank, "segment")) <= 1
                    ).cast("double")
                ).alias("pct_a_un_nivel"),
            )
            .first()
        )
        if r is not None:
            rows.append(
                (
                    name,
                    int(r["n"]),
                    r["pct_misma_etiqueta"],
                    r["pct_a_un_nivel"]
                )
            )

    base.unpersist()


    return (
        SparkSession
        .builder
        .getOrCreate()
        .createDataFrame(
            rows,
            T.StructType([
                T.StructField("variables_ocultas", T.StringType()),
                T.StructField("n", T.LongType()),
                T.StructField("pct_misma_etiqueta", T.DoubleType()),
                T.StructField("pct_a_un_nivel", T.DoubleType()),
            ])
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
