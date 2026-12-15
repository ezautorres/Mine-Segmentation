"""
model.py
--------

Author : Ezau Faridh Torres Torres.
Date   : December 2026.
"""
import logging
from typing import Sequence, Dict
from pyspark.sql import DataFrame, SparkSession, functions as F, Window
from utils.generals import save_csv
from data.dataset import get_dataset
from .prior_analysis import feature_analysis, select_k
from .stability import check_rf, perfil_clusters
from .training import Segmenter, score, fit_segmenter


def get_model(
    spark: SparkSession,
    train_mode: bool,
    train_pivot_week: int,
    n_history_weeks: int,
    n_depth_weeks: int,
    min_weeks: int,
    n_clusters: int,
    specs: Sequence,
    config: Dict,
    model_path: str,
    logger: logging.Logger,
) -> Segmenter:
    """
    """
    if train_mode:
        logger.info("Train mode active.")
        logger.info("   Generating train dataset.")
        #df_dataset = get_dataset(
        #    spark=spark,
        #    pivot_week=train_pivot_week,
        #    n_history_weeks=n_history_weeks,
        #    n_depth_weeks=n_depth_weeks,
        #    min_weeks=min_weeks,
        #    logger=logger,
        #    saving_mode=False,
        #)
        df_dataset = (
            spark.table(f"ws_cyc_analitica.tt_1200456_mines_{train_pivot_week}_{n_history_weeks}_{n_depth_weeks}")
            .where(F.col("week").between(202610, 202625))
        )
        logger.info("   Train dataset loaded successfully.")

        logger.info("   Exploring train dataset.")
        _run_explore(
            spark=spark,
            df=df_dataset,
            n_depth_weeks=n_depth_weeks,
            n_clusters=n_clusters,
            specs=specs,
            config=config,
        )

        logger.info("   Training model.")
        seg = _run_train(
            df=df_dataset,
            n_depth_weeks=n_depth_weeks,
            n_clusters=n_clusters,
            specs=specs,
            config=config,
            model_path=model_path,
            previous=None,
        )
        logger.info("   Model trained successfully.")

        return seg

    else:

        return Segmenter.load(f"{model_path}")


def _run_explore(
    spark: SparkSession,
    df: DataFrame,
    n_depth_weeks: int,
    n_clusters: int,
    specs: Sequence,
    config: Dict,
) -> None:
    """
    """
    feature_analysis(df, n_depth_weeks, specs)

    rows = []
    for r in select_k(
        df,
        k_values=(n_clusters,),
        n_depth_weeks=n_depth_weeks,
        specs=specs,
        block_weights=config["block_weights"],
        drop_cols=config["drop_cols"]
    ):
        rows.append({**r})

    spark.createDataFrame(rows).show()


def _run_train(
    df: DataFrame,
    n_depth_weeks: int,
    n_clusters: int,
    specs: Sequence,
    config: Dict,
    model_path: str,
    previous,
) -> Segmenter:
    """
    """
    seg = fit_segmenter(
        df=df,
        k=n_clusters,
        n_depth_weeks=n_depth_weeks,
        specs=specs,
        block_weights=config["block_weights"],
        drop_cols=config["drop_cols"],
        previous=previous
    )
    #seg.save(f"{model_path}")
    return seg


def run_infer(
    df: DataFrame,
    seg: Segmenter,
    specs: Sequence,
) -> DataFrame:
    """
    """
    return _stabilize_labels(score(df, seg, specs))


def evaluate_model(
    scored: DataFrame,
    df_score: DataFrame,
    df_rf: DataFrame,
    week: int,
) -> None:
    tam = (
        scored
        .groupBy("week", "segment_estable")
        .count()
        .withColumn(
            "pct",
            F.col("count") / F.sum("count").over(Window.partitionBy("week"))
        )
        .groupBy("week")
        .pivot("segment_estable")
        .agg(F.first("pct"))
        .orderBy("week")
    )
    save_csv(tam, f"tamanos_segment_estable.csv")

    perfil_in = (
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

    tabla = perfil_clusters(perfil_in, week=week)
    save_csv(tabla, f"perfil.csv")

    rf_info = check_rf(df_rf, scored)
    save_csv(rf_info, f"rf.csv")


def _stabilize_labels(df: DataFrame, confirm_weeks: int = 3) -> DataFrame:
    """
    """
    w = Window.partitionBy("cuadrilla_id").orderBy("week")

    lags = []
    for i in range(1, confirm_weeks):
        c = f"_lag{i}"
        df = df.withColumn(c, F.lag("segment", i).over(w))
        lags.append(c)

    cond = F.lit(True)
    for c in lags:
        cond = cond & (F.col(c) == F.col("segment"))

    return (
        df
        .withColumn(
            "_conf",
            F.when(
                cond | (F.row_number().over(w) <= F.lit(confirm_weeks)),
                F.col("segment")
            )
        )
        .withColumn(
            "segment_estable",
            F.last("_conf", ignorenulls=True).over(
                w.rowsBetween(
                    Window.unboundedPreceding,
                    Window.currentRow
                )
            )
        )
        .drop("_conf", *lags)
    )