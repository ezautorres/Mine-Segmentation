"""
model.py
--------
Entry point used by main.py. Only orchestration: reads the tables,
calls the model modules and writes the reports.

Author : Ezau Faridh Torres Torres.
Date   : December 2026.
"""
import logging
from typing import Sequence, Dict
from pyspark.sql import DataFrame, SparkSession, functions as F
from utils.generals import save_csv
from data.dataset import get_dataset
from .evaluation import (
    segment_sizes,
    build_profile_input,
    perfil_clusters,
    check_rf,
)
from .scoring import score
from .segmenter import Segmenter
from .stability import stabilize_labels
from .training import fit_segmenter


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
    Train mode: explores and fits on the training set. Otherwise loads
    the saved model from model_path.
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
    Feature diagnostics and k selection on the training set.
    """
    # Imported here so that scoring-only runs do not need pandas,
    # sklearn or scipy.
    from .exploration import feature_analysis, select_k

    reports = feature_analysis(df, n_depth_weeks, specs)
    reports["univariado"].to_csv("univariado.csv")
    reports["bloques_degenerados"].to_csv("bloques_degenerados.csv")
    reports["pares_correlados"].to_csv("pares_correlados.csv", index=False)
    reports["corr_spearman"].to_csv("corr_spearman.csv")
    reports["pca_bloques"].to_csv("pca_bloques.csv", index=False)
    print(reports["ventil"])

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
    Fits the segmenter on the training set. To keep it for scoring
    runs, uncomment seg.save.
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
) -> DataFrame:
    """
    Scores df and stabilizes the segments across weeks.
    """
    return stabilize_labels(score(df, seg))


def evaluate_model(
    scored: DataFrame,
    df_score: DataFrame,
    df_rf: DataFrame,
    week: int,
) -> None:
    """
    Writes the segment sizes per week, the segment profile of `week`
    and the roll-forward by segment.
    """
    save_csv(segment_sizes(scored), "tamanos_segment_estable.csv")

    tabla = perfil_clusters(build_profile_input(df_score, scored), week=week)
    save_csv(tabla, "perfil.csv")

    rf_info = check_rf(df_rf, scored)
    save_csv(rf_info, "rf.csv")
