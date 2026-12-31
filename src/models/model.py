"""
model.py
--------
Entry point used by main.py. Only orchestration: reads the
tables, calls the model modules and writes the reports.

Author : Ezau Faridh Torres Torres.
Date   : December 2026.
"""
import logging
from typing import Sequence, Dict
from pyspark.sql import DataFrame, SparkSession, functions as F
from utils.generals import save_csv
from data.dataset import get_dataset
from data.labels_table import get_label_history
from .constants import ORIGINS, ORIGIN_MODEL, CONFIRM_WEEKS, LABEL_CODES
from .evaluation import (
    segment_sizes,
    build_profile_input,
    profile_clusters,
    check_rf,
    label_report,
    stability_report,
    partial_assignment_report,
)
from .labels import lookup
from .scoring import score
from .segmenter import Segmenter
from .stability import stabilize_labels, stabilize_week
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
    Train mode: explores and fits on the training set.
    Otherwise loads the saved model from model_path.
    """
    if train_mode:
        logger.info("Train mode active.")
        logger.info("   Generating train dataset.")
        df_dataset = get_dataset(
            spark=spark,
            pivot_week=train_pivot_week,
            n_history_weeks=n_history_weeks,
            n_depth_weeks=n_depth_weeks,
            min_weeks=min_weeks,
            logger=logger,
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
    Fits the segmenter on the training set.
    """
    seg = fit_segmenter(
        df=df,
        n_clusters=n_clusters,
        n_depth_weeks=n_depth_weeks,
        specs=specs,
        block_weights=config["block_weights"],
        drop_cols=config["drop_cols"],
        previous=previous
    )
    seg.save(f"{model_path}")

    return seg


def run_infer(df: DataFrame, seg: Segmenter) -> DataFrame:
    """
    Scores df (several weeks) and stabilizes the segments
    across those weeks. segment_origin says how each
    weekly label was obtained.
    """
    return (
        stabilize_labels(score(df, seg), CONFIRM_WEEKS)
        .withColumn(
            "segment_code",
            lookup(LABEL_CODES, "segment")
        )
        .withColumn(
            "final_segment_code",
            lookup(LABEL_CODES, "final_segment")
        )
    )


def run_week(
    spark: SparkSession,
    df: DataFrame,
    seg: Segmenter,
    week: int,
) -> DataFrame:
    """
    Weekly production run: scores the single week in df and
    stabilizes it with the labels already published for each
    cuadrilla.

    The output uses the values of the published table:
    - final_segment: stabilized label, as in sgmto_mina.
    - final_segment_code: its code (LABEL_CODES), as in fitipo_mina.
    - segment: code of the weekly label, as in adicional_2_int. The
      next runs read it to confirm a change of segment.
    The codes are null for NO_LABEL, which has no code.
    """
    code_labels = {code: lab for lab, code in LABEL_CODES.items()}
    history = (
        get_label_history(spark, week, CONFIRM_WEEKS)
        .withColumn("segment", lookup(code_labels, "segment"))
    )

    return (
        stabilize_week(score(df, seg), history, CONFIRM_WEEKS)
        .withColumn(
            "segment",
            lookup(LABEL_CODES, "segment")
        )
        .withColumn(
            "final_segment_code",
            lookup(LABEL_CODES, "final_segment")
        )
    )


def evaluate_model(
    scored: DataFrame,
    df_score: DataFrame,
    df_rf: DataFrame,
    week: int,
    seg: Segmenter,
) -> None:
    """
    Writes the reports:
    - Over all the cuadrillas: segment sizes per
      week (tamanos_segment_estable.csv), origin of the labels per week
      (origen.csv) and week-to-week changes (cambios_semana.csv,
      transiciones.csv).
    - Only over the cuadrillas labeled by the model, to keep measuring
      what each label means: profile of `week` (perfil.csv),
      roll-forward (rf.csv) and label report (etiquetas.csv).
    - validacion_parcial.csv: how reliable the labels of non-eligible
      cuadrillas are (partial_assignment_report).
    """
    segments = (
        scored
        .select(
            "cuadrilla_id",
            "week",
            "segment",
            "final_segment",
            "segment_origin",
        )
        .cache()
    )

    save_csv(
        segment_sizes(segments, "final_segment"),
        "tamanos.csv",
    )
    save_csv(
        segment_sizes(segments, "segment_origin", ORIGINS),
        "origin.csv",
    )

    model_segments = segments.where(F.col("segment_origin") == ORIGIN_MODEL)
    save_csv(
        profile_clusters(
            build_profile_input(df_score, model_segments),
            week=week
        ),
        "profile.csv",
    )

    rf_info = check_rf(df_rf, model_segments)
    save_csv(rf_info, "rf.csv")
    save_csv(label_report(rf_info, seg), "labels.csv")

    weekly_changes, transitions = stability_report(segments)
    save_csv(weekly_changes, "weekly_changes.csv")
    save_csv(transitions, "transitions.csv")

    segments.unpersist()

    save_csv(partial_assignment_report(scored, seg), "validation.csv")