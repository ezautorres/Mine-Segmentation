#!/usr/bin/env python3
"""
main.py
-------

Author : Ezau Faridh Torres Torres.
Date   : December 2026.
"""
# Necessary imports.
import time
from pyspark.sql import SparkSession
from utils.spark_utils import SparkManager, save_table
from utils.config import LoggerFactory, load_params
from data.dataset import get_dataset
from data.delivery import build_delivery
from data.labels_table import count_own_weeks
from models.model import get_model, run_infer, run_week, evaluate_model
from models.constants import CONFIRM_WEEKS
from models.specs import default_shrink_specs
SHRINK_SPECS = default_shrink_specs()
params = load_params()

# Current wek.
week            = params["week"]
n_depth_weeks   = params["n_depth_weeks"]
n_clusters      = params["n_clusters"]
min_weeks       = params["min_weeks"]
production_mode = params["production_mode"]

tbl_out    = params["tbl_out"] + f"_{week}"
model_path = params["model_path"]
CONFIG     = params["CONFIG"]

# Retrain mode.
train_mode       = params["train_mode"]
train_pivot_week = params["train_pivot_week"]
n_history_weeks  = params["n_history_weeks"]


def main(spark: SparkSession, log_path: str = "../logs.log") -> None:
    """
    Main function
    """
    start_time = time.time()
    print("")
    logger = LoggerFactory.create_logger("MINES", log_path)

    # PARAMETERS.
    logger.info(
        "\n=== Parameters ===\n"
        "   Inference week   : %s\n"
        "   Depth weeks      : %s\n"
        "   # Clusters       : %s\n"
        "   Min weeks        : %s\n"
        "   Production Mode  : %s\n"
        "   Table out        : %s\n"
        "   Model path       : %s\n"
        "   Train mode       : %s\n"
        "   Train pivot week : %s\n"
        "   History weeks    : %s\n",
        week,
        n_depth_weeks,
        n_clusters,
        min_weeks,
        production_mode,
        tbl_out,
        model_path,
        train_mode,
        train_pivot_week,
        n_history_weeks,
    )

    try:

        # Model.
        logger.info("Preparing model.")
        seg = get_model(
            spark=spark,
            train_mode=train_mode,
            train_pivot_week=train_pivot_week,
            n_history_weeks=n_history_weeks,
            n_depth_weeks=n_depth_weeks,
            min_weeks=min_weeks,
            n_clusters=n_clusters,
            specs=SHRINK_SPECS,
            config=CONFIG,
            model_path=model_path,
            logger=logger,
        )
        logger.info("Model loaded successfully.")

        if production_mode:

            # Own history in the published table. While it is shorter than
            # CONFIRM_WEEKS, previous weeks are harvested to stabilize.
            n_own_weeks = count_own_weeks(spark, week)
            backfill = n_own_weeks < CONFIRM_WEEKS
            n_extra_weeks = CONFIRM_WEEKS + 1 if backfill else 0
            logger.info(
                "Own weeks published before %s: %s.",
                week, n_own_weeks,
            )

            logger.info("Getting dataset to score.")
            df_score = get_dataset(
                spark=spark,
                pivot_week=week,
                n_history_weeks=n_extra_weeks,
                n_depth_weeks=n_depth_weeks,
                min_weeks=min_weeks,
                logger=logger,
            )
            logger.info("Dataset to score loaded successfully.")

            # Applying model.
            logger.info("Running model.")
            scored = run_week(spark, df_score, seg, week, backfill)
            out = build_delivery(spark, scored, n_depth_weeks)

            # Saving.
            logger.info("Saving final results.")
            save_table(out, tbl_out)
            scored.unpersist()

        else:

            # Evaluation on the big table (several weeks).
            logger.info("Getting dataset to score.")
            df_score = spark.table("ws_cyc_analitica.tt_1200456_mines_202651_8_6")
            #df_score = spark.table("ws_cyc_analitica.tt_1200456_mines_202640_35_6")
            logger.info("Dataset to score loaded successfully.")

            # Applying model.
            logger.info("Running model.")
            scored = run_infer(df_score, seg)

            logger.info("Evaluating model.")
            df_rf = spark.table("ws_cyc_analitica.tt_1200456_mines_rf_202643_202651")
            #df_rf = spark.table("ws_cyc_analitica.tt_1200456_mines_rf_202605_202640")
            evaluate_model(scored, df_score, df_rf, train_pivot_week, seg)

            # Last processing.
            logger.info("Processing final information.")

            # Saving.
            logger.info("Saving final results.")
            save_table(scored, tbl_out + "_test")

        # Log completion.
        end_time = time.time()
        logger.info(
            "Process completed successfully."
            f"\n\n- [INFO] Total time: {end_time - start_time:.2f} s."
        )

    except Exception as e:

        logger.exception(f"An error occurred: {str(e)}")

if __name__ == '__main__':

    spark = SparkManager.getSparkSession("MINAS")
    main(spark)
    spark.stop()