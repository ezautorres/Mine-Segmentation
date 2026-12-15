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
from utils.spark_utils import SparkManager, register_udf, save_table
from utils.config import LoggerFactory, load_params
from data.dataset import get_dataset
from models.model import get_model, run_infer, evaluate_model
from models.features import default_shrink_specs
SHRINK_SPECS = default_shrink_specs()

# Load parameters.
params = load_params()
infer_week = params["week"]
train_mode = params["train_mode"]
train_pivot_week = params["train_pivot_week"]
n_history_weeks = params["n_history_weeks"]
n_depth_weeks = params["n_depth_weeks"]
min_weeks = params["min_weeks"]
tbl_out = params["tbl_out"]
n_clusters = params["n_clusters"]
model_path = params["model_path"]
tbl_dataset = f"{tbl_out}_{train_pivot_week}_{n_history_weeks}_{n_depth_weeks}"
CONFIG = params["CONFIG"]


def main(spark: SparkSession, log_path: str = "../logs.log") -> None:
    """
    Main function
    """
    start_time = time.time()
    print("")
    register_udf(spark)
    logger = LoggerFactory.create_logger("MINE", log_path)

    # PARAMETERS.
    logger.info(
        "\n=== Parameters ===\n"
        "   Inference week : %s\n"
        "   Train mode     : %s\n"
        "   Train week     : %s\n"
        "   History weeks  : %s\n"
        "   Depth weeks    : %s\n"
        "   Min weeks      : %s\n"
        "   Table out      : %s\n"
        "   K              : %s\n"
        "   Model path     : %s\n",
        infer_week,
        train_mode,
        train_pivot_week,
        n_history_weeks,
        n_depth_weeks,
        min_weeks,
        tbl_out,
        n_clusters,
        model_path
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

        logger.info("Getting dataset to score.")
        #df_score = get_dataset(
        #    spark=spark,
        #    pivot_week=infer_week,
        #    n_history_weeks=0,
        #    n_depth_weeks=n_depth_weeks,
        #    min_weeks=0,
        #    logger=logger,
        #)
        df_score = spark.table(tbl_dataset)
        logger.info("Dataset to score loaded successfully.")

        # Applying model.
        logger.info("Running model.")
        scored = run_infer(df_score, seg, SHRINK_SPECS)

        logger.info("Evaluating model.")
        df_rf = spark.table(f"{tbl_dataset}_rf")
        evaluate_model(scored, df_score, df_rf, train_pivot_week)

        # Last processing.
        logger.info("Processing final information.")

        # Saving.
        logger.info("Saving final results.")
        #save_table(scored, tbl_out)
        #save_table(df_rf, f"{tbl_dataset}_rf")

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