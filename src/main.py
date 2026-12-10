#!/usr/bin/env python3
"""
main.py
-------

Author : Ezau Faridh Torres Torres.
Date   : September 2026.
"""
# Necessary imports.
import time
from pyspark.sql import SparkSession
from utils.spark_utils import SparkManager, register_udf, save_table
from utils.config import LoggerFactory, load_params
from data.dataset import get_dataset
from models.model import apply_model
from data.collection import rf

# Load parameters.
params = load_params()
infer_week = params["week"]
train_pivot_week = params["train_pivot_week"]
n_history_weeks = params["n_history_weeks"]
n_depth_weeks = params["n_depth_weeks"]
min_weeks = params["min_weeks"]
tbl_out = params["tbl_out"]
tbl_dataset = f"{tbl_out}_{train_pivot_week}_{n_history_weeks}_{n_depth_weeks}"

CONFIG = params["CONFIG"]


def main(spark: SparkSession, log_path: str = "../logs.log") -> None:
    """
    Main function
    """
    start_time = time.time()
    print("")

    # Register jar for decryption.
    register_udf(spark)

    # Create logger.
    logger = LoggerFactory.create_logger("MINE", log_path)

    # Period of interest.
    logger.info(
        "\n=== Parameters ===\n"
        "   Inference week : %s\n"
        "   Train week     : %s\n"
        "   History weeks  : %s\n"
        "   Depth weeks    : %s\n"
        "   Min weeks      : %s\n"
        "   Table out      : %s\n",
        infer_week,
        train_pivot_week,
        n_history_weeks,
        n_depth_weeks,
        min_weeks,
        tbl_out
    )

    try:

        # Dataset.
        logger.info("Generating dataset.")
        get_dataset(
            spark=spark,
            pivot_week=train_pivot_week,
            n_history_weeks=n_history_weeks,
            n_depth_weeks=n_depth_weeks,
            min_weeks=min_weeks,
            logger=logger,
            saving_mode=True,
            table_name=tbl_dataset,
        )
        #df_dataset = spark.table(tbl_dataset)

        #df_score = get_dataset(
        #    spark=spark,
        #    pivot_week=infer_week,
        #    n_history_weeks=0,
        #    n_depth_weeks=n_depth_weeks,
        #    min_weeks=0,
        #    logger=logger,
        #)

        logger.info("Dataset loaded successfully.")

        # Applying model.
        logger.info("Running model.")
        #df_rf = rf(spark, 202610, 202640)
        #_df_rf = spark.table(tbl_dataset + "_rf")

        #apply_model(
        #    df=df_dataset,
        #    n_depth_weeks=n_depth_weeks,
        #    logger=logger,
        #    df_rf=df_rf,
        #    config=CONFIG,
        #)

        # Last processing.
        logger.info("Processing final information.")

        # Saving.
        logger.info("Saving final results.")
        #save_table(df_dataset, tbl_dataset)
        #save_table(df_rf, tbl_dataset + "_rf")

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