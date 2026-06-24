#!/usr/bin/env python3
"""
main.py
-------

Author : Ezau Faridh Torres Torres.
Date   : June 2026.
"""
# Necessary imports.
import time
from pyspark.sql import SparkSession, functions as F
from utils.spark_utils import (
    SparkManager,
    register_udf,
    save_table,
)
from utils.config import (
    LoggerFactory,
    load_params,
)
from utils.generals import save_csv

# Load parameters.
params = load_params()

# Extract parameters.

def main(spark: SparkSession, log_path: str = "../logs.log") -> None:
    """
    Main function
    """
    start_time = time.time()
    print("")

    # Register jar for decryption.
    #register_udf(spark)

    # Create logger.
    logger = LoggerFactory.create_logger("MED", log_path)
    
    # Period of interest.
    #logger.info(
    #    "\n=== Parameters ===\n"
    #    "   Week            : %s\n"
    #    "   Competence cuts : %s\n"
    #    "   Competence week : %s\n"
    #    "   Share pct       : %s\n"
    #    "   Min clients     : %s\n"
    #    "   Legal Segms.    : %s\n"
    #    "   Table dataset   : %s\n"
    #    "   Table out       : %s\n",
    #    week,
    #    f"{start_comp} - {end_comp}",
    #    n_week_comp,
    #    f"{share_pct * 100:.0f} %",
    #    min_clients,
    #    segm_legal,
    #    tbl_out_history,
    #    tbl_out
    #)

    # Metrics used.
    #logger.info(
    #    "\n=== Metrics ===\n"
    #    + "".join(
    #        f"   {key:<25}: "
    #        f"wt ={cfg['wt']:>5.1f}, "
    #        f"dir ={cfg['dir']:>3}, "
    #        f"active ={cfg['active']:>2}.\n"
    #        for key, cfg in METRICS.items()
    #    )
    #)
    
    try:

        # Dataset.
        logger.info("Generating dataset.")
        logger.info("Dataset loaded successfully.")

        # Applying model.
        logger.info("Running model.")

        # Last processing.
        logger.info("Processing final information.")

        # Saving.
        logger.info("Saving final results.")

        # Log completion.
        end_time = time.time()
        logger.info(
            "Process completed successfully."
            f"\n- [INFO] Total time: {end_time - start_time:.2f} s."
        )
        
    except Exception as e:

        logger.error(f"An error occurred: {str(e)}")

if __name__ == '__main__':
    
    spark = SparkManager.getSparkSession("MINAS")
    main(spark)
    spark.stop()