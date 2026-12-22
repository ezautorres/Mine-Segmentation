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
from data.labels_table import read_label_history, to_labels_table
from models.constants import CONFIRM_WEEKS, LABELS, NO_LABEL
from models.model import (
    get_model,
    run_infer,
    run_week,
    evaluate_model,
)
from models.specs import default_shrink_specs
SHRINK_SPECS = default_shrink_specs()

# Load parameters.
params = load_params()
infer_week = params["week"]
train_mode = params["train_mode"]
production_mode = params["production_mode"]
train_pivot_week = params["train_pivot_week"]
n_history_weeks = params["n_history_weeks"]
n_depth_weeks = params["n_depth_weeks"]
min_weeks = params["min_weeks"]
tbl_out = params["tbl_out"] + f"_{infer_week}"
n_clusters = params["n_clusters"]
model_path = params["model_path"]
max_fallback_share = params["max_fallback_share"]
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
        "   Production     : %s\n"
        "   Train week     : %s\n"
        "   History weeks  : %s\n"
        "   Depth weeks    : %s\n"
        "   Min weeks      : %s\n"
        "   Table out      : %s\n"
        "   # Clusters     : %s\n"
        "   Model path     : %s\n",
        infer_week,
        train_mode,
        production_mode,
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

        if production_mode:

            columns = spark.table("ma_bdbaz.ml_cyc_clasificacion_minas").columns

            logger.info("Getting dataset to score.")
            df_score = get_dataset(
                spark=spark,
                pivot_week=infer_week,
                n_history_weeks=0,
                n_depth_weeks=n_depth_weeks,
                min_weeks=min_weeks,
                logger=logger,
            )
            logger.info("Dataset to score loaded successfully.")

            logger.info("Reading previous labels.")
            history = read_label_history(
                spark=spark,
                week=infer_week,
                n_rows=CONFIRM_WEEKS,
                labels=[*LABELS, NO_LABEL],
            )

            # Applying model.
            logger.info("Running model.")
            scored = run_week(df_score, seg, history, infer_week).cache()

            # Saving.
            logger.info("Saving final results.")
            df = to_labels_table(scored, columns)
            save_table(df, tbl_out)
            scored.unpersist()

        else:

            # Evaluation on the big table (several weeks).
            logger.info("Getting dataset to score.")
            #df_score = spark.table("ws_cyc_analitica.tt_1200456_mines_202651_8_6")
            df_score = spark.table("ws_cyc_analitica.tt_1200456_mines_202640_35_6")
            logger.info("Dataset to score loaded successfully.")

            # Applying model.
            logger.info("Running model.")
            scored = run_infer(df_score, seg)

            logger.info("Evaluating model.")
            #df_rf = spark.table(f"ws_cyc_analitica.tt_1200456_mines_rf_202643_202651")
            #evaluate_model(scored, df_score, df_rf, train_pivot_week, seg)

            # Last processing.
            logger.info("Processing final information.")

            # Saving.
            logger.info("Saving final results.")
            save_table(scored, tbl_out)

        # Log completion.
        end_time = time.time()
        logger.info(
            "Process completed successfully."
            f"\n\n- [INFO] Total time: {end_time - start_time:.2f} s."
        )

    except Exception as e:

        logger.exception(f"An error occurred: {str(e)}")




def _rf_cteu(spark: SparkSession, start_week: int, end_week: int):
    from pyspark.sql import functions as F, Window
    start_week_ = 202640

    df = (
        spark.table("rd_baz_bdclientes.rd_clasificacteu")
        .where(
            F.col("fisemana").between(start_week_, end_week) &
            F.col("fitipodepto").isin(1, 3)
        )
        .select(
            F.concat_ws(
                "-",
                *[
                    F.coalesce(F.col(c).cast("string"), F.lit("NA"))
                    for c in ["fipais", "ficanal", "fisucursal", "fifolio"]
                ]
            ).alias("client_id"),
            F.col("fisemana").alias("week"),
            F.col("fitipodepto").alias("segm"),
            F.col("fisematrasomax").alias("week_delay"),
            F.col("fnsaldoatrasadocte").alias("delay_debt"),
            F.col("fnmoratorioscte"),

            F.col("ficuadrantegeo"),
            F.col("fizonageo"),

            F.col("fdfechasurtimiento"),
            F.col("fdfechaultimaact"),
        )
        .withColumn(
            "_rn",
            F.row_number().over(
                Window.partitionBy("client_id", "week").orderBy(
                    F.col("fdfechasurtimiento").desc(),
                    F.col("fdfechaultimaact").desc(),
                    F.col("week_delay").desc(),
                )
            ),
        )
        .where(F.col("_rn") == 1)
        .drop("_rn", "fdfechasurtimiento", "fdfechaultimaact")
    )

    weeks = (
        df
        .select("week").distinct()
        .withColumn(
            "expected_past_week",
            F.lag("week").over(Window.orderBy("week"))
        )
    )

    w = Window.partitionBy("client_id").orderBy("week")
    is_consecutive = F.col("past_week") == F.col("expected_past_week")

    return (
        df
        .join(F.broadcast(weeks), on=["week"], how="left")
        .withColumn("past_week", F.lag("week").over(w))
        .withColumn("_is_consecutive", is_consecutive)
        .withColumn(
            "past_week_delay",
            F.when(
                F.col("_is_consecutive"),
                F.lag("week_delay").over(w)
            )
        )

        # Roll Forward.
        .withColumn(
            "rf_eligible",
            F.when(
                F.col("past_week_delay").isNotNull() &
                (F.col("week_delay") >= 0),
                F.lit(1)
            ).otherwise(F.lit(0))
        )
        .withColumn(
            "roll_forward",
            F.when(
                (F.col("rf_eligible") == 1) &
                (F.col("past_week_delay") < F.col("week_delay")),
                F.lit(1)
            ).otherwise(F.lit(0))
        )

        .withColumn(
            "required_payment",
            F.when(
                F.col("_is_consecutive"),
                F.lag(F.col("delay_debt") + F.col("fnmoratorioscte"), 1).over(w)
            )
        )
        .drop("_is_consecutive")
        .where(F.col("week") >= start_week)
        .withColumn(
            "bucket",
            F.when(
                F.col("week_delay") <= F.lit(0),
                F.lit("0")
            ).when(
                F.col("week_delay") == F.lit(1),
                F.lit("1")
            ).when(
                F.col("week_delay") == F.lit(2),
                F.lit("2")
            ).when(
                F.col("week_delay") == F.lit(3),
                F.lit("3")
            ).when(
                F.col("week_delay").between(4, 6),
                F.lit("4_6")
            ).when(
                F.col("week_delay").between(7, 9),
                F.lit("7_9")
            )
        )
    )

def rf(spark: SparkSession, start_week: int, end_week: int) -> None:
    from pyspark.sql import functions as F

    cuadrilla = (
        spark.table("rd_baz_bdclientes.rd_tazgcuadrilla")
        .where(F.col("fitipodepto") == F.lit(1))
        .select(
            F.col("fizonageografica").alias("fizonageo"),
            F.col("ficuadrante").alias("ficuadrantegeo"),
            F.col("fiidcuadrilla").alias("cuadrilla_id"),
        )
    )
    rf_cteu = _rf_cteu(spark, start_week, end_week)
    rf_recup = (
        spark.table("rd_baz_bdclientes.rd_recuperacion_cuotas_cobranza")
        .where(F.col("fisemana").between(start_week, end_week))
        .select(

            # ID Client.
            F.concat_ws(
                "-",
                F.col("fipaiscu").cast("string"),
                F.col("ficanalcu").cast("string"),
                F.col("fisucursalcu").cast("string"),
                F.col("fifoliocu").cast("string"),
            ).alias("client_id"),

            F.col("fisemana").alias("week"),
            F.col("fdcreccapital"),
            F.col("fdcrecmoratorio"),
        )
        .groupBy("client_id", "week")
        .agg(
            F.sum(
                F.col("fdcreccapital") + F.col("fdcrecmoratorio")
            ).alias("collection"),
        )
    )

    out = (
        rf_cteu
        .join(rf_recup, on=["client_id", "week"], how="left")
        .join(
            F.broadcast(cuadrilla),
            on=["ficuadrantegeo", "fizonageo"],
            how="left",
        )
        .groupBy("bucket", "cuadrilla_id", "week")
        .agg(
            F.countDistinct("client_id").alias("n_clients"),
            F.countDistinct(
                F.when(
                    F.col("collection") > F.lit(50),
                    F.col("client_id")
                )
            ).alias("n_clients_with_payment"),
            F.countDistinct(
                F.when(
                    F.col("segm") == 1,
                    F.col("client_id")
                )
            ).alias("n_clients_rel"),
            F.countDistinct(
                F.when(
                    F.col("segm") == 3,
                    F.col("client_id")
                )
            ).alias("n_clients_vig"),
            F.sum("roll_forward").alias("n_roll_forward"),
            F.sum("rf_eligible").alias("n_rf_eligible"),
            F.sum("collection").alias("collection"),
            F.sum("required_payment").alias("required_payment"),
            F.sum("delay_debt").alias("delay_debt"),
            F.sum("week_delay").alias("week_delay"),
        )
    )

    save_table(out, f"ws_cyc_analitica.tt_1200456_mines_rf_{start_week}_{end_week}")

if __name__ == '__main__':

    spark = SparkManager.getSparkSession("MINAS")
    main(spark)
    #rf(spark, 202643, 202651)
    spark.stop()