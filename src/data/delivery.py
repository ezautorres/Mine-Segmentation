"""
delivery.py
-----------

Author : Ezau Faridh Torres Torres.
Date   : December 2026.
"""
import time
from typing import Dict, Tuple, Optional
from pyspark.sql import SparkSession, DataFrame, functions as F, types as T
from .constants import LABELS_VERSION


DELIVERY_SCHEMA: Dict[str, Tuple[Optional[str], T.DataType]] = {
    "fiidcuadrilla"                : ("cuadrilla_id"                 , T.IntegerType()),
    "id_gerencia"                  : ("gerency_id"                   , T.LongType()),
    "fiv_media_clientes_6"         : ("n_original_clients"           , T.DoubleType()),
    "fnv_media_fnsaldocapital_6"   : ("mean_weekly_outs_cap_balance" , T.DoubleType()),
    "fnv_media_cobranza_interes_6" : ("mean_weekly_interest_flow"    , T.DoubleType()),
    "fnv_rt_ctes_tot_ama_6"        : (None                           , T.DoubleType()),
    "fnv_rt_ctes_tot_rojo_6"       : (None                           , T.DoubleType()),
    "fnv_rt_pct_sdocap_conectiv_6" : (None                           , T.DoubleType()),
    "fnv_rt_pct_sdocap_efectivo_6" : (None                           , T.DoubleType()),
    "fnv_rt_pct_sdocap_hogar_6"    : (None                           , T.DoubleType()),
    "fnv_rt_pct_sdocap_movilid_6"  : (None                           , T.DoubleType()),
    "fnv_rt_pct_sdocap_taz_6"      : (None                           , T.DoubleType()),
    "fnv_rt_pct_cte_tor_6"         : (None                           , T.DoubleType()),
    "fnv_rt_pct_sdocap_renov_6"    : (None                           , T.DoubleType()),
    "fnv_rt_pct_sdocap_otros_6"    : (None                           , T.DoubleType()),
    "fnv_rt_pct_sols_dig_6"        : (None                           , T.DoubleType()),
    "fnv_rt_pct_sols_verde_3"      : (None                           , T.DoubleType()),
    "fnv_media_saldocap_riesgo_6"  : ("mean_weekly_risk_cap_balance" , T.DoubleType()),
    "fnv_rt_sdoriesgo_x_cte_3"     : (None                           , T.DoubleType()),
    "fnv_rt_pct_perdida_esperada"  : ("expected_loss"                , T.DoubleType()),
    "fitipo_mina"                  : ("segment"                      , T.IntegerType()),
    "sgmto_mina"                   : ("final_segment"                , T.StringType()),
    "tasa_plan_cumplimiento_6"     : ("pct_CUMPLIDO_plan"            , T.DoubleType()),
    "planes_cumplidos_6"           : (None                           , T.DoubleType()),
    "total_planes_6"               : (None                           , T.DoubleType()),
    "adicional_1_float"            : ("rt_G1_clients"                , T.DoubleType()),
    "adicional_2_float"            : ("rt_G2_clients"                , T.DoubleType()),
    "adicional_3_float"            : ("rt_G3_clients"                , T.DoubleType()),
    "adicional_4_float"            : ("rt_G4_clients"                , T.DoubleType()),
    "adicional_1_char"             : (None                           , T.StringType()),
    "adicional_2_char"             : (None                           , T.StringType()),
    "adicional_3_char"             : (None                           , T.StringType()),
    "adicional_4_char"             : (None                           , T.StringType()),
    "adicional_1_int"              : ("labels_version"               , T.IntegerType()),
    "adicional_2_int"              : (None                           , T.IntegerType()),
    "adicional_3_int"              : (None                           , T.IntegerType()),
    "adicional_4_int"              : (None                           , T.IntegerType()),
    "fcusuariocreacion"            : ("creation_user"                , T.StringType()),
    "fdfechacreacion"              : ("creation_date"                , T.LongType()),
    "num_periodo_sem"              : ("week"                         , T.IntegerType()),
}


def build_delivery(
    spark: SparkSession,
    df: DataFrame,
    n_depth_weeks: int,
) -> DataFrame:
    """
    """
    df = _prepare_delivery(spark, df, n_depth_weeks)
    missing = [
        src for src, _ in DELIVERY_SCHEMA.values()
        if src is not None and src not in df.columns
    ]
    if missing:
        raise ValueError(f"Columns needed: {missing}")

    return df.select(
        *[
            (
                F.lit(None) if src is None else F.col(src)
            ).cast(dtype).alias(name)
            for name, (src, dtype) in DELIVERY_SCHEMA.items()
        ]
    )


def _prepare_delivery(
    spark: SparkSession,
    df: DataFrame,
    n_depth_weeks: int,
) -> DataFrame:
    """
    Adds the delivery columns that the scored table does not have.
    The amounts come from the {col}_raw columns, in pesos: the ones
    without the suffix are deflated for the model.
    """
    return (
        df
        .withColumn(
            "mean_weekly_outs_cap_balance",
            F.col("outs_cap_balance_raw") / (n_depth_weeks + 1)
        )
        .withColumn(
            "mean_weekly_risk_cap_balance",
            F.col("risk_cap_balance_raw") / (n_depth_weeks + 1)
        )
        .withColumn(
            "mean_weekly_interest_flow",
            F.col("interest_flow_raw") / n_depth_weeks
        )
        .withColumn(
            "expected_loss",
            F.col("risk_cap_balance_raw") / F.col("outs_cap_balance_raw")
        )
        .withColumn(
            "pct_CUMPLIDO_plan",
            F.col("n_CUMPLIDO_status_plan") / F.col("n_plans")
        )
        .withColumn(
            "labels_version",
            F.lit(LABELS_VERSION)
        )
        .withColumn(
            "creation_user",
            F.lit(spark.sparkContext.sparkUser())
        )
        .withColumn(
            "creation_date",
            F.lit(int(time.time() * 1000))
        )
    )