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
from .collection import get_cuadrilla_type


DELIVERY_SCHEMA: Dict[str, Tuple[Optional[str], T.DataType]] = {
    "fiidcuadrilla"                : ("cuadrilla_id"       , T.IntegerType()),
    "id_gerencia"                  : ("gerency_id"         , T.LongType()),
    "fiv_media_clientes_6"         : (None                 , T.DoubleType()),
    "fnv_media_fnsaldocapital_6"   : (None                 , T.DoubleType()),
    "fnv_media_cobranza_interes_6" : (None                 , T.DoubleType()),
    "fnv_rt_ctes_tot_ama_6"        : (None                 , T.DoubleType()),
    "fnv_rt_ctes_tot_rojo_6"       : (None                 , T.DoubleType()),
    "fnv_rt_pct_sdocap_conectiv_6" : (None                 , T.DoubleType()),
    "fnv_rt_pct_sdocap_efectivo_6" : (None                 , T.DoubleType()),
    "fnv_rt_pct_sdocap_hogar_6"    : (None                 , T.DoubleType()),
    "fnv_rt_pct_sdocap_movilid_6"  : (None                 , T.DoubleType()),
    "fnv_rt_pct_sdocap_taz_6"      : (None                 , T.DoubleType()),
    "fnv_rt_pct_cte_tor_6"         : (None                 , T.DoubleType()),
    "fnv_rt_pct_sdocap_renov_6"    : (None                 , T.DoubleType()),
    "fnv_rt_pct_sdocap_otros_6"    : (None                 , T.DoubleType()),
    "fnv_rt_pct_sols_dig_6"        : (None                 , T.DoubleType()),
    "fnv_rt_pct_sols_verde_3"      : (None                 , T.DoubleType()),
    "fnv_media_saldocap_riesgo_6"  : (None                 , T.DoubleType()),
    "fnv_rt_sdoriesgo_x_cte_3"     : (None                 , T.DoubleType()),
    "fnv_rt_pct_perdida_esperada"  : (None                 , T.DoubleType()),
    "fitipo_mina"                  : ("final_segment_code" , T.IntegerType()),
    "sgmto_mina"                   : ("final_segment"      , T.StringType()),
    "tasa_plan_cumplimiento_6"     : (None                 , T.DoubleType()),
    "planes_cumplidos_6"           : (None                 , T.DoubleType()),
    "total_planes_6"               : (None                 , T.DoubleType()),
    "adicional_1_float"            : (None                 , T.DoubleType()),
    "adicional_2_float"            : (None                 , T.DoubleType()),
    "adicional_3_float"            : (None                 , T.DoubleType()),
    "adicional_4_float"            : (None                 , T.DoubleType()),
    "adicional_1_char"             : ("segment_origin"     , T.StringType()),
    "adicional_2_char"             : (None                 , T.StringType()),
    "adicional_3_char"             : (None                 , T.StringType()),
    "adicional_4_char"             : (None                 , T.StringType()),
    "adicional_1_int"              : ("cuadrilla_type"     , T.IntegerType()),
    "adicional_2_int"              : ("segment"            , T.IntegerType()),
    "adicional_3_int"              : ("labels_version"     , T.IntegerType()),
    "adicional_4_int"              : (None                 , T.IntegerType()),
    "fcusuariocreacion"            : ("creation_user"      , T.StringType()),
    "fdfechacreacion"              : ("creation_date"      , T.LongType()),
    "num_periodo_sem"              : ("week"               , T.IntegerType()),
}


def build_delivery(spark: SparkSession, df: DataFrame) -> DataFrame:
    """
    """
    df = _prepare_delivery(spark, df)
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
) -> DataFrame:
    """
    Adds the delivery columns that the scored table does not have.
    """
    return (
        df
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
        .join(
            get_cuadrilla_type(spark),
            on=["cuadrilla_id", "week"],
            how="left",
        )
    )
