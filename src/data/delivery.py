"""
delivery.py
-----------

Author : Ezau Faridh Torres Torres.
Date   : December 2026.
"""
from typing import Dict, Tuple
from pyspark.sql import DataFrame, functions as F, types as T
DELIVERY_SCHEMA: Dict[str, Tuple[str, T.DataType]] = {
    "cuadrilla_id"              : ("fiidcuadrilla"                   , T.IntegerType()),
    "week"                      : ("num_periodo_sem"                 , T.IntegerType()),
    "gerency_id"                : ("fideptoid"                       , T.IntegerType()),
    "segment"                   : ("segmento_id"                     , T.IntegerType()),
    "final_segment"             : ("segmento"                        , T.StringType()),
    "segment_origin"            : ("origen_etiqueta"                 , T.StringType()),
    "n_original_clients"        : ("total_clientes"                  , T.LongType()),
    "overdue_balance"           : ("fnsaldoatrasadocte_6"            , T.DecimalType(18, 2)),
    "interest_flow"             : ("intereses_pagados_acum_master_6" , T.DecimalType(18, 2)),
    "risk_cap_balance"          : ("saldocap_riesgo_6"               , T.DecimalType(18, 2)),
    "outs_cap_balance"          : ("sld_capital_pendiente_6"         , T.DecimalType(18, 2)),
    "paid_amount"               : ("mto_total_abono_6"               , T.DecimalType(18, 2)),
    "paid_cap_balance"          : ("sld_capital_pagado_6"            , T.DecimalType(18, 2)),
    "rt_segm_1_clients"         : ("tasa_clientes_relacional"        , T.DoubleType()),
    "rt_segm_3_clients"         : ("tasa_clientes_vigente"           , T.DoubleType()),
    "rt_bucket_0_clients"       : ("tasa_clientes_bucket_0"          , T.DoubleType()),
    "rt_bucket_1_clients"       : ("tasa_clientes_bucket_1"          , T.DoubleType()),
    "rt_bucket_2_clients"       : ("tasa_clientes_bucket_2"          , T.DoubleType()),
    "rt_bucket_3_clients"       : ("tasa_clientes_bucket_3"          , T.DoubleType()),
    "rt_bucket_4_6_clients"     : ("tasa_clientes_bucket_4_6"        , T.DoubleType()),
    "rt_bucket_7_9_clients"     : ("tasa_clientes_bucket_7_9"        , T.DoubleType()),
    "rt_G1_clients"             : ("tasa_clientes_G1"                , T.DoubleType()),
    "rt_G2_clients"             : ("tasa_clientes_G2"                , T.DoubleType()),
    "rt_G3_clients"             : ("tasa_clientes_G3"                , T.DoubleType()),
    "rt_G4_clients"             : ("tasa_clientes_G4"                , T.DoubleType()),
    "rt_GREEN_clients"          : ("tasa_clientes_verdes"            , T.DoubleType()),
    "rt_YELLOW_clients"         : ("tasa_clientes_amarillos"         , T.DoubleType()),
    "rt_RED_clients"            : ("tasa_clientes_rojos"             , T.DoubleType()),
    "rt_risk_1_clients"         : ("tasa_clientes_riesgo_1"          , T.DoubleType()),
    "rt_risk_2_clients"         : ("tasa_clientes_riesgo_2"          , T.DoubleType()),
    "rt_risk_3_clients"         : ("tasa_clientes_riesgo_3"          , T.DoubleType()),
    "rt_VIGENTE_status_plan"    : ("tasa_planes_vigentes"            , T.DoubleType()),
    "rt_CUMPLIDO_status_plan"   : ("tasa_planes_cumplidos"           , T.DoubleType()),
    "rt_INCUMPLIDO_status_plan" : ("tasa_planes_incumplidos"         , T.DoubleType()),
}


def build_delivery(df: DataFrame) -> DataFrame:
    """
    """
    missing = [c for c in DELIVERY_SCHEMA if c not in df.columns]
    if missing:
        raise ValueError(f"Columns needed: {missing}")

    return df.select(
        *[
            F.col(src).cast(dtype).alias(name)
            for src, (name, dtype) in DELIVERY_SCHEMA.items()
        ]
    )

"""
 |-- pct_outs_cap_balance_CONECTIVIDAD: double (nullable = true)
 |-- pct_outs_cap_balance_HOGAR: double (nullable = true)
 |-- pct_outs_cap_balance_MOVILIDAD: double (nullable = true)
 |-- pct_outs_cap_balance_EFECTIVO: double (nullable = true)
 |-- pct_outs_cap_balance_OTROS: double (nullable = true)
 |-- pct_outs_cap_balance_TAZ: double (nullable = true)

 |-- outs_cap_balance_CONECTIVIDAD: double (nullable = true)
 |-- outs_cap_balance_HOGAR: double (nullable = true)
 |-- outs_cap_balance_MOVILIDAD: double (nullable = true)
 |-- outs_cap_balance_EFECTIVO: double (nullable = true)
 |-- outs_cap_balance_OTROS: double (nullable = true)
 |-- outs_cap_balance_TAZ: double (nullable = true)
"""