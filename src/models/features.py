"""
features.py
-----------

Author : Ezau Faridh Torres Torres.
Date   : September 2026.
"""
import math
import operator
from dataclasses import dataclass
from functools import reduce
from typing import Dict, List, Sequence, Tuple
from pyspark.sql import DataFrame, functions as F, Column
from .model_utils import safe_div
from .constants import (
    SEGMS,
    DELAY_BUCKETS,
    SEGM_G,
    BH,
    VENTIL_GROUPS,
    PRODUCTS,
    RATIOS,
    RISK_LEVELS,
    COLORS,
    STATUS_RULES_LABELS,
    OUTS_CAP_BALANCE_MIX,
)



@dataclass(frozen=True)
class ShrinkSpec:
    """
    Conditional ratios from counts y encogida contra un prior.
    """
    out   : str
    num   : str
    den   : str
    block : str


def default_shrink_specs() -> Sequence[ShrinkSpec]:
    """
    All the conditional ratios.
    """
    specs: Sequence[ShrinkSpec] = []

    #! CLASIFICACTEU.
    specs += [ #? Segm clients.
        ShrinkSpec(
            f"rt_segm_{s}_clients",
            f"n_segm_{s}_clients",
            "n_total_clients",
            "segm_clients_MIX",
        )
        for s in SEGMS
    ]
    specs += [ #? Bucket clients.
        ShrinkSpec(
            f"rt_bucket_{b}_clients",
            f"n_bucket_{b}_clients",
            "n_total_clients",
            "bucket_clients_MIX",
        )
        for b in DELAY_BUCKETS
    ]

    #! BEHAVIOR.
    specs += [ #? G's.
        ShrinkSpec(
            f"rt_{g}_clients",
            f"n_{g}_clients",
            "n_clients_with_g",
            "clients_G_MIX",
        )
        for g in SEGM_G
    ]
    #specs += [ #? Finished_orders.
    #    ShrinkSpec(
    #        "rt_finished_orders",
    #        "n_finished_orders",
    #        "n_historical_orders",
    #        "intensity",
    #    ),
    #]
    specs += [ #? Clients with finished orders.
        ShrinkSpec(
            "rt_clients_with_finished_orders",
            "n_clients_with_finished_orders",
            "n_total_clients",
            "intensity",
        ),
    ]
    specs += [ #? Behavior score.
        ShrinkSpec(
            f"rt_BH_{m}_clients",
            f"n_BH_{m}_clients",
            "n_clients_with_bh_mark",
            "BH_clients_MIX",
        )
        for m in BH
    ]

    #! SALDO EN RIESGO.
    specs += [ #? Ventil.
        ShrinkSpec(
            f"rt_{v}_ventil_clients",
            f"n_{v}_ventil_clients",
            "n_clients_with_ventil",
            "ventil_clients_MIX",
        )
        for v in VENTIL_GROUPS
    ]

    #! CRE_HISTORICA.
    specs += [ #? Clients with current orders.
        ShrinkSpec(
            "rt_clients_with_current_orders",
            "n_clients_with_current_orders",
            "n_total_clients",
            "intensity",
        ),
    ]

    #! ORIGINACION.
    specs += [ #? Client color.
        ShrinkSpec(
            f"rt_{c}_clients",
            f"n_{c}_clients",
            "n_clients_with_color",
            "clients_color_MIX"
        )
        for c in COLORS
    ]
    specs += [ #? Client risk.
        ShrinkSpec(
            f"rt_risk_{r}_clients",
            f"n_risk_{r}_clients",
            "n_clients_with_risk",
            "clients_risk_MIX"
        )
        for r in RISK_LEVELS
    ]
    specs += [ #? Digital reqs.
        ShrinkSpec(
            "rt_digital",
            "n_digital_reqs",
            "n_reqs",
            "intensity",
        ),
    ]
    specs += [ #? # Products.
        ShrinkSpec(
            f"rt_{p}_reqs",
            f"n_{p}_reqs",
            "n_reqs",
            "products_MIX"
        )
        for p in PRODUCTS
    ]

    #! TAREGCONVCU.
    specs += [ #? Status plan.
        ShrinkSpec(
            f"rt_{s}_status_plan",
            f"n_{s}_status_plan",
            "n_plans",
            "status_plans_MIX",
        )
        for s in STATUS_RULES_LABELS
    ]

    #! ADMISIBLES.
    #specs += [ #? Coverage.
    #    ShrinkSpec(
    #        "rt_coverage",
    #        "n_total_clients",
    #        "n_original_clients",
    #        "coverage",
    #    ),
    #]

    return specs


def compute_priors(
    df: DataFrame,
    specs: Sequence[ShrinkSpec],
    default_fallback: float = 0.5,
) -> Dict[str, float]:
    """
    Prior of each ratio (ratios of sums) in training set.

    Parameters
    ----------
    df :  DataFrame
        Training PySpark DataFrame.
    specs : Sequence
        Sequence of specification objects.
        Each must have 'num', 'den', and 'out' attributes.
    default_fallback : float
        Value returned if the denominator sum is zero or null
        (default 0.5).

    Returns
    -------
    Dict[str, float]
        Dictionary mapping the output names ('s.out')
        to their calculated ratio priors.

    Example
    -------
    {
        rt_{c}_client for c in COLORS
        rt_clients_bucket_{b} for for b in DELAY_BUCKETS
        rt_segm_{s}_clients for s in SEGMS
        rt_digital
        rt_risk_level_{i}_reqs for i in RISK_LEVELS
        rt_{p}_reqs for p in PRODUCTS
        rt_{s}_status_plan for s in STATUS_RULES_LABELS
    }
    """
    aggs : List[Column] = []
    for s in specs:

        # Numerators.
        aggs.append(
            F.sum(
                F.coalesce(
                    F.col(s.num).cast("double"),
                    F.lit(0.0)
                )
            ).alias(f"_n_{s.out}")
        )
        # Denominators
        aggs.append(
            F.sum(
                F.coalesce(
                    F.col(s.den).cast("double"),
                    F.lit(0.0)
                )
            ).alias(f"_d_{s.out}")
        )
    row = df.agg(*aggs).collect()[0]

    priors : Dict[str, float] = {}
    for s in specs:
        n = row[f"_n_{s.out}"]
        d = row[f"_d_{s.out}"]

        priors[s.out] = (
            float(n) / float(d) if d and d > 0
            else default_fallback
        )

    return priors


def build_features(
    df: DataFrame,
    priors: Dict[str, float],
    specs: Sequence[ShrinkSpec],
    m: float = 20.0,
) -> Tuple[DataFrame, Dict[str, List[str]]]:
    """
    Description.

    Parameters
    ----------
    df :  DataFrame
        Training PySpark DataFrame.
    priors : Dict[str, float]
        Freezed dictionary mapping the variables to their calculated
        ratio priors.
    specs : Sequence
        Sequence of specification objects.
        Each must have 'num', 'den', and 'out' attributes.
    m : float
        Pseudo-conteos del encogimiento. m significa que una cuadrilla
        necesita ~m solicitudes de un producto para que su tasa observada
        pese más que el prior.
    """
    # Adding eligibility.
    df = add_eligibility(df)

    # Preprosing some columns.
    overdue_balance = _coalesce_numerical_column("overdue_balance")
    interest_flow = _coalesce_numerical_column("interest_flow")
    risk_cap_balance =_coalesce_numerical_column("risk_cap_balance")
    outs_cap_balance = _coalesce_numerical_column("outs_cap_balance")
    paid_amount = _coalesce_numerical_column("paid_amount")
    paid_cap_balance = _coalesce_numerical_column("paid_cap_balance")

    n_total_clients = _coalesce_numerical_column("n_total_clients")
    n_historical_orders = _coalesce_numerical_column("n_historical_orders")
    n_finished_orders = _coalesce_numerical_column("n_finished_orders")
    n_clients_with_finished_orders = _coalesce_numerical_column("n_clients_with_finished_orders")
    n_current_orders = _coalesce_numerical_column("n_current_orders")
    n_clients_with_current_orders = _coalesce_numerical_column("n_clients_with_current_orders")
    n_reqs = _coalesce_numerical_column("n_reqs")
    n_clients_with_reqs = _coalesce_numerical_column("n_clients_with_reqs")
    n_plans = _coalesce_numerical_column("n_plans")
    n_clients_with_plan_info = _coalesce_numerical_column("n_clients_with_plan_info")
    n_original_clients = _coalesce_numerical_column("n_original_clients")


    df = (
        df
        #! Main flows (por cliente).
        .withColumn(
            "log_overdue_balance_per_client",
            _log_ratio1(overdue_balance, n_total_clients)
        )
        .withColumn(
            "log_interest_per_client",
            _log_ratio1(interest_flow, n_total_clients)
        )
        .withColumn(
            "log_risk_cap_balance_per_client",
            _log_ratio1(risk_cap_balance, n_total_clients)
        )
        .withColumn(
            "log_outs_cap_balance_per_client",
            _log_ratio1(outs_cap_balance, n_total_clients)
        )
        .withColumn(
            "log_paid_amount_per_client",
            _log_ratio1(paid_amount, n_total_clients)
        )
        .withColumn(
            "log_paid_cap_balance_per_client",
            _log_ratio1(paid_cap_balance, n_total_clients)
        )

        #! Composición del saldo (dinero / dinero).
        .withColumn(
            "log_rt_risk_outs",
            _log_ratio1(risk_cap_balance, outs_cap_balance)
        )
        .withColumn(
            "log_rt_overdue_outs",
            _log_ratio1(overdue_balance, outs_cap_balance)
        )
        .withColumn(
            "log_rt_overdue_risk",
            _log_ratio1(overdue_balance, risk_cap_balance)
        )
        .withColumn(
            "log_rt_interest_outs",
            _log_ratio1(interest_flow, outs_cap_balance)
        )
        .withColumn(
            "log_rt_paid_outs",
            _log_ratio1(paid_amount, outs_cap_balance))

        .withColumn(
            "log_rt_amortized",
            _log_ratio1(paid_cap_balance, paid_cap_balance + outs_cap_balance)
        )
        .withColumn(
            "log_paid_vs_overdue",
            _log_ratio2(paid_amount, overdue_balance)
        )

        #! Conteos por cliente.
        .withColumn(
            "log_orders_per_client",
            _log_ratio1(n_current_orders, n_total_clients)
        )
        .withColumn(
            "log_reqs_per_client",
            _log_ratio1(n_reqs, n_total_clients)
        )
        .withColumn(
            "log_plans_per_client",
            _log_ratio1(n_plans, n_total_clients)
        )
        .withColumn(
            "log_finished_orders_per_client",
            _log_ratio1(n_finished_orders, n_total_clients)
        )
        .withColumn(
            "log_historical_orders_per_client",
            _log_ratio1(n_historical_orders, n_total_clients)
        )

        #! Intensidad entre activos.
        .withColumn(
            "log_orders_per_active_client",
            _log_ratio1(n_current_orders, n_clients_with_current_orders)
        )
        .withColumn(
            "log_outs_per_active_client",
            _log_ratio1(outs_cap_balance, n_clients_with_current_orders)
        )
        .withColumn(
            "log_reqs_per_req_client",
            _log_ratio1(n_reqs, n_clients_with_reqs)
        )
        .withColumn(
            "log_plans_per_plan_client",
            _log_ratio1(n_plans, n_clients_with_plan_info)
        )

        #! Ticket por orden.
        .withColumn(
            "log_outs_per_order",
            _log_ratio1(outs_cap_balance, n_current_orders)
        )
        .withColumn(
            "log_paid_per_order",
            _log_ratio1(paid_amount, n_current_orders)
        )

        #! Conteo / conteo.
        .withColumn(
            "log_rt_plans_reqs",
            _log_ratio2(n_plans, n_reqs)
        )
        .withColumn(
            "log_rt_finished_reqs",
            _log_ratio2(n_finished_orders, n_reqs))
        .withColumn(
            "log_rt_reqs_historical",
            _log_ratio2(n_reqs, n_historical_orders)
        )
        .withColumn(
            "log_rt_current_historical",
            _log_ratio2(n_current_orders, n_historical_orders)
        )
    )

    # 1. Intensity.
    blocks = {
        "intensity": [
            "log_overdue_balance_per_client",
            "log_interest_per_client",
            "log_risk_cap_balance_per_client",
            #"log_outs_cap_balance_per_client",
            #"log_paid_amount_per_client",
            #"log_paid_cap_balance_per_client",

            #"log_rt_risk_outs",
            #"log_rt_overdue_outs",
            "log_rt_overdue_risk",
            #"log_rt_interest_outs",
            "log_rt_paid_outs",
            #"log_rt_amortized",
            #"log_paid_vs_overdue",

            #"log_orders_per_client",
            "log_reqs_per_client",
            "log_plans_per_client",
            #"log_finished_orders_per_client",
            "log_historical_orders_per_client",

            "log_orders_per_active_client",
            #"log_outs_per_active_client",
            #"log_reqs_per_req_client",
            #"log_plans_per_plan_client",

            "log_outs_per_order",
            "log_paid_per_order",

            "log_rt_plans_reqs",
            #"log_rt_finished_reqs",
            #"log_rt_reqs_historical",
            #"log_rt_current_historical",


        ],
    }

    for s in specs:
        df = df.withColumn(s.out, _shrunk(s, priors[s.out], m))
        if not s.block.endswith("_MIX"):
            blocks.setdefault(s.block, []).append(s.out)

    # Compositions.
    df = df.select(
        "*",
        *[
            safe_div(F.col(num), F.col(den)).alias(name)
            for name, (num, den) in RATIOS.items()
        ]
    )
    df, c_sld = _ilr(df, OUTS_CAP_BALANCE_MIX, "outs_cap_balance_MIX", eps=0.01)
    blocks["outs_cap_balance_MIX"] = c_sld

    # Mixes.
    mixes: Dict[str, List[str]] = {}
    for s in specs:
        if s.block.endswith("_MIX"):
            mixes.setdefault(s.block, []).append(s.out)

    for block, parts in mixes.items():
        df, cols = _ilr(df, parts, block)
        blocks[block] = cols

    return df, blocks


def add_eligibility(df: DataFrame) -> DataFrame:
    """
    Clasify the eligibility of each (cuadrilla_id, week).
    """
    return (
        df
        .withColumn(
            "_has_clients",
            (F.coalesce(F.col("n_total_clients"), F.lit(0.0)) > 0) &
            (F.coalesce(F.col("outs_cap_balance"), F.lit(0.0)) > 0)
        )
        .withColumn("_eligible", F.col("_has_clients"))
    )


def _ilr(
    df: DataFrame,
    parts: Sequence[str],
    prefix: str,
    eps: float = 1e-6,
) -> Tuple[DataFrame, List[str]]:
    """
    Coordenadas ILR de una composición, con partición binaria secuencial.

        ilr_j = sqrt( j/(j+1) ) * ( mean(log x_1..x_j) - log x_{j+1} ),  j = 1..D-1

    Los ceros se tratan por reemplazo multiplicativo (suma eps y re-cierra la
    composición a 1), porque log(0) no existe. Las D-1 coordenadas resultantes
    son ortonormales y de rango completo: la distancia euclidiana entre ellas
    es la distancia de Aitchison entre las composiciones originales.
    """
    cols = [
        F.greatest(
            F.coalesce(F.col(c).cast("double"), F.lit(0.0)),
            F.lit(0.0)
        ) + F.lit(eps)
        for c in parts
    ]
    total = reduce(operator.add, cols)
    logs = [F.log(c / total) for c in cols]
    out = df
    names = []

    for j in range(1, len(parts)):
        name = f"{prefix}_ilr{j}"
        cum = reduce(operator.add, logs[:j]) / F.lit(float(j))
        coef = F.lit(math.sqrt(j / (j + 1.0)))
        out = out.withColumn(name, coef * (cum - logs[j]))
        names.append(name)

    return out, names

def _shrunk(
    spec,
    prior: float,
    m: float
) -> Column:
    """
    (num + m·prior) / (den + m).
    """
    num = F.coalesce(F.col(spec.num).cast("double"), F.lit(0.0))
    den = F.coalesce(F.col(spec.den).cast("double"), F.lit(0.0))

    return (num + F.lit(m * prior)) / (den + F.lit(m))


def _coalesce_numerical_column(
    col: str,
    data_type: str = "double",
) -> Column:
    return F.coalesce(F.col(col).cast(data_type), F.lit(0.0))


def _log_ratio1(a: Column, b: Column) -> Column:
    """
    log1p(a / b) = log((a + b) / b).
    """
    return F.log1p(safe_div(a, b))

def _log_ratio2(a: Column, b: Column) -> Column:
    """
    log((a + 1)/(b + 1)).
    """
    return F.log((a + 1) / (b + 1))


def deflate_by_week(
    df: DataFrame,
    cols: Tuple = (
        "interest_flow",
        "risk_cap_balance",
        "outs_cap_balance",
        "paid_amount",
        "paid_cap_balance",
        "overdue_balance",
    )
) -> DataFrame:
    """
    """
    med = (
        df
        .where(F.col("n_total_clients") > 0)
        .groupBy("week")
        .agg(
            *[
                F.expr(f"percentile_approx({c} / n_total_clients, 0.5)").alias(f"_m_{c}")
                for c in cols
            ]
        )
    )
    out = df.join(med, on="week", how="left")

    for c in cols:
        m = F.col(f"_m_{c}")
        out = (
            out
            .withColumn(
                c,
                F.when(m > 0, F.col(c) / m).otherwise(F.col(c))
            )
        )

    return out.drop(*[f"_m_{c}" for c in cols])