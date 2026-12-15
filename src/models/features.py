"""
features.py
-----------

Author : Ezau Faridh Torres Torres.
Date   : December 2026.
"""
import math
import operator
from dataclasses import dataclass
from functools import reduce
from typing import Dict, List, Sequence, Tuple
from pyspark.sql import DataFrame, functions as F, Column
from .constants import *


def add_eligibility(df: DataFrame) -> DataFrame:
    """
    Flag each (cuadrilla_id, week) as eligible for clustering.
    """
    return (
        df
        .withColumn(
            "is_eligible",
            (F.col("has_features") == 1)
            & (F.coalesce(F.col("n_reqs"), F.lit(0)) > 0)
            & (F.coalesce(F.col("n_plans"), F.lit(0)) > 0)
        )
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
        Value returned if the denominator sum is zero or
        null (default 0.5).

    Returns
    -------
    Dict[str, float]
        Dictionary mapping the output names ('s.out')
        to their calculated ratio priors.

    Example
    -------
    {
        rt_segm_{s}_clients for s in SEGS
        rt_bucket_{b}_clients for b in DELAY_BUCKETS
        rt_{g}_clients for g in SEGM_G
        rt_clients_with_finished_orders
        rt_BH_{m}_clients for m in BH
        rt_{v}_ventil_clients for v in VENTIL_GROUPS
        rt_clients_with_current_orders
        rt_{c}_clients for c in COLORS
        rt_risk_{r}_clients for r in RISK_LEVELS
        rt_digital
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
        # Denominators.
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
        Shrinkage pseudo-counts. m means that a group requires ~m
        requests for a product in order for its observed rate to
        carry more weight than the prior.
    """
    # Adding eligibility.
    df = add_eligibility(df)
    df = _deflate_by_week(df)

    # Preprosing some columns.
    overdue_balance = _coalesce_numerical_column("overdue_balance")
    interest_flow = _coalesce_numerical_column("interest_flow")
    risk_cap_balance =_coalesce_numerical_column("risk_cap_balance")
    outs_cap_balance = _coalesce_numerical_column("outs_cap_balance")
    paid_amount = _coalesce_numerical_column("paid_amount")

    n_total_clients = _coalesce_numerical_column("n_total_clients")
    n_historical_orders = _coalesce_numerical_column("n_historical_orders")
    n_current_orders = _coalesce_numerical_column("n_current_orders")
    n_clients_with_current_orders = _coalesce_numerical_column("n_clients_with_current_orders")
    n_reqs = _coalesce_numerical_column("n_reqs")
    n_plans = _coalesce_numerical_column("n_plans")


    df = (
        df
        #! Main flows per client.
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

        #! Saldos.
        .withColumn(
            "log_rt_overdue_risk",
            _log_ratio1(overdue_balance, risk_cap_balance)
        )
        .withColumn(
            "log_rt_paid_outs",
            _log_ratio1(paid_amount, outs_cap_balance)
        )


        #! Clients counts.
        .withColumn(
            "log_reqs_per_client",
            _log_ratio1(n_reqs, n_total_clients)
        )
        .withColumn(
            "log_plans_per_client",
            _log_ratio1(n_plans, n_total_clients)
        )
        .withColumn(
            "log_historical_orders_per_client",
            _log_ratio1(n_historical_orders, n_total_clients)
        )

        #! Active clients.
        .withColumn(
            "log_orders_per_active_client",
            _log_ratio1(n_current_orders, n_clients_with_current_orders)
        )

        #! Ticket per order.
        .withColumn(
            "log_outs_per_order",
            _log_ratio1(outs_cap_balance, n_current_orders)
        )
        .withColumn(
            "log_paid_per_order",
            _log_ratio1(paid_amount, n_current_orders)
        )

        #! Counts.
        .withColumn(
            "log_rt_plans_reqs",
            _log_ratio2(n_plans, n_reqs)
        )
    )

    # Intensity.
    blocks = {
        "intensity": [
            "log_overdue_balance_per_client",
            "log_interest_per_client",
            "log_risk_cap_balance_per_client",
            "log_rt_overdue_risk",
            "log_rt_paid_outs",
            "log_reqs_per_client",
            "log_plans_per_client",
            "log_historical_orders_per_client",
            "log_orders_per_active_client",
            "log_outs_per_order",
            "log_paid_per_order",
            "log_rt_plans_reqs",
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
            _safe_div(F.col(num), F.col(den)).alias(name)
            for name, (num, den) in RATIOS.items()
        ]
    )
    df, c_sld = _ilr(
        df,
        OUTS_CAP_BALANCE_MIX,
        "outs_cap_balance_MIX",
        eps=0.01,
    )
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


def _deflate_by_week(
    df: DataFrame,
    cols: Tuple = (
        "interest_flow",
        "risk_cap_balance",
        "outs_cap_balance",
        "paid_amount",
        "paid_cap_balance",
        "overdue_balance",
    ),
) -> DataFrame:
    """
    """
    med = (
        df
        .where(F.col("n_total_clients") > 0)
        .groupBy("week")
        .agg(
            *[
                F.expr(
                    f"percentile_approx({c} / n_total_clients, 0.5)"
                ).alias(f"_m_{c}")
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


def _ilr(
    df: DataFrame,
    parts: Sequence[str],
    prefix: str,
    eps: float = 1e-6,
) -> Tuple[DataFrame, List[str]]:
    """
        ilr_j = sqrt(j/(j+1)) * (mean(log x_1,...,x_j) - log x_{j+1})
        j = 1,...,D-1.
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
    (num + m*prior) / (den + m).
    """
    num = F.coalesce(F.col(spec.num).cast("double"), F.lit(0.0))
    den = F.coalesce(F.col(spec.den).cast("double"), F.lit(0.0))

    return (num + F.lit(m * prior)) / (den + F.lit(m))


def _coalesce_numerical_column(
    col: str,
    data_type: str = "double",
) -> Column:
    return F.coalesce(F.col(col).cast(data_type), F.lit(0.0))


def _safe_div(num: Column, den: Column) -> Column:
    """
    Calculates num / den, returning null if denominator is null
    or zero.
    """
    return F.when(
        den.isNull() | (den == 0),
        F.lit(None).cast("double")
    ).otherwise(num / den)


def _log_ratio1(a: Column, b: Column) -> Column:
    """
    log1p(a / b) = log((a + b) / b).
    """
    return F.log1p(_safe_div(a, b))


def _log_ratio2(a: Column, b: Column) -> Column:
    """
    log((a + 1)/(b + 1)).
    """
    return F.log((a + 1) / (b + 1))