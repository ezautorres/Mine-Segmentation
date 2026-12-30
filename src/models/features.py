"""
features.py
-----------
Features shared by fit and score. The statistics are learned only on
the training set and applied frozen. feature_denominators and
availability tell which features of a row come from data, to label
the rows that are not eligible.

Author : Ezau Faridh Torres Torres.
Date   : December 2026.
"""
import math
import operator
from functools import reduce
from typing import Dict, List, Sequence, Tuple
from pyspark.sql import DataFrame, functions as F, Column
from .constants import OUTS_CAP_BALANCE_MIX, RATIOS, SHRINK_M, MIN_CLIENTS
from .specs import ShrinkSpec


def add_eligibility(df: DataFrame) -> DataFrame:
    """
    Flag each (cuadrilla_id, week) as eligible for clustering.
    The same rule is used to train and to score.
    """
    return (
        df
        .withColumn(
            "is_eligible",
            (F.col("has_features") == 1)
            & (F.coalesce(F.col("n_total_clients"), F.lit(0)) >= MIN_CLIENTS)
            & (F.coalesce(F.col("n_reqs"), F.lit(0)) > 0)
            & (F.coalesce(F.col("n_plans"), F.lit(0)) > 0)
        )
    )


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
    m: float = SHRINK_M,
) -> Tuple[DataFrame, Dict[str, List[str]]]:
    """
    Builds the model features: weekly deflation, intensities, shrunk
    rates and ILR coordinates. Fit and score call it with the same
    arguments. Expects the output of add_eligibility.

    Parameters
    ----------
    df :  DataFrame
        Training or scoring PySpark DataFrame.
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

    Returns
    -------
    Tuple[DataFrame, Dict[str, List[str]]]
        The DataFrame with the new columns and the features of each
        block.
    """
    # Weekly deflation.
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
    n_reqs = _coalesce_numerical_column("n_reqs_adj")
    n_plans = _coalesce_numerical_column("n_plans_adj")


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


INTENSITY_DENOMINATORS: Dict[str, str] = {
    "log_overdue_balance_per_client"   : "n_total_clients",
    "log_interest_per_client"          : "n_total_clients",
    "log_risk_cap_balance_per_client"  : "n_total_clients",
    "log_rt_overdue_risk"              : "risk_cap_balance",
    "log_rt_paid_outs"                 : "outs_cap_balance",
    "log_reqs_per_client"              : "n_total_clients",
    "log_plans_per_client"             : "n_total_clients",
    "log_historical_orders_per_client" : "n_total_clients",
    "log_orders_per_active_client"     : "n_clients_with_current_orders",
    "log_outs_per_order"               : "n_current_orders",
    "log_paid_per_order"               : "n_current_orders",
    "log_rt_plans_reqs"                : "n_total_clients",
}


def feature_denominators(
    features: Sequence[str],
    block_of: Dict[str, str],
    specs: Sequence[ShrinkSpec],
) -> Dict[str, str]:
    """
    Column that must be positive for each model feature to come from
    data. When that column is zero or null, build_features and
    apply_caps fill the feature anyway (the prior for shrunk rates, the
    ILR of the priors for mixes, the lower cap for intensities), and
    that value is not information about the cuadrilla.
    """
    by_feature = {
        s.out: s.den
        for s in specs
        if not s.block.endswith("_MIX")
        }
    by_feature.update(INTENSITY_DENOMINATORS)
    by_block: Dict[str, set] = {
        "outs_cap_balance_MIX": {den for _, den in RATIOS.values()},
    }
    for s in specs:
        if s.block.endswith("_MIX"):
            by_block.setdefault(s.block, set()).add(s.den)

    out = {}
    for f in features:
        dens = (
            {by_feature[f]}
            if f in by_feature
            else by_block.get(block_of[f], set())
        )
        out[f] = next(iter(dens))

    return out


def availability(
    features: Sequence[str],
    block_of: Dict[str, str],
    specs: Sequence[ShrinkSpec],
    hidden: Sequence[str] = (),
) -> Column:
    """
    Array with one boolean per feature, in the order of 'features':
    true when the feature comes from data (see feature_denominators).
    Features whose column is in 'hidden' are marked as missing.
    """
    dens = feature_denominators(features, block_of, specs)
    return F.array(*[
        F.lit(False)
        if dens[f] in hidden
        else F.coalesce(F.col(dens[f]).cast("double"), F.lit(0.0)) > 0
        for f in features
    ])


def fit_caps(
    df: DataFrame,
    cols: Sequence[str],
    lo: float = 0.01,
    hi: float = 0.99,
) -> Dict[str, Tuple[float, float]]:
    """
    Learns the [lo, hi] quantiles of each column on the training set.
    """
    qs = df.approxQuantile(list(cols), [lo, hi], 0.001)
    return {c: (q[0], q[1]) for c, q in zip(cols, qs)}


def apply_caps(
    df: DataFrame,
    caps: Dict[str, Tuple[float, float]],
) -> DataFrame:
    """
    Clips each capped column to its frozen [lo, hi] range.
    """
    return df.select(*[
        F.least(F.greatest(F.col(c), F.lit(caps[c][0])), F.lit(caps[c][1])).alias(c)
        if c in caps else F.col(c)
        for c in df.columns
    ])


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
    counts: Tuple = ("n_plans", "n_reqs"),
) -> DataFrame:
    """
    Divides each amount column by the weekly median of that amount per
    client. The deflated values replace the original columns, which are
    kept as {col}_raw.

    The counts are divided the same way, but into new {col}_adj columns:
    the original counts are denominators of the shrunk rates and define
    the eligibility, so they must not change.

    The medians use the rows aggregated from long-time clients
    (has_features = 1) with n_total_clients > 0. Rows aggregated from
    all clients (has_features = 0) are deflated with those medians but
    do not move them, so they do not change the features of the other
    cuadrillas. Before those rows existed, the condition on
    has_features selected the same rows.
    """
    med = (
        df
        .where((F.col("n_total_clients") > 0) & (F.col("has_features") == 1))
        .groupBy("week")
        .agg(
            *[
                F.expr(
                    f"percentile_approx({c} / n_total_clients, 0.5)"
                ).alias(f"_m_{c}")
                for c in (*cols, *counts)
            ]
        )
    )
    out = df.join(med, on="week", how="left")

    for c in cols:
        m = F.col(f"_m_{c}")
        out = (
            out
            .withColumn(f"{c}_raw", F.col(c))
            .withColumn(
                c,
                F.when(m > 0, F.col(c) / m).otherwise(F.col(c))
            )
        )

    for c in counts:
        m = F.col(f"_m_{c}")
        out = (
            out
            .withColumn(
                f"{c}_adj",
                F.when(m > 0, F.col(c) / m).otherwise(F.col(c))
            )
        )

    return out.drop(*[f"_m_{c}" for c in (*cols, *counts)])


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