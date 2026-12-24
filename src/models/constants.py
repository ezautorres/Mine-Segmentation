"""
constants.py
------------
Model settings.

Author : Ezau Faridh Torres Torres.
Date   : December 2026.
"""
from typing import List, Dict, Tuple
from data.constants import (
    SEGMS,
    DELAY_BUCKETS,
    SEGM_G,
    BH,
    VENTIL_GROUPS,
    PRODUCTS,
    PRODUCTS_EXTENDED,
    RISK_LEVELS,
    COLORS,
    STATUS_RULES_LABELS,
)

# Fit and score.
SEED          : int   = 261125  # Seed of the final k-means.
SHRINK_M      : float = 20.0    # Pseudo-counts of the shrunk rates.
MIN_CLIENTS   : int   = 20      # Long-time clients needed to be eligible.
CONFIRM_WEEKS : int   = 3       # Weeks in a new segment before moving.

# Compositions.
OUTS_CAP_BALANCE_MIX : List[str] = [
    f"pct_outs_cap_balance_{p}"
    for p in PRODUCTS_EXTENDED
]
RATIOS : Dict[str, Tuple[str, str]] = {
    **{
        f"pct_outs_cap_balance_{p}": (
            f"outs_cap_balance_{p}",
            "outs_cap_balance"
        )
        for p in PRODUCTS_EXTENDED
    },
}

# Segment labels.
LABELS   : List[str] = ["Carbon", "Bronce", "Plata", "Oro", "Diamante"]
NO_LABEL : str       = "NO_ELIGIBLE"

# Carbon = 1, Bronce = 2, Plata = 3, Oro = 4, Diamante = 5.
LABEL_CODES : Dict[str, int] = {
    lab: code for code, lab in enumerate(LABELS, start=1)
}

# Origin of each weekly label (column segment_origin, scoring.score).
ORIGIN_MODEL       : str = "MODELO"          # Eligible: k-means of the model.
ORIGIN_PARTIAL     : str = "INFO_PARCIAL"    # Long-time clients, no requests or no plans.
ORIGIN_FEW_CLIENTS : str = "POCOS_CLIENTES"  # Requests and plans, < MIN_CLIENTS long-time clients.
ORIGIN_NO_TENURE   : str = "SIN_ANTIGUEDAD"  # No long-time client: all its clients.
ORIGIN_NO_DATA     : str = "SIN_INFO"        # No feature with data: stays NO_LABEL.
ORIGINS : List[str] = [
    ORIGIN_MODEL,
    ORIGIN_PARTIAL,
    ORIGIN_FEW_CLIENTS,
    ORIGIN_NO_TENURE,
    ORIGIN_NO_DATA,
]

# Label score: (metric, numerator, denominator, weight).
ORIENTATION : List[Tuple[str, str, str, float]] = [

    ("overdue_balance_per_client"     , "overdue_balance"          , "n_total_clients"      , -1.0),
    ("interest_per_client"            , "interest_flow"            , "n_total_clients"      , +1.0),
    ("risk_cap_balance_per_client"    , "risk_cap_balance"         , "n_total_clients"      , -1.0),
    ("paid_amount_per_cleint"         , "paid_amount"              , "n_total_clients"      , +1.0),
    ("overdue_over_outs_cap_balance"  , "overdue_balance"          , "outs_cap_balance"     , -1.0),
    ("risk_cap_over_outs_cap_balance" , "risk_cap_balance"         , "outs_cap_balance"     , -1.0),
    ("paid_over_outs_cap_balance"     , "paid_amount"              , "outs_cap_balance"     , +1.0),
    ("ticket_per_order"               , "outs_cap_balance"         , "n_current_orders"     , +1.0),
    ("paid_per_order"                 , "paid_amount"              , "n_current_orders"     , +1.0),
    ("plans_per_client"               , "n_plans"                  , "n_total_clients"      , -1.0),
    ("pct_clients_with_plan"          , "n_clients_with_plan_info" , "n_total_clients"      , -1.0),
    ("pct_VIGENTE_plan"               , "n_VIGENTE_status_plan"    , "n_plans"              , -1.0),
    ("pct_CUMPLIDO_plan"              , "n_CUMPLIDO_status_plan"   , "n_plans"              , +1.0),
    ("pct_INCUMPLIDO_plan"            , "n_INCUMPLIDO_status_plan" , "n_plans"              , -1.0),
    ("pct_SEGM_1_clients"             , "n_segm_1_clients"         , "n_total_clients"      , -1.0),
    ("pct_SEGM_3_clients"             , "n_segm_3_clients"         , "n_total_clients"      , +1.0),
    ("pct_RED_clients"                , "n_RED_clients"            , "n_clients_with_color" , -1.0),
    ("pct_YELLOW_clients"             , "n_YELLOW_clients"         , "n_clients_with_color" , -0.5),
    ("pct_GREEN_clients"              , "n_GREEN_clients"          , "n_clients_with_color" , +1.0),
    ("pct_G1_clients"                 , "n_G1_clients"             , "n_clients_with_g"     , +1.0),
    ("pct_G2_clients"                 , "n_G2_clients"             , "n_clients_with_g"     , -1.0),
    ("pct_G3_clients"                 , "n_G3_clients"             , "n_clients_with_g"     , -1.0),
    ("pct_G4_clients"                 , "n_G4_clients"             , "n_clients_with_g"     , -1.0),
    ("pct_bucket_0_clients"           , "n_bucket_0_clients"       , "n_total_clients"      , +1.0),
    ("pct_bucket_1_clients"           , "n_bucket_1_clients"       , "n_total_clients"      , -1.0),
    ("pct_bucket_2_clients"           , "n_bucket_2_clients"       , "n_total_clients"      , -1.0),
    ("pct_bucket_3_clients"           , "n_bucket_3_clients"       , "n_total_clients"      , -1.0),
    ("pct_bucket_4_6_clients"         , "n_bucket_4_6_clients"     , "n_total_clients"      , -1.0),
    ("pct_bucket_7_9_clients"         , "n_bucket_7_9_clients"     , "n_total_clients"      , -1.0),
]

# Segment profile.
POSTERIOR_METRICS : List[Tuple] = [

    ("Cuadrillas", "share", None),
    ("Clientes", "avg", "n_original_clients"),
    ("Clientes evaluados", "avg", "n_total_clients"),
    (
        "% Clientes evaluados",
        "ratio",
        ("n_total_clients", "n_original_clients")
    ),

    (
        "Saldo atrasado por cliente @6sem",
        "ratio",
        ("overdue_balance", "n_total_clients")
    ),
    (
        "Interes pagado por cliente @6sem",
        "ratio",
        ("interest_flow", "n_total_clients")
    ),
    (
        "Saldo en riesgo por cliente @6sem",
        "ratio",
        ("risk_cap_balance", "n_total_clients")
    ),
    (
        "Saldo cap por cliente @6sem",
        "ratio",
        ("outs_cap_balance", "n_total_clients")
    ),
    (
        "Abono por cliente @6sem",
        "ratio",
        ("paid_amount", "n_total_clients")
        ),
    (
        "Abono Saldo Capital por cliente @6sem",
        "ratio",
        ("paid_cap_balance", "n_total_clients")
    ),

    (
        "Saldo atrasado / Saldo Capital",
        "ratio",
        ("overdue_balance", "outs_cap_balance")
    ),
    (
        "Saldo en riesgo / Saldo Capital",
        "ratio",
        ("risk_cap_balance", "outs_cap_balance")
    ),
    (
        "Saldo atrasado / Saldo en riesgo",
        "ratio",
        ("overdue_balance", "risk_cap_balance")
    ),
    (
        "Pagado / Saldo Capital",
        "ratio",
        ("paid_amount", "outs_cap_balance")
    ),
    (
        "Pagado / Pagado Capital",
        "ratio",
        ("paid_amount", "paid_cap_balance")
    ),
    (
        "Capital Pagado / Saldo Capital",
        "ratio",
        ("paid_cap_balance", "outs_cap_balance")
    ),

    (
        "Pedidos historicos por cliente",
        "ratio",
        ("n_historical_orders", "n_total_clients")
    ),
    (
        "Pedidos finalizados por cliente",
        "ratio",
        ("n_finished_orders", "n_total_clients")
    ),
    (
        "Pedidos historicos terminados",
        "ratio",
        ("n_finished_orders", "n_historical_orders")
    ),
    (
        "% clientes con pedidos terminados",
        "ratio",
        ("n_clients_with_finished_orders", "n_total_clients")),
    (
        "Pedidos activos por cliente",
        "ratio",
        ("n_current_orders", "n_total_clients")),
    (
        "% clientes con pedidos activos",
        "ratio",
        ("n_clients_with_current_orders", "n_total_clients")),
    (
        "Solicitudes por cliente",
        "ratio",
        ("n_reqs", "n_total_clients")
    ),
    (
        "% clientes con solicitudes",
        "ratio",
        ("n_clients_with_reqs", "n_total_clients")
    ),
    (
        "Solicitudes / Pedidos finalizados",
        "ratio",
        ("n_reqs", "n_finished_orders")
    ),
    (
        "Planes por cliente",
        "ratio",
        ("n_plans", "n_total_clients")
    ),
    (
        "% clientes con plan",
        "ratio",
        ("n_clients_with_plan_info", "n_total_clients")
    ),
    (
        "% solicitudes digitales",
        "ratio",
        ("n_digital_reqs", "n_reqs")
    ),
    (
        "Ticket por pedido",
        "ratio",
        ("outs_cap_balance", "n_current_orders")
    ),
    (
        "Pagado por pedido",
        "ratio",
        ("paid_amount", "n_current_orders")
    ),

] + [
    (
        f"% Clientes segmento {s}",
        "ratio",
        (f"n_segm_{s}_clients", "n_total_clients"),
    )
    for s in SEGMS
] + [
    # Clientes colores.
    (
        f"% Clientes {c}",
        "ratio",
        (f"n_{c}_clients", "n_clients_with_color"),
    )
    for c in COLORS
] + [
    # Niveles de riesgo.
    (
        f"% Clientes riesgo {r}",
        "ratio",
        (f"n_risk_{r}_clients", "n_clients_with_risk"),
    )
    for r in RISK_LEVELS
] + [
    (
        f"% Plan {s}",
        "ratio",
        (f"n_{s}_status_plan", "n_plans"),
    )
    for s in STATUS_RULES_LABELS
] + [
    (
        f"% Clientes {g}",
        "ratio",
        (f"n_{g}_clients", "n_clients_with_g"),
    )
    for g in SEGM_G
] + [
    (
        f"% Clientes BHS {m}",
        "ratio",
        (f"n_BH_{m}_clients", "n_clients_with_bh_mark"),
    )
    for m in BH
] + [
    (
        f"% Saldo Capital en {p}",
        "ratio",
        (f"outs_cap_balance_{p}", "outs_cap_balance"),
    )
    for p in PRODUCTS_EXTENDED
] + [
    (
        f"% Solicitud tipo {p}",
        "ratio",
        (f"n_{p}_reqs", "n_reqs"),
    )
    for p in PRODUCTS
] + [
    (
        f"% Clientes bucket {b}",
        "ratio",
        (f"n_bucket_{b}_clients", "n_total_clients"),
    )
    for b in DELAY_BUCKETS
] + [
    (
        f"% clientes ventil {v}",
        "ratio",
        (f"n_{v}_ventil_clients", "n_clients_with_ventil"),
    )
    for v in VENTIL_GROUPS
]