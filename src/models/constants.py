"""
constants.py
------------

Author : Ezau Faridh Torres Torres.
Date   : December 2026.
"""
from typing import List, Dict, Tuple

SEGMS         : List[int] = [1, 3]
DELAY_BUCKETS : List[str] = ["0", "1", "2", "3", "4_6", "7_9"]
SEGM_G        : List[str] = ["G1", "G2", "G3", "G4"]
BH            : List[int] = [1, 2, 3, 4]
VENTIL        : List[int] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
    12, 13, 14, 15, 16, 17, 18, 19, 20
]
VENTIL_GROUPS : Dict[str, List[int]] = {
    "01_05" : [v for v in VENTIL if 1  <= int(v) <= 5],
    "06_10" : [v for v in VENTIL if 6  <= int(v) <= 10],
    "11_15" : [v for v in VENTIL if 11 <= int(v) <= 15],
    "16_20" : [v for v in VENTIL if 16 <= int(v) <= 20],
}
PRODUCTS      : List[str] = [
    "CONECTIVIDAD",
    "HOGAR",
    "MOVILIDAD",
    "EFECTIVO",
    "OTROS",
]
PRODUCTS_EXTENDED : List[str] = PRODUCTS + ["TAZ"]
RISK_LEVELS       : List[int] = [1, 2, 3]
COLORS            : List[str] = ["GREEN", "YELLOW", "RED"]
STATUS_RULES      : List[Tuple] = [
    # fiidtipoplan, fienviadotbco
    ((1, 11), 1, "VIGENTE"),     # ACTIVO_VIGENTE.
    ((1, 11), 2, "CUMPLIDO"),    # CUMPLIDO.
    ((1, 11), 3, "INCUMPLIDO"),  # INCUMPLIDO.
    ((1, 11), 4, "INCUMPLIDO"),  # CANCELADO.
    ((6,   ), 3, "VIGENTE"),     # REESTRUCTURADO_VIGENTE.
    ((6,   ), 4, "INCUMPLIDO"),  # CANCELADO.
    ((6,   ), 5, "INCUMPLIDO"),  # INCUMPLIDO.
]
STATUS_RULES_LABELS  : List[str] = list(
    dict.fromkeys(r[2] for r in STATUS_RULES)
)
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
POSTERIOR_METRICS : List[Tuple] = [

    # General.
    ("Cuadrillas", "share", None),
    ("Clientes", "avg", "n_original_clients"),
    ("Clientes evaluados", "avg", "n_total_clients"),
    ("% Clientes evaluados", "ratio", ("n_total_clients", "n_original_clients")),

    ("Saldo atrasado por cliente @6sem", "ratio", ("overdue_balance", "n_total_clients")),
    ("Interes pagado por cliente @6sem", "ratio", ("interest_flow", "n_total_clients")),
    ("Saldo en riesgo por cliente @6sem", "ratio", ("risk_cap_balance", "n_total_clients")),
    ("Saldo cap por cliente @6sem", "ratio", ("outs_cap_balance", "n_total_clients")),
    ("Abono por cliente @6sem", "ratio", ("paid_amount", "n_total_clients")),
    ("Abono Sdo Cap por cliente @6sem", "ratio", ("paid_cap_balance", "n_total_clients")),

    ("Saldo atrasado / Saldo Capital", "ratio", ("overdue_balance", "outs_cap_balance")),
    ("Saldo en riesgo / Saldo Capital", "ratio", ("risk_cap_balance", "outs_cap_balance")),
    ("% Saldo atrasado en riesgo", "ratio", ("overdue_balance", "risk_cap_balance")),
    ("Pagado / Saldo Capital", "ratio", ("paid_amount", "outs_cap_balance")),
    ("Pagado / Pagado Capital", "ratio", ("paid_amount", "paid_cap_balance")),
    ("Capital Pagado / Saldo Capital", "ratio", ("paid_cap_balance", "outs_cap_balance")),

    ("Pedidos historicos por cliente", "ratio", ("n_historical_orders", "n_total_clients")),
    ("Pedidos finalizados por cliente", "ratio", ("n_finished_orders", "n_total_clients")),
    ("Pedidos historicos terminados", "ratio", ("n_finished_orders", "n_historical_orders")),
    ("% clientes con pedidos terminados", "ratio", ("n_clients_with_finished_orders", "n_total_clients")),
    ("Pedidos activos por cliente", "ratio", ("n_current_orders", "n_total_clients")),
    ("% clientes con pedidos activos", "ratio", ("n_clients_with_current_orders", "n_total_clients")),
    ("Solicitudes por cliente", "ratio", ("n_reqs", "n_total_clients")),
    ("% clientes con solicitudes", "ratio", ("n_clients_with_reqs", "n_total_clients")),
    ("Solicitudes / Pedidos finalizados", "ratio", ("n_reqs", "n_finished_orders")),
    ("Planes por cliente", "ratio", ("n_plans", "n_total_clients")),
    ("% clientes con plan", "ratio", ("n_clients_with_plan_info", "n_total_clients")),
    ("% solicitudes digitales", "ratio", ("n_digital_reqs", "n_reqs")),
    ("% Planes cumplidos", "ratio", ("n_CUMPLIDO_status_plan", "n_planes_resueltos")),

    ("Ticket por pedido", "ratio", ("outs_cap_balance", "n_current_orders")),
    ("Pagado por pedido", "ratio", ("paid_amount", "n_current_orders")),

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
ORIENTATION: Dict[str, float] = {
    "pct_RED_clients"              : -1.0,
    "pct_YELLOW_clients"           : +0.5,
    "pct_GREEN_clients"            : +1.0,

    "pct_CUMPLIDO_status_plan"     : +1.0,
    "pct_INCUMPLIDO_status_plan"   : -1.0,

    "pct_amount_paid_outs_cap"     : +1.0,

    "pct_bucket_0_overdue_balance" : +1.0,
    "pct_bucket_0_clients"         : +1.0,
}