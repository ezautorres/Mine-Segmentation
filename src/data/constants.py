"""
constants.py
------------

Author : Ezau Faridh Torres Torres.
Date   : December 2026.
"""
from typing import List, Dict, Tuple

# Mark of this model in the published table (adicional_1_int). The rows
# of the previous process have it null. A new value starts the label
# history from scratch.
LABELS_VERSION : int = 1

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

STATUS_RULES : List[Tuple] = [

    # fiidtipoplan, fienviadotbco
    ((1, 11), 1, "VIGENTE"),     # ACTIVO_VIGENTE.
    ((1, 11), 2, "CUMPLIDO"),    # CUMPLIDO.
    ((1, 11), 3, "INCUMPLIDO"),  # INCUMPLIDO.
    ((1, 11), 4, "INCUMPLIDO"),  # CANCELADO.
    ((6,   ), 3, "VIGENTE"),     # REESTRUCTURADO_VIGENTE.
    ((6,   ), 4, "INCUMPLIDO"),  # CANCELADO.
    ((6,   ), 5, "INCUMPLIDO"),  # INCUMPLIDO.
]
STATUS_RULES_LABELS : List[int] = list(
    dict.fromkeys(r[2] for r in STATUS_RULES)
)

SUM_COLS : List[str] = (
    [
        #! CTEU.
        "overdue_balance",

        #! BHSCORE.
        "n_historical_orders",
        "n_finished_orders",

        #! INTEREST.
        "interest_flow",

        #! RISK.
        "risk_cap_balance",

        #! ACTIVE ORDERS.
        "outs_cap_balance",
        "paid_amount",
        "paid_cap_balance",
        "n_current_orders",

        #! ORIGIN.
        "n_reqs",
        "n_digital_reqs",

        #! PLANS.
        "n_plans",
    ]
    + [f"outs_cap_balance_{p}" for p in PRODUCTS_EXTENDED]
    + [f"n_{p}_reqs" for p in PRODUCTS]
    + [f"n_{s}_status_plan" for s in STATUS_RULES_LABELS]
)