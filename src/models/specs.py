"""
specs.py
--------
Conditional ratios of the model. Each ShrinkSpec is rebuilt from its
counts (num / den) and shrunk against its training prior. Specs whose
block ends in "_MIX" form a composition and enter the model as ILR
coordinates; the rest enter as they are.

Author : Ezau Faridh Torres Torres.
Date   : December 2026.
"""
from dataclasses import dataclass
from typing import Sequence
from data.constants import (
    SEGMS,
    DELAY_BUCKETS,
    SEGM_G,
    BH,
    VENTIL_GROUPS,
    PRODUCTS,
    RISK_LEVELS,
    COLORS,
    STATUS_RULES_LABELS,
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
