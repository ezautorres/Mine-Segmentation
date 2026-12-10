"""
collection.py
-------------

Author : Ezau Faridh Torres Torres.
Date   : December 2026.
"""
from pyspark.sql import SparkSession, DataFrame, functions as F
from pyspark.sql.window import Window
from .dataset_utils import (
    get_weeks_around,
    status_plan_col,
    add_week,
)
from .constants import (
    SEGMS,
    PRODUCTS,
    PRODUCTS_EXTENDED,
    STATUS_RULES_LABELS,
)

def _rf_cteu(spark: SparkSession, start_week: int, end_week: int) -> DataFrame:
    start_week_ = get_weeks_around(spark, start_week, 1)[-1]

    df = (
        spark.table("rd_baz_bdclientes.rd_clasificacteu")
        .where(
            F.col("fisemana").between(start_week_, end_week) &
            F.col("fitipodepto").isin(1, 3)
        )
        .select(
            F.concat_ws(
                "-",
                *[
                    F.coalesce(F.col(c).cast("string"), F.lit("NA"))
                    for c in ["fipais", "ficanal", "fisucursal", "fifolio"]
                ]
            ).alias("client_id"),
            F.col("fisemana").alias("week"),
            F.col("fitipodepto").alias("segm"),
            F.col("fisematrasomax").alias("week_delay"),
            F.col("fnsaldoatrasadocte").alias("delay_debt"),
            F.col("fnmoratorioscte"),

            F.col("ficuadrantegeo"),
            F.col("fizonageo"),

            F.col("fdfechasurtimiento"),
            F.col("fdfechaultimaact"),
        )
        .withColumn(
            "_rn",
            F.row_number().over(
                Window.partitionBy("client_id", "week").orderBy(
                    F.col("fdfechasurtimiento").desc(),
                    F.col("fdfechaultimaact").desc(),
                    F.col("week_delay").desc(),
                )
            ),
        )
        .where(F.col("_rn") == 1)
        .drop("_rn", "fdfechasurtimiento", "fdfechaultimaact")
    )

    weeks = (
        df
        .select("week").distinct()
        .withColumn(
            "expected_past_week",
            F.lag("week").over(Window.orderBy("week"))
        )
    )

    w = Window.partitionBy("client_id").orderBy("week")
    is_consecutive = F.col("past_week") == F.col("expected_past_week")

    return (
        df
        .join(F.broadcast(weeks), on=["week"], how="left")
        .withColumn("past_week", F.lag("week").over(w))
        .withColumn("_is_consecutive", is_consecutive)
        .withColumn(
            "past_week_delay",
            F.when(
                F.col("_is_consecutive"),
                F.lag("week_delay").over(w)
            )
        )

        # Roll Forward.
        .withColumn(
            "rf_eligible",
            F.when(
                F.col("past_week_delay").isNotNull() &
                (F.col("week_delay") >= 0),
                F.lit(1)
            ).otherwise(F.lit(0))
        )
        .withColumn(
            "roll_forward",
            F.when(
                (F.col("rf_eligible") == 1) &
                (F.col("past_week_delay") < F.col("week_delay")),
                F.lit(1)
            ).otherwise(F.lit(0))
        )

        .withColumn(
            "required_payment",
            F.when(
                F.col("_is_consecutive"),
                F.lag(F.col("delay_debt") + F.col("fnmoratorioscte"), 1).over(w)
            )
        )
        .drop("_is_consecutive")

        .where(F.col("week") >= start_week)
        .withColumn(
            "bucket",
            F.when(
                F.col("week_delay") <= F.lit(0),
                F.lit("0")
            ).when(
                F.col("week_delay") == F.lit(1),
                F.lit("1")
            ).when(
                F.col("week_delay") == F.lit(2),
                F.lit("2")
            ).when(
                F.col("week_delay") == F.lit(3),
                F.lit("3")
            ).when(
                F.col("week_delay").between(4, 6),
                F.lit("4_6")
            ).when(
                F.col("week_delay").between(7, 9),
                F.lit("7_9")
            )
        )
    )


def _rf_recup(spark: SparkSession, start_week: int, end_week: int) -> DataFrame:
    return (
        spark.table("rd_baz_bdclientes.rd_recuperacion_cuotas_cobranza")
        .where(F.col("fisemana").between(start_week, end_week))
        .select(

            # ID Client.
            F.concat_ws(
                "-",
                F.col("fipaiscu").cast("string"),
                F.col("ficanalcu").cast("string"),
                F.col("fisucursalcu").cast("string"),
                F.col("fifoliocu").cast("string"),
            ).alias("client_id"),

            F.col("fisemana").alias("week"),
            F.col("fdcreccapital"),
            F.col("fdcrecmoratorio"),
        )
        .groupBy("client_id", "week")
        .agg(
            F.sum(
                F.col("fdcreccapital") + F.col("fdcrecmoratorio")
            ).alias("collection"),
        )
    )


def rf(spark: SparkSession, start_week: int, end_week: int) -> DataFrame:

    cuadrilla = get_cuadrilla_info(spark)
    rf_cteu = _rf_cteu(spark, start_week, end_week)
    rf_recup = _rf_recup(spark, start_week, end_week)

    return (
        rf_cteu
        .join(rf_recup, on=["client_id", "week"], how="left")
        .join(
            F.broadcast(cuadrilla),
            on=["ficuadrantegeo", "fizonageo"],
            how="left",
        )
        .groupBy("bucket", "cuadrilla_id", "week")
        .agg(
            F.countDistinct("client_id").alias("n_clients"),
            F.countDistinct(
                F.when(
                    F.col("collection") > F.lit(200),
                    F.col("client_id")
                )
            ).alias("n_clients_with_payment"),
            F.countDistinct(
                F.when(
                    F.col("segm") == 1,
                    F.col("client_id")
                )
            ).alias("n_clients_rel"),
            F.countDistinct(
                F.when(
                    F.col("segm") == 3,
                    F.col("client_id")
                )
            ).alias("n_clients_vig"),
            F.sum("roll_forward").alias("n_roll_forward"),
            F.sum("rf_eligible").alias("n_rf_eligible"),
            F.sum("collection").alias("collection"),
            F.sum("required_payment").alias("required_payment"),
            F.sum("delay_debt").alias("delay_debt"),
            F.sum("week_delay").alias("week_delay"),
        )
    )


def get_week_info(
    spark: SparkSession,
    pivot_week: int,
    n_depth_weeks: int,
    cuadrilla_catalog: DataFrame,
    orders_catalog: DataFrame,
    min_weeks: int,
) -> DataFrame:
    """
    """
    start_week = get_weeks_around(spark, pivot_week, n_depth_weeks)[-1]
    pivot = get_pivot_info(spark, pivot_week)
    admissible = _get_admissible_clients(spark, pivot_week, min_weeks)
    behavior = get_behavior_info(spark, pivot_week)
    interest = get_interest_info(spark, start_week, pivot_week)
    risk = get_risk_info(spark, start_week, pivot_week)
    order_status = get_order_history(spark, start_week, pivot_week, orders_catalog)
    reqs = get_originacion_info(spark, start_week, pivot_week)
    plans = get_plan_info(spark, start_week, pivot_week)

    return (
        pivot
        .join(
            F.broadcast(cuadrilla_catalog),
            on=["ficuadrantegeo", "fizonageo"],
            how="left",
        )
        .join(admissible, on=["client_id"], how="left")
        .join(behavior, on=["client_id"], how="left")
        .join(interest, on=["client_id"], how="left")
        .join(risk, on=["client_id"], how="left")
        .join(order_status, on=["client_id"], how="left")
        .join(reqs, on=["client_id"], how="left")
        .join(plans, on=["client_id"], how="left")
        .where(
            F.col("cuadrilla_id").isNotNull()
            & F.col("segm").isNotNull()
            & F.col("delay_bucket").isNotNull()
        )
        .drop("ficuadrantegeo", "fizonageo")
    )


def get_pivot_info(spark: SparkSession, week: int) -> DataFrame:
    """
    """
    return (
        spark.table("rd_baz_bdclientes.rd_clasificacteu")
        .where(
            (F.col("fisemana") == week)
            & (F.col("fitipodepto").isin(SEGMS))
        )
        .select(

            # Client ID.
            F.concat_ws(
                "-",
                F.col("fipais").cast("string"),
                F.col("ficanal").cast("string"),
                F.col("fisucursal").cast("string"),
                F.col("fifolio").cast("string"),
            ).alias("client_id"),

            F.col("fisemana").alias("week"),
            F.col("fitipodepto").alias("segm"),
            F.col("fnsaldoatrasadocte").alias("overdue_balance"),
            F.col("fisematrasomax").alias("week_delay"),
            F.col("ficuadrantegeo"),
            F.col("fizonageo"),

            # Extra columns.
            F.col("fdfechasurtimiento"),
            F.col("fdfechaultimaact"),
        )
        .withColumn(
            "_rn",
            F.row_number().over(
                Window
                .partitionBy(["client_id"])
                .orderBy(
                    F.col("fdfechasurtimiento").desc(),
                    F.col("fdfechaultimaact").desc(),
                )
            )
        )
        .where(F.col("_rn") == 1)
        .withColumn(
            "delay_bucket",
            F.when(
                F.col("week_delay") <= F.lit(0),
                F.lit("0")
            ).when(
                F.col("week_delay") == F.lit(1),
                F.lit("1")
            ).when(
                F.col("week_delay") == F.lit(2),
                F.lit("2")
            ).when(
                F.col("week_delay") == F.lit(3),
                F.lit("3")
            ).when(
                F.col("week_delay").between(4, 6),
                F.lit("4_6")
            ).when(
                F.col("week_delay").between(7, 9),
                F.lit("7_9")
            )
        )
        .drop("_rn", "fdfechasurtimiento", "fdfechaultimaact", "week_delay")
    )


def get_cuadrilla_info(spark: SparkSession) -> DataFrame:
    """
    """
    return (
        spark.table("rd_baz_bdclientes.rd_tazgcuadrilla")
        .where(F.col("fitipodepto") == F.lit(1))
        .select(
            F.col("fizonageografica").alias("fizonageo"),
            F.col("ficuadrante").alias("ficuadrantegeo"),
            F.col("fiidcuadrilla").alias("cuadrilla_id"),
        )
    )


def get_behavior_info(spark: SparkSession, pivot_week: int) -> DataFrame:
    """
    """
    cuad = (
        spark.table("ma_bdbaz.ma_cyc_predictivo_segm_cobza_cmax")
        .where(F.col("num_periodo_sem_ref") == pivot_week)
        .select(

            # Client ID.
            F.concat_ws(
                "-",
                F.col("pais").cast("string"),
                F.col("canal").cast("string"),
                F.col("sucursal").cast("string"),
                F.col("folio").cast("string"),
            ).alias("client_id"),

            F.col("id_master"),
            F.trim(F.col("segm_g")).alias("segm_g"),
        )

    )
    bh = (
        spark.table("ec_baz_bdclientes.ec_cre_comportamental_bhs_score")
        .where(F.col("num_periodo_sem") == pivot_week)
        .select(
            F.col("id_master"),
            F.trim("bhs_etiqueta").alias("bhs_etiqueta"),
            F.col("num_pedidos").alias("n_historical_orders"),
            F.col("num_pedidos_liquidados").alias("n_finished_orders"),
        )
        .withColumn(
            "bh_mark",
            F.when(
                F.col("bhs_etiqueta") == "1.Premium",
                F.lit(1)
            ).when(
                F.col("bhs_etiqueta") == "2.Buenos",
                F.lit(2)
            ).when(
                F.col("bhs_etiqueta") == "3.Regulares",
                F.lit(3)
            ).when(
                F.col("bhs_etiqueta") == "4.Deficientes",
                F.lit(4)
            )
        )
        .drop("bhs_etiqueta")
    )
    base = cuad.join(bh, on=["id_master"], how="left")

    orders = (
        base
        .groupBy("client_id")
        .agg(
            F.sum("n_historical_orders").alias("n_historical_orders"),
            F.sum("n_finished_orders").alias("n_finished_orders"),
        )
    )

    segm = (
        base
        .where(F.col("segm_g").isNotNull())
        .groupBy("client_id", "segm_g")
        .agg(F.count("*").alias("cnt"))
        .withColumn(
            "rn",
            F.row_number().over(
                Window
                .partitionBy("client_id")
                .orderBy(F.col("cnt").desc(), F.col("segm_g").desc())
            ),
        )
        .where(F.col("rn") == 1)
        .drop("rn", "cnt")
    )

    mark = (
        base
        .where(F.col("bh_mark").isNotNull())
        .groupBy("client_id", "bh_mark")
        .agg(F.count("*").alias("cnt"))
        .withColumn(
            "rn",
            F.row_number().over(
                Window
                .partitionBy("client_id")
                .orderBy(F.col("cnt").desc(), F.col("bh_mark").desc())
            ),
        )
        .where(F.col("rn") == 1)
        .drop("rn", "cnt")
    )

    return (
        orders
        .join(segm, on=["client_id"], how="left")
        .join(mark, on=["client_id"], how="left")
    )


def get_interest_info(
    spark: SparkSession,
    start_week: int,
    end_week: int,
) -> DataFrame:
    """
    """
    table = "ec_baz_bdclientes.ec_cre_comportamental_layout_cerebro_full"
    return (
        spark.table(table)
        .where(
            (F.col("num_periodo_sem").between(start_week, end_week))
            & (F.col("intereses_pagados_acum_master").isNotNull())
        )
        .select(
            F.col("id_cte_unico").alias("client_id"),
            F.col("num_periodo_sem").alias("week"),
            F.col("intereses_pagados_acum_master").alias("v"),
        )
        .groupBy("client_id", "week")
        .agg(F.max("v").alias("v"))
        .groupBy("client_id")
        .agg(
            F.max(F.struct("week", "v")).alias("_last"),
            F.min(F.struct("week", "v")).alias("_first"),
            F.count("v").alias("n_week_obs"),
        )
        .where(F.col("n_week_obs") == F.lit(end_week - start_week + 1))
        .select(
            F.col("client_id"),
            (F.col("_last")["v"] - F.col("_first")["v"]).alias("interest_flow"),
        )
    )


def get_risk_info(
    spark: SparkSession,
    start_week: int,
    end_week: int,
) -> DataFrame:
    """
    """
    return (
        spark.table("ma_bdbaz.ma_cyc_comportamiento_saldo_en_riesgo")
        .where(F.col("num_periodo_sem").between(start_week, end_week))
        .select(
            F.concat_ws(
                "-",
                F.col("pais").cast("string"),
                F.col("canal").cast("string"),
                F.col("sucursal").cast("string"),
                F.col("folio").cast("string")
            ).alias("client_id"),
            F.col("saldocap_riesgo").alias("risk_cap_balance"),
            F.col("veintil_comportamental").cast("int").alias("ventil"),
            F.col("num_periodo_sem").alias("week"),
            F.col("fdfechacreacion"),
        )
        .withColumn(
            "_rn",
            F.row_number().over(
                Window
                .partitionBy("client_id", "week")
                .orderBy(F.col("fdfechacreacion").desc())
            )
        )
        .where(F.col("_rn") == 1)
        .drop("_rn", "fdfechacreacion")
        .groupBy("client_id")
        .agg(
            F.sum("risk_cap_balance").alias("risk_cap_balance"),
            F.max(
                F.when(F.col("week") == end_week, F.col("ventil"))
            ).alias("ventil"),
        )
    )


def get_orders_catalog(spark: SparkSession) -> DataFrame:
    """
    """
    orders = (
        spark.table("cd_baz_bdclientes.cd_cre_detalle_pedido")
        .where(
            (F.col("id_pedido_pais") == 1)
            & (F.col("ind_seguro") == 0)
            & (F.col("fec_surtimiento") >= 20260101)
        )
        .select(

            # Order ID.
            F.concat_ws(
                "-",
                F.col("id_pedido_pais").cast("string"),
                F.col("id_pedido_canal").cast("string"),
                F.col("id_pedido_sucursal").cast("string"),
                F.col("id_pedido_num").cast("string")
            ).alias("order_id"),

            F.col("id_cliente").alias("client_id"),
            F.col("cod_fitir").alias("fitir_code"),
        )
        .dropDuplicates(["order_id"])
    )

    product_type = (
        spark.table("ws_cyc_analitica.tt_1200456_fitires_niveles_20261023")
        .where(F.col("fisemanaproceso") == "202542")
        .select(
            F.trim(F.col("fcnivel_3")).alias("fcnivel_3"),
            F.trim(F.col("fcnivel_4")).alias("fcnivel_4"),
            F.trim(F.col("fccredimax_fitir")).cast("int").alias("fitir_code"),
        )
        .withColumn(
            "product_type",
            F.when(
                F.col("fcnivel_3") == "Préstamos Efectivo",
                F.lit("EFECTIVO")
            ).when(
                F.col("fcnivel_3") == "Préstamos Tarjeta Azteca",
                F.lit("TAZ")
            ).when(
                F.col("fcnivel_4") == "Conectividad",
                F.lit("CONECTIVIDAD")
            ).when(
                F.col("fcnivel_4") == "Hogar",
                F.lit("HOGAR")
            ).when(
                F.col("fcnivel_4") == "Movilidad",
                F.lit("MOVILIDAD")
            ).otherwise(F.lit("OTROS"))
        )
        .drop("fcnivel_3", "fcnivel_4")
    )

    return (
        orders
        .join(
            F.broadcast(product_type),
            on=["fitir_code"],
            how="left",
        )
        .drop("fitir_code")
    )


def get_order_history(
    spark: SparkSession,
    start_week: int,
    end_week: int,
    orders_catalog: DataFrame,
) -> DataFrame:
    """
    """
    order_history = (
        spark.table("cd_baz_bdclientes.cd_cre_historica")
        .where(F.col("num_periodo_sem").between(start_week, end_week))
        .select(

            # Pedido ID.
            F.concat_ws(
                "-",
                F.col("id_pedido_pais").cast("string"),
                F.col("id_pedido_canal").cast("string"),
                F.col("id_pedido_sucursal").cast("string"),
                F.col("id_pedido_num").cast("string"),
            ).alias("order_id"),

            F.col("num_periodo_sem").alias("week"),
            F.col("sld_capital_pendiente").alias("outs_cap_balance"),
            F.col("mto_total_abono").alias("paid_amount"),
            F.col("sld_capital_pagado").alias("paid_cap_balance"),
            F.col("fec_abono_sem"),
        )
        .withColumn(
            "rn_",
            F.row_number().over(
                Window
                .partitionBy(["order_id", "week"])
                .orderBy(F.col("fec_abono_sem").desc())
            )
        )
        .where(F.col("rn_") == 1)
        .drop("rn_", "fec_abono_sem")
    )

    return (
        order_history
        .join(orders_catalog, on=["order_id"], how="inner")
        .groupBy("client_id")
        .agg(
            *[
                F.sum(
                    F.when(
                        F.col("product_type") == c,
                        F.col("outs_cap_balance")
                    ).otherwise(F.lit(0.0))
                ).alias(f"outs_cap_balance_{c}")
                for c in PRODUCTS_EXTENDED
            ],
            F.sum("outs_cap_balance").alias("outs_cap_balance"),
            F.sum("paid_amount").alias("paid_amount"),
            F.sum("paid_cap_balance").alias("paid_cap_balance"),
            F.count_distinct(F.col("order_id")).alias("n_current_orders"),
        )
    )


def get_originacion_info(
    spark: SparkSession,
    start_week: int,
    end_week: int,
) -> DataFrame:
    """
    """
    return (
        spark.table("cd_baz_bdclientes.cd_cre_originacion_unica")
        .where(F.col("semana").between(start_week, end_week))
        .select(
            F.concat_ws(
                "-",
                F.col("fiidpaiscu").cast("string"),
                F.col("fiidcanalcu").cast("string"),
                F.col("fiidsucursalcu").cast("string"),
                F.col("fiidfoliocu").cast("string"),
            ).alias("client_id"),

            F.col("folio"),
            F.col("semana").alias("week"),
            F.trim(F.col("fccolor_cliente")).alias("client_color"),
            F.col("fiidnivelriesgo_cliente").alias("client_risk"),
            F.col("fiidplataforma").alias("platform_id"),
            F.col("fiidproducto").alias("product_id"),

            F.col("fechauni"),
        )
        .where(
            F.col("client_id").isNotNull()
            & F.col("client_color").isNotNull()
            & F.col("client_risk").isNotNull()
            & F.col("platform_id").isNotNull()
            & F.col("product_id").isNotNull()
        )
        .withColumn(
            "is_digital",
            F.when(
                F.col("platform_id").isin([
                    6, 9, 13, 18, 24, 25, 26,
                    31, 32, 33, 37, 39, 41
                ]),
                F.lit(1)
            ).otherwise(F.lit(0))
        )
        .withColumn(
            "client_color",
            F.when(
                F.col("client_color") == "VERDE",
                F.lit("GREEN")
            ).when(
                F.col("client_color") == "AMARILLO",
                F.lit("YELLOW")
            ).when(
                F.col("client_color") == "ROJO",
                F.lit("RED")
            )
        )
        .withColumn(
            "product_type",
            F.when(
                F.col("product_id") == 24,
                F.lit("EFECTIVO")
            ).when(
                F.col("product_id") == 23,
                F.lit("CONECTIVIDAD")
            ).when(
                F.col("product_id").isin(22, 34),
                F.lit("MOVILIDAD")
            ).when(
                F.col("product_id") == 21,
                F.lit("HOGAR")
            ).otherwise(F.lit("OTROS")), #! Empeño Inmuebles, Mi Negocio Azteca, Presta prenda.
        )
        .groupBy("client_id")
        .agg(

            # Generals.
            F.max(
                F.struct("fechauni", "folio", "client_color")
            ).getField("client_color").alias("client_color"),
            F.max(
                F.struct("fechauni", "folio", "client_risk")
            ).getField("client_risk").alias("client_risk"),

            # Requests.
            F.count("*").alias("n_reqs"),

            # Digital.
            F.sum("is_digital").alias("n_digital_reqs"),

            # Products.
            *[
                F.sum(
                    F.when(
                        F.col("product_type") == c,
                        F.lit(1)
                    ).otherwise(F.lit(0))
                ).alias(f"n_{c}_reqs")
                for c in PRODUCTS
            ],
        )
    )


def get_plan_info(
    spark: SparkSession,
    start_week: int,
    end_week: int,
) -> DataFrame:
    """
    """
    plans = (
        spark.table("rd_baz_bdclientes.rd_taregconvcu")
        .where(F.col("fiidtipoplan").isNotNull())
        .select(
            F.concat_ws(
                "-",
                F.col("fipais").cast("string"),
                F.col("ficanal").cast("string"),
                F.col("fisucursal").cast("string"),
                F.col("fifolio").cast("string"),
            ).alias("client_id"),
            F.from_unixtime(
                (F.col("fdfecha") / 1000).cast("bigint"),
                "yyyyMMdd"
            ).cast("int").alias("plan"),
            F.col("ficonsecut"),
            F.col("ficonfolio"),
            F.col("fiidtipoplan"),
            F.col("fienviadotbco"),
        )
    )

    return (
        add_week(spark, plans, "plan")
        .where(F.col("plan_week").between(start_week, end_week))
        .withColumn(
            "_rn",
            F.row_number().over(
                Window
                .partitionBy("client_id", "ficonfolio")
                .orderBy(F.col("ficonsecut").desc())
            )
        )
        .where(F.col("_rn") == 1)
        .drop("_rn")
        .withColumn("status_plan", status_plan_col())
        .groupBy("client_id")
        .agg(
            F.count("*").alias("n_plans"),
            *[
                F.sum(
                    (F.col("status_plan") == s).cast("int")
                ).alias(f"n_{s}_status_plan")
                for s in STATUS_RULES_LABELS
            ],
        )
    )


def _get_admissible_clients(
    spark: SparkSession,
    week: int,
    min_weeks: int,
) -> DataFrame:
    """
    """
    cal = (
        spark.table("rd_baz_bdclientes.rd_fechas_semanas")
        .select(
            F.concat(
                F.col("fianioproceso").cast("string"),
                F.lpad(F.col("fisemproceso").cast("string"), 2, "0"),
            ).cast("int").alias("pivot_week"),
            F.to_date(
                F.from_unixtime(
                    (F.col("fdfecinicial") / 1000).cast("long")
                )
            ).alias("start_week"),
            F.to_date(
                F.from_unixtime(
                    (F.col("fdfectermino") / 1000).cast("long")
                )
            ).alias("end_week")
        )
    )
    target = (
        cal
        .where(F.col("pivot_week") == int(week))
        .select("start_week")
        .first()
    )


    return (
        spark.table("ma_bdbaz.ma_cyc_comportamiento_cliente_estrategico")
        .select(
            F.concat_ws(
                "-",
                F.col("fipaiscu").cast("string"),
                F.col("ficanalcu").cast("string"),
                F.col("fisucursalcu").cast("string"),
                F.col("fifolio").cast("string"),
            ).alias("client_id"),
            F.col("antiguedadcliente").alias("antique"),
            F.to_date(
                F.from_unixtime(F.col("fdfechacreacion"))
            ).alias("date"),
        )
        .join(
            F.broadcast(cal),
            on=F.col("date").between(F.col("start_week"), F.col("end_week")),
            how="left",
        )
        .withColumn(
            "antique_week",
            F.col("antique") + (
                F.datediff(
                    F.lit(target["start_week"] if target is not None else None),
                    F.col("start_week")
                ) / 7
            ).cast("int")
        )
        .withColumn(
            "long_time_flag",
            (F.col("antique_week") >= min_weeks).cast("int")
        )
        .select("client_id", "long_time_flag")
    )