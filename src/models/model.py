"""
model.py
--------
"""
import os
from pyspark.sql import DataFrame, functions as F, Window
from .features import default_shrink_specs, deflate_by_week
from .prior_analysis import feature_analysis, select_k
from .training import score, fit_segmenter
from .perfil import perfil_clusters
from .model_utils import save_csv
from .stability import check_rf

SHRINK_SPECS = default_shrink_specs()


def apply_model(
    df: DataFrame,
    n_depth_weeks: int,
    logger,
    df_rf,
    config: dict
):
    start_week = 202610
    train_cut = 202625
    end_week = 202640

    df = df.where(F.col("week").between(start_week, end_week))

    df_raw = df
    df = deflate_by_week(df)
    df_train = df.where(F.col("week") < train_cut)

    #feature_analysis(
    #    df=df_raw,
    #    n_depth_weeks=n_depth_weeks,
    #    specs=SHRINK_SPECS,
    #)


    for name, cfg in config.items():
        #for r in select_k(
        #    df_train,
        #    k_values=(5,),
        #    n_depth_weeks=n_depth_weeks,
        #    specs=SHRINK_SPECS,
        #    block_weights=cfg["weights"],
        #    drop_cols=cfg["drop"],
        #):
        #    print(
        #        f"{name:12s} ARI={r['ari_estabilidad']:.3f} "
        #        f"silueta={r['silhouette_media']:.3f}."
        #    )

        seg = fit_segmenter(
            df=df_train,
            k=5,
            n_depth_weeks=n_depth_weeks,
            specs=SHRINK_SPECS,
            disjoint_sampling=False,
            block_weights=cfg["weights"],
            drop_cols=cfg["drop"],
        )
        scored = _stabilize_labels(
            score(
                df=df,
                seg=seg,
                specs=SHRINK_SPECS,
            ),
        ).cache()

       #seg.save("/minas_kmeans_v1")

        segm_col = "segment_estable"
        tam = (
            scored
            .groupBy("week", segm_col)
            .count()
            .withColumn(
                "pct",
                F.col("count") / F.sum("count").over(Window.partitionBy("week"))
            )
            .groupBy("week")
            .pivot(segm_col)
            .agg(F.round(F.first("pct"), 4))
            .orderBy("week")
        )
        save_csv(tam, f"{name}_tamanos_{segm_col}.csv")

        perfil_in = (
            df_raw
            .join(
                scored
                .select(
                    "cuadrilla_id",
                    "week",
                    "segment",
                    "segment_estable",
                ),
                on=["cuadrilla_id", "week"]
            )
            .withColumn(
                "n_planes_resueltos",
                F.col("n_CUMPLIDO_status_plan") + F.col("n_INCUMPLIDO_status_plan")
            )
        )
        tabla = perfil_clusters(perfil_in, week=end_week)
        save_csv(tabla, f"{name}_perfil.csv")

        rf_info = check_rf(df_rf, scored)
        save_csv(rf_info, f"rf_{name}.csv")

        scored.unpersist()
        #
        # Reestimación conservando la identidad de los segmentos:
        #prev = Segmenter.load("/ruta/modelos/minas_kmeans_v1")
        #seg2 = fit_segmenter(abt_nuevo, k=5, depth=DEPTH, previous=prev)


def _stabilize_labels(df: DataFrame, confirm_weeks: int = 3) -> DataFrame:
    """
    """
    w = Window.partitionBy("cuadrilla_id").orderBy("week")

    lags = []
    for i in range(1, confirm_weeks):
        c = f"_lag{i}"
        df = df.withColumn(c, F.lag("segment", i).over(w))
        lags.append(c)

    cond = F.lit(True)
    for c in lags:
        cond = cond & (F.col(c) == F.col("segment"))

    return (
        df
        .withColumn(
            "_conf",
            F.when(
                cond | (F.row_number().over(w) <= F.lit(confirm_weeks)),
                F.col("segment")
            )
        )
        .withColumn(
            "segment_estable",
            F.last("_conf", ignorenulls=True).over(
                w.rowsBetween(
                    Window.unboundedPreceding,
                    Window.currentRow
                )
            )
        )
        .drop("_conf", *lags)
    )
