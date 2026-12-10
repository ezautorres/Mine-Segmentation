"""
prior_analysis.py
-----------------

Author : Ezau Faridh Torres Torres.
Date   : December 2026.
"""
import numpy as np
import pandas as pd
from pyspark.sql import SparkSession, DataFrame, functions as F
from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import PCA
from pyspark.ml.evaluation import ClusteringEvaluator
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from typing import Sequence, Optional, Dict, List

from .model_utils import (
    assert_no_nulls,
    disjoint_weeks,
    flatten_blocks,
    block_scaling_vector,
)
from .pipeline import build_pipeline
from .features import add_eligibility, compute_priors, build_features


def prepare_train(
    df: DataFrame,
    n_depth_weeks: int,
    specs: Sequence,
    block_weights: Optional[Dict[str, float]] = None,
    drop_cols: Sequence[str] = [],
):
    df = add_eligibility(df)
    weeks = disjoint_weeks(df, n_depth_weeks)
    raw = df.where(F.col("week").isin(weeks) & F.col("_eligible"))

    priors = compute_priors(raw, specs)
    train, blocks = build_features(raw, priors, specs)

    blocks = {
        b: [c for c in cols if c not in drop_cols]
        for b, cols in blocks.items()
    }
    blocks = {b: cols for b, cols in blocks.items() if cols}

    features, block_of = flatten_blocks(blocks)
    svec = block_scaling_vector(features, block_of, block_weights)
    
    return train, features, block_of, svec, priors


def feature_analysis(
    df: DataFrame,
    n_depth_weeks: int,
    specs: Sequence,
    frac: float = 0.3,
    umbral_rho: float = 0.8,
    seed: int = 42,
) -> None:
    SparkSession.builder.getOrCreate().conf.set("spark.sql.codegen.wholeStage", "false")
    train, features, block_of, _, priors = prepare_train(
        df=df,
        n_depth_weeks=n_depth_weeks,
        specs=specs,
    )
    pdf = (
        train
        .select(features)
        .sample(fraction=frac, seed=seed)
        .toPandas()
    )
    
    uni = pd.DataFrame({
        "bloque": pd.Series(block_of),
        "pct_moda": pdf.apply(
            lambda s: s.round(8).value_counts(normalize=True).iloc[0]
        ),
        "moda": pdf.apply(
            lambda s: s.round(8).mode().iloc[0]
        ),
        "iqr": pdf.quantile(.75) - pdf.quantile(.25),
        "skew": pdf.skew(),
    })
    
    for s in specs:
        if s.out in pdf:
            uni.loc[s.out, "pct_en_prior"] = np.isclose(pdf[s.out], priors[s.out]).mean()
    uni["sospechosa"] = (uni["pct_moda"] > 0.3) | (uni["iqr"] == 0)

    degen = {}
    for b in set(block_of.values()):
        cols = [c for c in features if block_of[c] == b]
        if any("_ilr" in c for c in cols):
            degen[b] = (pdf[cols].abs().max(axis=1) < 1e-6).mean()
    degen = (
        pd
        .Series(degen, name="pct_filas_ilr_cero")
        .sort_values(ascending=False)
    )

    corr = pdf.corr(method="spearman")
    Z = linkage(
        squareform(1 - corr.abs().values, checks=False),
        method="average",
    )
    uni["grupo_corr"] = fcluster(
        Z,
        t=1 - umbral_rho,
        criterion="distance",
    )

    pares = (
        corr
        .where(np.triu(np.ones(corr.shape, bool), k=1))
        .stack()
        .rename("rho")
        .reset_index()
        .query("abs(rho) >= @umbral_rho")
        .sort_values("rho", key=abs, ascending=False)
    )
    pares["mismo_bloque"] = pares["level_0"].map(block_of) == pares["level_1"].map(block_of)

    pca_rows = []
    for b in set(block_of.values()):
        cols = [c for c in features if block_of[c] == b]
        if len(cols) < 2:
            continue
        ev = np.cumsum(
            PCA()
            .fit(RobustScaler().fit_transform(pdf[cols]))
            .explained_variance_ratio_
        )
        pca_rows.append(
            {
                "bloque": b,
                "n_cols": len(cols),
                "n_comp_80": int(np.searchsorted(ev, .8) + 1),
                "n_comp_90": int(np.searchsorted(ev, .9) + 1)
            }
        )

    pca_bloques = (
        pd
        .DataFrame(pca_rows)
        .sort_values("n_cols", ascending=False)
    )
    uni.to_csv("univariado.csv")
    degen.to_csv("bloques_degenerados.csv")
    pares.to_csv("pares_correlados.csv", index=False)
    corr.to_csv("corr_spearman.csv")
    pca_bloques.to_csv("pca_bloques.csv", index=False)

    v = [s for s in specs if s.block == "ventil_clients_MIX"]
    raw = train.select([s.num for s in v] + ["n_total_clients"]).toPandas()
    print(pd.DataFrame(
        {
            "share_total": raw[
                [s.num for s in v]
            ].sum() / raw["n_total_clients"].sum(),
            "pct_filas_cero": (raw[[s.num for s in v]] == 0).mean(),
        }
    ).sort_values("share_total"))


def select_k(
    df: DataFrame,
    k_values: Sequence[int],
    n_depth_weeks: int,
    specs: Sequence,
    block_weights: Optional[Dict[str, float]] = None,
    drop_cols: Sequence[str] = ()
) -> List[Dict[str, float]]:
    """
    """
    # Set seeds.
    seeds = (1, 2, 3, 4, 5)

    train, features, block_of, svec, _ = prepare_train(
        df,
        n_depth_weeks,
        specs,
        block_weights,
        drop_cols
    )

    train = train.cache()
    assert_no_nulls(train, features)
    n = train.count()

    ev = ClusteringEvaluator(
        featuresCol="features",
        predictionCol="prediction",
        metricName="silhouette",
    )
    results = []
    for k in k_values:
        sils, labelings = [], []
        for s in seeds:
            m = build_pipeline(features, svec, k, seed=s).fit(train)
            p = m.transform(train).select("cuadrilla_id", "week", "features",
                                          "prediction").cache()
            sils.append(ev.evaluate(p))
            labelings.append(p.select("cuadrilla_id", "week", "prediction"))

        aris = []
        for i in range(len(labelings)):
            for j in range(i + 1, len(labelings)):
                cont = (
                    labelings[i].alias("a")
                    .join(labelings[j].alias("b"), ["cuadrilla_id", "week"])
                    .groupBy(F.col("a.prediction").alias("pa"),
                             F.col("b.prediction").alias("pb"))
                    .count().collect()
                )
                aris.append(_ari([(r["pa"], r["pb"], r["count"]) for r in cont], n))

        results.append({
            "k": k,
            "silhouette_media": sum(sils) / len(sils),
            "silhouette_min": min(sils),
            "ari_estabilidad": sum(aris) / len(aris) if aris else 1.0,
            "n_train": n,
        })
    train.unpersist()
    
    return results


def _ari(contingency, n):
    c2 = lambda x: x * (x - 1) // 2
    s = sum(c2(c) for _, _, c in contingency)
    a, b = {}, {}

    for i, j, c in contingency:
        a[i] = a.get(i, 0) + c
        b[j] = b.get(j, 0) + c
    sa = sum(c2(v) for v in a.values())
    sb = sum(c2(v) for v in b.values())
    exp = sa * sb / c2(n)
    mx = (sa + sb) / 2

    return 1.0 if mx == exp else (s - exp) / (mx - exp)