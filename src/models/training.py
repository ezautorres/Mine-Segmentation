"""
training.py
-----------

Author : Ezau Faridh Torres Torres.
Date   : September 2026.
"""
import os
import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
from pyspark.ml import PipelineModel
from pyspark.ml.clustering import KMeansModel
from pyspark.sql import DataFrame, functions as F
from .features import (
    compute_priors,
    build_features,
    add_eligibility,
)
from .model_utils import (
    flatten_blocks,
    block_scaling_vector,
    assert_no_nulls,
    disjoint_weeks,
    add_cuadrilla_weights,
)
from .pipeline import build_pipeline
from .profiling import canonical_mapping, add_centroid_distances
from .constants import (
    ORIENTATION,
    WITHOUT_CLIENTS_CLUSTER,
    WITHOUT_REQS_CLUSTER,
    WITHOUT_PLANS_CLUSTER,
)

@dataclass
class Segmenter:
    """
    """
    pipeline_model: PipelineModel
    features: List[str]
    block_of: Dict[str, str]
    scaling_vec: List[float]
    cluster_to_segment: Dict[int, int]
    segment_profile: Dict[int, Dict[str, float]]
    priors: Dict[str, float]
    k: int
    seed: int
    train_weeks: List[int] = field(default_factory=list)
    caps: Dict[str, Tuple[float, float]] = field(default_factory=dict)

    @property
    def kmeans_model(self) -> KMeansModel:
        return self.pipeline_model.stages[-1]

    def save(self, path: str) -> None:
        self.pipeline_model.save(os.path.join(path, "pipeline"))
        meta = {
            "features"           : self.features,
            "block_of"           : self.block_of,
            "scaling_vec"        : self.scaling_vec,
            "cluster_to_segment" : {
                str(a): b
                for a, b
                in self.cluster_to_segment.items()
            },
            "segment_profile"    : {
                str(a): b
                for a, b
                in self.segment_profile.items()
            },
            "priors"             : self.priors,
            "k"                  : self.k,
            "seed"               : self.seed,
            "train_weeks"        : self.train_weeks,
            "caps"               : self.caps,
        }
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "meta.json"), "w") as fh:
            json.dump(meta, fh, indent=2)

    @classmethod
    def load(cls, path: str) -> "Segmenter":
        with open(os.path.join(path, "meta.json")) as fh:
            m = json.load(fh)
        return cls(
            pipeline_model=PipelineModel.load(os.path.join(path, "pipeline")),
            features=m["features"],
            block_of=m["block_of"],
            scaling_vec=m["scaling_vec"],
            cluster_to_segment={int(a): int(b) for a, b in m["cluster_to_segment"].items()},
            segment_profile={int(a): b for a, b in m["segment_profile"].items()},
            priors=m["priors"],
            k=m["k"],
            seed=m["seed"],
            train_weeks=m["train_weeks"],
            caps={c: Tuple(v) for c, v in m.get("caps", {}).items()},
        )
def fit_caps(df, cols, lo=0.01, hi=0.99):
    qs = df.approxQuantile(cols, [lo, hi], 0.001)
    return {c: (q[0], q[1]) for c, q in zip(cols, qs)}

def apply_caps(df, caps):
    return df.select(*[
        F.least(F.greatest(F.col(c), F.lit(caps[c][0])), F.lit(caps[c][1])).alias(c)
        if c in caps else F.col(c)
        for c in df.columns
    ])

def fit_segmenter(
    df: DataFrame,
    k: int,
    n_depth_weeks: int,
    specs: Sequence,
    disjoint_sampling: bool = False,
    block_weights: Optional[Dict[str, float]] = None,
    previous: Optional[Segmenter] = None,
    orientation: Dict[str, float] = ORIENTATION,
    drop_cols: Sequence[str] = (),
) -> Segmenter:
    """
    """
    # Set seeds.
    seed = 261125

    # Adding eligibility.
    df = add_eligibility(df)

    # Create training set.
    if disjoint_sampling:
        weeks = disjoint_weeks(df, n_depth_weeks)
        raw_train = df.where(F.col("week").isin(weeks))
    else:
        weeks = sorted(
            r[0] for r
            in df.select("week").distinct().collect()
        )
        raw_train = df

    # Select eligible set.
    raw_train = raw_train.where(F.col("_eligible"))
    priors = compute_priors(raw_train, specs)

    # Construye todo.
    feat_train, blocks = build_features(
        df=raw_train,
        priors=priors,
        specs=specs,
    )
    caps = fit_caps(feat_train, blocks["intensity"])
    feat_train = apply_caps(feat_train, caps)

    blocks = {
        b: [c for c in cols if c not in drop_cols]
        for b, cols in blocks.items()
    }
    blocks = {b: cols for b, cols in blocks.items() if cols}   # bloques que quedaron vacíos

    features, block_of = flatten_blocks(blocks)
    svec = block_scaling_vector(features, block_of, block_weights)

    weight_col = None
    if not disjoint_sampling:
        weight_col = "w"
        feat_train = add_cuadrilla_weights(feat_train, weight_col)

    assert_no_nulls(feat_train, features)

    feat_train = (
        feat_train
        .repartition(200, "cuadrilla_id")
        .sortWithinPartitions("cuadrilla_id", "week")
        .cache()
    )
    model = build_pipeline(
        features=features,
        scaling_vec=svec,
        k=k,
        seed=seed,
        weight_col=weight_col
    ).fit(feat_train)

    scored = model.transform(feat_train)
    mapping, profiles = canonical_mapping(
        scored=scored,
        k=k,
        orientation=orientation,
        previous=previous,
    )
    segment_profile = {mapping[p]: pr for p, pr in profiles.items()}

    seg = Segmenter(
        pipeline_model=model,
        features=features,
        block_of=block_of,
        scaling_vec=svec,
        cluster_to_segment=mapping,
        segment_profile=segment_profile,
        priors=priors,
        k=k,
        seed=seed,
        train_weeks=weeks,
        caps=caps,
    )
    feat_train.unpersist()

    return seg


# ---------------------------------------------------------------------------
# 8. Scoring
# ---------------------------------------------------------------------------
def score(
    df: DataFrame,
    seg: Segmenter,
    specs: Sequence,
) -> DataFrame:
    """
    """
    # Create features.
    feat, blocks = build_features(
        df=df,
        priors=seg.priors,
        specs=specs,
    )
    feat = apply_caps(feat, seg.caps)

    # Separate cuadrillas.
    eligibles = feat.where(F.col("_eligible"))
    non_eligibles = feat.where(~F.col("_eligible"))

    # Process non eligibles.
    non_eligibles = (
        non_eligibles
        .withColumn(
            "segment",
            F.when(
                ~F.col("_has_clients"),
                F.lit(WITHOUT_CLIENTS_CLUSTER)
            )
        )
    )

    # Process eligibles: apply model.
    mapping = F.create_map([
        F.lit(x)
        for kv in sorted(seg.cluster_to_segment.items())
        for x in kv
    ])
    out = seg.pipeline_model.transform(eligibles)
    out = out.withColumn("segment", mapping[F.col("prediction")])
    out = add_centroid_distances(out, seg)

    # Columns to use.
    feat_cols = [c for cols in blocks.values() for c in cols]


    keep = list(
        dict
        .fromkeys([
            *df.columns,
            *feat_cols,
            *[s.out for s in specs if s.out not in feat_cols],
            *[
                "_has_clients",
                "_eligible",
                "segment",
            ]
        ])
    )

    # Select.
    out = out.select(*keep, "dist_own", "dist_min", "prediction")
    non_eligibles = non_eligibles.select(*keep)

    return out.unionByName(non_eligibles, allowMissingColumns=True)