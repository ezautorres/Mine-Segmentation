"""
segmenter.py
------------
Fitted model: everything that travels from fit to score. If any piece
is replaced on its own, the segments stop meaning the same thing.

Author : Ezau Faridh Torres Torres.
Date   : December 2026.
"""
import json
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Tuple
from pyspark.ml import PipelineModel
from pyspark.ml.clustering import KMeansModel
from pyspark.sql import SparkSession
from .specs import ShrinkSpec


@dataclass
class Segmenter:
    """
    Fitted segmentation model: pipeline (scaler and centroids),
    segment mapping and profiles, priors, caps, and the specs and
    shrinkage used to build the features.
    """
    pipeline_model: PipelineModel
    features: List[str]
    block_of: Dict[str, str]
    scaling_vec: List[float]
    cluster_to_segment: Dict[int, int]
    segment_profile: Dict[int, Dict[str, float]]
    priors: Dict[str, float]
    specs: List[ShrinkSpec]
    shrink_m: float
    k: int
    seed: int
    train_weeks: List[int] = field(default_factory=list)
    caps: Dict[str, Tuple[float, float]] = field(default_factory=dict)

    @property
    def kmeans_model(self) -> KMeansModel:
        return self.pipeline_model.stages[-1]

    def save(self, path: str) -> None:
        """
        Saves the pipeline in {path}/pipeline and the rest in
        {path}/meta. Both are written through Spark, so they end up in
        the same filesystem (HDFS when it is the default one). A model
        already saved in path is overwritten.
        """
        path = path.rstrip("/")
        self.pipeline_model.write().overwrite().save(f"{path}/pipeline")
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
            "specs"              : [asdict(s) for s in self.specs],
            "shrink_m"           : self.shrink_m,
            "k"                  : self.k,
            "seed"               : self.seed,
            "train_weeks"        : self.train_weeks,
            "caps"               : self.caps,
        }
        spark = SparkSession.builder.getOrCreate()
        (
            spark.createDataFrame([(json.dumps(meta),)], ["meta"])
            .coalesce(1)
            .write
            .mode("overwrite")
            .text(f"{path}/meta")
        )

    @classmethod
    def load(cls, path: str) -> "Segmenter":
        """
        Loads a model saved with save().
        """
        path = path.rstrip("/")
        spark = SparkSession.builder.getOrCreate()
        m = json.loads(spark.read.text(f"{path}/meta").first()[0])
        return cls(
            pipeline_model=PipelineModel.load(f"{path}/pipeline"),
            features=m["features"],
            block_of=m["block_of"],
            scaling_vec=m["scaling_vec"],
            cluster_to_segment={int(a): int(b) for a, b in m["cluster_to_segment"].items()},
            segment_profile={int(a): b for a, b in m["segment_profile"].items()},
            priors=m["priors"],
            specs=[ShrinkSpec(**s) for s in m["specs"]],
            shrink_m=float(m["shrink_m"]),
            k=m["k"],
            seed=m["seed"],
            train_weeks=m["train_weeks"],
            caps={c: tuple(v) for c, v in m.get("caps", {}).items()},
        )
