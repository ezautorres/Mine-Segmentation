"""
segmenter.py
------------
Fitted model: everything that travels from fit to score. If any piece
is replaced on its own, the segments stop meaning the same thing.

Author : Ezau Faridh Torres Torres.
Date   : December 2026.
"""
import json
import os
import shutil
import uuid
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Tuple, cast, Any
from pyspark.ml import PipelineModel
from pyspark.ml.clustering import KMeansModel
from pyspark.sql import SparkSession
from .specs import ShrinkSpec


@dataclass
class Segmenter:
    """
    Fitted segmentation model: pipeline (scaler and centroids),
    segment mapping and profiles, priors, caps, the specs and
    shrinkage used to build the features, and the label of each
    segment with the score and metrics behind it.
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
    n_clusters: int
    seed: int
    train_weeks: List[int] = field(default_factory=list)
    caps: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    segment_label: Dict[int, str] = field(default_factory=dict)
    segment_score: Dict[int, float] = field(default_factory=dict)
    segment_metrics: Dict[int, Dict[str, float]] = field(default_factory=dict)

    @property
    def kmeans_model(self) -> KMeansModel:
        return cast(KMeansModel, self.pipeline_model.stages[-1])

    @property
    def cluster_label(self) -> Dict[int, str]:
        """
        Label of each k-means cluster (prediction).
        """
        return {
            c: self.segment_label[s]
            for c, s
            in self.cluster_to_segment.items()
        }

    def save(self, path: str) -> None:
        """
        Saves the model in the local folder `path` (relative to the
        working directory if it is relative): the pipeline in
        {path}/pipeline and the rest in {path}/meta.json. A model
        already saved there is overwritten.

        Spark ML writes the pipeline from the executors, so it cannot
        write straight to this machine's disk. It is written first to a
        temporary folder in the user's home of the default filesystem
        (HDFS), copied from there, and the temporary folder is removed.
        """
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
            "n_clusters"         : self.n_clusters,
            "seed"               : self.seed,
            "train_weeks"        : self.train_weeks,
            "caps"               : self.caps,
            "segment_label"      : {
                str(a): b
                for a, b
                in self.segment_label.items()
            },
            "segment_score"      : {
                str(a): b
                for a, b
                in self.segment_score.items()
            },
            "segment_metrics"    : {
                str(a): b
                for a, b
                in self.segment_metrics.items()
            },
        }
        local = os.path.abspath(path)
        os.makedirs(local, exist_ok=True)
        pipeline_dir = os.path.join(local, "pipeline")
        new_dir = os.path.join(local, ".pipeline_new")
        shutil.rmtree(new_dir, ignore_errors=True)

        spark = SparkSession.builder.getOrCreate()
        fs: Any
        hpath: Any
        fs, hpath, staging = _staging_dir(spark)
        try:
            self.pipeline_model.write().overwrite().save(f"{staging}/pipeline")
            fs.copyToLocalFile(
                False,
                hpath(f"{staging}/pipeline"),
                hpath("file://" + new_dir),
                True,
            )
        finally:
            fs.delete(hpath(staging), True)

        # The previous model is replaced only once the new one is copied.
        shutil.rmtree(pipeline_dir, ignore_errors=True)
        os.replace(new_dir, pipeline_dir)
        meta_tmp = os.path.join(local, "meta.json.tmp")
        with open(meta_tmp, "w") as fh:
            json.dump(meta, fh, indent=2)
        os.replace(meta_tmp, os.path.join(local, "meta.json"))

    @classmethod
    def load(cls, path: str) -> "Segmenter":
        """
        Loads a model saved with save() from the local folder `path`.
        The pipeline is copied to a temporary folder in the user's home
        of the default filesystem, loaded from there (Spark ML reads it
        from the executors) and the temporary folder is removed: once
        loaded, the model is in memory.
        """
        local = os.path.abspath(path)
        with open(os.path.join(local, "meta.json")) as fh:
            m = json.load(fh)

        spark = SparkSession.builder.getOrCreate()
        fs: Any
        hpath: Any
        fs, hpath, staging = _staging_dir(spark)
        try:
            fs.copyFromLocalFile(
                False,
                True,
                hpath("file://" + os.path.join(local, "pipeline")),
                hpath(f"{staging}/pipeline"),
            )
            pipeline_model = PipelineModel.load(f"{staging}/pipeline")
        finally:
            fs.delete(hpath(staging), True)

        return cls(
            pipeline_model=pipeline_model,
            features=m["features"],
            block_of=m["block_of"],
            scaling_vec=m["scaling_vec"],
            cluster_to_segment={int(a): int(b) for a, b in m["cluster_to_segment"].items()},
            segment_profile={int(a): b for a, b in m["segment_profile"].items()},
            priors=m["priors"],
            specs=[ShrinkSpec(**s) for s in m["specs"]],
            shrink_m=float(m["shrink_m"]),
            n_clusters=m["n_clusters"],
            seed=m["seed"],
            train_weeks=m["train_weeks"],
            caps={c: tuple(v) for c, v in m.get("caps", {}).items()},
            segment_label={int(a): b for a, b in m.get("segment_label", {}).items()},
            segment_score={int(a): float(b) for a, b in m.get("segment_score", {}).items()},
            segment_metrics={int(a): b for a, b in m.get("segment_metrics", {}).items()},
        )


def _staging_dir(spark: SparkSession) -> Tuple[Any, Any, str]:
    """
    Hadoop FileSystem of the default filesystem (HDFS), its Path class
    and a new temporary folder in the user's home there, where Spark ML
    can write and read.
    """
    sc = spark.sparkContext
    jvm: Any = sc._jvm
    jsc: Any = sc._jsc
    fs = jvm.org.apache.hadoop.fs.FileSystem.get(jsc.hadoopConfiguration())
    hpath = jvm.org.apache.hadoop.fs.Path
    home = fs.getHomeDirectory().toString()

    return fs, hpath, f"{home}/.minas_segmenter_{uuid.uuid4().hex}"