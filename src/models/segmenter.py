"""
segmenter.py
------------
Fitted model: everything that travels from fit to score. If any piece
is replaced on its own, the segments stop meaning the same thing.

Author : Ezau Faridh Torres Torres.
Date   : December 2026.
"""
import os
import json
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
from pyspark.ml import PipelineModel
from pyspark.ml.clustering import KMeansModel


@dataclass
class Segmenter:
    """
    Fitted segmentation model: pipeline (scaler and centroids),
    segment mapping and profiles, priors and caps.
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
