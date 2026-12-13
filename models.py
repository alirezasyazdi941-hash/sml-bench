"""SML-Bench v1.0 Versioned Schemas (Pydantic when available, stdlib dataclasses fallback)."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Literal, Optional

SCHEMA_VERSION = "1.0"
SOFTWARE_VERSION = "1.0.0"

BenchmarkId = Literal[
    "ood",
    "compositionality",
    "reasoning",
    "multimodal",
    "robustness",
    "reinforcement_learning",
]

@dataclass
class DatasetSampleSchema:
    id: str
    split: Literal["train", "validation", "test"] = "test"
    domain: Optional[str] = None
    group: Optional[str] = None
    distribution: Optional[Literal["in_distribution", "out_of_distribution"]] = None
    timestamp: Optional[str] = None
    features: Optional[List[float]] = None
    text: Optional[str] = None
    question: Optional[str] = None
    context: Optional[str] = None
    choices: Optional[List[str]] = None
    answer: Optional[Any] = None
    label: Optional[Any] = None
    attributes: Optional[Dict[str, str]] = None
    composition_key: Optional[str] = None
    is_novel_composition: bool = False
    task_type: Optional[str] = None
    hops: Optional[int] = None
    counterfactual_id: Optional[str] = None
    perturbation_group: Optional[str] = None
    image_embedding: Optional[List[float]] = None
    text_embedding: Optional[List[float]] = None
    caption: Optional[str] = None
    missing_modality: Optional[str] = None
    corruption_type: Optional[str] = None
    corruption_severity: Optional[int] = None
    clean_sample_id: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

@dataclass
class ExperimentRequestSchema:
    benchmark: BenchmarkId
    dataset_id: str
    model_id: str
    research_question: str = "Evaluate benchmark performance."
    seed: int = 42
    configuration: Dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION
