"""Stroke-risk concept benchmark: synthetic AF patients + clinical notes labeled by CHA2DS2-VA(Sc)."""

from .config import CLASS_NAMES, LABEL_RULES, RULE_CONCEPTS, SUBTYPES, StrokeRiskConfig
from .generator import DatasetGenerator, score_to_class

__all__ = [
    "DatasetGenerator", "StrokeRiskConfig", "score_to_class",
    "CLASS_NAMES", "LABEL_RULES", "RULE_CONCEPTS", "SUBTYPES",
]
