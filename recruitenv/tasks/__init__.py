"""Task definitions for RecruitEnv."""

from recruitenv.tasks.base import BaseGrader, TaskConfig
from recruitenv.tasks.easy_task import EASY_CONFIG, EasyGrader
from recruitenv.tasks.medium_task import MEDIUM_CONFIG, MediumGrader
from recruitenv.tasks.hard_task import HARD_CONFIG, HardGrader
from recruitenv.tasks.evidence_task import EVIDENCE_CONFIG, EvidenceGrader

TASK_REGISTRY: dict[str, TaskConfig] = {
    "easy": EASY_CONFIG,
    "medium": MEDIUM_CONFIG,
    "hard": HARD_CONFIG,
    "evidence": EVIDENCE_CONFIG,
}

GRADER_REGISTRY: dict[str, BaseGrader] = {
    "easy": EasyGrader(),
    "medium": MediumGrader(),
    "hard": HardGrader(),
    "evidence": EvidenceGrader(),
}

__all__ = [
    "BaseGrader",
    "TaskConfig",
    "EASY_CONFIG",
    "EasyGrader",
    "MEDIUM_CONFIG",
    "MediumGrader",
    "HARD_CONFIG",
    "HardGrader",
    "EVIDENCE_CONFIG",
    "EvidenceGrader",
    "TASK_REGISTRY",
    "GRADER_REGISTRY",
]
