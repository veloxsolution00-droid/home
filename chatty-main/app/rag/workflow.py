"""Typed state and transition tracing for RND2 conditional RAG workflow pipelines."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class WorkflowStage(str, Enum):
    SCOPE_RESOLUTION = "scope_resolution"
    QUESTION_PLANNING = "question_planning"
    CACHE_LOOKUP = "cache_lookup"
    HYBRID_RETRIEVAL = "hybrid_retrieval"
    SUFFICIENCY_ASSESSMENT = "sufficiency_assessment"
    RETRIEVAL_REFINEMENT = "retrieval_refinement"
    ANSWER_GENERATION = "answer_generation"
    CITATION_VALIDATION = "citation_validation"
    CLAIM_VERIFICATION = "claim_verification"
    FALLBACK_RECOVERY = "fallback_recovery"
    FINALIZATION = "finalization"


@dataclass
class WorkflowStep:
    stage: WorkflowStage
    action: str
    status: str = "completed"
    elapsed_seconds: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class WorkflowExecutionTrace:
    question: str
    session_id: str | None = None
    scope_fingerprint: str = ""
    started_at: float = field(default_factory=time.perf_counter)
    steps: list[WorkflowStep] = field(default_factory=list)
    final_status: str = "in_progress"

    def record_step(
        self,
        stage: WorkflowStage,
        action: str,
        status: str = "completed",
        elapsed: float = 0.0,
        **details: Any,
    ) -> WorkflowStep:
        step = WorkflowStep(
            stage=stage,
            action=action,
            status=status,
            elapsed_seconds=round(elapsed, 4),
            details=details,
        )
        self.steps.append(step)
        return step

    def to_dict(self) -> dict[str, Any]:
        total_time = round(time.perf_counter() - self.started_at, 4)
        return {
            "total_stages": len(self.steps),
            "total_seconds": total_time,
            "final_status": self.final_status,
            "scope_fingerprint": self.scope_fingerprint,
            "steps": [
                {
                    "stage": s.stage.value,
                    "action": s.action,
                    "status": s.status,
                    "elapsed_seconds": s.elapsed_seconds,
                    "details": s.details,
                }
                for s in self.steps
            ],
        }
