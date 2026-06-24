"""Counter-hypothesis generation (devil's advocate)."""

from __future__ import annotations

from anchorbreak.config import AppConfig
from anchorbreak.hypothesis_generator import generate_counter_hypothesis
from anchorbreak.llm_client import LLMClient
from anchorbreak.schemas import ExperimentResult, Hypothesis, TaskSummary


def propose_counter_hypothesis(
    llm: LLMClient,
    config: AppConfig,
    task_summary: TaskSummary,
    experiments: list[ExperimentResult],
    dominant_family: str | None,
    remaining_budget: int,
    experiment_index: int,
) -> Hypothesis:
    """Generate a counter-hypothesis challenging the dominant research direction."""
    return generate_counter_hypothesis(
        llm,
        config,
        task_summary,
        experiments,
        dominant_family,
        remaining_budget,
        experiment_index,
    )
