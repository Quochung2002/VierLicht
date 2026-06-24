"""Tests for experiment selection scoring."""

from __future__ import annotations

from anchorbreak.experiment_selector import (
    diversity_bonus,
    score_hypotheses,
    select_next_hypothesis,
)
from anchorbreak.schemas import Hypothesis


def _hyp(family: str, gain: float = 0.5, hyp_id: str = "hyp") -> Hypothesis:
    return Hypothesis(
        hypothesis_id=hyp_id,
        title=f"Test {family}",
        family=family,
        rationale="r",
        proposed_change=f"change {family} {hyp_id}",
        expected_effect="e",
        estimated_gain=gain,
        uncertainty_value=0.5,
        estimated_cost=0.2,
        implementation_risk=0.1,
    )


def test_diversity_bonus_untested_family():
    assert diversity_bonus("architecture", {}, 0) == 1.0


def test_diversity_bonus_tested_family():
    counts = {"optimization": 3}
    bonus = diversity_bonus("optimization", counts, 4)
    assert bonus == 0.25


def test_select_prefers_untested_family():
    candidates = [
        _hyp("optimization", gain=0.8, hyp_id="h1"),
        _hyp("architecture", gain=0.6, hyp_id="h2"),
    ]
    selected = select_next_hypothesis(candidates, {"optimization": 2}, 2)
    assert selected is not None
    assert selected.family == "architecture"


def test_score_hypotheses_sorted():
    candidates = [_hyp("loss", 0.3, "h1"), _hyp("optimization", 0.9, "h2")]
    scored = score_hypotheses(candidates, {}, 0)
    assert scored[0].hypothesis.family == "optimization"
