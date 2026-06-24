"""Tests for diverse hypothesis validation."""

from __future__ import annotations

import pytest

from anchorbreak.hypothesis_generator import validate_hypothesis_set
from anchorbreak.schemas import Hypothesis


def _hyp(hyp_id: str, family: str, title: str, change: str) -> Hypothesis:
    return Hypothesis(
        hypothesis_id=hyp_id,
        title=title,
        family=family,
        rationale="r",
        proposed_change=change,
        expected_effect="e",
    )


def test_validate_distinct_families():
    hyps = [
        _hyp("h1", "feature_engineering", "A", "change A"),
        _hyp("h2", "regularization", "B", "change B"),
        _hyp("h3", "optimization", "C", "change C"),
        _hyp("h4", "architecture", "D", "change D"),
    ]
    result = validate_hypothesis_set(hyps, min_count=4)
    assert len(result) == 4


def test_reject_duplicate_title():
    hyps = [
        _hyp("h1", "feature_engineering", "Same", "change A"),
        _hyp("h2", "regularization", "Same", "change B"),
        _hyp("h3", "optimization", "C", "change C"),
        _hyp("h4", "architecture", "D", "change D"),
    ]
    with pytest.raises(ValueError, match="Duplicate hypothesis title"):
        validate_hypothesis_set(hyps, min_count=4)


def test_normalize_family_on_ingest():
    hyp = _hyp("h1", "Optimization", "Title", "change")
    assert hyp.family == "optimization"
