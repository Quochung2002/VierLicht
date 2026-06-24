"""Tests for metric parsing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from anchorbreak.config import MetricConfig
from anchorbreak.metric_parser import parse_metric


def _stdout_config() -> MetricConfig:
    return MetricConfig(
        name="score",
        direction="maximize",
        source="stdout",
        regex=r"score[:=]\s*(\S+)",
    )


def test_regex_float():
    result = parse_metric(_stdout_config(), Path("."), "score: 0.5432\n", "")
    assert result.status == "ok"
    assert result.value == pytest.approx(0.5432)


def test_regex_integer():
    result = parse_metric(_stdout_config(), Path("."), "score: 1\n", "")
    assert result.status == "ok"
    assert result.value == 1.0


def test_scientific_notation():
    result = parse_metric(_stdout_config(), Path("."), "score: 1.5e-1\n", "")
    assert result.status == "ok"
    assert result.value == pytest.approx(0.15)


def test_missing_metric():
    result = parse_metric(_stdout_config(), Path("."), "no metric here\n", "")
    assert result.status == "missing"
    assert result.value is None


def test_malformed_metric():
    result = parse_metric(_stdout_config(), Path("."), "score: not_a_number\n", "")
    assert result.status == "malformed"


def test_nan_rejection():
    result = parse_metric(_stdout_config(), Path("."), "score: nan\n", "")
    assert result.status == "malformed"


def test_json_source(tmp_path: Path):
    output = tmp_path / "metrics.json"
    output.write_text(json.dumps({"score": 0.75}))
    config = MetricConfig(
        name="score",
        direction="maximize",
        source="json",
        output_file="metrics.json",
        json_key="score",
    )
    result = parse_metric(config, tmp_path, "", "")
    assert result.status == "ok"
    assert result.value == 0.75


def test_json_list_source(tmp_path: Path):
    output = tmp_path / "idea_evals.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "implementations": [
                    {"performance": 0.25},
                    {"performance": 0.5},
                ]
            }
        )
    )
    config = MetricConfig(
        name="score",
        direction="maximize",
        source="json",
        output_file="idea_evals.json",
        json_list_key="implementations",
        json_key="performance",
    )
    result = parse_metric(config, tmp_path, "", "")
    assert result.status == "ok"
    assert result.value == 0.5


def test_stderr_source():
    config = MetricConfig(
        name="loss",
        direction="minimize",
        source="stderr",
        regex=r"loss[:=]\s*([0-9.]+)",
    )
    result = parse_metric(config, Path("."), "", "loss: 0.42\n")
    assert result.status == "ok"
    assert result.value == pytest.approx(0.42)


def test_csv_source(tmp_path: Path):
    output = tmp_path / "results.csv"
    output.write_text("score,other\n0.88,foo\n")
    config = MetricConfig(
        name="score",
        direction="maximize",
        source="csv",
        output_file="results.csv",
    )
    result = parse_metric(config, tmp_path, "", "")
    assert result.status == "ok"
    assert result.value == pytest.approx(0.88)
