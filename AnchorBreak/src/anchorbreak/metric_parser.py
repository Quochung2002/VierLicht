"""Metric parsing from experiment output."""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

from anchorbreak.config import MetricConfig
from anchorbreak.schemas import ParseMetricResult


def _parse_float(raw: str) -> float | None:
    """Parse a float value, rejecting NaN and infinity."""
    try:
        value = float(raw)
    except (ValueError, TypeError):
        return None
    if math.isnan(value) or math.isinf(value):
        return None
    return value


def _parse_regex(text: str, pattern: str) -> ParseMetricResult:
    """Parse a metric from text using a regex pattern."""
    if not text.strip():
        return ParseMetricResult(status="missing")

    match = re.search(pattern, text)
    if not match:
        return ParseMetricResult(status="missing")

    raw = match.group(1)
    value = _parse_float(raw)
    if value is None:
        return ParseMetricResult(raw_match=raw, status="malformed")
    return ParseMetricResult(value=value, raw_match=raw, status="ok")


def _parse_json_file(
    workspace: Path,
    output_file: str,
    json_key: str,
    json_list_key: str | None = None,
) -> ParseMetricResult:
    """Parse a metric from a JSON output file."""
    filepath = workspace / output_file
    if not filepath.exists():
        return ParseMetricResult(status="missing")

    try:
        data = json.loads(filepath.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return ParseMetricResult(status="malformed")

    if json_list_key:
        entries = data.get(json_list_key)
        if not isinstance(entries, list) or not entries:
            return ParseMetricResult(status="missing")
        data = entries[-1]

    if not isinstance(data, dict) or json_key not in data:
        return ParseMetricResult(status="missing")

    raw = str(data[json_key])
    value = _parse_float(raw)
    if value is None:
        return ParseMetricResult(raw_match=raw, status="malformed")
    return ParseMetricResult(value=value, raw_match=raw, status="ok")


def _parse_csv_file(workspace: Path, output_file: str, metric_name: str) -> ParseMetricResult:
    """Parse a metric from a CSV output file (first data row)."""
    filepath = workspace / output_file
    if not filepath.exists():
        return ParseMetricResult(status="missing")

    try:
        with open(filepath, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            row = next(reader, None)
    except (OSError, csv.Error, StopIteration):
        return ParseMetricResult(status="malformed")

    if row is None or metric_name not in row:
        return ParseMetricResult(status="missing")

    raw = row[metric_name]
    value = _parse_float(raw)
    if value is None:
        return ParseMetricResult(raw_match=raw, status="malformed")
    return ParseMetricResult(value=value, raw_match=raw, status="ok")


def parse_metric(
    config: MetricConfig,
    workspace: Path,
    stdout: str,
    stderr: str,
) -> ParseMetricResult:
    """Parse a metric value from experiment output."""
    if config.source == "stdout":
        assert config.regex is not None
        return _parse_regex(stdout, config.regex)

    if config.source == "stderr":
        assert config.regex is not None
        return _parse_regex(stderr, config.regex)

    if config.source == "json":
        assert config.output_file is not None and config.json_key is not None
        return _parse_json_file(
            workspace,
            config.output_file,
            config.json_key,
            config.json_list_key,
        )

    if config.source == "csv":
        assert config.output_file is not None
        return _parse_csv_file(workspace, config.output_file, config.name)

    return ParseMetricResult(status="missing")
