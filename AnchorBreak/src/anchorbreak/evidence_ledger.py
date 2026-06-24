"""Append-only evidence ledger for experiments and hypotheses."""

from __future__ import annotations

import csv
import json
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

from anchorbreak.family import normalize_family
from anchorbreak.metrics import is_better
from anchorbreak.schemas import ExperimentPlan, ExperimentResult, Hypothesis


class EvidenceLedger:
    """JSONL-based evidence ledger for a single run."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir.resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.experiments_path = self.run_dir / "experiments.jsonl"
        self.hypotheses_path = self.run_dir / "hypotheses.jsonl"

    def add_hypothesis(self, hypothesis: Hypothesis) -> None:
        """Append a hypothesis record."""
        self._append_jsonl(self.hypotheses_path, hypothesis.model_dump(mode="json"))

    def start_experiment(
        self,
        plan: ExperimentPlan,
        condition: str,
        metric_name: str,
    ) -> ExperimentResult:
        """Create and record a new planned experiment."""
        result = ExperimentResult(
            experiment_id=plan.experiment_id,
            condition=condition,  # type: ignore[arg-type]
            hypothesis_id=plan.hypothesis_id,
            family=plan.family,
            status="running",
            metric_name=metric_name,
            created_at=datetime.now(timezone.utc),
        )
        self._append_jsonl(self.experiments_path, result.model_dump(mode="json"))
        return result

    def complete_experiment(self, result: ExperimentResult) -> None:
        """Record a completed experiment."""
        updated = result.model_copy(update={"status": "completed"})
        self._append_jsonl(self.experiments_path, updated.model_dump(mode="json"))

    def fail_experiment(self, result: ExperimentResult) -> None:
        """Record a failed experiment."""
        self._append_jsonl(self.experiments_path, result.model_dump(mode="json"))

    def record_experiment(self, result: ExperimentResult) -> None:
        """Append an experiment record with any status."""
        self._append_jsonl(self.experiments_path, result.model_dump(mode="json"))

    def get_all_hypotheses(self) -> list[Hypothesis]:
        """Return all recorded hypotheses."""
        records = self._read_jsonl(self.hypotheses_path)
        return [Hypothesis.model_validate(r) for r in records]

    def get_all_experiments(self) -> list[ExperimentResult]:
        """Return latest state for each experiment."""
        records = self._read_jsonl(self.experiments_path)
        latest: OrderedDict[str, dict] = OrderedDict()
        for record in records:
            latest[record["experiment_id"]] = record
        return [
            ExperimentResult.model_validate(
                self._sanitize_experiment_record(record)
            )
            for record in latest.values()
        ]

    @staticmethod
    def _sanitize_experiment_record(record: dict) -> dict:
        """Normalize legacy ledger rows with invalid repair lineage."""
        if (
            record.get("repair_of_experiment_id") is not None
            and record.get("repair_of_experiment_id")
            == record.get("experiment_id")
        ):
            sanitized = dict(record)
            sanitized["repair_of_experiment_id"] = None
            return sanitized
        return record

    def get_completed_experiments(self) -> list[ExperimentResult]:
        """Return completed experiments only."""
        return [e for e in self.get_all_experiments() if e.status == "completed"]

    def get_best_experiment(
        self,
        metric_direction: str,
    ) -> ExperimentResult | None:
        """Return the best completed experiment by metric value."""
        completed = [
            e for e in self.get_completed_experiments()
            if e.metric_value is not None
        ]
        if not completed:
            return None

        best = completed[0]
        for candidate in completed[1:]:
            assert candidate.metric_value is not None
            assert best.metric_value is not None
            if is_better(candidate.metric_value, best.metric_value, metric_direction):  # type: ignore[arg-type]
                best = candidate
        return best

    def get_family_distribution(self) -> dict[str, int]:
        """Count completed experiments per family."""
        dist: dict[str, int] = {}
        for exp in self.get_completed_experiments():
            label = normalize_family(exp.family)
            dist[label] = dist.get(label, 0) + 1
        return dist

    def export_csv(self, output_path: Path) -> None:
        """Export experiment table to CSV."""
        experiments = self.get_all_experiments()
        if not experiments:
            output_path.write_text("", encoding="utf-8")
            return

        fieldnames = [
            "experiment_id",
            "condition",
            "hypothesis_id",
            "family",
            "status",
            "metric_name",
            "metric_value",
            "baseline_metric",
            "improvement",
            "runtime_seconds",
            "return_code",
            "decision",
            "error_type",
            "created_at",
        ]

        tmp = output_path.with_suffix(".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for exp in experiments:
                row = {k: getattr(exp, k, None) for k in fieldnames}
                row["created_at"] = exp.created_at.isoformat()
                writer.writerow(row)
        tmp.replace(output_path)

    def _append_jsonl(self, path: Path, record: dict) -> None:
        """Append a validated JSON record to a JSONL file."""
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, default=str) + "\n"
        with open(path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()

    def _read_jsonl(self, path: Path) -> list[dict]:
        """Read all records from a JSONL file."""
        if not path.exists():
            return []
        records: list[dict] = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records
