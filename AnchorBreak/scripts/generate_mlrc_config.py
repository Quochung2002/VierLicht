#!/usr/bin/env python3
"""Generate an AnchorBreak YAML config for an MLRC-Bench task."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml

DEFAULT_MLRC_REL = "../MLRC-Bench"
BENCH_SUBDIR = "MLAgentBench/benchmarks_base"


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def list_tasks(mlrc_root: Path) -> list[str]:
    bench_dir = mlrc_root / BENCH_SUBDIR
    if not bench_dir.is_dir():
        raise FileNotFoundError(f"MLRC benchmarks not found: {bench_dir}")
    return sorted(
        p.name
        for p in bench_dir.iterdir()
        if p.is_dir() and (p / "env" / "main.py").is_file()
    )


def _read_protected_paths(scripts_dir: Path) -> list[str]:
    paths: list[str] = []
    read_only = scripts_dir / "read_only_files.txt"
    if read_only.is_file():
        for line in read_only.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                paths.append(line)
    if "methods/__init__.py" not in paths:
        paths.append("methods/__init__.py")
    return paths


def _discover_editable_files(env_dir: Path) -> list[str]:
    single = env_dir / "methods" / "MyMethod.py"
    if single.is_file():
        return ["methods/MyMethod.py"]

    method_dir = env_dir / "methods" / "MyMethod"
    if method_dir.is_dir():
        files = sorted(
            p.relative_to(env_dir).as_posix()
            for p in method_dir.glob("*.py")
            if p.name != "__init__.py"
        )
        if files:
            return files

    raise FileNotFoundError(
        f"No editable MyMethod file found under {env_dir / 'methods'}. "
        "Expected methods/MyMethod.py or methods/MyMethod/*.py"
    )


def _has_prepare_marker(scripts_dir: Path) -> bool:
    if (scripts_dir / "prepared").exists():
        return True
    prepare_py = scripts_dir / "prepare.py"
    if prepare_py.is_file():
        text = prepare_py.read_text(encoding="utf-8", errors="ignore")
        return 'open("prepared"' in text or "open('prepared'" in text
    return False


def _dev_timeout_seconds(task: str, mlrc_root: Path) -> int:
    constants = mlrc_root / "MLAgentBench" / "constants.py"
    if constants.is_file():
        text = constants.read_text(encoding="utf-8")
        match = re.search(
            rf'"{re.escape(task)}"\s*:\s*\{{[^}}]*"dev"\s*:\s*([0-9.]+)',
            text,
            re.DOTALL,
        )
        if match:
            return max(int(float(match.group(1)) * 1.5), 120)
    return 1800


def _metric_name(task: str) -> str:
    aliases = {
        "product-recommendation": "mrr",
        "base-competition": "score",
        "weather_forcast": "test_mcsi",
        "meta-learning": "balanced_accuracy",
        "perception_temporal_action_loc": "map",
    }
    return aliases.get(task, "performance")


def build_config(task: str, mlrc_root: Path, *, condition: str = "anchorbreak") -> dict:
    bench_dir = mlrc_root / BENCH_SUBDIR / task
    env_dir = bench_dir / "env"
    scripts_dir = bench_dir / "scripts"
    if not env_dir.is_dir():
        raise FileNotFoundError(f"Task env not found: {env_dir}")

    editable = _discover_editable_files(env_dir)
    protected = _read_protected_paths(scripts_dir)
    timeout = _dev_timeout_seconds(task, mlrc_root)

    task_cfg: dict = {
        "name": task,
        "benchmark_kind": "mlrc",
        "skip_method_contract": True,
        "repository_path": f"{DEFAULT_MLRC_REL}/{BENCH_SUBDIR}/{task}/env",
        "extra_pythonpath": [DEFAULT_MLRC_REL],
        "files_to_modify": editable,
        "editable_paths": editable,
        "protected_paths": protected,
        "baseline_command": ["python", "main.py", "-m", "my_method", "-p", "dev"],
    }

    if (scripts_dir / "prepare.py").is_file():
        task_cfg["prepare_cwd"] = f"{DEFAULT_MLRC_REL}/{BENCH_SUBDIR}/{task}/scripts"
        task_cfg["prepare_command"] = ["python", "prepare.py"]
        if _has_prepare_marker(scripts_dir):
            task_cfg["prepare_marker"] = "prepared"

    return {
        "project_name": "anchorbreak",
        "condition": condition,
        "task": task_cfg,
        "experiment": {
            "budget": 4,
            "timeout_seconds": timeout,
            "max_failure_retries": 2,
            "max_patch_files": 4,
            "max_patch_lines": 500,
            "random_seed": 42,
        },
        "agent": {
            "initial_hypothesis_count": 4,
            "anchor_threshold": 0.65,
            "max_same_family_fraction": 0.50,
            "same_family_trigger_count": 3,
            "stagnation_trigger_count": 2,
        },
        "metric": {
            "name": _metric_name(task),
            "direction": "maximize",
            "source": "json",
            "output_file": "output/idea_evals.json",
            "json_list_key": "implementations",
            "json_key": "performance",
        },
        "llm": {
            "provider": "openai",
            "model": "placeholder-model",
            "temperature": 0.2,
            "max_output_tokens": 4000,
            "code_edit_max_output_tokens": 12000,
            "max_retries": 1,
        },
        "logging": {
            "run_directory": "runs",
            "save_prompts": True,
            "save_responses": True,
            "save_patches": True,
            "save_workspaces": False,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate AnchorBreak config YAML for an MLRC-Bench task.",
    )
    parser.add_argument(
        "task",
        nargs="?",
        help="MLRC task name (directory under benchmarks_base/)",
    )
    parser.add_argument(
        "--mlrc-root",
        type=Path,
        default=_project_root() / DEFAULT_MLRC_REL,
        help=f"Path to MLRC-Bench clone (default: {_project_root() / DEFAULT_MLRC_REL})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Write config to this path (default: configs/mlrc/<task>.yaml)",
    )
    parser.add_argument(
        "--condition",
        choices=("anchorbreak", "baseline"),
        default="anchorbreak",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available MLRC tasks and exit",
    )
    args = parser.parse_args(argv)

    mlrc_root = args.mlrc_root.resolve()
    tasks = list_tasks(mlrc_root)

    if args.list:
        for name in tasks:
            print(name)
        return 0

    if not args.task:
        parser.error("task is required unless --list is used")

    if args.task not in tasks:
        print(f"Unknown task: {args.task}", file=sys.stderr)
        print("Available tasks:", ", ".join(tasks), file=sys.stderr)
        return 1

    config = build_config(args.task, mlrc_root, condition=args.condition)
    out = args.output or (_project_root() / "configs" / "mlrc" / f"{args.task}.yaml")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        yaml.dump(config, default_flow_style=False, sort_keys=False),
        encoding="utf-8",
    )
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
