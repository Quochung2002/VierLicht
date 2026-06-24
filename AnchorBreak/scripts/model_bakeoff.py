#!/usr/bin/env python3
"""CLI entrypoint for the AnchorBreak model bake-off."""

from __future__ import annotations

import argparse
from pathlib import Path

from anchorbreak.bakeoff import run_bakeoff


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="AnchorBreak multi-model bake-off")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=root / "configs" / "bakeoff_models.yaml",
        help="YAML manifest listing models to evaluate",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        help="Optional subset of model labels from the manifest",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Directory for bake-off summary artifacts",
    )
    parser.add_argument(
        "--require-all-keys",
        action="store_true",
        help="Fail immediately if any model API key is missing",
    )
    args = parser.parse_args()

    run_bakeoff(
        args.manifest.resolve(),
        models=args.models,
        output_dir=args.output_dir.resolve() if args.output_dir else None,
        skip_missing_keys=not args.require_all_keys,
    )


if __name__ == "__main__":
    main()
