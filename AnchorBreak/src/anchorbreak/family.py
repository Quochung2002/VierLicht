"""Normalize hypothesis family labels for consistent counting."""

from __future__ import annotations

import re

# Map common synonyms and variants to a canonical family label.
_FAMILY_ALIASES: dict[str, str] = {
    "hyperparameter_optimization": "optimization",
    "hyperparameter_tuning": "optimization",
    "hyperparam_optimization": "optimization",
    "hyperparam_tuning": "optimization",
    "hp_optimization": "optimization",
    "hp_tuning": "optimization",
    "param_tuning": "optimization",
    "parameter_tuning": "optimization",
    "regularisation": "regularization",
    "loss_function": "loss",
    "loss_functions": "loss",
    "data_aug": "data_augmentation",
    "augmentation": "data_augmentation",
    "arch": "architecture",
    "model_architecture": "architecture",
    "feature_eng": "feature_engineering",
}


def normalize_family(family: str) -> str:
    """Normalize a hypothesis family label to a canonical form.

  Steps:
  - trim and lowercase
  - replace spaces, hyphens, and slashes with underscores
  - collapse repeated underscores
  - map known synonyms to canonical labels
    """
    if not family or not family.strip():
        return "unknown"

    normalized = family.strip().lower()
    normalized = re.sub(r"[\s\-/]+", "_", normalized)
    normalized = re.sub(r"_+", "_", normalized).strip("_")

    if not normalized:
        return "unknown"

    return _FAMILY_ALIASES.get(normalized, normalized)
