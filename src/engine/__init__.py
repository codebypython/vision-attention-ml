"""Engine package exports for training and stress-set generation."""

from __future__ import annotations

from typing import Any

from .trainer import run_experiment, seed_everything

__all__ = [
    "seed_everything",
    "run_experiment",
    "generate_stress_sets",
]


def __getattr__(name: str) -> Any:
    """Lazily expose stress_generator helpers owned by the data package."""
    if name == "generate_stress_sets":
        from .stress_generator import generate_stress_sets

        return generate_stress_sets
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
