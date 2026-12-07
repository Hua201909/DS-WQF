from __future__ import annotations

from itertools import product
from typing import Iterable


PARAMETER_NAMES = ("epsilon_f", "epsilon_s", "lambda_s")


def grid_parameter_combinations(values: Iterable[float]) -> list[dict[str, float]]:
    """Return the Cartesian product for the three two-branch DS-WQF parameters."""
    candidates = [float(value) for value in values]
    if not candidates or any(value <= 0 for value in candidates):
        raise ValueError("Grid-search values must be a non-empty sequence of positive numbers.")
    if len(candidates) != len(set(candidates)):
        raise ValueError("Grid-search values must be unique.")
    return [
        dict(zip(PARAMETER_NAMES, combination))
        for combination in product(candidates, repeat=len(PARAMETER_NAMES))
    ]
