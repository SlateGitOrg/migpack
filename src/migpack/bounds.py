"""Lower bounds on the number of GPUs a demand needs."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.optimize import LinearConstraint, milp

from .placement import catalogue
from .profiles import GpuModel

EPS = 1e-7


@dataclass(frozen=True)
class Bounds:
    compute: int  # ceil(total compute slices / slices per GPU)
    memory: int  # ceil(total memory slots / slots per GPU)
    lp: int  # ceil of the LP relaxation over the layout catalogue

    @property
    def best(self) -> int:
        return max(self.compute, self.memory, self.lp)


def compute_bound(model: GpuModel, demand: Mapping[str, int]) -> int:
    total = sum(model.profile(name).compute * n for name, n in demand.items())
    return math.ceil(total / model.compute_slices)


def memory_bound(model: GpuModel, demand: Mapping[str, int]) -> int:
    total = sum(model.profile(name).size * n for name, n in demand.items())
    return math.ceil(total / model.slots)


def coverage_matrix(model: GpuModel) -> np.ndarray:
    """Rows are profiles, columns are catalogue layouts."""
    return np.array(catalogue(model), dtype=float).T


def demand_vector(model: GpuModel, demand: Mapping[str, int]) -> np.ndarray:
    for name in demand:
        model.profile(name)
    return np.array([demand.get(p.name, 0) for p in model.profiles], dtype=float)


def lp_bound(model: GpuModel, demand: Mapping[str, int]) -> int:
    """Smallest integer at least the optimum of the LP relaxation of the layout cover."""
    matrix = coverage_matrix(model)
    need = demand_vector(model, demand)
    if not need.any():
        return 0
    result = milp(
        c=np.ones(matrix.shape[1]),
        constraints=LinearConstraint(matrix, lb=need, ub=np.inf),
        integrality=np.zeros(matrix.shape[1]),
        bounds=(0, np.inf),
    )
    if not result.success:
        raise RuntimeError(f"LP relaxation failed: {result.message}")
    return math.ceil(result.fun - EPS)


def lower_bounds(model: GpuModel, demand: Mapping[str, int]) -> Bounds:
    return Bounds(
        compute=compute_bound(model, demand),
        memory=memory_bound(model, demand),
        lp=lp_bound(model, demand),
    )
