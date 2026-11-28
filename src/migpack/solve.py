"""MILP layout selection, churn-aware re-planning and a first-fit-decreasing baseline."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds as VarBounds
from scipy.optimize import LinearConstraint, milp

from .bounds import coverage_matrix, demand_vector
from .placement import Layout, catalogue, expand, fits, layout_dict
from .profiles import GpuModel


@dataclass(frozen=True)
class Solution:
    """A multiset of layouts, one entry per GPU used.

    ``counts`` and ``kept`` run over the catalogue (the maximal layouts) followed by
    ``extras``: legal but non-maximal layouts that GPUs already carry, which a re-plan may
    keep as they are.
    """

    counts: tuple[int, ...]
    kept: tuple[int, ...] = ()  # per column: GPUs whose current layout is retained
    extras: tuple[Layout, ...] = ()

    @property
    def gpus(self) -> int:
        return sum(self.counts)

    @property
    def kept_gpus(self) -> int:
        return sum(self.kept)

    @property
    def reconfigured(self) -> int:
        return self.gpus - self.kept_gpus

    def columns(self, model: GpuModel) -> tuple[Layout, ...]:
        """The layout behind each entry of ``counts``: catalogue order, then extras."""
        return catalogue(model) + self.extras

    def layouts(self, model: GpuModel) -> list[Layout]:
        """Layouts in column order, repeated by count."""
        out: list[Layout] = []
        for layout, n in zip(self.columns(model), self.counts, strict=True):
            out.extend([layout] * n)
        return out


def _run(c, constraints, integrality, bounds):
    result = milp(
        c=np.asarray(c, dtype=float),
        constraints=constraints,
        integrality=integrality,
        bounds=bounds,
    )
    if result.status == 2:  # infeasible
        return None
    if not result.success:
        raise RuntimeError(f"MILP failed: {result.message}")
    return np.rint(result.x).astype(int)


def _cover_constraint(
    model: GpuModel,
    demand: Mapping[str, int],
    extras: Sequence[Layout] = (),
    aux_cols: int = 0,
):
    matrix = coverage_matrix(model)
    if extras:
        matrix = np.hstack([matrix, np.array(extras, dtype=float).T])
    if aux_cols:
        matrix = np.hstack([matrix, np.zeros((matrix.shape[0], aux_cols))])
    return LinearConstraint(matrix, lb=demand_vector(model, demand), ub=np.inf)


def _lexicographic(constraints, n_vars: int, n_ordered: int, upper) -> np.ndarray:
    """A feasible point that maximises x_0, then x_1, and so on over the first ``n_ordered``.

    Each variable is solved in turn and then pinned, so the result is the one lexicographic
    optimum of the feasible set: it does not depend on how the solver breaks ties.
    """
    lower = np.zeros(n_vars)
    upper = np.array(upper, dtype=float)
    integrality = np.ones(n_vars)
    x = None
    for i in range(n_ordered):
        c = np.zeros(n_vars)
        c[i] = -1.0
        x = _run(c, constraints, integrality, VarBounds(lb=lower, ub=upper))
        lower[i] = upper[i] = x[i]
    if x is None:  # nothing to order
        x = _run(np.zeros(n_vars), constraints, integrality, VarBounds(lb=lower, ub=upper))
    return x


def solve(
    model: GpuModel, demand: Mapping[str, int], max_gpus: int | None = None
) -> Solution | None:
    """Fewest GPUs whose layouts cover the demand, or None if ``max_gpus`` makes it infeasible.

    Among equal-GPU solutions the lexicographically largest count vector in catalogue order
    wins (as many of the first layout as possible, then of the second, ...), so the result
    is the same on every solver version.
    """
    n = len(catalogue(model))
    if not demand_vector(model, demand).any():
        return Solution((0,) * n)
    cover = _cover_constraint(model, demand)
    first = _run(np.ones(n), cover, np.ones(n), VarBounds(lb=np.zeros(n), ub=np.inf))
    if first is None:
        return None
    gpus = int(first.sum())
    if max_gpus is not None and gpus > max_gpus:
        return None
    total = LinearConstraint(np.ones((1, n)), lb=gpus, ub=gpus)
    counts = _lexicographic([cover, total], n, n, np.full(n, float(gpus)))
    return Solution(tuple(int(v) for v in counts))


def solve_churn_aware(
    model: GpuModel,
    demand: Mapping[str, int],
    current: Mapping[Layout, int],
    max_gpus: int | None = None,
) -> Solution | None:
    """Fewest GPUs first, then most GPUs left on their current layout.

    ``current`` counts GPUs per legal layout. Layouts outside the catalogue (legal but not
    maximal) become extra columns, so a GPU already carrying one can keep it. Kept GPUs per
    column are min(current, new); auxiliary variables k_l <= x_l, k_l <= current_l linearise
    the min. Extra columns never lower the GPU count: each is contained in a catalogue layout.
    """
    base = solve(model, demand, max_gpus)
    if base is None:
        return None
    layouts = catalogue(model)
    extras = tuple(
        sorted(lay for lay, c in current.items() if c > 0 and any(lay) and lay not in layouts)
    )
    columns = layouts + extras
    m = len(columns)
    gpus = base.gpus
    if gpus == 0:
        return Solution(base.counts + (0,) * len(extras), (0,) * m, extras)
    cur = np.array([current.get(layout, 0) for layout in columns], dtype=float)
    cover = _cover_constraint(model, demand, extras, aux_cols=m)
    total = LinearConstraint(np.hstack([np.ones((1, m)), np.zeros((1, m))]), lb=gpus, ub=gpus)
    link = LinearConstraint(np.hstack([-np.eye(m), np.eye(m)]), lb=-np.inf, ub=0)  # k - x <= 0
    upper = np.concatenate([np.full(m, float(gpus)), cur])
    stage_b = _run(
        np.concatenate([np.zeros(m), -np.ones(m)]),
        [cover, total, link],
        np.ones(2 * m),
        VarBounds(lb=np.zeros(2 * m), ub=upper),
    )
    kept_total = int(stage_b[m:].sum())
    keep_fixed = LinearConstraint(
        np.hstack([np.zeros((1, m)), np.ones((1, m))]), lb=kept_total, ub=kept_total
    )
    stage_c = _lexicographic([cover, total, link, keep_fixed], 2 * m, m, upper)
    counts = stage_c[:m]
    kept = np.minimum(counts, cur.astype(int))
    return Solution(tuple(int(v) for v in counts), tuple(int(v) for v in kept), extras)


def first_fit_decreasing(model: GpuModel, demand: Mapping[str, int]) -> list[dict[str, int]]:
    """Baseline: place instances largest first on the first GPU where the placement search fits."""
    gpus: list[dict[str, int]] = []
    for profile in expand(model, demand):
        for gpu in gpus:
            trial = dict(gpu)
            trial[profile.name] = trial.get(profile.name, 0) + 1
            if fits(model, trial):
                gpu[profile.name] = trial[profile.name]
                break
        else:
            gpus.append({profile.name: 1})
    return gpus


def solution_demand(model: GpuModel, solution: Solution) -> dict[str, int]:
    """Instances provided by a solution (layouts are maximal, so this exceeds the demand)."""
    provided: dict[str, int] = {}
    for layout in solution.layouts(model):
        for name, n in layout_dict(model, layout).items():
            provided[name] = provided.get(name, 0) + n
    return provided


def layouts_by_count(model: GpuModel, solution: Solution) -> list[tuple[Layout, int]]:
    return [
        (layout, n) for layout, n in zip(solution.columns(model), solution.counts, strict=True) if n
    ]


def covers(model: GpuModel, solution: Solution, demand: Mapping[str, int]) -> bool:
    provided = solution_demand(model, solution)
    return all(provided.get(name, 0) >= n for name, n in demand.items())
