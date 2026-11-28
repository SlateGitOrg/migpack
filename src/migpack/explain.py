"""Say why the optimum is above the slice-arithmetic bound."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations

from .bounds import compute_bound
from .profiles import GpuModel
from .solve import solve


def binding_profiles(model: GpuModel, demand: Mapping[str, int], optimum: int) -> tuple[str, ...]:
    """Smallest set of requested profiles whose demand alone already needs ``optimum`` GPUs."""
    names = [p.name for p in model.profiles if demand.get(p.name, 0)]
    for size in range(1, len(names) + 1):
        for subset in combinations(names, size):
            sub = solve(model, {name: demand[name] for name in subset})
            if sub is not None and sub.gpus == optimum:
                return subset
    return tuple(names)


def binding_reason(model: GpuModel, demand: Mapping[str, int], optimum: int) -> str:
    """One paragraph naming the profiles and start-slot limits that force the extra GPUs."""
    slice_gpus = compute_bound(model, demand)
    if optimum <= slice_gpus:
        return (
            f"slice arithmetic is tight: {slice_gpus} GPUs by compute slices and the placement fits"
        )
    subset = binding_profiles(model, demand, optimum)
    parts = []
    for name in subset:
        profile = model.profile(name)
        starts = ", ".join(str(s) for s in profile.starts)
        limit = profile.max_per_gpu
        alone = solve(model, {name: demand[name]})
        assert alone is not None
        parts.append(
            f"{name} may only start at slot {{{starts}}} so at most {limit} fit "
            f"per GPU ({demand[name]} requested, {alone.gpus} GPUs on its own)"
        )
    slices = sum(model.profile(n).compute * demand[n] for n in subset)
    instances = sum(demand[n] for n in subset)
    together = "Together," if len(subset) > 1 else "These"
    return (
        f"slice arithmetic says {slice_gpus} GPUs but placement needs {optimum}. "
        + "; ".join(parts)
        + f". {together} {instances} instances ({slices} compute slices) need {optimum} GPUs, "
        f"and {optimum - 1} GPUs is infeasible."
    )
