"""Independent reference implementations used to cross-check the solvers."""

from __future__ import annotations

import itertools
from collections.abc import Mapping

import numpy as np

from migpack.placement import catalogue
from migpack.profiles import GpuModel


def brute_force_fits(model: GpuModel, counts: Mapping[str, int]) -> bool:
    """Every reachable set of occupied slots after each instance, tried at every legal start.

    No ordering heuristics and no pruning: the frontier holds all distinct occupancy masks.
    """
    profiles = [model.profile(name) for name, n in counts.items() for _ in range(n)]
    frontier = {0}
    for profile in profiles:
        block = (1 << profile.size) - 1
        frontier = {
            used | (block << start)
            for used in frontier
            for start in profile.starts
            if start + profile.size <= model.slots and not used & (block << start)
        }
        if not frontier:
            return False
    return True


def brute_force_maximal_layouts(model: GpuModel) -> set[tuple[int, ...]]:
    """All feasible multisets by full enumeration, then those nothing can be added to."""
    limits = [p.starts.__len__() + 1 for p in model.profiles]
    feasible = {
        counts
        for counts in itertools.product(*(range(n) for n in limits))
        if brute_force_fits(model, {p.name: c for p, c in zip(model.profiles, counts, strict=True)})
    }
    maximal = set()
    for counts in feasible:
        grown = (tuple(c + (i == j) for j, c in enumerate(counts)) for i in range(len(counts)))
        if not any(g in feasible for g in grown):
            maximal.add(counts)
    return maximal


def exhaustive_min_gpus(model: GpuModel, demand: Mapping[str, int], limit: int) -> int | None:
    """Smallest k <= limit such that some k catalogue layouts cover the demand."""
    layouts = np.array(catalogue(model))
    need = np.array([demand.get(p.name, 0) for p in model.profiles])
    for k in range(1, limit + 1):
        for combo in itertools.combinations_with_replacement(range(len(layouts)), k):
            if (layouts[list(combo)].sum(axis=0) >= need).all():
                return k
    return None


def lexicographic_best(model: GpuModel, demand: Mapping[str, int], k: int) -> tuple[int, ...]:
    """The largest count vector (tuple order) among all k-layout covers, by enumeration."""
    layouts = np.array(catalogue(model))
    need = np.array([demand.get(p.name, 0) for p in model.profiles])
    best = None
    for combo in itertools.combinations_with_replacement(range(len(layouts)), k):
        if (layouts[list(combo)].sum(axis=0) >= need).all():
            counts = tuple(combo.count(i) for i in range(len(layouts)))
            if best is None or counts > best:
                best = counts
    assert best is not None
    return best
