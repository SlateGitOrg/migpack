"""Exact feasibility of a profile multiset on one GPU, by search over start slots."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache

from .profiles import GpuModel, Profile


@dataclass(frozen=True)
class Instance:
    profile: str
    start: int
    size: int

    @property
    def slots(self) -> range:
        return range(self.start, self.start + self.size)


@dataclass(frozen=True)
class Placement:
    """Outcome of a placement search."""

    fits: bool
    instances: tuple[Instance, ...]  # ordered by start slot when fits
    failed_profile: str | None = None
    failed_index: int | None = None  # position in the largest-first request order
    taken: tuple[int, ...] = ()  # slots already occupied when the failing instance was tried

    def explain(self, model: GpuModel) -> str:
        if self.fits or self.failed_profile is None:
            return "fits"
        profile = model.profile(self.failed_profile)
        starts = ", ".join(str(s) for s in profile.starts)
        return (
            f"{profile.name} has no free start slot: it may only start at {{{starts}}} "
            f"and needs {profile.size} consecutive slot(s), but slots {_ranges(self.taken)} "
            "are taken"
        )


def _ranges(slots: tuple[int, ...]) -> str:
    """Compact slot list: (0, 1, 2, 4) -> "0-2, 4"."""
    if not slots:
        return "none"
    out, begin, prev = [], slots[0], slots[0]
    for slot in (*slots[1:], None):
        if slot is not None and slot == prev + 1:
            prev = slot
            continue
        out.append(str(begin) if begin == prev else f"{begin}-{prev}")
        if slot is not None:
            begin = prev = slot
    return ", ".join(out)


def expand(model: GpuModel, counts: Mapping[str, int]) -> list[Profile]:
    """Instances to place, largest first (size, then compute, then canonical order)."""
    order = {name: i for i, name in enumerate(model.profile_names)}
    items: list[Profile] = []
    for name, n in counts.items():
        items.extend([model.profile(name)] * n)
    items.sort(key=lambda p: (-p.size, -p.compute, order[p.name]))
    return items


def place(model: GpuModel, counts: Mapping[str, int]) -> Placement:
    """Place every requested instance at a legal start slot, or report the one that cannot be."""
    items = expand(model, counts)
    chosen: list[int] = []
    deepest = {"depth": -1, "mask": 0}

    def mask_of(profile: Profile, start: int) -> int:
        return ((1 << profile.size) - 1) << start

    def search(index: int, used: int) -> bool:
        if index == len(items):
            return True
        profile = items[index]
        previous = items[index - 1] if index else None
        # Identical neighbours are interchangeable: force strictly increasing starts.
        floor = chosen[index - 1] + 1 if previous is profile else 0
        for start in profile.starts:
            if start < floor:
                continue
            mask = mask_of(profile, start)
            if mask & used:
                continue
            chosen.append(start)
            if search(index + 1, used | mask):
                return True
            chosen.pop()
        if index > deepest["depth"]:
            deepest["depth"], deepest["mask"] = index, used
        return False

    if search(0, 0):
        placed = sorted(
            (Instance(p.name, s, p.size) for p, s in zip(items, chosen, strict=True)),
            key=lambda i: (i.start, i.profile),
        )
        return Placement(True, tuple(placed))
    index = deepest["depth"]
    taken = tuple(slot for slot in range(model.slots) if deepest["mask"] >> slot & 1)
    return Placement(False, (), items[index].name, index, taken)


def fits(model: GpuModel, counts: Mapping[str, int]) -> bool:
    return fits_key(model, tuple(sorted((k, v) for k, v in counts.items() if v)))


@cache
def fits_key(model: GpuModel, key: tuple[tuple[str, int], ...]) -> bool:
    return place(model, dict(key)).fits


def render_slots(model: GpuModel, placement: Placement) -> str:
    """One text row per instance over the slot axis, e.g. ``3g.20gb  ....####``."""
    lines = []
    width = max((len(i.profile) for i in placement.instances), default=0)
    for inst in placement.instances:
        row = "".join("#" if s in inst.slots else "." for s in range(model.slots))
        lines.append(f"{inst.profile:<{width}}  {row}  start {inst.start}")
    return "\n".join(lines)


# ---------------------------------------------------------------- layout catalogue

Layout = tuple[int, ...]  # counts aligned with GpuModel.profiles


def layout_dict(model: GpuModel, layout: Layout) -> dict[str, int]:
    return {p.name: n for p, n in zip(model.profiles, layout, strict=True) if n}


def layout_label(model: GpuModel, layout: Layout) -> str:
    parts = [f"{n}x{p.name}" for p, n in zip(model.profiles, layout, strict=True) if n]
    return " + ".join(parts) if parts else "(empty)"


def layout_key(model: GpuModel, counts: Mapping[str, int]) -> Layout:
    return tuple(counts.get(p.name, 0) for p in model.profiles)


@cache
def catalogue(model: GpuModel) -> tuple[Layout, ...]:
    """Every maximal feasible layout: nothing more can be added to any of them.

    Ordered by counts descending in profile order (largest profile first), so the order is
    total and stable.
    """
    limits = [p.max_per_gpu for p in model.profiles]
    found: list[Layout] = []

    def grow(index: int, counts: list[int]) -> None:
        if index == len(limits):
            if _is_maximal(model, tuple(counts)):
                found.append(tuple(counts))
            return
        for n in range(limits[index] + 1):
            counts.append(n)
            if fits(model, layout_dict(model, tuple(counts) + (0,) * (len(limits) - index - 1))):
                grow(index + 1, counts)
            counts.pop()

    grow(0, [])
    found.sort(reverse=True)
    return tuple(found)


def _is_maximal(model: GpuModel, layout: Layout) -> bool:
    if not fits(model, layout_dict(model, layout)):
        return False
    for i in range(len(layout)):
        bigger = list(layout)
        bigger[i] += 1
        if fits(model, layout_dict(model, tuple(bigger))):
            return False
    return True
