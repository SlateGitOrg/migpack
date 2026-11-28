"""MIG placement tables as data.

Source: the NVIDIA MIG user guide, "Supported profiles" and "Device nodes and
placement" sections. Memory is modelled as an axis of equal slots; a GPU instance
occupies ``size`` consecutive slots and may only begin at one of the profile's
``starts``. ``compute`` is the number of compute slices the instance consumes.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    name: str
    compute: int
    size: int
    starts: tuple[int, ...]
    memory_gb: int

    @property
    def max_per_gpu(self) -> int:
        """Most instances of this profile that can coexist, ignoring other profiles."""
        count, free_until = 0, -1
        for start in self.starts:
            if start > free_until:
                count += 1
                free_until = start + self.size - 1
        return count


@dataclass(frozen=True)
class GpuModel:
    name: str
    slots: int
    compute_slices: int
    profiles: tuple[Profile, ...]  # largest first, the canonical profile order

    def profile(self, name: str) -> Profile:
        for profile in self.profiles:
            if profile.name == name:
                return profile
        known = ", ".join(self.profile_names)
        raise KeyError(f"{self.name} has no profile {name!r} (known: {known})")

    @property
    def profile_names(self) -> tuple[str, ...]:
        return tuple(profile.name for profile in self.profiles)


A100_40GB = GpuModel(
    name="A100-40GB",
    slots=8,
    compute_slices=7,
    profiles=(
        Profile("7g.40gb", compute=7, size=8, starts=(0,), memory_gb=40),
        Profile("4g.20gb", compute=4, size=4, starts=(0,), memory_gb=20),
        Profile("3g.20gb", compute=3, size=4, starts=(0, 4), memory_gb=20),
        Profile("2g.10gb", compute=2, size=2, starts=(0, 2, 4), memory_gb=10),
        Profile("1g.5gb", compute=1, size=1, starts=(0, 1, 2, 3, 4, 5, 6), memory_gb=5),
    ),
)

A30_24GB = GpuModel(
    name="A30-24GB",
    slots=4,
    compute_slices=4,
    profiles=(
        Profile("4g.24gb", compute=4, size=4, starts=(0,), memory_gb=24),
        Profile("2g.12gb", compute=2, size=2, starts=(0, 2), memory_gb=12),
        Profile("1g.6gb", compute=1, size=1, starts=(0, 1, 2, 3), memory_gb=6),
    ),
)

MODELS: dict[str, GpuModel] = {model.name: model for model in (A100_40GB, A30_24GB)}
DEFAULT_MODEL = A100_40GB.name


def get_model(name: str) -> GpuModel:
    try:
        return MODELS[name]
    except KeyError:
        raise KeyError(f"unknown GPU model {name!r} (known: {', '.join(sorted(MODELS))})") from None


def parse_counts(text: str, model: GpuModel) -> dict[str, int]:
    """Parse ``3g.20gb=2,1g.5gb=1`` (a bare profile name means one) into a count dict."""
    counts: dict[str, int] = {}
    for part in filter(None, (piece.strip() for piece in text.split(","))):
        name, sep, number = part.partition("=")
        name = name.strip()
        model.profile(name)
        try:
            value = int(number) if sep else 1
        except ValueError:
            raise ValueError(f"bad count in {part!r}") from None
        if value < 0:
            raise ValueError(f"negative count in {part!r}")
        if value:
            counts[name] = counts.get(name, 0) + value
    return counts
