"""Seeded demand and fleet generator.

Synthetic data only. The fleet is 12 nodes x 8 A100-40GB. There are 18 inference services
from three teams. Two patterns are planted so the planner has something to recover:

* ``trap``: a capacity drill whose compute-slice bound is 9 GPUs while placement needs 10.
* a fleet whose current layouts (the off-peak optimum) were scattered across devices, so a
  re-solve that deals layouts out in catalogue order reconfigures most GPUs while the
  churn-aware plan reconfigures only a handful. The peak is not a hand-placed pattern: each
  service gains a seeded random 0..step replicas (step 3, 2, 1, 1, 0 by profile size).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

from .k8s import Fleet, Node, Service, demand_of, render_deployments, render_fleet
from .placement import layout_dict
from .profiles import A100_40GB, GpuModel
from .solve import solve

NODES = 12
GPUS_PER_NODE = 8

# (name, team, profile, off-peak replica range)
CATALOG: tuple[tuple[str, str, str, tuple[int, int]], ...] = (
    ("search-embed-query", "search", "1g.5gb", (14, 28)),
    ("search-embed-doc", "search", "1g.5gb", (14, 28)),
    ("search-embed-multilingual", "search", "1g.5gb", (8, 16)),
    ("assistant-embed-memory", "assistant", "1g.5gb", (8, 16)),
    ("assistant-embed-intent", "assistant", "1g.5gb", (10, 20)),
    ("platform-embed-code", "platform", "1g.5gb", (8, 16)),
    ("platform-embed-logs", "platform", "1g.5gb", (6, 12)),
    ("search-rerank-web", "search", "2g.10gb", (8, 16)),
    ("search-rerank-product", "search", "2g.10gb", (6, 12)),
    ("assistant-rerank-memory", "assistant", "2g.10gb", (6, 12)),
    ("platform-rerank-code", "platform", "2g.10gb", (4, 10)),
    ("search-llm-rewrite-7b", "search", "3g.20gb", (8, 14)),
    ("assistant-llm-chat-13b", "assistant", "4g.20gb", (8, 14)),
    ("assistant-llm-tools-13b", "assistant", "4g.20gb", (8, 12)),
    ("platform-llm-code-7b", "platform", "3g.20gb", (8, 14)),
    ("platform-llm-summarize-7b", "platform", "3g.20gb", (6, 12)),
    ("assistant-llm-reason-13b", "assistant", "4g.20gb", (8, 12)),
    ("platform-batch-forecast", "platform", "7g.40gb", (2, 4)),
)

TRAP: tuple[tuple[str, str, str, int], ...] = (
    ("drill-llm-chat", "assistant", "4g.20gb", 7),
    ("drill-llm-summarize", "platform", "3g.20gb", 7),
    ("drill-rerank", "search", "2g.10gb", 7),
)


@dataclass(frozen=True)
class SynthData:
    model: GpuModel
    fleet: Fleet
    offpeak: list[Service]
    peak: list[Service]
    trap: list[Service]


def node_name(index: int) -> str:
    return f"gpu-node-{index + 1:02d}"


def _services(rows) -> list[Service]:
    return sorted(
        (
            Service(name, team, team, replicas, ((profile, 1),))
            for name, team, profile, replicas in rows
        ),
        key=lambda s: s.key,
    )


def generate(seed: int, model: GpuModel = A100_40GB) -> SynthData:
    rng = random.Random(seed)
    offpeak_rows = []
    for name, team, profile, (low, high) in CATALOG:
        offpeak_rows.append((name, team, profile, rng.randint(low, high)))
    # Peak: every service gains a seeded random number of replicas (daytime traffic).
    peak_rows = []
    for name, team, profile, replicas in offpeak_rows:
        step = {"1g.5gb": 3, "2g.10gb": 2, "3g.20gb": 1, "4g.20gb": 1, "7g.40gb": 0}[profile]
        peak_rows.append((name, team, profile, replicas + rng.randint(0, step)))
    offpeak, peak = _services(offpeak_rows), _services(peak_rows)
    trap = _services([(n, t, p, r) for n, t, p, r in TRAP])
    return SynthData(model, _fleet(seed, model, offpeak), offpeak, peak, trap)


def _fleet(seed: int, model: GpuModel, offpeak: list[Service]) -> Fleet:
    """Current layouts: the off-peak optimum, scattered over devices as organic growth leaves it."""
    rng = random.Random(f"fleet-{seed}")
    solution = solve(model, demand_of(offpeak))
    assert solution is not None
    layouts = solution.layouts(model)
    total = NODES * GPUS_PER_NODE
    slots: list[dict[str, int]] = [layout_dict(model, layout) for layout in layouts]
    slots.extend({} for _ in range(total - len(slots)))
    rng.shuffle(slots)
    nodes = []
    for n in range(NODES):
        current = tuple(slots[n * GPUS_PER_NODE : (n + 1) * GPUS_PER_NODE])
        nodes.append(Node(node_name(n), GPUS_PER_NODE, current))
    return Fleet(model, tuple(nodes))


def write_synth(data: SynthData, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    files = {
        "deployments-offpeak.yaml": render_deployments(data.offpeak),
        "deployments-peak.yaml": render_deployments(data.peak),
        "deployments-trap.yaml": render_deployments(data.trap),
        "nodes.yaml": render_fleet(data.fleet),
    }
    paths = []
    for name, text in files.items():
        path = out / name
        path.write_text(text, encoding="utf-8", newline="\n")
        paths.append(path)
    return paths
