"""Turn a layout solution into per-device configs, label plans and replica assignments."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .bounds import Bounds, lower_bounds
from .explain import binding_reason
from .k8s import (
    LABEL_KEY,
    Fleet,
    Service,
    config_name,
    current_layouts,
    mig_parted_config,
    render_mig_parted,
)
from .placement import Instance, Layout, layout_dict, layout_label, place
from .profiles import GpuModel
from .solve import Solution, first_fit_decreasing, layouts_by_count, solve, solve_churn_aware


@dataclass(frozen=True)
class Device:
    node: str
    index: int
    previous: Layout | None
    layout: Layout | None  # None: device is not used by the plan and is left as it is
    kept: bool  # used and still on its previous layout

    @property
    def used(self) -> bool:
        return self.layout is not None

    @property
    def reconfigured(self) -> bool:
        return self.used and not self.kept


@dataclass(frozen=True)
class Assignment:
    namespace: str
    service: str
    replica: int
    profile: str
    node: str
    gpu: int
    start: int


class PlanError(RuntimeError):
    pass


def assign_devices(fleet: Fleet, solution: Solution, *, keep_current: bool) -> list[Device]:
    """Map the solution's layouts onto physical devices in node/device order.

    With ``keep_current`` the GPUs the solution keeps stay where they are; the remaining
    layouts, in catalogue order, go to the other devices in order. Without it every layout
    is dealt out in catalogue order over the devices, ignoring what they carry (the naive
    re-solve), and a device counts as kept only if it happens to receive its current
    layout. A naive that first matched layouts to the devices already carrying them would
    reconfigure fewer GPUs than this one.
    """
    model = fleet.model
    layouts = solution.columns(model)
    if solution.gpus > fleet.total_gpus:
        raise PlanError(f"plan needs {solution.gpus} GPUs but the fleet has {fleet.total_gpus}")
    slots = current_layouts(fleet)
    chosen: dict[int, Layout] = {}
    kept_flags: dict[int, bool] = {}
    remaining = list(solution.counts)
    if keep_current:
        for li, layout in enumerate(layouts):
            budget = solution.kept[li] if solution.kept else 0
            for position, (_, _, prev) in enumerate(slots):
                if budget == 0:
                    break
                if prev == layout and position not in chosen:
                    chosen[position] = layout
                    kept_flags[position] = True
                    budget -= 1
                    remaining[li] -= 1
    queue = [layouts[li] for li in range(len(layouts)) for _ in range(remaining[li])]
    free = (p for p in range(len(slots)) if p not in chosen)
    for layout in queue:
        position = next(free)
        chosen[position] = layout
        kept_flags[position] = slots[position][2] == layout
    devices = []
    for position, (node, index, prev) in enumerate(slots):
        layout = chosen.get(position)
        devices.append(Device(node, index, prev, layout, kept_flags.get(position, False)))
    return devices


def assign_replicas(
    model: GpuModel, devices: Sequence[Device], services: Sequence[Service]
) -> list[Assignment]:
    """Give every requested MIG device of every replica a concrete instance; none twice."""
    pools: dict[str, list[tuple[str, int, Instance]]] = {}
    for device in devices:
        if device.layout is None:
            continue
        placed = place(model, layout_dict(model, device.layout))
        for instance in placed.instances:
            pools.setdefault(instance.profile, []).append((device.node, device.index, instance))
    cursor = dict.fromkeys(pools, 0)
    out: list[Assignment] = []
    for svc in sorted(services, key=lambda s: s.key):
        for replica in range(svc.replicas):
            for profile, per_replica in svc.per_replica:
                for _ in range(per_replica):
                    pool = pools.get(profile, [])
                    if cursor.get(profile, 0) >= len(pool):
                        raise PlanError(f"no free {profile} instance for {svc.name}/{replica}")
                    node, gpu, instance = pool[cursor[profile]]
                    cursor[profile] += 1
                    out.append(
                        Assignment(
                            svc.namespace, svc.name, replica, profile, node, gpu, instance.start
                        )
                    )
    return out


@dataclass(frozen=True)
class FleetPlan:
    fleet: Fleet
    demand: dict[str, int]
    bounds: Bounds
    solution: Solution
    devices: list[Device]
    assignments: list[Assignment]
    baseline_gpus: int
    reason: str
    # re-plan only
    naive_gpus: int | None = None
    naive_reconfigured: int | None = None

    @property
    def model(self) -> GpuModel:
        return self.fleet.model

    @property
    def gpus(self) -> int:
        return self.solution.gpus

    @property
    def kept(self) -> int:
        return sum(1 for d in self.devices if d.used and d.kept)

    @property
    def reconfigured(self) -> int:
        return sum(1 for d in self.devices if d.reconfigured)


def _prepare(fleet: Fleet, services: Sequence[Service], demand: Mapping[str, int]):
    bounds = lower_bounds(fleet.model, demand)
    base = solve(fleet.model, demand, max_gpus=fleet.total_gpus)
    if base is None:
        raise PlanError(
            f"demand needs more than the fleet's {fleet.total_gpus} GPUs "
            f"(lower bound {bounds.best})"
        )
    return bounds, base


def make_plan(fleet: Fleet, services: Sequence[Service], demand: Mapping[str, int]) -> FleetPlan:
    """Minimum-GPU plan, dealt out to devices in order (current layouts ignored)."""
    model = fleet.model
    bounds, solution = _prepare(fleet, services, demand)
    devices = assign_devices(fleet, solution, keep_current=False)
    return FleetPlan(
        fleet=fleet,
        demand=dict(demand),
        bounds=bounds,
        solution=solution,
        devices=devices,
        assignments=assign_replicas(model, devices, services),
        baseline_gpus=len(first_fit_decreasing(model, demand)),
        reason=binding_reason(model, demand, solution.gpus),
    )


def make_replan(fleet: Fleet, services: Sequence[Service], demand: Mapping[str, int]) -> FleetPlan:
    """Minimum GPUs first, then the most GPUs left on their current layout."""
    model = fleet.model
    bounds, naive = _prepare(fleet, services, demand)
    counts: dict[Layout, int] = {}
    for _, _, prev in current_layouts(fleet):
        if prev is not None:
            counts[prev] = counts.get(prev, 0) + 1
    solution = solve_churn_aware(model, demand, counts, max_gpus=fleet.total_gpus)
    assert solution is not None  # feasible, checked by _prepare
    naive_devices = assign_devices(fleet, naive, keep_current=False)
    devices = assign_devices(fleet, solution, keep_current=True)
    return FleetPlan(
        fleet=fleet,
        demand=dict(demand),
        bounds=bounds,
        solution=solution,
        devices=devices,
        assignments=assign_replicas(model, devices, services),
        baseline_gpus=len(first_fit_decreasing(model, demand)),
        reason=binding_reason(model, demand, solution.gpus),
        naive_gpus=naive.gpus,
        naive_reconfigured=sum(1 for d in naive_devices if d.reconfigured),
    )


# ------------------------------------------------------------------ outputs


def device_counts(plan: FleetPlan, node: str) -> dict[int, dict[str, int] | None]:
    """What each device of a node should be set to; unused devices keep their current layout."""
    model = plan.model
    out: dict[int, dict[str, int] | None] = {}
    for device in plan.devices:
        if device.node != node:
            continue
        layout = device.layout if device.used else device.previous
        out[device.index] = layout_dict(model, layout) if layout else None
    return out


def node_changed(plan: FleetPlan, node: str) -> bool:
    return any(d.reconfigured for d in plan.devices if d.node == node)


def label_plan(plan: FleetPlan) -> list[dict]:
    return [
        {
            "node": node.name,
            "label": LABEL_KEY,
            "value": config_name(node.name),
            "action": "apply" if node_changed(plan, node.name) else "unchanged",
            "reconfigured_gpus": sum(
                1 for d in plan.devices if d.node == node.name and d.reconfigured
            ),
        }
        for node in plan.fleet.nodes
    ]


def summary(plan: FleetPlan) -> dict:
    model = plan.model
    return {
        "model": model.name,
        "demand": dict(sorted(plan.demand.items())),
        "bounds": {
            "compute_slices": plan.bounds.compute,
            "memory_slots": plan.bounds.memory,
            "lp_relaxation": plan.bounds.lp,
        },
        "optimum_gpus": plan.gpus,
        "first_fit_decreasing_gpus": plan.baseline_gpus,
        "binding_reason": plan.reason,
        "layouts": [
            {"layout": layout_dict(model, layout), "gpus": n}
            for layout, n in layouts_by_count(model, plan.solution)
        ],
        "kept_gpus": plan.kept,
        "reconfigured_gpus": plan.reconfigured,
        "naive_gpus": plan.naive_gpus,
        "naive_reconfigured_gpus": plan.naive_reconfigured,
        "devices": [
            {
                "node": d.node,
                "gpu": d.index,
                "layout": layout_dict(model, d.layout) if d.layout else None,
                "previous": layout_dict(model, d.previous) if d.previous else None,
                "status": "kept" if d.used and d.kept else "reconfigured" if d.used else "unused",
            }
            for d in plan.devices
        ],
    }


def assignments_csv(plan: FleetPlan) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["namespace", "service", "replica", "profile", "node", "gpu", "start_slot"])
    for a in plan.assignments:
        writer.writerow([a.namespace, a.service, a.replica, a.profile, a.node, a.gpu, a.start])
    return buffer.getvalue()


def write_plan(plan: FleetPlan, out: Path) -> list[Path]:
    """Write plan.json, labels.json, assignments.csv and one mig-parted file per node."""
    (out / "mig-parted").mkdir(parents=True, exist_ok=True)
    written = []

    def put(path: Path, text: str) -> None:
        path.write_text(text, encoding="utf-8", newline="\n")
        written.append(path)

    put(out / "plan.json", json.dumps(summary(plan), indent=2, sort_keys=True) + "\n")
    put(out / "labels.json", json.dumps(label_plan(plan), indent=2, sort_keys=True) + "\n")
    put(out / "assignments.csv", assignments_csv(plan))
    for node in plan.fleet.nodes:
        config = mig_parted_config(node.name, device_counts(plan, node.name))
        put(out / "mig-parted" / f"{node.name}.yaml", render_mig_parted(config))
    return written


def layouts_table(plan: FleetPlan) -> list[tuple[int, str]]:
    return [
        (n, layout_label(plan.model, layout))
        for layout, n in layouts_by_count(plan.model, plan.solution)
    ]
