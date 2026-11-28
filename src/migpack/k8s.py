"""Kubernetes side: read Deployments and nodes, write mig-parted configs and label plans."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .placement import fits, layout_key
from .profiles import GpuModel, get_model

RESOURCE_PREFIX = "nvidia.com/mig-"
LABEL_KEY = "nvidia.com/mig.config"
CONFIG_PREFIX = "migpack-"


class InputError(ValueError):
    """Bad Deployment or node input; the message names the offending object."""


@dataclass(frozen=True)
class Service:
    name: str
    namespace: str
    team: str
    replicas: int
    per_replica: tuple[tuple[str, int], ...]  # (profile, MIG devices one replica requests)

    @property
    def key(self) -> tuple[str, str]:
        return (self.namespace, self.name)


@dataclass(frozen=True)
class Node:
    name: str
    gpus: int
    current: tuple[dict[str, int], ...] = field(default=())  # per device; {} means no MIG


@dataclass(frozen=True)
class Fleet:
    model: GpuModel
    nodes: tuple[Node, ...]

    @property
    def total_gpus(self) -> int:
        return sum(node.gpus for node in self.nodes)


# ------------------------------------------------------------------ Deployments


def parse_deployments(text: str, model: GpuModel) -> list[Service]:
    """Read every Deployment that requests ``nvidia.com/mig-<profile>`` devices."""
    services: list[Service] = []
    for doc in yaml.safe_load_all(text):
        if not isinstance(doc, dict) or doc.get("kind") != "Deployment":
            continue
        meta = doc.get("metadata") or {}
        name = meta.get("name")
        if not name:
            raise InputError("a Deployment has no metadata.name")
        namespace = meta.get("namespace", "default")
        team = (meta.get("labels") or {}).get("team", namespace)
        replicas = (doc.get("spec") or {}).get("replicas", 1)
        if not isinstance(replicas, int) or replicas < 0:
            raise InputError(f"Deployment {name}: replicas must be a non-negative integer")
        requests: dict[str, int] = {}
        pod = ((doc.get("spec") or {}).get("template") or {}).get("spec") or {}
        for container in pod.get("containers") or []:
            resources = container.get("resources") or {}
            merged = {**(resources.get("requests") or {}), **(resources.get("limits") or {})}
            for key, quantity in merged.items():
                if not str(key).startswith(RESOURCE_PREFIX):
                    continue
                profile = str(key)[len(RESOURCE_PREFIX) :]
                try:
                    model.profile(profile)
                    amount = int(quantity)
                except (KeyError, ValueError) as exc:
                    raise InputError(f"Deployment {name}: bad resource {key!r}: {exc}") from exc
                requests[profile] = requests.get(profile, 0) + amount
        if requests and replicas:
            services.append(
                Service(name, namespace, team, replicas, tuple(sorted(requests.items())))
            )
    services.sort(key=lambda s: s.key)
    return services


def load_deployments(path: Path, model: GpuModel) -> list[Service]:
    return parse_deployments(path.read_text(encoding="utf-8"), model)


def demand_of(services: Iterable[Service]) -> dict[str, int]:
    """Total MIG devices needed per profile."""
    demand: dict[str, int] = {}
    for svc in services:
        for profile, per_replica in svc.per_replica:
            demand[profile] = demand.get(profile, 0) + svc.replicas * per_replica
    return dict(sorted(demand.items()))


def render_deployments(services: Iterable[Service]) -> str:
    """Deployment manifests for the services, as multi-document YAML."""
    docs = []
    for svc in services:
        limits = {f"{RESOURCE_PREFIX}{p}": n for p, n in svc.per_replica}
        docs.append(
            {
                "apiVersion": "apps/v1",
                "kind": "Deployment",
                "metadata": {
                    "name": svc.name,
                    "namespace": svc.namespace,
                    "labels": {"team": svc.team},
                },
                "spec": {
                    "replicas": svc.replicas,
                    "selector": {"matchLabels": {"app": svc.name}},
                    "template": {
                        "metadata": {"labels": {"app": svc.name}},
                        "spec": {
                            "containers": [
                                {
                                    "name": "server",
                                    "image": f"registry.example.com/{svc.team}/{svc.name}:1.0",
                                    "resources": {"limits": limits},
                                }
                            ]
                        },
                    },
                },
            }
        )
    return yaml.safe_dump_all(docs, sort_keys=False)


# ------------------------------------------------------------------ nodes


def parse_fleet(text: str) -> Fleet:
    data = yaml.safe_load(text)
    if not isinstance(data, dict) or "nodes" not in data:
        raise InputError("nodes file needs a top-level 'nodes' list")
    model = get_model(data.get("model", "A100-40GB"))
    nodes: list[Node] = []
    for entry in data["nodes"]:
        name, gpus = entry.get("name"), entry.get("gpus")
        if not name or not isinstance(gpus, int) or gpus < 1:
            raise InputError(f"node entry needs a name and a positive gpus count: {entry!r}")
        current = tuple(dict(c or {}) for c in entry.get("current") or [])
        if current and len(current) != gpus:
            raise InputError(f"node {name}: 'current' lists {len(current)} devices for {gpus} GPUs")
        for index, counts in enumerate(current):
            for profile in counts:
                model.profile(profile)
            if counts and not fits(model, counts):
                raise InputError(f"node {name} gpu {index}: current layout {counts} is not legal")
        nodes.append(Node(str(name), gpus, current))
    names = [n.name for n in nodes]
    if len(set(names)) != len(names):
        raise InputError("node names must be unique")
    return Fleet(model, tuple(sorted(nodes, key=lambda n: n.name)))


def load_fleet(path: Path) -> Fleet:
    return parse_fleet(path.read_text(encoding="utf-8"))


def render_fleet(fleet: Fleet) -> str:
    nodes = []
    for node in fleet.nodes:
        entry: dict = {"name": node.name, "gpus": node.gpus}
        if node.current:
            entry["current"] = [dict(sorted(c.items())) for c in node.current]
        nodes.append(entry)
    return yaml.safe_dump({"model": fleet.model.name, "nodes": nodes}, sort_keys=False)


def current_layouts(fleet: Fleet) -> list[tuple[str, int, tuple[int, ...] | None]]:
    """(node, device index, layout key or None) in node/device order."""
    out = []
    for node in fleet.nodes:
        for index in range(node.gpus):
            counts = node.current[index] if node.current else {}
            out.append((node.name, index, layout_key(fleet.model, counts) if counts else None))
    return out


# ------------------------------------------------------------------ mig-parted


def config_name(node: str) -> str:
    return f"{CONFIG_PREFIX}{node}"


def mig_parted_config(node: str, device_counts: Mapping[int, Mapping[str, int] | None]) -> dict:
    """A mig-parted ``v1`` config for one node; devices sharing a layout are grouped."""
    entries: list[dict] = []
    groups: dict[tuple, list[int]] = {}
    for index in sorted(device_counts):
        counts = device_counts[index]
        key = tuple(sorted(counts.items())) if counts else ()
        groups.setdefault(key, []).append(index)
    for key, devices in sorted(groups.items(), key=lambda kv: kv[1][0]):
        if key:
            entries.append({"devices": devices, "mig-enabled": True, "mig-devices": dict(key)})
        else:
            entries.append({"devices": devices, "mig-enabled": False})
    return {"version": "v1", "mig-configs": {config_name(node): entries}}


def render_mig_parted(config: dict) -> str:
    return yaml.safe_dump(config, sort_keys=False, default_flow_style=None)
