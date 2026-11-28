import pytest
import yaml

from migpack.k8s import (
    InputError,
    demand_of,
    mig_parted_config,
    parse_deployments,
    parse_fleet,
    render_deployments,
    render_fleet,
    render_mig_parted,
)
from migpack.profiles import A30_24GB, A100_40GB
from migpack.synth import generate

M = A100_40GB

DEPLOYMENT = """
apiVersion: apps/v1
kind: Deployment
metadata: {name: embed, namespace: search, labels: {team: retrieval}}
spec:
  replicas: 3
  template:
    spec:
      containers:
        - name: a
          resources: {limits: {nvidia.com/mig-1g.5gb: 1, cpu: "2"}}
        - name: b
          resources: {requests: {nvidia.com/mig-1g.5gb: 1}}
---
apiVersion: v1
kind: Service
metadata: {name: not-a-deployment}
---
apiVersion: apps/v1
kind: Deployment
metadata: {name: cpu-only}
spec:
  replicas: 5
  template: {spec: {containers: [{name: c, resources: {limits: {cpu: "1"}}}]}}
"""


def test_parse_deployments_reads_mig_requests_only():
    services = parse_deployments(DEPLOYMENT, M)
    assert len(services) == 1
    svc = services[0]
    assert (svc.name, svc.namespace, svc.team, svc.replicas) == ("embed", "search", "retrieval", 3)
    assert svc.per_replica == (("1g.5gb", 2),)
    assert demand_of(services) == {"1g.5gb": 6}


def test_unknown_profile_for_the_model_is_rejected_with_the_deployment_name():
    text = DEPLOYMENT.replace("mig-1g.5gb: 1, cpu", "mig-9g.99gb: 1, cpu")
    with pytest.raises(InputError, match="embed"):
        parse_deployments(text, M)
    with pytest.raises(InputError, match="1g.5gb"):
        parse_deployments(DEPLOYMENT, A30_24GB)


def test_negative_replicas_are_rejected():
    with pytest.raises(InputError, match="replicas"):
        parse_deployments(DEPLOYMENT.replace("replicas: 3", "replicas: -1"), M)


def test_rendered_deployments_parse_back_to_the_same_services():
    data = generate(13)
    assert parse_deployments(render_deployments(data.peak), M) == data.peak


def test_fleet_round_trip_and_illegal_current_layout():
    fleet = generate(13).fleet
    assert parse_fleet(render_fleet(fleet)) == fleet
    bad = {
        "model": "A100-40GB",
        "nodes": [{"name": "n1", "gpus": 1, "current": [{"3g.20gb": 2, "1g.5gb": 1}]}],
    }
    with pytest.raises(InputError, match="not legal"):
        parse_fleet(yaml.safe_dump(bad))


def test_fleet_needs_unique_nodes_and_matching_current_length():
    dup = {"nodes": [{"name": "n", "gpus": 1}, {"name": "n", "gpus": 1}]}
    with pytest.raises(InputError, match="unique"):
        parse_fleet(yaml.safe_dump(dup))
    short = {"nodes": [{"name": "n", "gpus": 2, "current": [{}]}]}
    with pytest.raises(InputError, match="lists 1 devices"):
        parse_fleet(yaml.safe_dump(short))


def test_mig_parted_config_groups_devices_with_equal_layouts():
    config = mig_parted_config(
        "n1",
        {0: {"4g.20gb": 1, "3g.20gb": 1}, 1: {"4g.20gb": 1, "3g.20gb": 1}, 2: None},
    )
    parsed = yaml.safe_load(render_mig_parted(config))
    assert parsed["version"] == "v1"
    entries = parsed["mig-configs"]["migpack-n1"]
    assert entries[0] == {
        "devices": [0, 1],
        "mig-enabled": True,
        "mig-devices": {"3g.20gb": 1, "4g.20gb": 1},
    }
    assert entries[1] == {"devices": [2], "mig-enabled": False}
