import csv
import io
import json

import pytest
import yaml

from migpack.k8s import demand_of
from migpack.placement import fits
from migpack.plan import PlanError, make_plan, make_replan, write_plan
from migpack.profiles import A100_40GB
from migpack.synth import generate

M = A100_40GB


@pytest.fixture(scope="module")
def data():
    return generate(13)


@pytest.fixture(scope="module")
def peak_plan(data):
    return make_plan(data.fleet, data.peak, demand_of(data.peak))


@pytest.fixture(scope="module")
def peak_replan(data):
    return make_replan(data.fleet, data.peak, demand_of(data.peak))


def test_every_replica_gets_a_device_of_its_profile_and_no_device_is_assigned_twice(
    data, peak_replan
):
    assignments = peak_replan.assignments
    assert len(assignments) == sum(demand_of(data.peak).values())
    slots = [(a.node, a.gpu, a.start) for a in assignments]
    assert len(set(slots)) == len(slots)
    profile_of = {s.name: s.per_replica[0][0] for s in data.peak}
    for a in assignments:
        assert a.profile == profile_of[a.service]
    per_service = {}
    for a in assignments:
        per_service[a.service] = per_service.get(a.service, 0) + 1
    assert per_service == {s.name: s.replicas for s in data.peak}


def test_assigned_start_slots_are_legal_for_their_profile(peak_replan):
    for a in peak_replan.assignments:
        assert a.start in M.profile(a.profile).starts


def test_mig_parted_files_parse_and_every_device_passes_the_placement_check(peak_replan, tmp_path):
    write_plan(peak_replan, tmp_path)
    files = sorted((tmp_path / "mig-parted").glob("*.yaml"))
    assert len(files) == 12
    devices_seen = 0
    for path in files:
        parsed = yaml.safe_load(path.read_text())
        assert parsed["version"] == "v1"
        ((name, entries),) = parsed["mig-configs"].items()
        assert name == f"migpack-{path.stem}"
        for entry in entries:
            for _ in entry["devices"]:
                devices_seen += 1
                if entry["mig-enabled"]:
                    assert fits(M, entry["mig-devices"]), entry
    assert devices_seen == 96


def test_label_plan_marks_only_changed_nodes_for_apply(peak_replan, tmp_path):
    write_plan(peak_replan, tmp_path)
    labels = json.loads((tmp_path / "labels.json").read_text())
    assert {row["label"] for row in labels} == {"nvidia.com/mig.config"}
    applied = sum(row["reconfigured_gpus"] for row in labels)
    assert applied == peak_replan.reconfigured
    for row in labels:
        assert (row["action"] == "apply") == (row["reconfigured_gpus"] > 0)


def test_identical_inputs_give_byte_identical_plan_files(data, peak_replan, tmp_path):
    again = make_replan(data.fleet, data.peak, demand_of(data.peak))
    a, b = tmp_path / "a", tmp_path / "b"
    write_plan(peak_replan, a)
    write_plan(again, b)
    names = sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file())
    assert names == sorted(p.relative_to(b) for p in b.rglob("*") if p.is_file())
    assert len(names) == 15
    for name in names:
        assert (a / name).read_bytes() == (b / name).read_bytes(), name


def test_assignments_csv_has_one_row_per_replica_device(peak_plan):
    from migpack.plan import assignments_csv

    rows = list(csv.reader(io.StringIO(assignments_csv(peak_plan))))
    assert rows[0] == ["namespace", "service", "replica", "profile", "node", "gpu", "start_slot"]
    assert len(rows) - 1 == len(peak_plan.assignments)


def test_plan_reports_bounds_and_optimum(peak_plan):
    assert peak_plan.bounds.best <= peak_plan.gpus <= peak_plan.baseline_gpus
    assert sum(1 for d in peak_plan.devices if d.used) == peak_plan.gpus


def test_unchanged_demand_replan_leaves_every_node_alone(data, tmp_path):
    plan = make_replan(data.fleet, data.offpeak, demand_of(data.offpeak))
    assert plan.reconfigured == 0
    write_plan(plan, tmp_path)
    labels = json.loads((tmp_path / "labels.json").read_text())
    assert {row["action"] for row in labels} == {"unchanged"}


def test_trap_plan_uses_ten_gpus_and_says_why(data):
    plan = make_plan(data.fleet, data.trap, demand_of(data.trap))
    assert plan.bounds.compute == 9
    assert plan.gpus == 10
    assert "4g.20gb" in plan.reason and "start" in plan.reason


def test_demand_beyond_the_fleet_is_a_plan_error(data):
    from migpack.k8s import Service

    huge = [Service("big", "ns", "t", 200, (("7g.40gb", 1),))]
    with pytest.raises(PlanError, match="fleet"):
        make_plan(data.fleet, huge, demand_of(huge))
