import re

import pytest
import yaml

from migpack.cli import main


def run(capsys, *argv):
    code = main(list(argv))
    captured = capsys.readouterr()
    text = re.sub(r"\x1b\[[0-9;]*m", "", captured.out)
    return code, re.sub(r"[ \t]+", " ", text), captured.err


def test_check_reports_the_failed_placement(capsys):
    code, out, _ = run(capsys, "check", "3g.20gb=2,1g.5gb=1")
    assert code == 1
    assert "compute slices 7 of 7" in out
    assert "does not fit on one GPU although the compute slices sum to 7 of 7" in out
    assert "1g.5gb has no free start slot" in out


def test_check_prints_the_slot_picture_when_it_fits(capsys):
    code, out, _ = run(capsys, "check", "3g.20gb,2g.10gb,1g.5gb=2")
    assert code == 0
    assert "fits on one GPU" in out
    assert "3g.20gb ....#### start 4" in out


def test_check_a30(capsys):
    code, _, _ = run(capsys, "check", "--model", "A30-24GB", "2g.12gb=2")
    assert code == 0


def test_catalog_lists_every_maximal_layout(capsys):
    code, out, _ = run(capsys, "catalog")
    assert code == 0
    first = out.splitlines()[0]
    count = int(re.search(r": (\d+) maximal", first).group(1))
    assert len(out.splitlines()) == count + 1


def test_plan_seed_13_trap_prints_bounds_optimum_and_reason(capsys):
    code, out, _ = run(capsys, "plan", "--seed", "13", "--scenario", "trap")
    assert code == 0
    assert "compute slices 9" in out
    assert "optimum: 10 GPUs" in out
    assert "binding reason: slice arithmetic says 9 GPUs but placement needs 10" in out
    assert "4g.20gb may only start at slot {0} so at most 1 fit per GPU" in out


def test_replan_prints_kept_reconfigured_and_naive_comparison(capsys, tmp_path):
    code, out, _ = run(capsys, "replan", "--seed", "13", "--current", "--out", str(tmp_path))
    assert code == 0
    kept = int(re.search(r"kept on their current layout: (\d+) of (\d+)", out).group(1))
    reconf = int(re.search(r"GPUs reconfigured: (\d+)", out).group(1))
    naive = int(re.search(r"reconfigures (\d+)", out).group(1))
    assert reconf <= 6 < naive
    assert kept > 0
    assert (
        yaml.safe_load((tmp_path / "mig-parted" / "gpu-node-01.yaml").read_text())["version"]
        == "v1"
    )


def test_synth_writes_inputs_that_plan_accepts(capsys, tmp_path):
    code, _, _ = run(capsys, "synth", "--seed", "13", "--out", str(tmp_path))
    assert code == 0
    code, out, _ = run(
        capsys,
        "replan",
        "--current",
        "--deployments",
        str(tmp_path / "deployments-peak.yaml"),
        "--nodes",
        str(tmp_path / "nodes.yaml"),
    )
    assert code == 0
    assert "GPUs reconfigured:" in out


def test_errors_exit_2_with_a_message(capsys):
    code, _, err = run(capsys, "check", "9g.99gb=1")
    assert code == 2 and "9g.99gb" in err
    code, _, err = run(capsys, "plan")
    assert code == 2 and "--seed" in err
    code, _, err = run(capsys, "replan", "--seed", "13")
    assert code == 2 and "--current" in err


def test_unknown_command_is_a_usage_error():
    with pytest.raises(SystemExit):
        main(["nope"])
