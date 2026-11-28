"""Command line interface: check, catalog, plan, replan, synth."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .k8s import Fleet, InputError, Service, demand_of, load_deployments, load_fleet
from .placement import catalogue, layout_label, place, render_slots
from .plan import FleetPlan, PlanError, layouts_table, make_plan, make_replan, write_plan
from .profiles import DEFAULT_MODEL, MODELS, GpuModel, get_model, parse_counts
from .synth import generate, write_synth

SCENARIOS = ("peak", "offpeak", "trap")


def _fmt_demand(demand: dict[str, int]) -> str:
    return ", ".join(f"{name} x{n}" for name, n in demand.items()) or "(none)"


def cmd_check(args: argparse.Namespace) -> int:
    model = get_model(args.model)
    counts = parse_counts(args.counts, model)
    compute = sum(model.profile(name).compute * n for name, n in counts.items())
    memory = sum(model.profile(name).size * n for name, n in counts.items())
    print(f"{model.name}: {_fmt_demand(counts)}")
    print(
        f"compute slices {compute} of {model.compute_slices}, "
        f"memory slots {memory} of {model.slots}"
    )
    result = place(model, counts)
    if result.fits:
        print("fits on one GPU:")
        print(render_slots(model, result))
        return 0
    if compute <= model.compute_slices:
        print(
            f"does not fit on one GPU although the compute slices sum to "
            f"{compute} of {model.compute_slices}"
        )
    else:
        print(f"does not fit on one GPU: {compute} compute slices exceed {model.compute_slices}")
    print(result.explain(model))
    return 1


def cmd_catalog(args: argparse.Namespace) -> int:
    model = get_model(args.model)
    layouts = catalogue(model)
    print(f"{model.name}: {len(layouts)} maximal layouts (no profile can be added to any)")
    for layout in layouts:
        print(f"  {layout_label(model, layout)}")
    return 0


def _load_inputs(args: argparse.Namespace) -> tuple[GpuModel, Fleet, list[Service]]:
    if args.seed is not None:
        data = generate(args.seed)
        services = {"peak": data.peak, "offpeak": data.offpeak, "trap": data.trap}[args.scenario]
        return data.model, data.fleet, services
    if not (args.deployments and args.nodes):
        raise InputError("give --seed N, or both --deployments FILE and --nodes FILE")
    fleet = load_fleet(Path(args.nodes))
    return fleet.model, fleet, load_deployments(Path(args.deployments), fleet.model)


def _print_plan(plan: FleetPlan, label: str) -> None:
    model = plan.model
    print(
        f"{model.name}, {label}: {len(plan.assignments)} MIG devices requested "
        f"across {len({(a.namespace, a.service) for a in plan.assignments})} services"
    )
    print(f"demand: {_fmt_demand(plan.demand)}")
    print(
        f"lower bounds: compute slices {plan.bounds.compute}, memory slots {plan.bounds.memory}, "
        f"LP relaxation {plan.bounds.lp}"
    )
    print(f"optimum: {plan.gpus} GPUs (first-fit-decreasing baseline {plan.baseline_gpus})")
    print("GPUs by layout:")
    for count, text in layouts_table(plan):
        print(f"  {count:>3} x {text}")
    print(f"binding reason: {plan.reason}")


def cmd_plan(args: argparse.Namespace) -> int:
    _, fleet, services = _load_inputs(args)
    plan = make_plan(fleet, services, demand_of(services))
    _print_plan(plan, f"scenario {args.scenario}" if args.seed is not None else "plan")
    if args.out:
        write_plan(plan, Path(args.out))
        print(f"wrote plan to {args.out}")
    return 0


def cmd_replan(args: argparse.Namespace) -> int:
    if not args.current:
        raise InputError("replan needs --current: it plans from the fleet's current layouts")
    _, fleet, services = _load_inputs(args)
    if not any(node.current for node in fleet.nodes):
        raise InputError("the nodes carry no current layouts")
    plan = make_replan(fleet, services, demand_of(services))
    _print_plan(plan, f"scenario {args.scenario}" if args.seed is not None else "re-plan")
    changed = sum(
        1 for n in fleet.nodes if any(d.reconfigured for d in plan.devices if d.node == n.name)
    )
    print(f"GPUs kept on their current layout: {plan.kept} of {plan.gpus}")
    print(f"GPUs reconfigured: {plan.reconfigured}, on {changed} of {len(fleet.nodes)} nodes")
    print(
        f"naive re-solve (layouts dealt out in catalogue order, current layouts ignored): "
        f"{plan.naive_gpus} GPUs, reconfigures {plan.naive_reconfigured}"
    )
    if args.out:
        write_plan(plan, Path(args.out))
        print(f"wrote plan to {args.out}")
    return 0


def cmd_synth(args: argparse.Namespace) -> int:
    data = generate(args.seed)
    for path in write_synth(data, Path(args.out)):
        print(f"wrote {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="migpack", description=__doc__)
    parser.add_argument("--version", action="version", version=f"migpack {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="does a profile mix fit on one GPU?")
    check.add_argument("counts", help="e.g. 3g.20gb=2,1g.5gb=1")
    check.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(MODELS))
    check.set_defaults(func=cmd_check)

    cat = sub.add_parser("catalog", help="list the maximal layouts of a GPU model")
    cat.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(MODELS))
    cat.set_defaults(func=cmd_catalog)

    for name, func, help_text in (
        ("plan", cmd_plan, "minimum-GPU layout plan for a demand"),
        ("replan", cmd_replan, "minimum-GPU plan that keeps as many GPUs as possible"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--seed", type=int, help="use the seeded synthetic fleet and services")
        p.add_argument(
            "--scenario",
            choices=SCENARIOS,
            default="peak",
            help="demand of the synthetic data; only used with --seed (ignored with files)",
        )
        p.add_argument("--deployments", help="Deployment manifests (multi-document YAML)")
        p.add_argument("--nodes", help="node list with GPU counts and current layouts")
        p.add_argument("--out", help="directory for plan.json, mig-parted configs, labels")
        if name == "replan":
            p.add_argument("--current", action="store_true", help="start from current layouts")
        p.set_defaults(func=func)

    synth = sub.add_parser("synth", help="write a seeded synthetic fleet and demand")
    synth.add_argument("--seed", type=int, default=13)
    synth.add_argument("--out", required=True)
    synth.set_defaults(func=cmd_synth)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (InputError, PlanError, KeyError, ValueError) as exc:
        message = exc.args[0] if isinstance(exc, KeyError) and exc.args else exc
        print(f"migpack: error: {message}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
