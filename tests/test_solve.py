import random

import pytest

from helpers import exhaustive_min_gpus
from migpack.bounds import lower_bounds
from migpack.explain import binding_profiles, binding_reason
from migpack.k8s import demand_of
from migpack.placement import catalogue, layout_dict
from migpack.profiles import A100_40GB
from migpack.solve import (
    covers,
    first_fit_decreasing,
    solve,
    solve_churn_aware,
)
from migpack.synth import TRAP, generate

M = A100_40GB
TRAP_DEMAND = {"4g.20gb": 7, "3g.20gb": 7, "2g.10gb": 7}


def small_demand(rng: random.Random) -> dict[str, int]:
    layouts = catalogue(M)
    demand: dict[str, int] = {}
    for layout in rng.sample(layouts, rng.randint(1, 4)):
        for name, n in layout_dict(M, layout).items():
            take = rng.randint(0, n)
            demand[name] = demand.get(name, 0) + take
    return {k: v for k, v in demand.items() if v} or {"1g.5gb": 1}


def test_milp_matches_exhaustive_search_on_100_seeded_small_demands():
    rng = random.Random(2024)
    for _ in range(100):
        demand = small_demand(rng)
        solution = solve(M, demand)
        assert solution is not None
        assert solution.gpus <= 4
        assert solution.gpus == exhaustive_min_gpus(M, demand, 4), demand
        assert covers(M, solution, demand)


def test_trap_slice_bound_is_9_but_optimum_is_10():
    assert demand_of(generate(13).trap) == TRAP_DEMAND
    bounds = lower_bounds(M, TRAP_DEMAND)
    assert bounds.compute == 9
    assert solve(M, TRAP_DEMAND).gpus == 10
    assert solve(M, TRAP_DEMAND, max_gpus=9) is None
    assert bounds.lp == 10  # the LP relaxation already proves slice arithmetic is wrong


def test_binding_reason_names_the_start_slot_limit():
    assert binding_profiles(M, TRAP_DEMAND, 10) == ("4g.20gb", "3g.20gb", "2g.10gb")
    reason = binding_reason(M, TRAP_DEMAND, 10)
    assert "4g.20gb may only start at slot {0} so at most 1 fit per GPU" in reason
    assert "9 GPUs is infeasible" in reason
    # each profile alone needs fewer GPUs than the set does together; the text says so
    assert "(7 requested, 7 GPUs on its own)" in reason  # 4g.20gb
    assert "(7 requested, 4 GPUs on its own)" in reason  # 3g.20gb
    assert "(7 requested, 3 GPUs on its own)" in reason  # 2g.10gb
    assert "Together, these" not in reason
    assert "Together, 21 instances (63 compute slices) need 10 GPUs" in reason


def test_binding_reason_when_slice_arithmetic_is_tight():
    assert "tight" in binding_reason(M, {"7g.40gb": 2}, 2)


def test_binding_set_is_minimal():
    # Seven 4g.20gb alone need seven GPUs, which is what the 2g.10gb x6 demand rides on.
    demand = {"4g.20gb": 7, "2g.10gb": 6}
    assert solve(M, demand).gpus == 7
    assert binding_profiles(M, demand, 7) == ("4g.20gb",)


def test_optimum_respects_all_lower_bounds_and_baseline_on_the_synthetic_fleet():
    data = generate(13)
    for services in (data.offpeak, data.peak):
        demand = demand_of(services)
        bounds = lower_bounds(M, demand)
        solution = solve(M, demand)
        assert bounds.compute <= bounds.best <= solution.gpus
        assert bounds.lp <= solution.gpus
        assert covers(M, solution, demand)
        assert len(first_fit_decreasing(M, demand)) >= solution.gpus


def test_first_fit_decreasing_layouts_are_legal():
    from migpack.placement import fits

    for gpu in first_fit_decreasing(M, demand_of(generate(13).peak)):
        assert fits(M, gpu)


def test_empty_demand_needs_no_gpus():
    assert solve(M, {}).gpus == 0
    assert solve_churn_aware(M, {}, {}).gpus == 0


def test_solutions_are_canonical():
    demand = demand_of(generate(13).peak)
    assert solve(M, demand) == solve(M, dict(reversed(list(demand.items()))))


def current_counts(data):
    layouts = catalogue(M)
    counts = {}
    for node in data.fleet.nodes:
        for device in node.current:
            if device:
                key = tuple(device.get(p.name, 0) for p in M.profiles)
                if key in layouts:
                    counts[key] = counts.get(key, 0) + 1
    return counts


def test_unchanged_demand_reconfigures_nothing():
    data = generate(13)
    demand = demand_of(data.offpeak)
    result = solve_churn_aware(M, demand, current_counts(data))
    assert result.gpus == solve(M, demand).gpus
    assert result.reconfigured == 0


def test_churn_aware_uses_the_unconstrained_optimum_and_beats_the_naive_resolve():
    from migpack.plan import make_replan

    data = generate(13)
    demand = demand_of(data.peak)
    result = solve_churn_aware(M, demand, current_counts(data))
    assert result.gpus == solve(M, demand).gpus
    assert result.reconfigured <= 6
    plan = make_replan(data.fleet, data.peak, demand)
    assert plan.gpus == result.gpus
    assert plan.reconfigured == result.reconfigured <= 6
    assert plan.reconfigured < plan.naive_reconfigured
    assert plan.naive_reconfigured > 30


def test_churn_aware_kept_is_min_of_current_and_new():
    layouts = catalogue(M)
    demand = {"1g.5gb": 14}
    seven = layouts.index((0, 0, 0, 0, 7))
    result = solve_churn_aware(M, demand, {layouts[seven]: 1})
    assert result.gpus == 2
    assert result.kept[seven] == 1
    assert result.reconfigured == 1


@pytest.mark.parametrize("seed", range(1, 9))
def test_churn_aware_never_worse_than_naive(seed):
    from migpack.plan import make_replan

    data = generate(seed)
    plan = make_replan(data.fleet, data.peak, demand_of(data.peak))
    assert plan.reconfigured <= plan.naive_reconfigured
    assert plan.reconfigured <= 6  # random peak growth, not only the planted seed 13
    assert plan.gpus == plan.naive_gpus


def test_trap_constant_matches_generator():
    assert sum(r for *_, r in TRAP) == 21


def test_tie_break_is_lexicographic_not_a_weighted_sum():
    import numpy as np
    from scipy.optimize import LinearConstraint

    from migpack.solve import _lexicographic

    # x0 = x2 and x0 + x1 + x2 = 2: (0, 2, 0) and (1, 0, 1) both weigh 4 under weights 1, 2, 3.
    constraints = [
        LinearConstraint(np.array([[1, 0, -1]]), lb=0, ub=0),
        LinearConstraint(np.array([[1, 1, 1]]), lb=2, ub=2),
    ]
    assert tuple(_lexicographic(constraints, 3, 3, np.full(3, 2.0))) == (1, 0, 1)


@pytest.mark.parametrize("seed", range(40))
def test_solve_returns_the_lexicographically_largest_optimum(seed):
    from helpers import lexicographic_best

    demand = small_demand(random.Random(seed))
    solution = solve(M, demand)
    if solution.gpus <= 3:
        assert solution.counts == lexicographic_best(M, demand, solution.gpus), demand


def test_non_maximal_current_layout_that_covers_the_demand_is_kept():
    from migpack.k8s import Fleet, Node, Service
    from migpack.plan import make_replan

    # One 3g.20gb sits alone on a GPU (legal, not maximal); demand is exactly that instance.
    current = (0, 0, 1, 0, 0)
    assert current not in catalogue(M)
    result = solve_churn_aware(M, {"3g.20gb": 1}, {current: 1})
    assert result.gpus == 1 and result.reconfigured == 0
    assert result.layouts(M) == [current]

    fleet = Fleet(M, (Node("n1", 2, ({"3g.20gb": 1}, {})),))
    services = [Service("s", "ns", "t", 1, (("3g.20gb", 1),))]
    plan = make_replan(fleet, services, {"3g.20gb": 1})
    assert plan.gpus == 1
    assert plan.reconfigured == 0 and plan.kept == 1
    assert [a.gpu for a in plan.assignments] == [0]
