# migpack

[![CI](https://github.com/SlateGitOrg/migpack/actions/workflows/ci.yml/badge.svg)](https://github.com/SlateGitOrg/migpack/actions/workflows/ci.yml)

![migpack](assets/hero.png)

migpack plans NVIDIA Multi-Instance GPU (MIG) layouts for a Kubernetes inference fleet. It decides
whether a mix of MIG profiles fits on one GPU by searching the hardware's start-slot table, builds
the catalogue of maximal layouts, and chooses layouts with a mixed-integer program (SciPy's HiGHS)
that minimises GPUs. A churn-aware re-plan then keeps as many GPUs as possible on their current
layout, because every layout change drains the GPU. The result is written as mig-parted configs,
a `nvidia.com/mig.config` label plan and a replica-to-device assignment. All demo data is synthetic.

## The problem

ML inference platforms run many small models on A100 GPUs split with MIG, configured per node by
the GPU Operator's MIG manager. Teams size the fleet by adding up compute slices, but MIG instances
can only start at fixed positions, so a mix that adds up to 7 slices may not fit on one GPU. Every
layout change also forces that GPU to be drained. The result is either GPUs bought for nothing or
a re-plan that drains half the fleet for a small demand shift.

## How it works

```mermaid
flowchart LR
    D[Inference Deployments<br/>nvidia.com/mig-PROFILE] --> V[Demand vector<br/>devices per profile]
    T[Start-slot tables<br/>A100-40GB, A30-24GB] --> P[Placement search<br/>backtracking over start slots]
    P --> C[Layout catalogue<br/>all maximal layouts]
    C --> M[MILP over layout counts<br/>minimum GPUs]
    V --> M
    N[Current layouts<br/>per node and GPU] --> R[Churn-aware stage<br/>maximise kept GPUs]
    M --> R
    R --> O[Plan]
    M --> O
    O --> Y[mig-parted YAML<br/>per node]
    O --> L[Label plan<br/>nvidia.com/mig.config]
    O --> A[Replica assignments<br/>node, GPU, start slot]
```

1. `migpack.profiles` holds the placement tables as data. Memory is an axis of equal slots (8 for
   A100-40GB, 4 for A30-24GB); a profile occupies `size` consecutive slots and may start only at
   the listed slots. Source: the NVIDIA MIG User Guide, supported profiles and placements.
2. `migpack.placement` decides feasibility of a profile multiset on one GPU by backtracking over
   start slots, largest profile first. It returns a concrete placement or the instance that has no
   free start slot. The catalogue is every maximal feasible layout.
3. `migpack.bounds` computes the compute-slice, memory-slot and LP-relaxation lower bounds.
4. `migpack.solve` selects layout counts with `scipy.optimize.milp`. The re-plan first minimises
   GPUs, then maximises kept GPUs (sum over layouts of min(current, new), linearised with
   auxiliary variables), then breaks ties lexicographically (as many of the first catalogue layout as possible, then of the
   second, and so on) so output is canonical. Legal layouts outside the catalogue that a GPU already
   carries are extra columns, so such a GPU can be kept as it is.
   A first-fit-decreasing baseline is reported next to the optimum.
5. `migpack.k8s` reads Deployments and a node list, and writes mig-parted `v1` configs and labels.
   `migpack.plan` deals layouts to devices in node/device order and assigns replicas to devices.
6. `migpack.synth` generates a seeded fleet and demand.

## Quick start

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

migpack check 3g.20gb=2,1g.5gb=1          # does this mix fit on one A100?
migpack catalog                            # every maximal layout
migpack plan --seed 13                     # plan the synthetic peak demand
migpack plan --seed 13 --scenario trap     # the planted slice-arithmetic trap
migpack replan --seed 13 --current --out plan-out
migpack synth --seed 13 --out data         # write Deployments and nodes as files
migpack replan --current --deployments data/deployments-peak.yaml --nodes data/nodes.yaml
# --scenario picks the synthetic demand and is only used with --seed

pytest -q
```

## Example output

All numbers below come from running the commands on the seeded synthetic data.

```text
$ migpack check 3g.20gb=2,1g.5gb=1
A100-40GB: 3g.20gb x2, 1g.5gb x1
compute slices 7 of 7, memory slots 9 of 8
does not fit on one GPU although the compute slices sum to 7 of 7
1g.5gb has no free start slot: it may only start at {0, 1, 2, 3, 4, 5, 6} and needs 1 consecutive slot(s), but slots 0-7 are taken

$ migpack check 3g.20gb,2g.10gb,1g.5gb=2
A100-40GB: 3g.20gb x1, 2g.10gb x1, 1g.5gb x2
compute slices 7 of 7, memory slots 8 of 8
fits on one GPU:
2g.10gb  ##......  start 0
1g.5gb   ..#.....  start 2
1g.5gb   ...#....  start 3
3g.20gb  ....####  start 4
```

The planted trap: 7 x 4g.20gb, 7 x 3g.20gb and 7 x 2g.10gb are 63 compute slices, so slice
arithmetic says 9 GPUs.

```text
$ migpack plan --seed 13 --scenario trap
A100-40GB, scenario trap: 21 MIG devices requested across 3 services
demand: 2g.10gb x7, 3g.20gb x7, 4g.20gb x7
lower bounds: compute slices 9, memory slots 9, LP relaxation 10
optimum: 10 GPUs (first-fit-decreasing baseline 10)
GPUs by layout:
    7 x 1x4g.20gb + 1x3g.20gb
    1 x 1x4g.20gb + 1x2g.10gb + 1x1g.5gb
    2 x 3x2g.10gb + 1x1g.5gb
binding reason: slice arithmetic says 9 GPUs but placement needs 10. 4g.20gb may only start at slot {0} so at most 1 fit per GPU (7 requested, 7 GPUs on its own); 3g.20gb may only start at slot {0, 4} so at most 2 fit per GPU (7 requested, 4 GPUs on its own); 2g.10gb may only start at slot {0, 2, 4} so at most 3 fit per GPU (7 requested, 3 GPUs on its own). Together, 21 instances (63 compute slices) need 10 GPUs, and 9 GPUs is infeasible.
```

Peak demand on the 12 node x 8 GPU fleet, planned from the current layouts:

```text
$ migpack replan --seed 13 --current --out plan-out
A100-40GB, scenario peak: 217 MIG devices requested across 18 services
demand: 1g.5gb x108, 2g.10gb x42, 3g.20gb x33, 4g.20gb x32, 7g.40gb x2
lower bounds: compute slices 62, memory slots 59, LP relaxation 62
optimum: 62 GPUs (first-fit-decreasing baseline 62)
GPUs by layout:
    2 x 1x7g.40gb
   32 x 1x4g.20gb + 1x3g.20gb
    1 x 1x3g.20gb + 2x2g.10gb
   12 x 3x2g.10gb + 1x1g.5gb
    2 x 2x2g.10gb + 3x1g.5gb
   13 x 7x1g.5gb
binding reason: slice arithmetic is tight: 62 GPUs by compute slices and the placement fits
GPUs kept on their current layout: 57 of 62
GPUs reconfigured: 5, on 2 of 12 nodes
naive re-solve (layouts dealt out in catalogue order, current layouts ignored): 62 GPUs, reconfigures 48
wrote plan to plan-out
```

An excerpt of `plan-out/mig-parted/gpu-node-01.yaml`:

```yaml
version: v1
mig-configs:
  migpack-gpu-node-01:
  - devices: [0, 1, 2, 5]
    mig-enabled: true
    mig-devices: {3g.20gb: 1, 4g.20gb: 1}
  - devices: [3]
    mig-enabled: true
    mig-devices: {2g.10gb: 2, 3g.20gb: 1}
  ...
```

## Design decisions

- **Placement search, not slice arithmetic.** Feasibility is a backtracking search over the start
  slots of each profile. It is exact for these tables and cheap (a GPU holds at most 7 instances).
  The cost is that every new GPU model needs its table written down; the tables are plain data.
- **MILP over maximal layouts.** Variables are counts of catalogue layouts (12 for A100-40GB), not
  per-instance assignments. That keeps the program tiny and removes symmetry. Using only maximal
  layouts loses nothing, since a GPU with a maximal layout can leave instances unused. A re-plan
  adds the legal non-maximal layouts found on the fleet as extra columns, so a GPU that already
  covers what it is needed for is kept rather than reconfigured to a maximal layout.
- **Lexicographic objectives by successive solves.** GPUs first, then kept GPUs, then a canonical
  tie-break. Each stage fixes the previous optimum as a constraint, so the churn-aware plan uses
  exactly the unconstrained optimum. The tie-break solves one variable at a time, maximising each
  layout count in catalogue order and pinning it. A weighted sum would let different count vectors
  tie and leave the choice to HiGHS; this way the result is the single lexicographic optimum, so
  it does not depend on the SciPy or HiGHS version.
- **Kept GPUs as min(current, new).** Auxiliary variables `k_l <= x_l` and `k_l <= current_l`
  linearise the minimum. The device mapping then pins kept GPUs in node/device order and deals the
  remaining layouts out in catalogue order.
- **The naive re-solve is a deliberately blunt comparison.** It deals the unconstrained optimum's
  layouts out in catalogue order over the devices, ignoring what they carry, so its reconfigure
  count (48 here) overstates what a naive that first matched layouts to the GPUs already
  carrying them would do. The churn-aware plan is optimal for kept GPUs; the naive figure only
  shows what ignoring current layouts costs.
- **The synthetic peak is random growth.** `synth` adds a seeded random 0 to 3 replicas per
  service (fewer for larger profiles) to the off-peak counts; nothing else is planted in the
  peak. The tests assert at most 6 reconfigured GPUs for seeds 1 to 8.
- **Unused GPUs are left alone.** A device the plan does not use keeps whatever layout it has, so
  it never counts as reconfigured and the label plan does not touch nodes that did not change.
- **Cross-checks instead of trust.** The test suite compares the MILP against exhaustive search
  over catalogue layouts, and the placement search and catalogue against an independent
  enumeration of reachable slot masks.

## Testing

111 tests, run with `pytest -q`. They cover the placement table cases (including 7 x 1g.5gb fits and
8 does not, 7g.40gb with 1g.5gb does not), maximality of every catalogue layout and equality with
brute-force enumeration, Hypothesis agreement between the search and an independent enumeration,
100 seeded small demands against exhaustive search, the planted trap (bound 9, optimum 10, 9 GPUs
infeasible), churn-aware plans (unchanged demand reconfigures nothing, the peak shift uses the
unconstrained optimum and reconfigures at most 6 GPUs, strictly fewer than the naive re-solve, for seed 13 and at most 6 for seeds 1 to 8), mig-parted YAML,
unique replica assignments, byte-identical plan files, a hand-built tie that a weighted sum
would get wrong, the lexicographic optimum against enumeration, and a GPU with a legal
non-maximal layout that is kept.

## Project layout

```text
src/migpack/
  profiles.py    placement tables and profile parsing
  placement.py   start-slot search and layout catalogue
  bounds.py      compute, memory and LP-relaxation bounds
  solve.py       MILP, churn-aware stage, first-fit-decreasing baseline
  explain.py     why the optimum exceeds the slice bound
  k8s.py         Deployment and node parsing, mig-parted output
  plan.py        device mapping, replica assignment, plan files
  synth.py       seeded demand and fleet generator
  cli.py         check, catalog, plan, replan, synth
tests/           pytest and Hypothesis suites
```

## License

MIT. See `LICENSE`.
