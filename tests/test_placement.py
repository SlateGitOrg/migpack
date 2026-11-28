import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from helpers import brute_force_fits, brute_force_maximal_layouts
from migpack.placement import (
    catalogue,
    fits,
    layout_dict,
    layout_label,
    place,
    render_slots,
)
from migpack.profiles import A30_24GB, A100_40GB, MODELS, parse_counts

M = A100_40GB


def starts(counts):
    result = place(M, counts)
    return result.fits, [(i.profile, i.start) for i in result.instances]


def test_mixed_layout_fits_with_exact_start_slots():
    ok, placed = starts({"3g.20gb": 1, "2g.10gb": 1, "1g.5gb": 2})
    assert ok
    assert placed == [("2g.10gb", 0), ("1g.5gb", 2), ("1g.5gb", 3), ("3g.20gb", 4)]


def test_two_3g_and_a_1g_does_not_fit_although_slices_sum_to_seven():
    counts = {"3g.20gb": 2, "1g.5gb": 1}
    assert sum(M.profile(n).compute * c for n, c in counts.items()) == 7
    result = place(M, counts)
    assert not result.fits
    assert result.failed_profile == "1g.5gb"
    assert "no free start slot" in result.explain(M)


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        ({"4g.20gb": 1, "3g.20gb": 1}, True),
        ({"2g.10gb": 3, "1g.5gb": 1}, True),
        ({"1g.5gb": 7}, True),
        ({"1g.5gb": 8}, False),
        ({"7g.40gb": 1, "1g.5gb": 1}, False),
        ({"7g.40gb": 1}, True),
        ({"4g.20gb": 2}, False),
        ({"3g.20gb": 3}, False),
        ({"2g.10gb": 4}, False),
        ({}, True),
    ],
)
def test_a100_placement_table(counts, expected):
    assert fits(M, counts) is expected


def test_4g_can_only_start_at_slot_zero():
    result = place(M, {"4g.20gb": 1, "2g.10gb": 1})
    assert result.fits
    assert {i.profile: i.start for i in result.instances} == {"4g.20gb": 0, "2g.10gb": 4}


def test_a30_table():
    assert fits(A30_24GB, {"4g.24gb": 1})
    assert fits(A30_24GB, {"2g.12gb": 2})
    assert not fits(A30_24GB, {"2g.12gb": 2, "1g.6gb": 1})
    assert fits(A30_24GB, {"1g.6gb": 4})
    assert not fits(A30_24GB, {"4g.24gb": 1, "1g.6gb": 1})


def test_render_slots_draws_each_instance_on_the_slot_axis():
    text = render_slots(M, place(M, {"4g.20gb": 1, "3g.20gb": 1}))
    assert text.splitlines() == ["4g.20gb  ####....  start 0", "3g.20gb  ....####  start 4"]


@pytest.mark.parametrize("model", list(MODELS.values()), ids=lambda m: m.name)
def test_catalogue_layouts_are_maximal(model):
    layouts = catalogue(model)
    assert layouts == tuple(sorted(layouts, reverse=True))
    for layout in layouts:
        assert fits(model, layout_dict(model, layout))
        for i, profile in enumerate(model.profiles):
            bigger = list(layout)
            bigger[i] += 1
            assert not fits(model, layout_dict(model, tuple(bigger))), (
                f"{profile.name} still fits next to {layout_label(model, layout)}"
            )


@pytest.mark.parametrize("model", list(MODELS.values()), ids=lambda m: m.name)
def test_catalogue_equals_brute_force_enumeration(model):
    assert set(catalogue(model)) == brute_force_maximal_layouts(model)


def test_a100_catalogue_size_and_labels():
    layouts = catalogue(M)
    assert len(layouts) == 12
    assert layout_label(M, layouts[0]) == "1x7g.40gb"
    assert layout_label(M, layouts[-1]) == "7x1g.5gb"


@settings(derandomize=True, max_examples=150, deadline=None)
@given(
    st.fixed_dictionaries(
        {
            "7g.40gb": st.integers(0, 1),
            "4g.20gb": st.integers(0, 2),
            "3g.20gb": st.integers(0, 3),
            "2g.10gb": st.integers(0, 3),
            "1g.5gb": st.integers(0, 3),
        }
    )
)
def test_search_agrees_with_brute_force(counts):
    result = place(M, counts)
    assert result.fits is brute_force_fits(M, counts)
    if result.fits:
        used: set[int] = set()
        for inst in result.instances:
            assert inst.start in M.profile(inst.profile).starts
            assert not used & set(inst.slots)
            used |= set(inst.slots)
        assert max(used, default=0) < M.slots


def test_parse_counts():
    assert parse_counts("3g.20gb=2, 1g.5gb", M) == {"3g.20gb": 2, "1g.5gb": 1}
    with pytest.raises(KeyError):
        parse_counts("9g.99gb=1", M)
    with pytest.raises(ValueError, match="bad count"):
        parse_counts("1g.5gb=x", M)
