from types import SimpleNamespace

import pytest

from panflat.linearizer import _solve_window_fallback_on_slices
from panflat.local_sv_solver import ShadowSolverConfig, WindowProblem, solve_window_dag
from panflat.models import Step
from tests.e2e.helpers import make_complex_seq


def solve(ref, query, dag=False):
    nodes = {c: make_complex_seq(80, 800 + i) for i, c in enumerate("LADERBCFGH")}
    graph = SimpleNamespace(
        _node_lens=None,
        nodes=nodes,
        ref_seq="".join(nodes[c] for c in "L" + ref + "R"),
        ref_step_ranges=[(80 * i, 80 * (i + 1)) for i in range(len(ref) + 2)],
    )
    rs, qs = [tuple(Step(c, "+") for c in s) for s in (ref, query)]
    cfg = ShadowSolverConfig(
        dag_max_state_cells=25_000,
        dag_max_edges=150_000,
        dag_max_steps_per_side=200,
        max_enumerated_optimal_paths=10_000,
    ) if dag else ShadowSolverConfig(max_enumerated_optimal_paths=256)
    if dag:
        result = solve_window_dag(
            WindowProblem(rs, qs, nodes, ref_rank_offset=1, ref_bp_offset=80), cfg
        )
        assert not result.fallback_reason
    else:
        result = _solve_window_fallback_on_slices(
            rs, qs, 0, len(rs) + 1, (0,), True, False, "test", graph, cfg
        )
    return (
        tuple((c.r_lo, c.r_hi, c.k_ref, c.k_alt) for c in result.unambiguous_cnvs),
        result.unambiguous_dels,
        tuple((k[0], k[1]) for k in result.ambiguous_cnv_loci),
    )


@pytest.mark.parametrize("n", [58, 59, 60])
@pytest.mark.parametrize("mirror", [False, True])
def test_unequal_loci(n, mirror):
    left, right = (n, 5) if mirror else (5, n)
    cnvs, dels, ambiguous = solve("A" * left + "D" + "A" * right, "A" * (left + right))
    assert not cnvs and not ambiguous
    assert dels == ((80 * (left + 1), 80 * (left + 2)),)


@pytest.mark.parametrize(
    "ref,query",
    [("AADAAEAA", "AAAAAA"), ("AADAA", "AAAAAA"), ("AAAAADAAAAAA", "AAAAAAAAAAAA")],
)
def test_small_cases_match_dag(ref, query):
    assert solve(ref, query) == solve(ref, query, True)


@pytest.mark.parametrize("n", [19, 130, 1000])
def test_large_expansion_keeps_separator_deletion(n):
    cnvs, dels, ambiguous = solve("ADA", "A" * n)
    assert cnvs == ()
    assert dels == ((160, 240),)
    assert ambiguous == ((1, 2), (3, 4))


@pytest.mark.parametrize(
    "ref,query", [("A" * 385, "A"), ("A", "A" * 385), ("A" * 385, "")]
)
def test_one_short_side_of_long_window(ref, query):
    cnvs, dels, ambiguous = solve(ref, query)
    assert not ambiguous
    if query:
        assert cnvs == ((1, len(ref) + 1, len(ref), len(query)),)
        assert not dels
    else:
        assert not cnvs
        assert dels == ((80, 80 * (len(ref) + 1)),)


@pytest.mark.parametrize("unit", ["AB", "AAB", "ABC", "ABCEFGH"])
def test_multinode_arrays_retain_deleted_separator(unit):
    # D is the only step absent from the alternate path, including when
    # the repeated unit has a shorter internal tandem repeat.
    ref = unit * 5 + "D" + unit * 59
    alt = unit * 64
    cnvs, dels, ambiguous = solve(ref, alt)
    start = 80 * (1 + 5 * len(unit))
    assert (cnvs, dels, ambiguous) == ((), ((start, start + 80),), ())


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("left,right", [(5, 46), (3, 48)])
def test_composite_asymmetric_expansion_and_mirrors(left, right, mirror):
    l_cnt, r_cnt = (right, left) if mirror else (left, right)
    ref = "AB" * l_cnt + "D" + "AB" * r_cnt
    alt = "AB" * (left + right + 1)
    assert solve(ref, alt) == solve(ref, alt, dag=True)


@pytest.mark.parametrize("alt_total", [49, 51])
def test_composite_equal_length_arrays_tie(alt_total):
    ref = "AB" * 25 + "D" + "AB" * 25
    alt = "AB" * alt_total
    cnvs, dels, ambiguous = solve(ref, alt)
    assert cnvs == ()
    assert dels == ((4080, 4160),)
    assert ambiguous == ((1, 51), (52, 102))
    assert (cnvs, dels, ambiguous) == solve(ref, alt, dag=True)


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("alt_total", [50, 51, 53, 54])
def test_composite_net_copy_variants(alt_total, mirror):
    l_cnt, r_cnt = (46, 5) if mirror else (5, 46)
    ref = "AB" * l_cnt + "D" + "AB" * r_cnt
    alt = "AB" * alt_total
    assert solve(ref, alt) == solve(ref, alt, dag=True)


@pytest.mark.parametrize(
    "ref,alt",
    [
        ("AB" + "D" + "AB" * 46, "AB" * 48),
        ("AB" + "D" + "AB" * 46, "BA" * 48),
        ("BA" + "D" + "AB" * 46, "BA" * 48),
        ("AB" * 3 + "E" + "AB" * 4 + "F" + "AB" * 5, "AB" * 13),
        ("ABCBABCB", "BCBABCB"),
    ],
)
def test_composite_phase_and_multi_spacer_match_dag(ref, alt):
    assert solve(ref, alt) == solve(ref, alt, dag=True)
