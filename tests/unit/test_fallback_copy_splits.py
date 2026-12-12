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
    cfg = ShadowSolverConfig(max_enumerated_optimal_paths=256)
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
