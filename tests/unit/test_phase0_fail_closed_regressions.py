"""Phase 0 fail-closed regression suite locking in §5 counterexamples and 5aa212f fixes."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import panflat.linearizer as lin
from panflat.gfa_io import load_and_validate_inputs
from panflat.local_sv_solver import (
    ShadowSolverConfig,
    WindowCNVObservation,
    WindowProblem,
    solve_window_dag,
)
from panflat.models import BuildConfig, Step
from tests.e2e.helpers import (
    SyntheticInputBuilder,
    assert_all_global_invariants,
    make_complex_seq,
    run_build,
)
from tests.unit.test_sv_backend_equivalence import assert_backend_results_equal

_RELAXED_DAG_CFG = ShadowSolverConfig(
    dag_max_state_cells=25_000,
    dag_max_edges=150_000,
    max_enumerated_optimal_paths=10_000,
    dag_max_steps_per_side=200,
    max_homolog_align_calls=10_000,
    max_homolog_pair_checks=5_000_000,
)


def _make_nodes(*, a_len: int = 80) -> dict[str, str]:
    return {
        "L": make_complex_seq(80, 100),
        "R": make_complex_seq(80, 101),
        "A": make_complex_seq(a_len, 102 + a_len),
        "B": make_complex_seq(80, 103),
        "C": make_complex_seq(80, 104),
        "D": make_complex_seq(80, 105),
        "E": make_complex_seq(80, 106),
        "X": "G",
        "Y": "T",
        "Z": "C",
        "W": "A",
    }


def _solve_window_pair(
    ref_str: str,
    alt_str: str,
    nodes: dict[str, str],
    *,
    ref_spec: tuple[Step, ...] | None = None,
    alt_spec: tuple[Step, ...] | None = None,
    max_states: int | None = None,
    max_edges: int | None = None,
):
    rs = ref_spec if ref_spec is not None else tuple(Step(c, "+") for c in ref_str)
    qs = alt_spec if alt_spec is not None else tuple(Step(c, "+") for c in alt_str)
    l_bp = len(nodes["L"])
    r_bp = len(nodes["R"])
    ranges = [(0, l_bp)]
    cur = l_bp
    for st in rs:
        ln = len(nodes[st.node_id])
        ranges.append((cur, cur + ln))
        cur += ln
    ranges.append((cur, cur + r_bp))
    ref_seq = nodes["L"] + "".join(nodes[st.node_id] for st in rs) + nodes["R"]
    graph = SimpleNamespace(
        _node_lens=None,
        nodes=nodes,
        ref_seq=ref_seq,
        ref_step_ranges=ranges,
    )
    prob = WindowProblem(rs, qs, nodes, ref_rank_offset=1, ref_bp_offset=l_bp)
    dag = None
    if max_states is None and max_edges is None:
        dag = solve_window_dag(prob, _RELAXED_DAG_CFG)
        assert dag.fallback_reason is None
        assert dag.replay_verified and dag.single_consumption_verified
    fb = lin._solve_window_fallback_on_slices(
        r_slice=rs,
        b_slice=qs,
        anc_l_w=0,
        anc_r_w=len(rs) + 1,
        kept_tup=(0,),
        is_single_full=True,
        mh_w=False,
        fb_reason="phase0_regression",
        graph=graph,
        config=ShadowSolverConfig(),
        max_states=max_states,
        max_edges=max_edges,
    )
    return dag, fb


def _run_pipeline_events(
    tmp_path: Path,
    name: str,
    nodes: dict[str, str],
    ref_seq_nodes: str,
    alt_paths: dict[str, str],
    *,
    use_relaxed_dag: bool = False,
):
    builder = SyntheticInputBuilder(tmp_path / name)
    used_ids = set("LR" + ref_seq_nodes + "".join(alt_paths.values()))
    for nid in sorted(used_ids):
        builder.add_node(nid, nodes[nid])
    builder.set_ref_path("Ref#1#Chr01", [f"{c}+" for c in ("L" + ref_seq_nodes + "R")])
    for hap_id, seq_nodes in alt_paths.items():
        builder.add_path(f"{hap_id}#Chr01", [f"{c}+" for c in ("L" + seq_nodes + "R")])
    inputs = builder.write(name)
    cfg = BuildConfig(
        gfa=str(inputs.gfa_path),
        ref_fa=str(inputs.ref_fa_path),
        backbone_prefix=inputs.backbone_prefix,
        out_prefix=str(inputs.out_prefix),
    )
    graph = load_and_validate_inputs(cfg)
    if not use_relaxed_dag:
        _, out = run_build(inputs)
        assert out is not None
        assert_all_global_invariants(out, inputs.gfa_path, inputs.ref_fa_path)
        res = lin.run_chromosome_pipeline(graph, cfg)
    else:
        with (
            patch.object(lin, "ShadowSolverConfig", lambda **kw: _RELAXED_DAG_CFG),
            patch.object(
                lin,
                "_solve_window_fallback_on_slices",
                side_effect=AssertionError("relaxed DAG unexpectedly fell back"),
            ),
        ):
            res = lin.run_chromosome_pipeline(graph, cfg)
    return [
        (e.event_type, e.ref_start, e.ref_end, dict(e.genotypes))
        for e in res.sv_events
    ]


def test_bug1_deferred_surplus_ref_copies_suspend_del_consensus(tmp_path: Path) -> None:
    """5aa212f live bug 1: A^68 -> A^30 X A^30 must not emit false DEL=(2480, 3120)."""
    nodes = _make_nodes(a_len=80)
    dag, fb = _solve_window_pair("A" * 68, "A" * 30 + "X" + "A" * 30, nodes)
    assert dag.n_optimal_paths == 61
    assert dag.unambiguous_dels == ()
    assert dag.has_del_ambiguity is True
    assert dag.unambiguous_cnvs == ()

    assert fb.solve_status == "complete"
    assert fb.del_consensus_suspended is False
    assert_backend_results_equal(dag, fb, check_score=True, label="bug1_complete")

    _, fb_lim = _solve_window_pair(
        "A" * 68, "A" * 30 + "X" + "A" * 30, nodes, max_edges=50
    )
    assert fb_lim.solve_status == "unresolved"
    assert any(r.startswith("edge_limit") for r in fb_lim.fallback_stop_reasons)
    assert fb_lim.del_consensus_suspended is True
    assert fb_lim.has_del_ambiguity is True
    assert fb_lim.unambiguous_dels == ()
    assert fb_lim.unambiguous_cnvs == ()
    assert fb_lim.unknown_ref_rank_spans == ((1, 69),)
    assert fb_lim.unknown_query_rank_spans == ((0, 61),)

    fb_evs = _run_pipeline_events(
        tmp_path,
        "bug1_fb",
        nodes,
        "A" * 68,
        {"Alt#1": "A" * 30 + "X" + "A" * 30},
        use_relaxed_dag=False,
    )
    dag_evs = _run_pipeline_events(
        tmp_path,
        "bug1_dag",
        nodes,
        "A" * 68,
        {"Alt#1": "A" * 30 + "X" + "A" * 30},
        use_relaxed_dag=True,
    )
    assert fb_evs == dag_evs == []


def test_bug1_variants_fail_closed_and_preserve_separable_cnv() -> None:
    """Composite/trailing surplus copies fail closed while strictly outside E^2->E^3 survives."""
    nodes = _make_nodes(a_len=80)

    # Composite 2-step repeat with surplus ref copies: 81 tied DEL placements in DAG.
    dag_ab, fb_ab = _solve_window_pair("AB" * 52, "AB" * 20 + "X" + "AB" * 20, nodes)
    assert dag_ab.n_optimal_paths == 81
    assert dag_ab.unambiguous_dels == ()
    assert_backend_results_equal(dag_ab, fb_ab, check_score=True, label="bug1_ab")
    _, fb_ab_lim = _solve_window_pair(
        "AB" * 52, "AB" * 20 + "X" + "AB" * 20, nodes, max_edges=50
    )
    assert fb_ab_lim.solve_status == "unresolved"
    assert fb_ab_lim.del_consensus_suspended is True
    assert fb_ab_lim.unambiguous_dels == ()

    # Surplus ref copies + trailing D: exact solve matches DAG and tight budget fails closed without false split DELs.
    dag_d, fb_d = _solve_window_pair("A" * 68 + "D", "A" * 30 + "X" + "A" * 30, nodes)
    assert_backend_results_equal(dag_d, fb_d, check_score=True, label="bug1_d")
    _, fb_d_lim = _solve_window_pair(
        "A" * 68 + "D", "A" * 30 + "X" + "A" * 30, nodes, max_edges=50
    )
    assert fb_d_lim.del_consensus_suspended is True
    assert fb_d_lim.unambiguous_dels == ()

    # Surplus query copies with competing non-deferred CNV: exact solve matches DAG and tight budget fails closed.
    dag_q, fb_q = _solve_window_pair("AZ" * 16 + "EE", "AW" * 16 + "EEE" + "AZ" * 16, nodes)
    assert dag_q.unambiguous_cnvs == (
        WindowCNVObservation(33, 35, (("E", "+"),), 80, 2, 3, True),
    )
    assert_backend_results_equal(dag_q, fb_q, check_score=True, label="bug1_q")
    _, fb_q_lim = _solve_window_pair(
        "AZ" * 16 + "EE", "AW" * 16 + "EEE" + "AZ" * 16, nodes, max_edges=50
    )
    assert fb_q_lim.del_consensus_suspended is True
    assert any(r.startswith("edge_limit") for r in fb_q_lim.fallback_stop_reasons)

    # Independent E^2 -> E^3 strictly after A^68 on both axes is preserved (complete and partial under tight budget).
    dag_e, fb_e = _solve_window_pair(
        "A" * 68 + "EE", "A" * 30 + "X" + "A" * 30 + "EEE", nodes
    )
    exp_e = (WindowCNVObservation(69, 71, (("E", "+"),), 80, 2, 3, True),)
    assert dag_e.unambiguous_cnvs == exp_e
    assert_backend_results_equal(dag_e, fb_e, check_score=True, label="bug1_e")

    nodes_m = {**nodes, "M": make_complex_seq(80, 107)}
    _, fb_e_part = _solve_window_pair(
        "A" * 68 + "MEE", "A" * 30 + "X" + "A" * 30 + "MEEE", nodes_m, max_edges=50
    )
    assert fb_e_part.solve_status == "partial"
    assert fb_e_part.del_consensus_suspended is True
    assert fb_e_part.unambiguous_dels == ()
    assert fb_e_part.unambiguous_cnvs == (
        WindowCNVObservation(70, 72, (("E", "+"),), 80, 2, 3, True),
    )


def test_bug2_2d_crossing_suppresses_false_cnv_b(tmp_path: Path) -> None:
    """5aa212f live bug 2: (AX)^31 BB -> BBB (AY)^31 crosses in 2D; suppress CNV(B: 2->3)."""
    nodes = _make_nodes(a_len=10)
    ref_s = "AX" * 31 + "BB"
    alt_s = "BBB" + "AY" * 31

    dag, fb = _solve_window_pair(ref_s, alt_s, nodes)
    assert dag.n_optimal_paths == 1
    assert dag.unambiguous_cnvs == ()
    assert dag.unambiguous_dels == ()

    assert fb.solve_status == "complete"
    assert fb.del_consensus_suspended is False
    assert_backend_results_equal(dag, fb, check_score=True, label="bug2_complete")

    _, fb_lim = _solve_window_pair(ref_s, alt_s, nodes, max_states=10)
    assert fb_lim.solve_status == "unresolved"
    assert any(r.startswith("state_limit") for r in fb_lim.fallback_stop_reasons)
    assert fb_lim.del_consensus_suspended is True
    assert fb_lim.unambiguous_cnvs == ()
    assert fb_lim.unambiguous_dels == ()
    assert fb_lim.unknown_ref_rank_spans == ((1, 65),)
    assert fb_lim.unknown_query_rank_spans == ((0, 65),)

    # Single-sample pipeline parity with solve_window_dag
    fb_evs = _run_pipeline_events(
        tmp_path, "bug2_fb", nodes, ref_s, {"Alt#1": alt_s}, use_relaxed_dag=False
    )
    dag_evs = _run_pipeline_events(
        tmp_path, "bug2_dag", nodes, ref_s, {"Alt#1": alt_s}, use_relaxed_dag=True
    )
    assert fb_evs == dag_evs == []

    # Multi-sample: Carrier has clean B: 2->3, Unknown crossing sample must get "." (never "2" or "3")
    ms_evs = _run_pipeline_events(
        tmp_path,
        "bug2_multisample",
        nodes,
        ref_s,
        {"Carrier#1": "AX" * 31 + "BBB", "Unknown#1": alt_s},
        use_relaxed_dag=False,
    )
    assert ms_evs == [
        (
            "CNV",
            80 + 31 * 11,
            80 + 31 * 11 + 160,
            {"Ref#1": "2", "Carrier#1": "3", "Unknown#1": "."},
        )
    ]


def test_bug2_2d_crossing_also_filters_equal_inv_and_one_axis_separable() -> None:
    """Verify 2D crossing suppresses EQUAL/INV crossings and requires separability on BOTH axes."""
    nodes = _make_nodes(a_len=10)

    # Crossing EQUAL CC: ref [63, 65) after A, query [0, 2) before A -> suppressed.
    dag_eq, fb_eq = _solve_window_pair("AX" * 31 + "CC", "CC" + "AY" * 31, nodes)
    assert dag_eq.unambiguous_cnvs == ()
    assert_backend_results_equal(dag_eq, fb_eq, check_score=True, label="bug2_eq")
    assert all(sp[0] < 63 for sp in fb_eq.equal_copy_spans)
    assert 63 not in fb_eq.matched_1to1_ranks and 64 not in fb_eq.matched_1to1_ranks
    _, fb_eq_lim = _solve_window_pair(
        "AX" * 31 + "CC", "CC" + "AY" * 31, nodes, max_edges=50
    )
    assert fb_eq_lim.solve_status == "unresolved"
    assert fb_eq_lim.equal_copy_spans == ()
    assert fb_eq_lim.matched_1to1_ranks == ()

    # Separable on ref ONLY (E after A & B on ref), but crosses A on query (q=[3,6) < uq_hi=67).
    # With A=20bp (ub_s1=1240 > B+E=800), A is not strictly dominated so both B and E must be suppressed.
    nodes_a20 = _make_nodes(a_len=20)
    dag_q_cross, fb_q_cross = _solve_window_pair(
        "AX" * 31 + "BBEE", "BBB" + "EEE" + "AY" * 31, nodes_a20
    )
    assert dag_q_cross.unambiguous_cnvs == ()
    assert_backend_results_equal(dag_q_cross, fb_q_cross, check_score=True, label="bug2_qcross")
    assert fb_q_cross.unambiguous_cnvs == ()

    # Whereas with A=10bp (ub_s1=620 < B+E=800), B+E strictly dominates A in both DAG and fallback.
    dag_dom, fb_dom = _solve_window_pair(
        "AX" * 31 + "BBEE", "BBB" + "EEE" + "AY" * 31, nodes
    )
    assert_backend_results_equal(dag_dom, fb_dom, check_score=True, label="dom_be_over_a10")

    # When B+B -> B+B+B gives S1=400 > 0 while A+ vs A- only gives S3 (inv_both),
    # B strictly dominates A on S1 in both DAG and fallback.
    ref_inv = tuple(Step(c, "+") for c in ("AX" * 31 + "BB"))
    alt_inv = tuple(Step("B", "+") for _ in range(3)) + tuple(
        Step("A", "-") if c == "A" else Step(c, "+") for c in ("AY" * 31)
    )
    dag_inv, fb_inv = _solve_window_pair(
        "", "", nodes, ref_spec=ref_inv, alt_spec=alt_inv
    )
    assert_backend_results_equal(dag_inv, fb_inv, check_score=True, label="inv_dominated_by_s1")

    # Inversion 2D crossing where A+ vs A- (S3=620) dominates C+C+ vs C-C- (S3=320):
    ref_inv2 = tuple(Step(c, "+") for c in ("AX" * 31 + "CC"))
    alt_inv2 = tuple(Step("C", "-") for _ in range(2)) + tuple(
        Step("A", "-") if c == "A" else Step(c, "+") for c in ("AY" * 31)
    )
    dag_inv2, fb_inv2 = _solve_window_pair(
        "", "", nodes, ref_spec=ref_inv2, alt_spec=alt_inv2
    )
    assert dag_inv2.unambiguous_cnvs == ()
    assert_backend_results_equal(dag_inv2, fb_inv2, check_score=True, label="bug2_inv2")
    _, fb_inv2_lim = _solve_window_pair(
        "", "", nodes, ref_spec=ref_inv2, alt_spec=alt_inv2, max_edges=50
    )
    assert fb_inv2_lim.solve_status == "unresolved"
    assert any(r.startswith("edge_limit") for r in fb_inv2_lim.fallback_stop_reasons)
    assert fb_inv2_lim.unambiguous_cnvs == ()
    assert fb_inv2_lim.unknown_ref_rank_spans == ((1, 65),)
    assert fb_inv2_lim.unknown_query_rank_spans == ((0, 64),)


def test_bug2_preserves_independent_e_expansion_on_both_sides(tmp_path: Path) -> None:
    """E^2 -> E^3 strictly outside unknown crossing box on BOTH ref and query axes survives."""
    nodes = _make_nodes(a_len=10)

    # 1. E^2 -> E^3 strictly AFTER crossing region on both ref and query
    ref_after = "AX" * 31 + "BBEE"
    alt_after = "BBB" + "AY" * 31 + "EEE"
    dag_a, fb_a = _solve_window_pair(ref_after, alt_after, nodes)
    exp_after = (WindowCNVObservation(65, 67, (("E", "+"),), 80, 2, 3, True),)
    assert dag_a.unambiguous_cnvs == exp_after
    assert_backend_results_equal(dag_a, fb_a, check_score=True, label="bug2_e_after")

    nodes_m = {**nodes, "M": make_complex_seq(80, 107)}
    _, fb_a_part = _solve_window_pair(
        "AX" * 31 + "BBMEE", "BBB" + "AY" * 31 + "MEEE", nodes_m, max_edges=50
    )
    assert fb_a_part.solve_status == "partial"
    assert fb_a_part.unambiguous_cnvs == (
        WindowCNVObservation(66, 68, (("E", "+"),), 80, 2, 3, True),
    )
    assert fb_a_part.unambiguous_dels == ()
    assert fb_a_part.unknown_ref_rank_spans == ((1, 65),)
    assert fb_a_part.unknown_query_rank_spans == ((0, 65),)

    fb_evs_a = _run_pipeline_events(
        tmp_path, "bug2_e_after_fb", nodes, ref_after, {"Alt#1": alt_after}
    )
    dag_evs_a = _run_pipeline_events(
        tmp_path,
        "bug2_e_after_dag",
        nodes,
        ref_after,
        {"Alt#1": alt_after},
        use_relaxed_dag=True,
    )
    assert fb_evs_a == dag_evs_a
    e_start_a = 80 + 31 * 11 + 2 * 80
    assert fb_evs_a == [("CNV", e_start_a, e_start_a + 160, {"Ref#1": "2", "Alt#1": "3"})]

    # 2. E^2 -> E^3 strictly BEFORE crossing region on both ref and query
    ref_before = "EE" + "AX" * 31 + "BB"
    alt_before = "EEEBBB" + "AY" * 31
    dag_b, fb_b = _solve_window_pair(ref_before, alt_before, nodes)
    exp_before = (WindowCNVObservation(1, 3, (("E", "+"),), 80, 2, 3, True),)
    assert dag_b.unambiguous_cnvs == exp_before
    assert_backend_results_equal(dag_b, fb_b, check_score=True, label="bug2_e_before")

    _, fb_b_part = _solve_window_pair(
        "EEM" + "AX" * 31 + "BB", "EEEMBBB" + "AY" * 31, nodes_m, max_edges=50
    )
    assert fb_b_part.solve_status == "partial"
    assert fb_b_part.unambiguous_cnvs == exp_before
    assert fb_b_part.unambiguous_dels == ()
    assert fb_b_part.unknown_ref_rank_spans == ((4, 68),)
    assert fb_b_part.unknown_query_rank_spans == ((4, 69),)

    fb_evs_b = _run_pipeline_events(
        tmp_path, "bug2_e_before_fb", nodes, ref_before, {"Alt#1": alt_before}
    )
    dag_evs_b = _run_pipeline_events(
        tmp_path,
        "bug2_e_before_dag",
        nodes,
        ref_before,
        {"Alt#1": alt_before},
        use_relaxed_dag=True,
    )
    assert fb_evs_b == dag_evs_b
    assert fb_evs_b == [("CNV", 80, 240, {"Ref#1": "2", "Alt#1": "3"})]


def test_section5_core_counterexamples_contract(tmp_path: Path) -> None:
    """Lock in the core §5 counterexamples across fallback, DAG, and full pipeline."""
    nodes = _make_nodes(a_len=80)
    cases = [
        (
            "a10_to_a11",
            "A" * 10,
            "A" * 11,
            [("CNV", 80, 880, {"Ref#1": "10", "Alt#1": "11"})],
        ),
        (
            "ab5_d_ab46_to_ab52",
            "AB" * 5 + "D" + "AB" * 46,
            "AB" * 52,
            [
                ("DEL", 880, 960, {"Ref#1": "0", "Alt#1": "1"}),
                ("CNV", 960, 8320, {"Ref#1": "46", "Alt#1": "47"}),
            ],
        ),
        (
            "a5_d_a59_to_a64",
            "A" * 5 + "D" + "A" * 59,
            "A" * 64,
            [("DEL", 480, 560, {"Ref#1": "0", "Alt#1": "1"})],
        ),
        (
            "a10_d_to_a11_zero_delta",
            "A" * 10 + "D",
            "A" * 11,
            [
                ("CNV", 80, 880, {"Ref#1": "10", "Alt#1": "11"}),
                ("DEL", 880, 960, {"Ref#1": "0", "Alt#1": "1"}),
            ],
        ),
    ]
    for label, ref_s, alt_s, expected_evs in cases:
        dag, fb = _solve_window_pair(ref_s, alt_s, nodes)
        assert fb.solve_status == "complete", label
        assert fb.del_consensus_suspended is False, label
        assert_backend_results_equal(dag, fb, check_score=True, label=label)

        fb_evs = _run_pipeline_events(
            tmp_path, f"{label}_fb", nodes, ref_s, {"Alt#1": alt_s}
        )
        dag_evs = _run_pipeline_events(
            tmp_path,
            f"{label}_dag",
            nodes,
            ref_s,
            {"Alt#1": alt_s},
            use_relaxed_dag=True,
        )
        assert fb_evs == dag_evs == expected_evs, label
