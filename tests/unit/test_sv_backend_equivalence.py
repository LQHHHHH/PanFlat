"""Differential equivalence harness and self-tests for local SV backends."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

import panflat.linearizer as lin
from panflat.gfa_io import spell_steps
from panflat.local_sv_solver import (
    ShadowSolverConfig,
    WindowProblem,
    WindowSolveResult,
    _TransitionEdge,
    _aggregate_optimal_path_projections,
    _cum_bp_for_steps,
    solve_window_dag,
    solve_window_exhaustive_oracle,
)
from panflat.models import Step
from tests.e2e.helpers import make_complex_seq


def make_steps(spec: str) -> tuple[Step, ...]:
    """Parse compact node specs like ``'AADAAEAA'`` or ``'A+B-A+'`` into Steps."""
    tokens: list[Step] = []
    i = 0
    while i < len(spec):
        ch = spec[i]
        if ch.isspace():
            i += 1
            continue
        ori = "+"
        if i + 1 < len(spec) and spec[i + 1] in ("+", "-"):
            ori = spec[i + 1]
            i += 2
        else:
            i += 1
        tokens.append(Step(ch, ori))  # type: ignore[arg-type]
    return tuple(tokens)


def make_fallback_graph(
    ref_steps: tuple[Step, ...],
    nodes: dict[str, str],
    *,
    ref_rank_offset: int = 1,
    ref_bp_offset: int = 80,
) -> SimpleNamespace:
    """Build a minimal graph matching ``WindowProblem`` outer anchor offsets."""
    if ref_rank_offset < 1:
        raise ValueError("fallback requires ref_rank_offset >= 1 for outer left anchor")
    prefix_bp = ref_bp_offset
    ranges: list[tuple[int, int]] = []
    if ref_rank_offset == 1:
        ranges.append((0, prefix_bp))
    else:
        for idx in range(ref_rank_offset - 1):
            ranges.append((0, 0))
        ranges.append((0, prefix_bp))
    cur = prefix_bp
    for st in ref_steps:
        step_seq = spell_steps((st,), nodes)
        nxt = cur + len(step_seq)
        ranges.append((cur, nxt))
        cur = nxt
    ranges.append((cur, cur + 80))
    inner_seq = spell_steps(ref_steps, nodes)
    ref_seq = ("N" * prefix_bp) + inner_seq + ("N" * 80)
    return SimpleNamespace(
        _node_lens=None,
        nodes=nodes,
        ref_seq=ref_seq,
        ref_step_ranges=ranges,
    )


def _spans_covered_by_fallback(
    spans: tuple[tuple[int, int, tuple[tuple[str, str], ...], int], ...],
    other: Any,
) -> bool:
    other_spans = set(other.equal_copy_spans)
    other_ranks = set(other.matched_1to1_ranks)
    other_ins = set(other.internal_ins_ranks)
    other_unm = set(other.unmatched_ins_node_ids)
    for r_lo, r_hi, u_can, k in spans:
        if (r_lo, r_hi, u_can, k) in other_spans:
            continue
        if not all(r in other_ranks for r in range(r_lo, r_hi)):
            return False
        if any(r_lo < r_ins < r_hi for r_ins in other_ins):
            return False
        if not {nid for nid, _ in u_can}.isdisjoint(other_unm):
            return False
    return True


def _assert_required_fields(obj: Any, required_fields: tuple[str, ...], label: str) -> None:
    missing = [name for name in required_fields if not hasattr(obj, name)]
    if missing:
        raise AssertionError(f"{label} missing required fields: {missing}")


def assert_backend_results_equal(
    ref_res: WindowSolveResult,
    cand_res: Any,
    *,
    check_score: bool = False,
    label: str = "window",
) -> None:
    """Assert observable equivalence between reference and candidate window results."""
    req = (
        "unambiguous_cnvs",
        "subthreshold_cnvs",
        "ambiguous_cnv_loci",
        "unambiguous_dels",
        "has_del_ambiguity",
        "equal_copy_spans",
        "non_preserved_ref_bp_ivs",
        "matched_1to1_ranks",
        "internal_ins_ranks",
        "unmatched_ins_node_ids",
    )
    _assert_required_fields(ref_res, req, f"{label}:ref")
    _assert_required_fields(cand_res, req, f"{label}:cand")

    assert tuple(cand_res.unambiguous_cnvs) == tuple(ref_res.unambiguous_cnvs), label
    assert tuple(cand_res.subthreshold_cnvs) == tuple(ref_res.subthreshold_cnvs), label
    assert tuple(cand_res.ambiguous_cnv_loci) == tuple(ref_res.ambiguous_cnv_loci), label
    assert tuple(cand_res.unambiguous_dels) == tuple(ref_res.unambiguous_dels), label
    assert bool(cand_res.has_del_ambiguity) == bool(ref_res.has_del_ambiguity), label
    assert tuple(cand_res.non_preserved_ref_bp_ivs) == tuple(
        ref_res.non_preserved_ref_bp_ivs
    ), label
    assert tuple(cand_res.matched_1to1_ranks) == tuple(ref_res.matched_1to1_ranks), label
    assert tuple(cand_res.internal_ins_ranks) == tuple(ref_res.internal_ins_ranks), label
    assert tuple(cand_res.unmatched_ins_node_ids) == tuple(
        ref_res.unmatched_ins_node_ids
    ), label
    assert _spans_covered_by_fallback(ref_res.equal_copy_spans, cand_res), label
    assert _spans_covered_by_fallback(tuple(cand_res.equal_copy_spans), ref_res), label

    if check_score:
        _assert_required_fields(
            cand_res,
            ("optimal_score", "replay_verified", "single_consumption_verified"),
            f"{label}:score",
        )
        if hasattr(cand_res, "solve_status"):
            assert cand_res.solve_status == "complete", label
        assert cand_res.replay_verified and cand_res.single_consumption_verified, label
        assert cand_res.optimal_score == ref_res.optimal_score, label


def compare_window(
    prob: WindowProblem,
    cfg: ShadowSolverConfig,
    *,
    dag_cfg: ShadowSolverConfig | None = None,
    check_fallback: bool = True,
    check_score: bool = False,
    label: str = "window",
) -> tuple[WindowSolveResult, Any | None]:
    """Compare exact DAG, <=8-step exhaustive oracle, and forced fallback on ``prob``."""
    dag = solve_window_dag(prob, dag_cfg or cfg)
    assert dag.fallback_reason is None, f"{label}: DAG unexpectedly fell back: {dag.fallback_reason}"
    assert dag.replay_verified and dag.single_consumption_verified, label

    if (
        len(prob.ref_steps) <= cfg.exhaustive_max_steps
        and len(prob.branch_steps) <= cfg.exhaustive_max_steps
    ):
        ex = solve_window_exhaustive_oracle(prob, cfg)
        assert ex.replay_verified and ex.single_consumption_verified, label
        assert dag.optimal_score == ex.optimal_score, label
        assert_backend_results_equal(ex, dag, check_score=True, label=f"{label}:dag_vs_ex")

    fb = None
    if check_fallback:
        if prob.ref_rank_offset < 1:
            raise ValueError("compare_window with check_fallback=True requires ref_rank_offset >= 1")
        graph = make_fallback_graph(
            prob.ref_steps,
            dict(prob.nodes),
            ref_rank_offset=prob.ref_rank_offset,
            ref_bp_offset=prob.ref_bp_offset,
        )
        anc_l = prob.ref_rank_offset - 1
        anc_r = prob.ref_rank_offset + len(prob.ref_steps)
        fb = lin._solve_window_fallback_on_slices(
            r_slice=prob.ref_steps,
            b_slice=prob.branch_steps,
            anc_l_w=anc_l,
            anc_r_w=anc_r,
            kept_tup=(0,),
            is_single_full=True,
            mh_w=False,
            fb_reason="differential_compare",
            graph=graph,
            config=cfg,
        )
        assert_backend_results_equal(
            dag, fb, check_score=check_score, label=f"{label}:fb_vs_dag"
        )
    return dag, fb


def _contract_nodes(extra: str = "") -> dict[str, str]:
    special = {"X": "G", "Z": "C"}
    all_ids = sorted(set("LRABDEXZ" + extra))
    return {
        nid: special.get(nid, make_complex_seq(80, 700 + i))
        for i, nid in enumerate(all_ids)
    }


def test_comparator_rejects_silent_dag_fallback() -> None:
    nodes = _contract_nodes()
    prob = WindowProblem(
        ref_steps=make_steps("AADAAEAA"),
        branch_steps=make_steps("AAAAAAXA"),
        nodes=nodes,
        ref_rank_offset=1,
        ref_bp_offset=80,
    )
    with pytest.raises(AssertionError, match="unexpectedly fell back"):
        compare_window(
            prob,
            ShadowSolverConfig(),
            dag_cfg=ShadowSolverConfig(dag_max_state_cells=1),
            check_fallback=False,
        )


def test_comparator_detects_breakpoint_and_genotype_mismatch() -> None:
    nodes = _contract_nodes()
    prob = WindowProblem(
        ref_steps=make_steps("AADAAEAA"),
        branch_steps=make_steps("AAAAAAXA"),
        nodes=nodes,
        ref_rank_offset=1,
        ref_bp_offset=80,
    )
    dag = solve_window_dag(prob, ShadowSolverConfig())
    diff_del = replace(dag, unambiguous_dels=((240, 320), (560, 640)))
    with pytest.raises(AssertionError):
        assert_backend_results_equal(dag, diff_del, label="del_breakpoint_diff")

    prob_copy = WindowProblem(
        ref_steps=make_steps("AADAAEAA"),
        branch_steps=make_steps("AXAAAAAAXA"),
        nodes=nodes,
        ref_rank_offset=1,
        ref_bp_offset=80,
    )
    dag_copy = solve_window_dag(prob_copy, ShadowSolverConfig())
    diff_k = replace(
        dag_copy,
        unambiguous_cnvs=(replace(dag_copy.unambiguous_cnvs[0], k_alt=3),),
    )
    with pytest.raises(AssertionError):
        assert_backend_results_equal(dag_copy, diff_k, label="cnv_genotype_diff")

    missing_field = SimpleNamespace(unambiguous_cnvs=dag.unambiguous_cnvs)
    with pytest.raises(AssertionError, match="missing required fields"):
        assert_backend_results_equal(dag, missing_field, label="missing_fields")

    diff_non_pres = replace(dag, non_preserved_ref_bp_ivs=((240, 320), (480, 600)))
    with pytest.raises(AssertionError):
        assert_backend_results_equal(dag, diff_non_pres, label="non_preserved_diff")

    diff_ins = replace(dag, internal_ins_ranks=(7,))
    with pytest.raises(AssertionError):
        assert_backend_results_equal(dag, diff_ins, label="ins_rank_diff")


def test_full_del_interval_intersection_does_not_fabricate_overlap() -> None:
    nodes = {
        "A": make_complex_seq(50, 901),
        "B": make_complex_seq(50, 902),
    }
    prob = WindowProblem(
        ref_steps=make_steps("ABA"),
        branch_steps=make_steps("A"),
        nodes=nodes,
        ref_rank_offset=1,
        ref_bp_offset=100,
    )
    cfg = ShadowSolverConfig(min_sv_len=50)
    dag = solve_window_dag(prob, cfg)
    ex = solve_window_exhaustive_oracle(prob, cfg)
    assert dag.n_optimal_paths == 2
    assert dag.unambiguous_dels == ()
    assert dag.has_del_ambiguity
    assert dag.ambiguous_del_alternatives == (((100, 200),), ((150, 250),))
    assert dag.non_preserved_ref_bp_ivs == ((100, 250),)
    assert_backend_results_equal(ex, dag, check_score=True, label="aba_vs_a")

    # Direct path aggregation check with constructed overlapping DEL intervals [100,200) and [150,250)
    _, ref_cum = _cum_bp_for_steps(prob.ref_steps, nodes)
    p1 = (
        _TransitionEdge("DEL", 0, 1, 0, 0, (0, 0, 0, 0, 0, -1)),
        _TransitionEdge("DEL", 1, 2, 0, 0, (0, 0, 0, 0, 0, 0)),
        _TransitionEdge("STEP_MATCH", 2, 3, 0, 1, (100, 50, 0, 0, 0, 0)),
    )
    p2 = (
        _TransitionEdge("STEP_MATCH", 0, 1, 0, 1, (100, 50, 0, 0, 0, 0)),
        _TransitionEdge("DEL", 1, 2, 1, 1, (0, 0, 0, 0, 0, -1)),
        _TransitionEdge("DEL", 2, 3, 1, 1, (0, 0, 0, 0, 0, 0)),
    )
    agg = _aggregate_optimal_path_projections(
        prob=prob,
        opt_score=(100, 50, 0, 0, 0, -1),
        opt_paths=(p1, p2),
        ref_cum=ref_cum,
        cfg=cfg,
        n_candidate_edges=0,
        homolog_align_ms=0.0,
        solve_ms=0.0,
    )
    assert agg.unambiguous_dels == ()
    assert agg.has_del_ambiguity
    assert agg.ambiguous_del_alternatives == (((100, 200),), ((150, 250),))
    assert agg.non_preserved_ref_bp_ivs == ((100, 250),)


def test_spec_section3_dag_internal_reference_values() -> None:
    nodes = _contract_nodes()
    relaxed = ShadowSolverConfig(
        dag_max_state_cells=25_000,
        dag_max_edges=150_000,
        max_enumerated_optimal_paths=10_000,
        dag_max_steps_per_side=200,
        max_homolog_align_calls=10_000,
        max_homolog_pair_checks=5_000_000,
    )
    tail = "Z" * 58
    cases = [
        (
            "composite-limit",
            "AB" * 5 + "D" + "AB" * 46,
            "AB" * 52,
            (16480, 8160, 0, 0, 14880, -2),
            1,
            ((880, 960),),
            (),
            ((12, 104, (("A", "+"), ("B", "+")), 46, 47),),
            (),
            (),
        ),
        (
            "regression",
            "AB" * 3 + "D" + "AB" * 48,
            "AB" * 52,
            (16480, 8160, 0, 0, 15520, -2),
            1,
            ((560, 640),),
            (),
            ((8, 104, (("A", "+"), ("B", "+")), 48, 49),),
            (),
            (),
        ),
        (
            "tie",
            "AADAAEAA" + tail,
            "AAAAAAXA" + tail,
            (1156, 538, 0, 0, 400, -4),
            2,
            ((240, 320), (480, 560)),
            ((1, 3, (("A", "+"),)), (4, 6, (("A", "+"),))),
            (),
            (8,),
            ("X",),
        ),
        (
            "copy",
            "AADAAEAA" + tail,
            "AXAAAAAAXA" + tail,
            (1236, 538, 0, 0, 480, -5),
            1,
            ((240, 320), (480, 560)),
            (),
            ((4, 6, (("A", "+"),), 2, 4),),
            (2, 8),
            ("X",),
        ),
    ]
    for (
        name,
        ref_s,
        alt_s,
        score,
        n_opt,
        non_pres,
        ambig_loci,
        cnvs,
        ins_ranks,
        unm_nids,
    ) in cases:
        prob = WindowProblem(
            ref_steps=make_steps(ref_s),
            branch_steps=make_steps(alt_s),
            nodes=nodes,
            ref_rank_offset=1,
            ref_bp_offset=80,
        )
        dag, _ = compare_window(prob, relaxed, check_fallback=False, label=name)
        assert dag.optimal_score == score, name
        assert dag.n_optimal_paths == n_opt, name
        assert dag.non_preserved_ref_bp_ivs == non_pres, name
        assert dag.unambiguous_dels == non_pres, name
        assert dag.ambiguous_cnv_loci == ambig_loci, name
        assert (
            tuple(
                (c.r_lo, c.r_hi, c.unit_tokens, c.k_ref, c.k_alt)
                for c in dag.unambiguous_cnvs
            )
            == cnvs
        ), name
        assert dag.internal_ins_ranks == ins_ranks, name
        assert dag.unmatched_ins_node_ids == unm_nids, name

    # Verify tail-less controls subtract 116 and 58 from first two tuple elements
    tie_ctrl, _ = compare_window(
        WindowProblem(make_steps("AADAAEAA"), make_steps("AAAAAAXA"), nodes, 1, 80),
        relaxed,
        check_fallback=False,
        label="tie-control",
    )
    assert tie_ctrl.optimal_score == (1040, 480, 0, 0, 400, -4)
    copy_ctrl, _ = compare_window(
        WindowProblem(make_steps("AADAAEAA"), make_steps("AXAAAAAAXA"), nodes, 1, 80),
        relaxed,
        check_fallback=False,
        label="copy-control",
    )
    assert copy_ctrl.optimal_score == (1120, 480, 0, 0, 480, -5)


def test_comparator_passes_on_small_controls() -> None:
    nodes = _contract_nodes()
    cfg = ShadowSolverConfig()
    for label, ref_s, alt_s in (
        ("no-x-control", "AADAAEAA", "AAAAAA"),
        ("small-2to1", "AADAA", "AAAAAA"),
        ("small-composite", "ABAB" + "D" + "ABABAB", "AB" * 6),
    ):
        prob = WindowProblem(
            ref_steps=make_steps(ref_s),
            branch_steps=make_steps(alt_s),
            nodes=nodes,
            ref_rank_offset=1,
            ref_bp_offset=80,
        )
        compare_window(prob, cfg, check_fallback=True, check_score=False, label=label)

    # On baseline 31f1fa3, DAG and exhaustive oracle match on tie/copy controls
    # (forced fallback parity for tie/copy is added and checked in Task C).
    for label, ref_s, alt_s in (
        ("tie-control-dag-ex", "AADAAEAA", "AAAAAAXA"),
        ("copy-control-dag-ex", "AADAAEAA", "AXAAAAAAXA"),
    ):
        prob = WindowProblem(
            ref_steps=make_steps(ref_s),
            branch_steps=make_steps(alt_s),
            nodes=nodes,
            ref_rank_offset=1,
            ref_bp_offset=80,
        )
        compare_window(prob, cfg, check_fallback=False, check_score=False, label=label)


@pytest.mark.parametrize(
    "label,ref_s,alt_s",
    [
        ("composite-limit", "AB" * 5 + "D" + "AB" * 46, "AB" * 52),
        ("composite-limit-mirror", "AB" * 46 + "D" + "AB" * 5, "AB" * 52),
        ("regression", "AB" * 3 + "D" + "AB" * 48, "AB" * 52),
        ("regression-mirror", "AB" * 48 + "D" + "AB" * 3, "AB" * 52),
        ("equal-25-plus1", "AB" * 25 + "D" + "AB" * 25, "AB" * 51),
        ("equal-25-minus1", "AB" * 25 + "D" + "AB" * 25, "AB" * 49),
        ("delta-0", "AB" * 5 + "D" + "AB" * 46, "AB" * 51),
        ("delta-minus1", "AB" * 5 + "D" + "AB" * 46, "AB" * 50),
        ("delta-minus1-mirror", "AB" * 46 + "D" + "AB" * 5, "AB" * 50),
        ("delta-plus2", "AB" * 5 + "D" + "AB" * 46, "AB" * 53),
        ("delta-plus3", "AB" * 5 + "D" + "AB" * 46, "AB" * 54),
        ("single-phase-match", "AB" + "D" + "AB" * 46, "AB" * 48),
        ("single-phase-mismatch", "AB" + "D" + "AB" * 46, "BA" * 48),
        ("single-phase-rotated", "BA" + "D" + "AB" * 46, "BA" * 48),
    ],
)
def test_composite_phase_and_split_equivalence(
    label: str, ref_s: str, alt_s: str
) -> None:
    nodes = _contract_nodes()
    relaxed_dag_cfg = ShadowSolverConfig(
        dag_max_state_cells=25_000,
        dag_max_edges=150_000,
        max_enumerated_optimal_paths=10_000,
        dag_max_steps_per_side=200,
        max_homolog_align_calls=10_000,
        max_homolog_pair_checks=5_000_000,
    )
    prob = WindowProblem(
        ref_steps=make_steps(ref_s),
        branch_steps=make_steps(alt_s),
        nodes=nodes,
        ref_rank_offset=1,
        ref_bp_offset=80,
    )
    compare_window(
        prob,
        ShadowSolverConfig(),
        dag_cfg=relaxed_dag_cfg,
        check_fallback=True,
        check_score=False,
        label=label,
    )
