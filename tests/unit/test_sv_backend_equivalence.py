"""Differential equivalence harness and self-tests for local SV backends."""

from __future__ import annotations

import random
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

import panflat.linearizer as lin
from panflat.gfa_io import load_and_validate_inputs, spell_steps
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
from panflat.models import BuildConfig, Step
from tests.e2e.helpers import SyntheticInputBuilder, make_complex_seq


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


def _run_forced_fallback(prob: WindowProblem, cfg: ShadowSolverConfig) -> Any:
    if prob.ref_rank_offset < 1:
        raise ValueError("forced fallback requires ref_rank_offset >= 1")
    graph = make_fallback_graph(
        prob.ref_steps,
        dict(prob.nodes),
        ref_rank_offset=prob.ref_rank_offset,
        ref_bp_offset=prob.ref_bp_offset,
    )
    anc_l = prob.ref_rank_offset - 1
    anc_r = prob.ref_rank_offset + len(prob.ref_steps)
    return lin._solve_window_fallback_on_slices(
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
        fb = _run_forced_fallback(prob, cfg)
        assert getattr(fb, "solve_status", None) == "complete", label
        assert getattr(fb, "fallback_stop_reasons", None) == (), label
        assert getattr(fb, "unknown_ref_rank_spans", None) == (), label
        assert getattr(fb, "unknown_query_rank_spans", None) == (), label
        assert getattr(fb, "unknown_ref_bp_ivs", None) == (), label
        assert getattr(fb, "del_consensus_suspended", None) is False, label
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
        compare_window(prob, cfg, check_fallback=True, check_score=True, label=label)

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
        compare_window(prob, cfg, check_fallback=True, check_score=True, label=label)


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
        check_score=True,
        label=label,
    )


def _relaxed_dag_cfg() -> ShadowSolverConfig:
    return ShadowSolverConfig(
        dag_max_state_cells=25_000,
        dag_max_edges=150_000,
        max_enumerated_optimal_paths=10_000,
        dag_max_steps_per_side=200,
        max_homolog_align_calls=10_000,
        max_homolog_pair_checks=5_000_000,
    )


@pytest.mark.parametrize(
    "label,ref_s,alt_s",
    [
        ("tie-control", "AADAAEAA", "AAAAAAXA"),
        ("tie-tail58", "AADAAEAA" + "Z" * 58, "AAAAAAXA" + "Z" * 58),
        ("tie-prefix30", "Z" * 30 + "AADAAEAA", "Z" * 30 + "AAAAAAXA"),
        ("tie-tail70", "AADAAEAA" + "Z" * 70, "AAAAAAXA" + "Z" * 70),
        ("tie-mirror", "AAEAADAA" + "Z" * 58, "AXAAAAAA" + "Z" * 58),
        ("tie-non-disjoint-tail", "AADAAEAA" + "Y" * 58 + "A", "AAAAAAXA" + "Y" * 58 + "A"),
    ],
)
def test_tie_keeps_both_loci_ambiguous(label: str, ref_s: str, alt_s: str) -> None:
    nodes = _contract_nodes("Y")
    prob = WindowProblem(
        ref_steps=make_steps(ref_s),
        branch_steps=make_steps(alt_s),
        nodes=nodes,
        ref_rank_offset=1,
        ref_bp_offset=80,
    )
    dag, _ = compare_window(
        prob,
        ShadowSolverConfig(),
        dag_cfg=_relaxed_dag_cfg(),
        check_fallback=True,
        check_score=True,
        label=label,
    )
    assert len(dag.ambiguous_cnv_loci) == 2
    assert dag.unambiguous_cnvs == ()
    assert len(dag.unambiguous_dels) == 2


@pytest.mark.parametrize(
    "label,ref_s,alt_s",
    [
        ("copy-control", "AADAAEAA", "AXAAAAAAXA"),
        ("copy-tail58", "AADAAEAA" + "Z" * 58, "AXAAAAAAXA" + "Z" * 58),
        ("copy-prefix58", "Z" * 58 + "AADAAEAA", "Z" * 58 + "AXAAAAAAXA"),
        ("copy-shifted-x", "AADAAEAA" + "Z" * 58, "AAXAAAAAAXA" + "Z" * 58),
        ("copy-b-split", "A" * 50, "A" * 20 + "X" + "A" * 30),
        ("copy-non-disjoint-tail", "AADAAEAA" + "Y" * 58 + "A", "AXAAAAAAXA" + "Y" * 58 + "A"),
    ],
)
def test_copy_preserves_internal_breaks(label: str, ref_s: str, alt_s: str) -> None:
    nodes = _contract_nodes("Y")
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
        dag_cfg=_relaxed_dag_cfg(),
        check_fallback=True,
        check_score=True,
        label=label,
    )


@pytest.mark.parametrize(
    "mode,alt_core,expected_a2",
    [
        ("tie", "AAAAAAXA", "."),
        ("copy", "AXAAAAAAXA", "4"),
    ],
)
def test_third_sample_cnv_activation_on_tie_and_copy(
    tmp_path: Path, mode: str, alt_core: str, expected_a2: str
) -> None:
    builder = SyntheticInputBuilder(tmp_path)
    special = {"X": "G", "Z": "C"}
    for idx, nid in enumerate("LRABDEXZ"):
        builder.add_node(nid, special.get(nid, make_complex_seq(80, 1700 + idx)))

    def _p(seq: str) -> list[str]:
        return [c + "+" for c in "L" + seq + "R"]

    tail = "Z" * 58
    builder.set_ref_path("Ref#1#Chr01", _p("AADAAEAA" + "BB" + tail))
    builder.add_path("Alt#1#Chr01", _p(alt_core + "BB" + tail))
    builder.add_path("Act1#1#Chr01", _p("AAADAAEAA" + "BB" + tail))
    builder.add_path("Act2#1#Chr01", _p("AADAAAEAA" + "BB" + tail))
    builder.add_path("Act3#1#Chr01", _p("AADAAEAAA" + "BB" + tail))
    builder.add_path("ActB#1#Chr01", _p("AADAAEAA" + "BBB" + tail))
    inputs = builder.write(f"third_{mode}")
    cfg = BuildConfig(
        gfa=str(inputs.gfa_path),
        ref_fa=str(inputs.ref_fa_path),
        backbone_prefix=inputs.backbone_prefix,
        out_prefix=str(inputs.out_prefix),
    )
    graph = load_and_validate_inputs(cfg)
    res = lin.run_chromosome_pipeline(graph, cfg)
    cnvs = {
        (e.ref_start, e.ref_end): e.genotypes
        for e in res.sv_events
        if e.event_type == "CNV"
    }
    assert cnvs[(80, 240)]["Alt#1"] == "."
    assert cnvs[(320, 480)]["Alt#1"] == expected_a2
    assert cnvs[(560, 720)]["Alt#1"] == "."
    assert cnvs[(720, 880)]["Alt#1"] == "2"
    assert cnvs[(80, 240)]["Act1#1"] == "3"
    assert cnvs[(320, 480)]["Act2#1"] == "3"
    assert cnvs[(560, 720)]["Act3#1"] == "3"
    assert cnvs[(720, 880)]["ActB#1"] == "3"


def test_cross_boundary_refusal_and_cross_segment_rescue() -> None:
    # 1. Shared Z at prefix and suffix: Z^58 must NOT be cut as a mandatory segment
    nodes = _contract_nodes("C")
    ref_z = make_steps("ZAADAAEAA" + "Z" * 58)
    alt_z = make_steps("ZAAAAAAXA" + "Z" * 58)
    b_toks_z = [(s.node_id, s.orient) for s in ref_z]
    q_toks_z = [(s.node_id, s.orient) for s in alt_z]
    segs_z = lin._find_mandatory_disjoint_segments(
        ref_z, alt_z, b_toks_z, q_toks_z, [len(nodes[s.node_id]) for s in ref_z]
    )
    assert segs_z == []
    prob_z = WindowProblem(ref_z, alt_z, nodes, ref_rank_offset=1, ref_bp_offset=80)
    compare_window(
        prob_z,
        ShadowSolverConfig(),
        dag_cfg=_relaxed_dag_cfg(),
        check_fallback=True,
        check_score=False,
        label="shared_z_boundary",
    )

    # 2. Cross-segment 1-to-1 residual rescue across a 66-step mandatory segment.
    # Use a 66-step repeating 2bp segment (ZY)^33 (67x67 = 4489 > 4225 triggers fallback
    # by default, while relaxed DAG caches identical substring alignments quickly), and
    # also verify 66 distinct 80bp nodes M0..M65 in fallback mode.
    zy_nodes = {
        "Z": "AC",
        "Y": "TG",
        "D": make_complex_seq(80, 3999),
    }
    zy_nodes["H"] = zy_nodes["D"]
    seg_zy = tuple(Step(c, "+") for c in ("Z", "Y") * 33)
    for with_h in (True, False):
        ref_zy = (Step("D", "+"),) + seg_zy
        alt_zy = seg_zy + ((Step("H", "+"),) if with_h else ())
        prob_zy = WindowProblem(ref_zy, alt_zy, zy_nodes, ref_rank_offset=1, ref_bp_offset=80)
        dag_zy, fb_zy = compare_window(
            prob_zy,
            ShadowSolverConfig(),
            dag_cfg=_relaxed_dag_cfg(),
            check_fallback=True,
            check_score=True,
            label=f"cross_segment_rescue_zy_h={with_h}",
        )
        expected_del = () if with_h else ((80, 160),)
        assert dag_zy.unambiguous_dels == expected_del
        assert fb_zy.unambiguous_dels == expected_del

    seg_names = [f"M{i}" for i in range(66)]
    seg_nodes = {nid: make_complex_seq(80, 3100 + i) for i, nid in enumerate(seg_names)}
    d_seq = make_complex_seq(80, 3999)
    seg_nodes["D"] = d_seq
    seg_nodes["H"] = d_seq
    for with_h in (True, False):
        ref_m = (Step("D", "+"),) + tuple(Step(nid, "+") for nid in seg_names)
        alt_m = tuple(Step(nid, "+") for nid in seg_names) + ((Step("H", "+"),) if with_h else ())
        segs_m = lin._find_mandatory_disjoint_segments(
            ref_m,
            alt_m,
            [(s.node_id, s.orient) for s in ref_m],
            [(s.node_id, s.orient) for s in alt_m],
            [len(seg_nodes[s.node_id]) for s in ref_m],
        )
        assert segs_m == [(1, 67, 0, 66)]
        fb_m = _run_forced_fallback(
            WindowProblem(ref_m, alt_m, seg_nodes, ref_rank_offset=1, ref_bp_offset=80),
            ShadowSolverConfig(),
        )
        assert fb_m.unambiguous_dels == (() if with_h else ((80, 160),))

    # 3. Overlapping composite units sharing node A
    prob_ac = WindowProblem(
        make_steps("AB" * 5 + "AC" * 5),
        make_steps("AB" * 6 + "AC" * 5),
        nodes,
        ref_rank_offset=1,
        ref_bp_offset=80,
    )
    compare_window(
        prob_ac,
        ShadowSolverConfig(),
        dag_cfg=_relaxed_dag_cfg(),
        check_fallback=True,
        check_score=True,
        label="shared_a_ab_ac",
    )


def test_inversion_breaks_graph_tie() -> None:
    nodes = _contract_nodes()
    nodes["X"] = make_complex_seq(80, 7601)
    for label, ref_s, alt_s, exp_r_lo, exp_r_hi in (
        ("inv-fwd", "X+A+A+B+B+", "B+B+B+X-A+A+A+", 2, 4),
        ("inv-mirror", "B+B+A+A+X+", "A+A+A+X-B+B+B+", 3, 5),
    ):
        prob = WindowProblem(
            ref_steps=make_steps(ref_s),
            branch_steps=make_steps(alt_s),
            nodes=nodes,
            ref_rank_offset=1,
            ref_bp_offset=80,
        )
        dag, fb = compare_window(
            prob, ShadowSolverConfig(), check_fallback=True, check_score=True, label=label
        )
        assert dag.optimal_score == (400, 160, 160, 0, 400, -3), label
        assert [(c.r_lo, c.r_hi, c.unit_tokens, c.k_ref, c.k_alt) for c in dag.unambiguous_cnvs] == [
            (exp_r_lo, exp_r_hi, (("A", "+"),), 2, 3)
        ], label
        assert fb is not None and fb.unambiguous_cnvs == dag.unambiguous_cnvs

    # Large fallback version where cells > 4225
    prob_lg = WindowProblem(
        ref_steps=make_steps("X+" + "A+" * 35 + "B+" * 35),
        branch_steps=make_steps("B+" * 36 + "X-" + "A+" * 36),
        nodes=nodes,
        ref_rank_offset=1,
        ref_bp_offset=80,
    )
    dag_lg, fb_lg = compare_window(
        prob_lg,
        ShadowSolverConfig(),
        dag_cfg=_relaxed_dag_cfg(),
        check_fallback=True,
        check_score=True,
        label="inv-large",
    )
    assert [(c.r_lo, c.r_hi, c.k_ref, c.k_alt) for c in dag_lg.unambiguous_cnvs] == [
        (2, 37, 35, 36)
    ]
    assert fb_lg is not None and fb_lg.unambiguous_cnvs == dag_lg.unambiguous_cnvs


def test_homology_precedes_tandem_span() -> None:
    nodes = _contract_nodes("CH")
    nodes["A"] = make_complex_seq(160, 7701)
    nodes["H"] = nodes["D"]
    for label, ref_s, alt_s, exp_r_lo in (
        ("hom-fwd", "DACBBB", "BBBBHACC", 3),
        ("hom-mirror", "BBBCAD", "CCAHBBBB", 4),
    ):
        prob = WindowProblem(
            ref_steps=make_steps(ref_s),
            branch_steps=make_steps(alt_s),
            nodes=nodes,
            ref_rank_offset=1,
            ref_bp_offset=80,
        )
        dag, fb = compare_window(
            prob, ShadowSolverConfig(), check_fallback=True, check_score=True, label=label
        )
        assert dag.optimal_score == (560, 240, 0, 160, 240, -4), label
        assert [(c.r_lo, c.r_hi, c.unit_tokens, c.k_ref, c.k_alt) for c in dag.unambiguous_cnvs] == [
            (exp_r_lo, exp_r_lo + 1, (("C", "+"),), 1, 2)
        ], label
        assert dag.unambiguous_dels == ()
        assert fb is not None and fb.unambiguous_dels == ()

    # Large fallback variant: A=80bp, C->C^2 + A^32 ties B^33->B^34 on (S1, S2) = (5360, 2640),
    # while HOMOLOG_BLOCK(D<->H) gives S4=160 > 0 preceding S5=5360.
    nodes_lg = _contract_nodes("CH")
    nodes_lg["H"] = nodes_lg["D"]
    prob_lg = WindowProblem(
        ref_steps=make_steps("D" + "A" * 32 + "C" + "B" * 33),
        branch_steps=make_steps("B" * 34 + "H" + "A" * 32 + "CC"),
        nodes=nodes_lg,
        ref_rank_offset=1,
        ref_bp_offset=80,
    )
    dag_lg, fb_lg = compare_window(
        prob_lg,
        ShadowSolverConfig(),
        dag_cfg=replace(
            _relaxed_dag_cfg(),
            max_homolog_align_calls=50_000,
            max_homolog_pair_checks=2_000_000,
        ),
        check_fallback=True,
        check_score=True,
        label="hom-large",
    )
    assert dag_lg.optimal_score == (5360, 2640, 0, 160, 240, -4)
    assert [(c.r_lo, c.r_hi, c.unit_tokens, c.k_ref, c.k_alt) for c in dag_lg.unambiguous_cnvs] == [
        (34, 35, (("C", "+"),), 1, 2)
    ]
    assert fb_lg is not None and fb_lg.unambiguous_dels == ()


def test_equal_bound_preserves_alternative() -> None:
    nodes_base = _contract_nodes("CH")
    nodes_base["D1"] = make_complex_seq(80, 8101)
    nodes_base["D2"] = nodes_base["D1"]
    nodes_base["H1"] = nodes_base["D1"]
    permuted_nodes = {
        "B": nodes_base["A"],
        "A": nodes_base["B"],
        "C": nodes_base["A"],
        "D": nodes_base["D"],
        "D1": nodes_base["D1"],
        "D2": nodes_base["D2"],
        "H1": nodes_base["H1"],
    }
    cases = [
        ("cross-eq", "AABB", "BBBAAA", "BBAA", "AAABBB"),
        ("del-eq", "AAADAAA", "AAAAAAA", "CCCDCCC", "CCCCCCC"),
        ("hom-eq", ("D1", "D2"), ("H1",), None, None),
    ]
    for label, r1, a1, r2, a2 in cases:
        ref_st1 = tuple(Step(x, "+") for x in r1)
        alt_st1 = tuple(Step(x, "+") for x in a1)
        dag1, fb1 = compare_window(
            WindowProblem(ref_st1, alt_st1, nodes_base, 1, 80),
            ShadowSolverConfig(),
            check_fallback=True,
            check_score=True,
            label=f"{label}-p1",
        )
        assert dag1.n_optimal_paths >= 2, label
        assert fb1 is not None and fb1.optimal_score == dag1.optimal_score
        if label == "hom-eq":
            assert fb1.has_del_ambiguity and fb1.unambiguous_dels == ()
        if r2 is not None and a2 is not None:
            dag2, fb2 = compare_window(
                WindowProblem(make_steps(r2), make_steps(a2), permuted_nodes, 1, 80),
                ShadowSolverConfig(),
                check_fallback=True,
                check_score=True,
                label=f"{label}-p2",
            )
            assert dag2.optimal_score == dag1.optimal_score
            assert dag2.n_optimal_paths == dag1.n_optimal_paths
            assert dag2.has_del_ambiguity == dag1.has_del_ambiguity
            assert dag2.unambiguous_dels == dag1.unambiguous_dels
            assert len(dag2.ambiguous_cnv_loci) == len(dag1.ambiguous_cnv_loci)


def test_randomized_small_window_three_way_equivalence() -> None:
    rng = random.Random(20261212)
    base_lens = {"P25": 25, "P49": 49, "P50": 50, "P51": 51, "U": 80, "V": 80, "W": 80, "D": 80}
    nodes = {nid: make_complex_seq(ln, 9100 + idx) for idx, (nid, ln) in enumerate(base_lens.items())}
    nodes["H"] = nodes["D"]
    pool = ("U", "V", "W", "D", "H", "P25", "P49", "P50", "P51")
    cfg = ShadowSolverConfig()

    for trial in range(300):
        m_t = rng.randint(0, 7)
        n_t = rng.randint(0, 7)

        def _gen_side(k_steps: int) -> tuple[Step, ...]:
            out: list[Step] = []
            while len(out) < k_steps:
                mode = rng.random()
                if mode < 0.25 and k_steps - len(out) >= 2:
                    # Composite repeat (U V)
                    o1 = "-" if rng.random() < 0.2 else "+"
                    o2 = "-" if rng.random() < 0.2 else "+"
                    out.append(Step("U", o1))  # type: ignore[arg-type]
                    out.append(Step("V", o2))  # type: ignore[arg-type]
                elif mode < 0.35:
                    nid = rng.choice(("U", "V", "W", "P50", "P51"))
                    ln = len(nodes[nid])
                    s0 = rng.randint(0, ln // 2)
                    s1 = rng.randint(s0 + 1, ln)
                    if s0 == 0 and s1 == ln:
                        out.append(Step(nid, "+"))
                    else:
                        out.append(Step(nid, "+", is_partial=True, slice_start=s0, slice_end=s1))
                else:
                    nid = rng.choice(pool)
                    ori = "-" if rng.random() < 0.25 else "+"
                    out.append(Step(nid, ori))  # type: ignore[arg-type]
            return tuple(out)

        prob = WindowProblem(
            ref_steps=_gen_side(m_t),
            branch_steps=_gen_side(n_t),
            nodes=nodes,
            ref_rank_offset=1,
            ref_bp_offset=80,
        )
        compare_window(
            prob,
            cfg,
            check_fallback=True,
            check_score=True,
            label=f"rand_trial_{trial}",
        )


def test_synchronous_resegmentation_equivalence(tmp_path: Path) -> None:
    """§5.2: Synchronous order- & orient-preserving re-segmentation keeps exact bp & genotypes."""
    import panflat.linearizer as lin_mod

    for unit_bp, cuts, copies, with_snp, exp_end in (
        (420, (6, 7), 10, False, 80 + 420 * 10),
        (272, (16, 17), 25, True, 80 + 272 * 25),
    ):
        unit_seq = make_complex_seq(unit_bp, 9500 + unit_bp)
        l_seq = make_complex_seq(80, 9510)
        r_seq = make_complex_seq(80, 9520)
        observed_by_k: list[list[tuple[str, int, int, dict[str, str]]]] = []
        for k_parts in cuts:
            base, rem = divmod(unit_bp, k_parts)
            sizes = [base + (1 if i < rem else 0) for i in range(k_parts)]
            b = SyntheticInputBuilder(tmp_path / f"reseg_{unit_bp}_{k_parts}")
            b.add_node("L", l_seq)
            b.add_node("R", r_seq)
            pos = 0
            u_nodes: list[str] = []
            for idx, sz in enumerate(sizes):
                nid = f"U{idx}"
                b.add_node(nid, unit_seq[pos : pos + sz])
                u_nodes.append(nid)
                pos += sz
            if with_snp:
                b.add_node("SX", "A")
                b.add_node("SY", "C")
            ref_nodes = ["L"] + u_nodes * copies + (["SX", "R"] if with_snp else ["R"])
            alt_nodes = ["L"] + u_nodes * (copies + 1) + (["SY", "R"] if with_snp else ["R"])
            b.set_ref_path("Ref#1#Chr01", [f"{n}+" for n in ref_nodes])
            b.add_path("Alt#1#Chr01", [f"{n}+" for n in alt_nodes])
            inputs = b.write(f"reseg_{unit_bp}_{k_parts}")
            cfg = BuildConfig(
                gfa=str(inputs.gfa_path),
                ref_fa=str(inputs.ref_fa_path),
                backbone_prefix=inputs.backbone_prefix,
                out_prefix=str(inputs.out_prefix),
            )
            graph = load_and_validate_inputs(cfg)
            res = lin_mod.run_chromosome_pipeline(graph, cfg)
            evs = [
                (e.event_type, e.ref_start, e.ref_end, e.genotypes)
                for e in res.sv_events
            ]
            assert evs == [("CNV", 80, exp_end, {"Ref#1": str(copies), "Alt#1": str(copies + 1)})]
            observed_by_k.append(evs)
        assert observed_by_k[0] == observed_by_k[1]


def test_extreme_lengths_thresholds_and_node_renaming(tmp_path: Path) -> None:
    """§5.2: Extreme copy ratios (385<->1/0), 49/50/51bp thresholds, and node-ID renaming invariance."""
    import panflat.linearizer as lin_mod

    # 1. Extreme ratios in full pipeline
    nodes_ex = {n: make_complex_seq(80, 9600 + i) for i, n in enumerate("LAR")}
    for label, ref_n, alt_n, exp_evs in (
        ("385to1", ["L"] + ["A"] * 385 + ["R"], ["L", "A", "R"], [("CNV", 80, 80 + 385 * 80, {"Ref#1": "385", "Alt#1": "1"})]),
        ("1to385", ["L", "A", "R"], ["L"] + ["A"] * 385 + ["R"], [("CNV", 80, 160, {"Ref#1": "1", "Alt#1": "385"})]),
        ("385to0", ["L"] + ["A"] * 385 + ["R"], ["L", "R"], [("DEL", 80, 80 + 385 * 80, {"Ref#1": "0", "Alt#1": "1"})]),
    ):
        b = SyntheticInputBuilder(tmp_path / label)
        for k, v in nodes_ex.items():
            b.add_node(k, v)
        b.set_ref_path("Ref#1#Chr01", [f"{n}+" for n in ref_n])
        b.add_path("Alt#1#Chr01", [f"{n}+" for n in alt_n])
        inp = b.write(label)
        cfg = BuildConfig(
            gfa=str(inp.gfa_path),
            ref_fa=str(inp.ref_fa_path),
            backbone_prefix=inp.backbone_prefix,
            out_prefix=str(inp.out_prefix),
        )
        res = lin_mod.run_chromosome_pipeline(load_and_validate_inputs(cfg), cfg)
        assert [
            (e.event_type, e.ref_start, e.ref_end, e.genotypes)
            for e in res.sv_events
        ] == exp_evs, label

    # 2. 49 / 50 / 51 bp min_sv_len boundary equivalence (CNV and DEL)
    scfg = ShadowSolverConfig()
    for sz in (49, 50, 51):
        nodes_b = {
            "A": make_complex_seq(sz, 9700 + sz),
            "D": make_complex_seq(sz, 9800 + sz),
            "B": make_complex_seq(80, 9900 + sz),
        }
        p_cnv = WindowProblem(make_steps("AA"), make_steps("AAA"), nodes_b, 1, 80)
        d_c, f_c = compare_window(p_cnv, scfg, check_fallback=True, check_score=True, label=f"bp{sz}_cnv")
        assert (len(d_c.unambiguous_cnvs) == 1) == (sz >= 50)
        assert (len(d_c.subthreshold_cnvs) == 1) == (sz < 50)
        p_del = WindowProblem(make_steps("BD"), make_steps("B"), nodes_b, 1, 80)
        d_d, _ = compare_window(p_del, scfg, check_fallback=True, check_score=True, label=f"bp{sz}_del")
        assert (len(d_d.unambiguous_dels) == 1) == (sz >= 50)

    # 3. Bijective node-ID renaming invariance (exact bp coords, scores, counts & genotypes)
    nodes_r = _contract_nodes("C")
    rename_map = {"L": "N90", "R": "N10", "A": "N50", "B": "N20", "C": "N40", "D": "N70", "E": "N30", "X": "N05", "Z": "N60"}
    nodes_ren = {rename_map[k]: v for k, v in nodes_r.items()}
    for lbl, r_s, a_s, big in (
        ("ren_tie", "AADAAEAA", "AAAAAAXA", False),
        ("ren_copy", "AADAAEAA", "AXAAAAAAXA", False),
        ("ren_big", "A" * 5 + "D" + "A" * 58, "A" * 63, True),
    ):
        p1 = WindowProblem(make_steps(r_s), make_steps(a_s), nodes_r, 1, 80)
        p2 = WindowProblem(
            tuple(Step(rename_map[st.node_id], st.orient) for st in p1.ref_steps),
            tuple(Step(rename_map[st.node_id], st.orient) for st in p1.branch_steps),
            nodes_ren,
            1,
            80,
        )
        cfg_cmp = _relaxed_dag_cfg() if big else scfg
        d1, f1 = compare_window(p1, scfg, dag_cfg=cfg_cmp, check_fallback=True, check_score=True, label=f"{lbl}_1")
        d2, f2 = compare_window(p2, scfg, dag_cfg=cfg_cmp, check_fallback=True, check_score=True, label=f"{lbl}_2")
        assert d1.optimal_score == d2.optimal_score
        assert d1.unambiguous_dels == d2.unambiguous_dels
        assert d1.has_del_ambiguity == d2.has_del_ambiguity
        assert [(c.r_lo, c.r_hi, c.k_ref, c.k_alt, c.unit_bp) for c in d1.unambiguous_cnvs] == [
            (c.r_lo, c.r_hi, c.k_ref, c.k_alt, c.unit_bp) for c in d2.unambiguous_cnvs
        ]
        assert [(a[0], a[1], len(a[2])) for a in d1.ambiguous_cnv_loci] == [
            (a[0], a[1], len(a[2])) for a in d2.ambiguous_cnv_loci
        ]
        assert f1 is not None and f2 is not None
        assert f1.optimal_score == f2.optimal_score
