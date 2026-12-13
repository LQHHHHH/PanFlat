"""Unit and differential tests for panflat.sv_window_core."""

from __future__ import annotations

import ast
from pathlib import Path
import random
import time
import tracemalloc

import pytest

from panflat.local_sv_solver import (
    ShadowSolverConfig,
    WindowCNVObservation,
    WindowProblem,
    solve_window_dag,
    solve_window_exhaustive_oracle,
)
from panflat.models import Step
from panflat.sv_window_core import WindowCoreResult, solve_window_core
from tests.e2e.helpers import make_complex_seq


def _mk_steps(spec: str) -> tuple[Step, ...]:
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


def _spans_covered(
    spans: tuple[tuple[int, int, tuple[tuple[str, str], ...], int], ...],
    other: object,
) -> bool:
    other_spans = set(other.equal_copy_spans)  # type: ignore[attr-defined]
    other_ranks = set(other.matched_1to1_ranks)  # type: ignore[attr-defined]
    other_ins = set(other.internal_ins_ranks)  # type: ignore[attr-defined]
    other_unm = set(other.unmatched_ins_node_ids)  # type: ignore[attr-defined]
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


def _assert_core_matches_dag(
    core_res: WindowCoreResult,
    dag_res: object,
    label: str,
    *,
    strict_eq_spans: bool = True,
) -> None:
    assert core_res.solve_status == "complete", label
    assert core_res.fallback_reason is None, label
    assert core_res.replay_verified and core_res.single_consumption_verified, label
    assert core_res.optimal_score == dag_res.optimal_score, label  # type: ignore[attr-defined]
    assert core_res.n_optimal_paths == dag_res.n_optimal_paths, label  # type: ignore[attr-defined]
    assert core_res.unambiguous_cnvs == dag_res.unambiguous_cnvs, label  # type: ignore[attr-defined]
    assert core_res.subthreshold_cnvs == dag_res.subthreshold_cnvs, label  # type: ignore[attr-defined]
    assert core_res.ambiguous_cnv_loci == dag_res.ambiguous_cnv_loci, label  # type: ignore[attr-defined]
    assert core_res.unambiguous_dels == dag_res.unambiguous_dels, label  # type: ignore[attr-defined]
    assert core_res.has_del_ambiguity == dag_res.has_del_ambiguity, label  # type: ignore[attr-defined]
    assert core_res.ambiguous_del_alternatives == dag_res.ambiguous_del_alternatives, label  # type: ignore[attr-defined]
    assert core_res.non_preserved_ref_bp_ivs == dag_res.non_preserved_ref_bp_ivs, label  # type: ignore[attr-defined]
    assert core_res.matched_1to1_ranks == dag_res.matched_1to1_ranks, label  # type: ignore[attr-defined]
    assert core_res.internal_ins_ranks == dag_res.internal_ins_ranks, label  # type: ignore[attr-defined]
    assert core_res.unmatched_ins_node_ids == dag_res.unmatched_ins_node_ids, label  # type: ignore[attr-defined]
    if strict_eq_spans:
        assert core_res.equal_copy_spans == dag_res.equal_copy_spans, label  # type: ignore[attr-defined]
    else:
        assert _spans_covered(dag_res.equal_copy_spans, core_res), label  # type: ignore[attr-defined]
        assert _spans_covered(core_res.equal_copy_spans, dag_res), label  # type: ignore[attr-defined]
    conv = core_res.to_window_solve_result()
    assert conv.optimal_score == core_res.optimal_score


def test_ast_simplicity_and_function_length_redline() -> None:
    """Every function/method in panflat/sv_window_core.py must be <= 120 lines with zero nested closures."""
    src_path = Path(__file__).resolve().parents[2] / "panflat" / "sv_window_core.py"
    src = src_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    func_nodes: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            func_nodes.append(node)
            assert node.end_lineno is not None
            length = node.end_lineno - node.lineno + 1
            assert length <= 120, f"{node.name} is {length} lines (> 120)"
            for inner in ast.walk(node):
                if inner is not node and isinstance(inner, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    raise AssertionError(f"Nested closure {inner.name} inside {node.name}")
    assert len(func_nodes) >= 10


def test_parity_with_dag_on_all_7_acceptance_cases() -> None:
    """100% parity with solve_window_dag on all 7 cases from test_sv_fallback_contract.py."""
    special = {"X": "G", "Z": "C"}
    nodes = {
        ch: special.get(ch, make_complex_seq(80, 700 + i))
        for i, ch in enumerate(sorted(set("LRABDEXZ")))
    }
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
        ("composite-control", "AB" * 5 + "D" + "AB" * 45, "AB" * 51, True),
        ("composite-limit", "AB" * 5 + "D" + "AB" * 46, "AB" * 52, True),
        ("regression", "AB" * 3 + "D" + "AB" * 48, "AB" * 52, True),
        ("tie-control", "AADAAEAA", "AAAAAAXA", True),
        ("tie", "AADAAEAA" + tail, "AAAAAAXA" + tail, False),
        ("copy-control", "AADAAEAA", "AXAAAAAAXA", True),
        ("copy", "AADAAEAA" + tail, "AXAAAAAAXA" + tail, False),
    ]
    for label, ref_s, alt_s, strict_eq in cases:
        prob = WindowProblem(
            ref_steps=_mk_steps(ref_s),
            branch_steps=_mk_steps(alt_s),
            nodes=nodes,
            ref_rank_offset=1,
            ref_bp_offset=80,
        )
        dag_res = solve_window_dag(prob, relaxed)
        assert dag_res.fallback_reason is None, label
        core_res = solve_window_core(prob)
        _assert_core_matches_dag(core_res, dag_res, label, strict_eq_spans=strict_eq)


def test_parity_with_dag_and_oracle_across_300_randomized_trials() -> None:
    """100% parity with solve_window_dag and brute-force oracle across 300 trials (seed=20261212)."""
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
        dag_res = solve_window_dag(prob, cfg)
        ex_res = solve_window_exhaustive_oracle(prob, cfg)
        core_res = solve_window_core(prob, cfg)
        _assert_core_matches_dag(core_res, dag_res, f"trial={trial}", strict_eq_spans=True)
        _assert_core_matches_dag(core_res, ex_res, f"trial={trial}:oracle", strict_eq_spans=True)


def test_section5_counterexamples_and_large_tie_o_e_consensus() -> None:
    """Verify all §5 window counterexamples including >64 optimal-path ties in O(|E|)."""
    nodes = {
        ch: make_complex_seq(80, 1100 + i)
        for i, ch in enumerate("ABDX")
    }
    nodes["X"] = "G"
    nodes["Y"] = "T"

    # 1. Clean pure array A^10 -> A^11 (O(L) fast path)
    r1 = solve_window_core(WindowProblem(_mk_steps("A" * 10), _mk_steps("A" * 11), nodes, 1, 80))
    assert r1.used_fast_path is True
    assert r1.n_optimal_paths == 1
    assert [(c.r_lo, c.r_hi, c.k_ref, c.k_alt) for c in r1.unambiguous_cnvs] == [(1, 11, 10, 11)]
    assert r1.unambiguous_dels == ()

    # 2. (AB)^5 D (AB)^46 -> (AB)^52
    r2 = solve_window_core(WindowProblem(_mk_steps("AB" * 5 + "D" + "AB" * 46), _mk_steps("AB" * 52), nodes, 1, 80))
    assert r2.solve_status == "complete"
    assert r2.unambiguous_dels == ((880, 960),)
    assert [(c.r_lo, c.r_hi, c.unit_tokens, c.k_ref, c.k_alt) for c in r2.unambiguous_cnvs] == [
        (12, 104, (("A", "+"), ("B", "+")), 46, 47)
    ]

    # 3. A^5 D A^59 -> A^64 (total A conserved, D deleted, NO A contraction)
    r3 = solve_window_core(WindowProblem(_mk_steps("A" * 5 + "D" + "A" * 59), _mk_steps("A" * 64), nodes, 1, 80))
    assert r3.solve_status == "complete"
    assert r3.unambiguous_cnvs == ()
    assert r3.ambiguous_cnv_loci == ()
    assert r3.unambiguous_dels == ((480, 560),)

    # 4. A^68 -> A^30 X A^30 (X=1bp, n_optimal_paths=61, dels=())
    r4 = solve_window_core(WindowProblem(_mk_steps("A" * 68), _mk_steps("A" * 30 + "X" + "A" * 30), nodes, 1, 80))
    assert r4.solve_status == "complete"
    assert r4.n_optimal_paths == 61
    assert r4.unambiguous_dels == ()
    assert r4.has_del_ambiguity is True
    assert r4.non_preserved_ref_bp_ivs == ((80, 5520),)
    assert r4.unmatched_ins_node_ids == ("X",)

    # 5. Large-tie A^200 -> A^90 X A^90 (n_optimal_paths=181 > 64, solved fast in O(|E|))
    t0 = time.perf_counter()
    r5 = solve_window_core(WindowProblem(_mk_steps("A" * 200), _mk_steps("A" * 90 + "X" + "A" * 90), nodes, 1, 80))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert r5.solve_status == "complete"
    assert r5.fallback_reason is None
    assert r5.n_optimal_paths == 181
    assert r5.unambiguous_dels == ()
    assert r5.has_del_ambiguity is True
    assert r5.non_preserved_ref_bp_ivs == ((80, 16080),)
    assert r5.replay_verified and r5.single_consumption_verified
    assert elapsed_ms < 2000.0

    # 6. (AX)^31 BB -> BBB (AY)^31 with A=10bp, X/Y=1bp, B=80bp -> cnvs=(), dels=()
    cross_nodes = {
        "A": make_complex_seq(10, 2001),
        "B": make_complex_seq(80, 2002),
        "X": "C",
        "Y": "G",
    }
    p6 = WindowProblem(_mk_steps("AX" * 31 + "BB"), _mk_steps("BBB" + "AY" * 31), cross_nodes, 1, 80)
    r6 = solve_window_core(p6)
    d6 = solve_window_dag(
        p6,
        ShadowSolverConfig(
            dag_max_state_cells=25_000,
            dag_max_edges=150_000,
            max_enumerated_optimal_paths=10_000,
        ),
    )
    _assert_core_matches_dag(r6, d6, "cross_ax_bb")
    assert r6.unambiguous_cnvs == ()
    assert r6.subthreshold_cnvs == ()
    assert r6.ambiguous_cnv_loci == ()
    assert r6.unambiguous_dels == ()

    # 7. A^10 D -> A^11 (delta_bp=0, MUST emit DEL(D) + CNV(A: 10->11), never ref)
    r7 = solve_window_core(WindowProblem(_mk_steps("A" * 10 + "D"), _mk_steps("A" * 11), nodes, 1, 80))
    assert r7.solve_status == "complete"
    assert r7.unambiguous_dels == ((880, 960),)
    assert [(c.r_lo, c.r_hi, c.k_ref, c.k_alt) for c in r7.unambiguous_cnvs] == [(1, 11, 10, 11)]


def test_exponential_ties_without_64_path_limit_and_fast_path_guards() -> None:
    """Verify O(|E|) handles 2^10 and 2^20 tied optimal paths under default config + fast-path rules."""
    nodes: dict[str, str] = {"A": make_complex_seq(80, 3001), "B": make_complex_seq(80, 3002), "S": make_complex_seq(60, 3003)}

    def _build_inv_tie_prob(n_blocks: int) -> WindowProblem:
        ref_parts: list[Step] = []
        br_parts: list[Step] = []
        for k in range(n_blocks):
            tk = f"TK{k}"
            nodes[tk] = make_complex_seq(60, 3100 + k)
            if k > 0:
                ref_parts.append(Step("S", "-"))
                br_parts.append(Step("S", "+"))
            ref_parts.extend([Step(tk, "-"), Step(tk, "-")])
            br_parts.append(Step(tk, "+"))
        return WindowProblem(tuple(ref_parts), tuple(br_parts), nodes, 1, 80)

    res_10 = solve_window_core(_build_inv_tie_prob(10))
    assert res_10.solve_status == "complete"
    assert res_10.n_optimal_paths == 2**10
    assert res_10.unambiguous_dels == ()
    assert res_10.has_del_ambiguity is True
    assert res_10.replay_verified and res_10.single_consumption_verified

    res_20 = solve_window_core(
        _build_inv_tie_prob(20),
        ShadowSolverConfig(max_homolog_align_calls=10_000),
    )
    assert res_20.solve_status == "complete"
    assert res_20.n_optimal_paths == 2**20
    assert res_20.unambiguous_dels == ()
    assert res_20.has_del_ambiguity is True
    assert res_20.replay_verified and res_20.single_consumption_verified

    # Identical ref and branch (B == Q) solves cleanly via mandatory 1-to-1 match with 0 CNVs/DELs
    r_eq = solve_window_core(WindowProblem(_mk_steps("A" * 58), _mk_steps("A" * 58), nodes, 1, 80))
    assert r_eq.solve_status == "complete"
    assert r_eq.n_optimal_paths == 1
    assert r_eq.unambiguous_cnvs == ()
    assert r_eq.unambiguous_dels == ()
    assert len(r_eq.matched_1to1_ranks) == 58

    # Fast path honors min_sv_len (subthreshold), single-copy phase, and composite units
    small_nodes = {"A": make_complex_seq(20, 3501), "B": make_complex_seq(30, 3502)}
    r_sub = solve_window_core(WindowProblem(_mk_steps("A" * 5), _mk_steps("A" * 6), small_nodes, 1, 80))
    assert r_sub.used_fast_path is True
    assert r_sub.unambiguous_cnvs == ()
    assert len(r_sub.subthreshold_cnvs) == 1
    assert r_sub.subthreshold_cnvs[0].is_sv_cnv is False

    r_comp = solve_window_core(WindowProblem(_mk_steps("AB" * 10), _mk_steps("AB" * 12), small_nodes, 1, 80))
    assert r_comp.used_fast_path is True
    assert [(c.unit_tokens, c.k_ref, c.k_alt) for c in r_comp.unambiguous_cnvs] == [((("A", "+"), ("B", "+")), 10, 12)]

    r_phase = solve_window_core(WindowProblem(_mk_steps("AB"), _mk_steps("BABA"), small_nodes, 1, 80))
    assert r_phase.used_fast_path is False
    assert r_phase.unambiguous_cnvs == ()


def test_boundary_touching_homolog_del_and_cross_segment_transposition() -> None:
    """Verify touching HOMOLOG residual DEL + DEL merge and cross-segment 1-to-1 transposition."""
    flank = make_complex_seq(90, 4001)
    lost = "A" + make_complex_seq(109, 4002)
    alt_suf = "C" + make_complex_seq(74, 4003)
    d_seq = make_complex_seq(80, 4004)
    nodes = {
        "P": flank + lost,
        "Q": flank + alt_suf,
        "D": d_seq,
        "H": d_seq,
    }
    prob_touch = WindowProblem(_mk_steps("PD"), _mk_steps("Q"), nodes, 1, 80)
    dag_t = solve_window_dag(prob_touch)
    core_t = solve_window_core(prob_touch)
    _assert_core_matches_dag(core_t, dag_t, "touching_homolog_del")
    assert core_t.unambiguous_dels == ((170, 360),)

    # Cross-segment transposition across mandatory segment ZY^33
    zy_nodes = {"Z": "AC", "Y": "TG", "D": d_seq, "H": d_seq}
    seg = tuple(Step(c, "+") for c in ("Z", "Y") * 33)
    prob_tr = WindowProblem((Step("D", "+"),) + seg, seg + (Step("H", "+"),), zy_nodes, 1, 80)
    core_tr = solve_window_core(prob_tr)
    assert core_tr.solve_status == "complete"
    assert core_tr.unambiguous_dels == ()
    assert core_tr.non_preserved_ref_bp_ivs == ()


def test_budget_exceeded_fail_closed_and_mandatory_isolation() -> None:
    """Verify fail-closed unresolved/partial behavior when state or edge budgets are exceeded."""
    nodes = {c: make_complex_seq(80, 5000 + i) for i, c in enumerate("ADEXMC")}
    prob = WindowProblem(_mk_steps("AADAAEAA"), _mk_steps("AAAAAAXA"), nodes, 1, 80)

    r_states = solve_window_core(prob, max_states=3)
    assert r_states.solve_status == "unresolved"
    assert r_states.fallback_reason is not None and "state_limit" in r_states.fallback_reason
    assert r_states.n_optimal_paths == 0
    assert r_states.unambiguous_cnvs == ()
    assert r_states.unambiguous_dels == ()
    assert r_states.unknown_ref_rank_spans == ((1, 9),)
    assert r_states.unknown_query_rank_spans == ((0, 8),)
    assert r_states.unknown_ref_bp_ivs == ((80, 720),)
    assert r_states.replay_verified is False

    r_cfg_states = solve_window_core(prob, ShadowSolverConfig(dag_max_state_cells=1))
    assert r_cfg_states.solve_status == "unresolved"
    assert r_cfg_states.fallback_reason is not None and "state_limit" in r_cfg_states.fallback_reason

    r_edges = solve_window_core(prob, max_edges=4)
    assert r_edges.solve_status == "unresolved"
    assert r_edges.fallback_reason is not None and "edge_limit" in r_edges.fallback_reason
    assert r_edges.unknown_ref_rank_spans == ((1, 9),)

    # Mandatory segment separates budget-exceeded left region from clean right CNV (C^2 -> C^3)
    prob_part = WindowProblem(
        _mk_steps("AADAAEAADAAEAA" + "M" + "CC"),
        _mk_steps("AAAAAAXAAAAAAXA" + "M" + "CCC"),
        nodes,
        1,
        80,
    )
    r_part = solve_window_core(prob_part, max_states=10)
    assert r_part.solve_status == "partial"
    assert r_part.unambiguous_dels == ()
    assert r_part.has_del_ambiguity is True
    assert r_part.unknown_ref_rank_spans == ((1, 15),)
    assert r_part.unknown_query_rank_spans == ((0, 15),)
    assert 15 in r_part.matched_1to1_ranks
    assert [(c.r_lo, c.r_hi, c.k_ref, c.k_alt) for c in r_part.unambiguous_cnvs] == [(16, 18, 2, 3)]


def test_tricky_structural_parity_and_compact_store_compatibility() -> None:
    """Verify tricky homology/rotation/split/overlapping-DEL cases and CompactNodeStore inputs."""
    from panflat.models import CompactNodeStore, LazyStepTuple

    seq_u = make_complex_seq(80, 6101)
    seq_d = make_complex_seq(80, 6102)
    nodes = {
        "A": make_complex_seq(80, 6103),
        "B": make_complex_seq(80, 6104),
        "C": make_complex_seq(80, 6105),
        "M": make_complex_seq(80, 6106),
        "U": seq_u,
        "H": seq_u,
        "X": seq_u,
        "1": seq_d,
        "2": seq_d,
        "Y": seq_d,
        "Z": make_complex_seq(80, 6107),
    }
    cases = [
        ("graph_tandem_priority", "HU", "UU"),
        ("homolog_non_tandem", "HU", "XU"),
        ("event_level_tie_del_unamb_cnv", "12U", "YUU"),
        ("ambiguous_cnv_loci", "UAU", "UUU"),
        ("dual_cnv", "AABB", "AAAB"),
        ("cyclic_rotation", "BABA", "ABABAB"),
        ("split_not_cnv", "U", "UAUU"),
        ("inv_split_not_cnv", "UU", "UAU-"),
        ("overlapping_del_no_fab", "1M2", "Y"),
        ("transposition_ab_ba", "AB", "BA"),
    ]
    for label, ref_s, br_s in cases:
        prob = WindowProblem(_mk_steps(ref_s), _mk_steps(br_s), nodes, 1, 80)
        dag_r = solve_window_dag(prob)
        core_r = solve_window_core(prob)
        _assert_core_matches_dag(core_r, dag_r, label)

    # CompactNodeStore + LazyStepTuple compatibility
    import numpy as np
    s1, s2, s3 = nodes["A"], nodes["B"], nodes["Z"]
    seq_b = (s1 + s2 + s3).encode("ascii")
    offsets = np.array([0, 0, len(s1), len(s1) + len(s2), len(seq_b)], dtype=np.int64)
    lens = np.array([0, len(s1), len(s2), len(s3)], dtype=np.int64)
    cstore = CompactNodeStore(seq_b, offsets, lens, 3)
    r_lazy = LazyStepTuple(np.array([1, 1, 2], dtype=np.int32))
    q_lazy = LazyStepTuple(np.array([1, 1, 1, 2], dtype=np.int32))
    res_lazy = solve_window_core(WindowProblem(r_lazy, q_lazy, cstore, 1, 80))  # type: ignore[arg-type]
    assert res_lazy.solve_status == "complete"
    assert [(c.r_lo, c.r_hi, c.k_ref, c.k_alt) for c in res_lazy.unambiguous_cnvs] == [(1, 3, 2, 3)]


def test_slots_default_config_check_and_fail_closed_120_locus() -> None:
    """Verify slots=True default config comparison and 120-locus fail-closed memory/time limits."""
    nodes_ax = {"A": make_complex_seq(80, 700), "X": make_complex_seq(80, 701)}
    prob_200 = WindowProblem(
        tuple([Step("A", "+")] * 200),
        tuple([Step("A", "+")] * 80 + [Step("X", "+")] + [Step("A", "+")] * 80),
        nodes_ax,
        1,
        80,
    )
    # Needs >12,675 states (4225 * 3) and >25,000 edge ops; passes under default ShadowSolverConfig()
    # and fails closed only when explicit tight limits or lowered ShadowSolverConfig are supplied.
    res_none = solve_window_core(prob_200)
    res_default = solve_window_core(prob_200, ShadowSolverConfig())
    assert res_none.solve_status == "complete"
    assert res_default.solve_status == "complete"
    assert res_none.optimal_score == res_default.optimal_score
    res_old_bug = solve_window_core(prob_200, max_states=12_675, max_edges=25_000)
    assert res_old_bug.solve_status == "unresolved"
    res_custom_cfg = solve_window_core(
        prob_200, ShadowSolverConfig(dag_max_state_cells=4_000, dag_max_edges=24_000)
    )
    assert res_custom_cfg.solve_status == "unresolved"

    # 120-locus private spacer must fail closed cleanly in < 2s and < 12 MiB peak.
    nodes120: dict[str, str] = {"U": make_complex_seq(80, seed=1)}
    r120: list[Step] = []
    q120: list[Step] = []
    for idx in range(120):
        rn, qn = f"ref{idx}", f"alt{idx}"
        nodes120[rn] = make_complex_seq(80, seed=1000 + idx)
        nodes120[qn] = make_complex_seq(80, seed=2000 + idx)
        r120.extend([Step("U", "+"), Step("U", "+"), Step(rn, "+")])
        q120.extend([Step("U", "+"), Step("U", "+"), Step("U", "+"), Step(qn, "+")])
    prob120 = WindowProblem(tuple(r120), tuple(q120), nodes120, 1, 80)
    tracemalloc.start()
    t0 = time.perf_counter()
    res120 = solve_window_core(prob120)
    dt120 = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert res120.solve_status == "unresolved"
    assert dt120 < 2.0, f"120-locus took {dt120:.3f}s"
    assert peak_bytes < 12 * 1024 * 1024, f"120-locus peak {peak_bytes / (1024 * 1024):.2f} MiB"


def test_del_coalescing_across_ins_bridges_with_homolog_residuals() -> None:
    """DEL+INS+HOMOLOG_BLOCK coalesces both >=50bp and <50bp residual DELs with 100% DAG parity."""
    nodes = {
        "A": make_complex_seq(80, 5000),
        "B": make_complex_seq(80, 5001),
        "D0": make_complex_seq(120, 5002),
        "D1": make_complex_seq(80, 5003),
        "I1": make_complex_seq(60, 5004),
        "I2": make_complex_seq(60, 5005),
        "R_BIG": make_complex_seq(150, 5006),
        "R_SML": make_complex_seq(110, 5007),
        "R_A40": make_complex_seq(110, 5008),
        "R_B40": make_complex_seq(110, 5009),
    }
    nodes["Q_BIG_SUF"] = nodes["R_BIG"][80:]  # prefix 80bp (>=50bp) residual DEL
    nodes["Q_SML_SUF"] = nodes["R_SML"][40:]  # prefix 40bp (<50bp) residual DEL
    nodes["Q_SML_PRE"] = nodes["R_SML"][:70]  # suffix 40bp (<50bp) residual DEL
    nodes["Q_A40"] = nodes["R_A40"][:70]      # trailing 40bp (<50bp) DEL
    nodes["Q_B40"] = nodes["R_B40"][40:]      # leading 40bp (<50bp) DEL

    cfg = ShadowSolverConfig()
    cases = [
        (
            "del_ins_hom_lt50",
            ("A", "D0", "R_SML", "B"),
            ("A", "I1", "Q_SML_SUF", "B"),
            ((160, 320),),
        ),
        (
            "del_2ins_hom_ge50",
            ("A", "D0", "R_BIG", "B"),
            ("A", "I1", "I2", "Q_BIG_SUF", "B"),
            ((160, 360),),
        ),
        (
            "hom_lt50_ins_del",
            ("A", "R_SML", "D0", "B"),
            ("A", "Q_SML_PRE", "I1", "B"),
            ((230, 390),),
        ),
        (
            "del_ins_del",
            ("A", "D0", "D1", "B"),
            ("A", "I1", "B"),
            ((160, 360),),
        ),
        (
            "hom_lt50_ins_hom_lt50",
            ("A", "R_A40", "R_B40", "B"),
            ("A", "Q_A40", "I1", "Q_B40", "B"),
            ((230, 310),),
        ),
    ]
    for label, ref_nids, alt_nids, exp_dels in cases:
        prob = WindowProblem(
            tuple(Step(nid, "+") for nid in ref_nids),
            tuple(Step(nid, "+") for nid in alt_nids),
            nodes,
            1,
            80,
        )
        dag_res = solve_window_dag(prob, cfg)
        assert dag_res.fallback_reason is None, label
        core_res = solve_window_core(prob, cfg)
        _assert_core_matches_dag(core_res, dag_res, label)
        assert core_res.unambiguous_dels == exp_dels, label


def test_exact_64bit_kmer_homology_inv_large_and_hom_large() -> None:
    """Exact 64-bit k-mer filtering solves inv-large and hom-large under default config in < 1s."""
    nodes = {ch: make_complex_seq(80, 700 + i) for i, ch in enumerate(sorted(set("ABCDHX")))}
    nodes["H"] = nodes["D"]
    relaxed = ShadowSolverConfig(
        dag_max_state_cells=50_000,
        dag_max_edges=250_000,
        max_enumerated_optimal_paths=10_000,
        dag_max_steps_per_side=400,
        max_homolog_align_calls=50_000,
        max_homolog_pair_checks=2_000_000,
    )

    prob_inv = WindowProblem(
        _mk_steps("X+" + "A+" * 35 + "B+" * 35),
        _mk_steps("B+" * 36 + "X-" + "A+" * 36),
        nodes,
        1,
        80,
    )
    t0 = time.perf_counter()
    core_inv = solve_window_core(prob_inv)
    dt_inv = time.perf_counter() - t0
    dag_inv = solve_window_dag(prob_inv, relaxed)
    assert dag_inv.fallback_reason is None
    _assert_core_matches_dag(core_inv, dag_inv, "inv-large")
    assert dt_inv < 1.0, f"inv-large took {dt_inv:.3f}s"

    prob_hom = WindowProblem(
        _mk_steps("D" + "A" * 32 + "C" + "B" * 33),
        _mk_steps("B" * 34 + "H" + "A" * 32 + "CC"),
        nodes,
        1,
        80,
    )
    t1 = time.perf_counter()
    core_hom = solve_window_core(prob_hom)
    dt_hom = time.perf_counter() - t1
    dag_hom = solve_window_dag(prob_hom, relaxed)
    assert dag_hom.fallback_reason is None
    _assert_core_matches_dag(core_hom, dag_hom, "hom-large")
    assert dt_hom < 1.0, f"hom-large took {dt_hom:.3f}s"


def test_fast_paths_empty_rotated_and_linear_q_run() -> None:
    """Verify empty-side O(L), rotated array O(L), linear K_q>64 Q-run, and unsplit mandatory flag."""
    nodes = {ch: make_complex_seq(80, 800 + i) for i, ch in enumerate("ABCDEFXZ")}

    # Empty query / empty ref fast paths vs DAG on small inputs and O(L) speed on large inputs.
    for label, rs, qs in [("A6_empty", "A" * 6, ""), ("empty_A6", "", "A" * 6)]:
        p = WindowProblem(_mk_steps(rs), _mk_steps(qs), nodes, 1, 80)
        dag = solve_window_dag(p)
        core = solve_window_core(p)
        assert core.used_fast_path
        _assert_core_matches_dag(core, dag, label)

    core_385 = solve_window_core(WindowProblem(_mk_steps("A" * 385), (), nodes, 1, 80))
    assert core_385.solve_status == "complete" and core_385.used_fast_path
    assert core_385.unambiguous_dels == ((80, 80 + 385 * 80),)
    core_empty_50 = solve_window_core(WindowProblem((), _mk_steps("A" * 50), nodes, 1, 80))
    assert core_empty_50.solve_status == "complete" and core_empty_50.used_fast_path
    assert core_empty_50.unmatched_ins_node_ids == ("A",)

    # Rotated equal-copy arrays vs DAG on small cases (equal, unequal lengths, cross-node homology) + U1 (CD)^316 vs (DC)^316.
    rot_cases = [
        ("rot_CD5", "CD" * 5, "DC" * 5, {"C": make_complex_seq(80, 1), "D": make_complex_seq(80, 2)}, True),
        ("rot_ABC5", "ABC" * 5, "BCA" * 5, {"A": make_complex_seq(80, 3), "B": make_complex_seq(80, 4), "C": make_complex_seq(80, 5)}, True),
        ("rot_unequal_CD5", "CD" * 5, "DC" * 5, {"C": make_complex_seq(30, 6), "D": make_complex_seq(80, 7)}, True),
        ("rot_unequal_rev", "CD" * 5, "DC" * 5, {"C": make_complex_seq(80, 8), "D": make_complex_seq(30, 9)}, True),
        ("rot_unequal_ABC5", "ABC" * 5, "BCA" * 5, {"A": make_complex_seq(80, 10), "B": make_complex_seq(40, 11), "C": make_complex_seq(40, 12)}, True),
        ("rot_hom_C_eq_D", "CD" * 5, "DC" * 5, {"C": nodes["C"], "D": nodes["C"]}, False),
    ]
    for label, rs, qs, nd, expect_fast in rot_cases:
        p = WindowProblem(_mk_steps(rs), _mk_steps(qs), nd, 1, 80)
        dag = solve_window_dag(p)
        core = solve_window_core(p)
        assert core.used_fast_path == expect_fast, label
        _assert_core_matches_dag(core, dag, label)

    u1_t0 = time.perf_counter()
    u1_res = solve_window_core(WindowProblem(_mk_steps("CD" * 316), _mk_steps("DC" * 316), nodes, 1, 80))
    assert u1_res.solve_status == "complete" and u1_res.used_fast_path
    assert u1_res.optimal_score == (100_960, 50_480, 0, 0, 0, -2)
    assert u1_res.n_optimal_paths == 2
    assert (time.perf_counter() - u1_t0) < 0.1

    # Linear O(K_q) Q-run: ADA -> A^1000 keeps separator deletion and runs fast.
    ada_t0 = time.perf_counter()
    ada_res = solve_window_core(WindowProblem(_mk_steps("ADA"), _mk_steps("A" * 1000), nodes, 1, 80))
    ada_dt = time.perf_counter() - ada_t0
    assert ada_res.solve_status == "complete"
    assert ada_res.unambiguous_cnvs == ()
    assert ada_res.unambiguous_dels == ((160, 240),)
    assert [(k[0], k[1]) for k in ada_res.ambiguous_cnv_loci] == [(1, 2), (3, 4)]
    assert ada_dt < 0.25, f"ADA->A^1000 took {ada_dt * 1000:.1f}ms"

    # Cross-suite wave2 compatibility: test_fallback_copy_splits + allow_mandatory_split=False.
    relaxed = ShadowSolverConfig(dag_max_state_cells=50_000, dag_max_edges=250_000, max_enumerated_optimal_paths=10_000, dag_max_steps_per_side=400)
    for label, rs, qs in [
        ("ab_phase", "AB" + "D" + "AB" * 46, "BA" * 48),
        ("multi_spacer", "AB" * 3 + "E" + "AB" * 4 + "F" + "AB" * 5, "AB" * 13),
        ("abcbabcb", "ABCBABCB", "BCBABCB"),
    ]:
        p = WindowProblem(_mk_steps(rs), _mk_steps(qs), nodes, 1, 80)
        _assert_core_matches_dag(solve_window_core(p), solve_window_dag(p, relaxed), label)

    ref_m: list[str] = []
    alt_m: list[str] = []
    for idx in range(6):
        f, g, sp = f"F{idx}", f"G{idx}", f"Spacer{idx}"
        ref_m.extend([f, f, g, g, sp])
        alt_m.extend([g, g, g, f, f, f, sp])
    mid_rank = len(ref_m) + 4
    ref_m.extend(["U", "U", "x", "U", "U", "y", "U", "U"])
    alt_m.extend(["U", "U", "a", "U", "U", "U", "b", "U", "U", "U", "c", "U", "U"])
    mn = {nid: make_complex_seq(80, 4400 + i) for i, nid in enumerate(sorted(set(ref_m + alt_m)))}
    res_unsplit = solve_window_core(
        WindowProblem(tuple(Step(x, "+") for x in ref_m), tuple(Step(x, "+") for x in alt_m), mn, 1, 80),
        allow_mandatory_split=False,
    )
    assert res_unsplit.solve_status == "complete"
    assert res_unsplit.has_del_ambiguity
    assert [
        (obs.r_lo, obs.r_hi, obs.k_ref, obs.k_alt)
        for obs in res_unsplit.unambiguous_cnvs
        if obs.unit_tokens == (("U", "+"),)
    ] == [(mid_rank, mid_rank + 2, 2, 3)]
    # Ensure partial match / complete preserves WindowCNVObservation fields cleanly
    assert isinstance(res_unsplit.unambiguous_cnvs[0], WindowCNVObservation)


def test_homolog_budget_fast_fail_and_shared_bitmask_parity() -> None:
    """Verify exact homolog_align_limit/homolog_pair_limit fast-fail and shared-only bitmasks."""
    seed = make_complex_seq(20, 9101)
    # 1. Mixed shared/private, all-private, and all-shared parity vs solve_window_dag (including seed_ok path).
    n_mix = {
        "S0": make_complex_seq(40, 9102),
        "S1": seed + make_complex_seq(25, 9103),
        "P0": make_complex_seq(12, 9104) + seed[:10],
        "P1": seed[10:] + make_complex_seq(15, 9105),
        "Q0": make_complex_seq(25, 9106),
        "Q1": make_complex_seq(30, 9107),
    }
    cases = [
        ("mixed", ("S0", "P0", "P1"), ("Q0", "S0")),
        ("all_private", ("P0", "P1"), ("Q0", "Q1")),
        ("all_shared", ("S0", "S1", "S0"), ("S1", "S0", "S0")),
        ("hom_mixed", ("P0", "P1", "S0"), ("Q0", "S1", "S0")),
    ]
    for label, r_nids, q_nids in cases:
        p = WindowProblem(_mk_steps(r_nids), _mk_steps(q_nids), n_mix, 1, 80)
        _assert_core_matches_dag(solve_window_core(p), solve_window_dag(p), label)

    # 2. PGGB-like 1-bp-node bubbles hitting >1024 unique non-identical spans must fail closed in <0.2s.
    r40 = make_complex_seq(40, 9201)
    r60 = make_complex_seq(60, 9202)
    r120 = make_complex_seq(120, 9203)
    n1 = {"Q0": make_complex_seq(10, 9204) + seed + make_complex_seq(10, 9205), "Q1": make_complex_seq(15, 9206)}
    r120_nids = [f"r_{i}" for i in range(40)] + [f"s_{i}" for i in range(20)] + [f"t_{i}" for i in range(60)]
    for i, base in enumerate(r40):
        n1[f"r_{i}"] = base
    for i, base in enumerate(seed):
        n1[f"s_{i}"] = base
    for i, base in enumerate(r120):
        n1[f"t_{i}"] = base
    p_120 = WindowProblem(_mk_steps(r120_nids), _mk_steps(("Q0", "Q1")), n1, 1, 80)
    t_dag0 = time.perf_counter()
    dag_120 = solve_window_dag(p_120)
    assert (time.perf_counter() - t_dag0) < 0.25
    assert dag_120.fallback_reason == "homolog_align_limit(1025>1024)"
    t_core0 = time.perf_counter()
    core_120 = solve_window_core(p_120)
    assert (time.perf_counter() - t_core0) < 0.25
    assert core_120.solve_status == "unresolved"
    assert core_120.fallback_reason == "homolog_align_limit(1025>1024)"

    for label, pre_len, post_len, q_nids in [
        ("m188_n2", 45, 123, ("Q0", "Q1")),
        ("m441_n1", 300, 121, ("Q0",)),
    ]:
        for i in range(pre_len):
            n1.setdefault(f"rp_{i}", r120[i % len(r120)])
        for i in range(post_len):
            n1.setdefault(f"tp_{i}", r60[i % len(r60)])
        r_nids = [f"rp_{i}" for i in range(pre_len)] + [f"s_{i}" for i in range(20)] + [f"tp_{i}" for i in range(post_len)]
        prob_hi = WindowProblem(_mk_steps(r_nids), _mk_steps(q_nids), n1, 1, 80)
        ts = time.perf_counter()
        res_hi = solve_window_core(prob_hi)
        assert (time.perf_counter() - ts) < 0.25, f"{label} slow"
        assert res_hi.solve_status == "unresolved"
        assert res_hi.fallback_reason == "homolog_align_limit(1025>1024)"

    # 3. Huge asymmetric private-node bubble (m=1, n=1042 and m=2, n=1042) hits homolog_pair_limit in <0.5s.
    n_priv = {"R5": "ACGTG", "R25": "AAAAA" + seed, "Qseed": "TTTTT" + seed + "CCCCC"}
    for idx in range(1042):
        n_priv[f"q_{idx}"] = "A" if idx % 2 == 0 else "C"
    t_p0 = time.perf_counter()
    res_p1 = solve_window_core(WindowProblem(_mk_steps(("R5",)), _mk_steps([f"q_{i}" for i in range(1042)]), n_priv, 1, 80))
    assert (time.perf_counter() - t_p0) < 0.5
    assert res_p1.solve_status == "unresolved"
    assert res_p1.fallback_reason == "homolog_pair_limit(300001>300000)"

    q_mid = [f"q_{i}" for i in range(520)] + ["Qseed"] + [f"q_{i}" for i in range(520, 1041)]
    t_p2 = time.perf_counter()
    res_p2 = solve_window_core(WindowProblem(_mk_steps(("R25", "R5")), _mk_steps(q_mid), n_priv, 1, 80))
    assert (time.perf_counter() - t_p2) < 0.5
    assert res_p2.solve_status == "unresolved"
    assert res_p2.fallback_reason == "homolog_pair_limit(300001>300000)"


def _brute_expand_oracle(
    rects: set[tuple[int, int, int, int]],
    m: int,
    n: int,
    ref_cum: list[int],
    q_cum: list[int],
    b_bits: list[int],
    q_bits: list[int],
    min_hom_bp: int,
    reach3: tuple[tuple[int, int, int], dict[int, tuple[int, int, int]], dict[int, tuple[int, int, int]]] | None,
) -> set[tuple[int, int, int, int]]:
    from panflat.sv_window_core import _span_bitmask

    n_cols = n + 1
    out: set[tuple[int, int, int, int]] = set()
    best3 = reach3[0] if reach3 is not None else (0, 0, 0)
    fwd3 = reach3[1] if reach3 is not None else {}
    bwd3 = reach3[2] if reach3 is not None else {}
    for i1 in range(m):
        for i2 in range(i1 + 1, m + 1):
            if ref_cum[i2] - ref_cum[i1] < min_hom_bp:
                continue
            bnm = _span_bitmask(b_bits, i1, i2)
            for j1 in range(n):
                for j2 in range(j1 + 1, n + 1):
                    if q_cum[j2] - q_cum[j1] < min_hom_bp:
                        continue
                    if (bnm & _span_bitmask(q_bits, j1, j2)) != 0:
                        continue
                    if not any(i1 <= bl and bh <= i2 and j1 <= ql and qh <= j2 for bl, bh, ql, qh in rects):
                        continue
                    if reach3 is not None:
                        f3 = fwd3.get(i1 * n_cols + j1)
                        b3 = bwd3.get(i2 * n_cols + j2)
                        if f3 is None or b3 is None or (f3[0] + b3[0], f3[1] + b3[1], f3[2] + b3[2]) != best3:
                            continue
                    out.add((i1, i2, j1, j2))
    return out


def test_expand_homolog_pareto_exact_parity_and_hang_regression() -> None:
    """Verify exact brute-force parity and <0.5s runtime on real 37-hap stall topologies."""
    from panflat.local_sv_solver import _cum_bp_for_steps
    from panflat.sv_window_core import (
        _build_step_bitmasks,
        _compute_s123_reachability,
        _expand_homolog_candidates,
        _expand_homolog_via_reach3,
    )

    rng = random.Random(20261213)
    for seed in range(50):
        m = rng.randint(1, 18) if seed % 3 != 0 else rng.randint(1, 8)
        n = rng.randint(1, 18) if seed % 3 != 1 else rng.randint(1, 8)
        min_hom = rng.choice([1, 4, 10, 19])
        n_shared = rng.randint(0, 4)
        nodes: dict[str, str] = {}
        for k in range(n_shared):
            nodes[f"S{k}"] = make_complex_seq(rng.randint(2, 12), seed * 100 + k)
        r_steps: list[Step] = []
        q_steps: list[Step] = []
        for i in range(m):
            if n_shared and rng.random() < 0.35:
                r_steps.append(Step(f"S{rng.randrange(n_shared)}", rng.choice(["+", "-"])))
            else:
                nid = f"R{i}"
                nodes[nid] = make_complex_seq(rng.randint(1, 12), seed * 1000 + i)
                r_steps.append(Step(nid, "+"))
        for j in range(n):
            if n_shared and rng.random() < 0.35:
                q_steps.append(Step(f"S{rng.randrange(n_shared)}", rng.choice(["+", "-"])))
            else:
                nid = f"Q{j}"
                nodes[nid] = make_complex_seq(rng.randint(1, 12), seed * 2000 + j)
                q_steps.append(Step(nid, "+"))

        prob = WindowProblem(tuple(r_steps), tuple(q_steps), nodes, 1, 100)
        ref_lens, ref_cum = _cum_bp_for_steps(prob.ref_steps, nodes)
        q_lens, q_cum = _cum_bp_for_steps(prob.branch_steps, nodes)
        b_bits, q_bits = _build_step_bitmasks(prob.ref_steps, prob.branch_steps)

        n_rects = rng.randint(1, max(2, min(40, m * n)))
        rects: set[tuple[int, int, int, int]] = set()
        for _ in range(n_rects):
            bl = rng.randrange(m)
            bh = rng.randint(bl + 1, m)
            ql = rng.randrange(n)
            qh = rng.randint(ql + 1, n)
            rects.add((bl, bh, ql, qh))
        if m >= 3 and n >= 3:
            # Force nested + boundary-sharing rects to exercise Pareto domination.
            rects.add((0, 3, 0, 3))
            rects.add((1, 2, 1, 2))
            rects.add((1, 3, 1, 2))
            rects.add((0, 2, 1, 3))

        # Test reach3=None (both unrestricted and tight budget).
        brute_no = _brute_expand_oracle(rects, m, n, ref_cum, q_cum, b_bits, q_bits, min_hom, None)
        got_no, _, fb_no = _expand_homolog_candidates(
            rects, m, n, ref_cum, q_cum, b_bits, q_bits, min_hom, None, 100_000,
        )
        assert fb_no is None, f"seed={seed} unexpected fb={fb_no}"
        assert got_no == brute_no, f"seed={seed} no-reach3 mismatch: got={len(got_no)} vs brute={len(brute_no)}"

        if brute_no:
            tight = max(0, len(brute_no) // 2)
            got_t, _, fb_t = _expand_homolog_candidates(
                rects, m, n, ref_cum, q_cum, b_bits, q_bits, min_hom, None, tight,
            )
            assert fb_t == f"homolog_pair_limit({tight + 1}>{tight})"
            assert got_t == set()

        # Test real reach3 from _compute_s123_reachability AND multi-bucket synthetic reach3.
        real_r3 = _compute_s123_reachability(prob, ref_lens, q_lens, {}, 32_768, 26_000)
        if real_r3 is not None:
            brute_r3 = _brute_expand_oracle(rects, m, n, ref_cum, q_cum, b_bits, q_bits, min_hom, real_r3)
            got_r3, _, fb_r3 = _expand_homolog_candidates(
                rects, m, n, ref_cum, q_cum, b_bits, q_bits, min_hom, real_r3, 100_000,
            )
            assert fb_r3 is None
            assert got_r3 == brute_r3, f"seed={seed} real-reach3 mismatch"
            if brute_r3:
                tight = len(brute_r3) - 1
                _, _, fb_rt = _expand_homolog_candidates(
                    rects, m, n, ref_cum, q_cum, b_bits, q_bits, min_hom, real_r3, tight,
                )
                assert fb_rt == f"homolog_pair_limit({tight + 1}>{tight})"

        # Multi-bucket admissible reach3 obeying dS2<=min(dr,dq) and dS1+dS3<=dr+dq.
        best_s2 = max(0, min(ref_cum[m], q_cum[n]) - min_hom * 2)
        syn_best3 = (2 * best_s2, best_s2, 0)
        n_cols = n + 1
        syn_fwd: dict[int, tuple[int, int, int]] = {}
        syn_bwd: dict[int, tuple[int, int, int]] = {}
        for i1 in range(m + 1):
            for j1 in range(n + 1):
                if rng.random() < 0.45:
                    s2_f = min(best_s2, ref_cum[i1], q_cum[j1])
                    syn_fwd[i1 * n_cols + j1] = (rng.choice([2 * s2_f, 0]), s2_f, 0)
        for i2 in range(m + 1):
            for j2 in range(n + 1):
                if rng.random() < 0.45:
                    f3_pick = rng.choice(list(syn_fwd.values())) if syn_fwd else (0, 0, 0)
                    rem_b = (syn_best3[0] - f3_pick[0], syn_best3[1] - f3_pick[1], syn_best3[2] - f3_pick[2])
                    if (
                        0 <= rem_b[1] <= min(ref_cum[m] - ref_cum[i2], q_cum[n] - q_cum[j2])
                        and rem_b[0] + rem_b[2] <= (ref_cum[m] - ref_cum[i2]) + (q_cum[n] - q_cum[j2])
                    ):
                        syn_bwd[i2 * n_cols + j2] = rem_b
        syn_r3 = (syn_best3, syn_fwd, syn_bwd)
        brute_syn = _brute_expand_oracle(rects, m, n, ref_cum, q_cum, b_bits, q_bits, min_hom, syn_r3)
        got_syn, _, fb_syn = _expand_homolog_candidates(
            rects, m, n, ref_cum, q_cum, b_bits, q_bits, min_hom, syn_r3, 100_000,
        )
        assert fb_syn is None
        assert got_syn == brute_syn, f"seed={seed} syn-reach3 mismatch"

    # Real-data hang regression 1: m=16, n=2500 with zero-slack best3 == ref_bp -> instant empty set.
    s_nids = [f"S_{k}" for k in range(16)]
    q_long_nids = [s_nids[0]] + [f"QL_{k}" for k in range(2484)] + s_nids[1:]
    n_hang1 = {nid: "AC" if idx % 2 else "TG" for idx, nid in enumerate(s_nids)}
    for k in range(2484):
        n_hang1[f"QL_{k}"] = "AT"
    p_hang1 = WindowProblem(_mk_steps(s_nids), _mk_steps(q_long_nids), n_hang1, 1, 100)
    r_lens1, r_cum1 = _cum_bp_for_steps(p_hang1.ref_steps, n_hang1)
    q_lens1, q_cum1 = _cum_bp_for_steps(p_hang1.branch_steps, n_hang1)
    b1, q1 = _build_step_bitmasks(p_hang1.ref_steps, p_hang1.branch_steps)
    r3_1 = _compute_s123_reachability(p_hang1, r_lens1, q_lens1, {}, 32_768, 26_000)
    assert r3_1 is not None
    rects1 = {(0, 10, k, k + 10) for k in range(100, 125)}
    t_h1 = time.perf_counter()
    c1, _, fb1 = _expand_homolog_via_reach3(rects1, 16, 2500, r_cum1, q_cum1, b1, q1, 19, r3_1, 300_000)
    assert (time.perf_counter() - t_h1) < 0.05
    assert fb1 is None and c1 == set()
    t_c1 = time.perf_counter()
    core_h1 = solve_window_core(p_hang1)
    assert (time.perf_counter() - t_c1) < 0.5
    assert core_h1.solve_status == "complete"

    # Real-data hang regression 2: m=320, n=60 non-trivial reach3 + 2000 rects matches brute oracle in <0.2s.
    r_cum2 = list(range(0, 321 * 12, 12))
    q_cum2 = list(range(0, 61 * 8, 8))
    b2 = [1 if i % 40 == 5 else 0 for i in range(320)]
    q2 = [1 if j == 30 else 0 for j in range(60)]
    best3_2 = (80, 40, 0)
    fwd2: dict[int, tuple[int, int, int]] = {}
    bwd2: dict[int, tuple[int, int, int]] = {}
    n_cols2 = 61
    for i1 in range(0, 120, 15):
        for j1 in range(0, 20, 4):
            fwd2[i1 * n_cols2 + j1] = (40, 20, 0) if i1 % 30 == 0 else (20, 10, 0)
    for i2 in range(200, 321, 15):
        for j2 in range(40, 61, 4):
            bwd2[i2 * n_cols2 + j2] = (40, 20, 0) if i2 % 30 == 20 else (60, 30, 0)
    rects2: set[tuple[int, int, int, int]] = set()
    for r_i in range(2000):
        bl = 20 + (r_i * 7) % 250
        ql = 4 + (r_i * 3) % 48
        rects2.add((bl, min(320, bl + 1 + (r_i % 5)), ql, min(60, ql + 1 + (r_i % 4))))
    r3_2 = (best3_2, fwd2, bwd2)
    t_h2 = time.perf_counter()
    got_2, _, fb_2 = _expand_homolog_via_reach3(rects2, 320, 60, r_cum2, q_cum2, b2, q2, 19, r3_2, 300_000)
    dt_h2 = time.perf_counter() - t_h2
    assert dt_h2 < 0.2, f"m320_n60 reach3 took {dt_h2:.3f}s"
    assert fb_2 is None
    # Verify sampled + structural parity against explicit endpoint enumeration.
    n_active_f = len(fwd2)
    n_active_b = len(bwd2)
    assert n_active_f > 0 and n_active_b > 0
    for i1, i2, j1, j2 in list(got_2)[:25]:
        assert r_cum2[i2] - r_cum2[i1] >= 19 and q_cum2[j2] - q_cum2[j1] >= 19
        f3, b3 = fwd2[i1 * n_cols2 + j1], bwd2[i2 * n_cols2 + j2]
        assert (f3[0] + b3[0], f3[1] + b3[1], f3[2] + b3[2]) == best3_2
        assert any(i1 <= bl and bh <= i2 and j1 <= ql and qh <= j2 for bl, bh, ql, qh in rects2)
    valid_rects = [(bl, bh, ql, qh) for bl, bh, ql, qh in rects2 if not (bl <= 5 < bh and ql <= 30 < qh)]
    for cell_f, f3 in fwd2.items():
        i1, j1 = divmod(cell_f, n_cols2)
        for cell_b, b3 in bwd2.items():
            i2, j2 = divmod(cell_b, n_cols2)
            if (f3[0] + b3[0], f3[1] + b3[1], f3[2] + b3[2]) != best3_2:
                continue
            if i2 <= i1 or j2 <= j1 or r_cum2[i2] - r_cum2[i1] < 19 or q_cum2[j2] - q_cum2[j1] < 19:
                continue
            if any(i1 <= k < i2 for k in (5, 45, 85, 125, 165, 205, 245, 285)) and j1 <= 30 < j2:
                assert (i1, i2, j1, j2) not in got_2
            elif any(i1 <= bl and bh <= i2 and j1 <= ql and qh <= j2 for bl, bh, ql, qh in valid_rects):
                assert (i1, i2, j1, j2) in got_2

    # Real-data hang regression 3: m=1, n=1044 with 853 rects (reach3=None) fails closed in <0.05s.
    r_cum3 = [0, 24406]
    q_cum3 = list(range(0, 1045 * 14, 14))
    b3_bits = [0]
    q3_bits = [0] * 1044
    rects3 = {(0, 1, j, j + 1) for j in range(50, 903)}
    t_h3 = time.perf_counter()
    c3, _, fb3 = _expand_homolog_candidates(rects3, 1, 1044, r_cum3, q_cum3, b3_bits, q3_bits, 19, None, 300_000)
    assert (time.perf_counter() - t_h3) < 0.05
    assert fb3 == "homolog_pair_limit(300001>300000)" and c3 == set()
