"""Unit and differential tests for panflat.sv_window_core."""

from __future__ import annotations

import ast
from pathlib import Path
import random
import time

import pytest

from panflat.local_sv_solver import (
    ShadowSolverConfig,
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
