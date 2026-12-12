from __future__ import annotations

from pathlib import Path
import random
from typing import Any

import pytest

from panflat.gfa_io import load_and_validate_inputs
from panflat.linearizer import run_chromosome_pipeline
from panflat.local_sv_solver import (
    ShadowSolverConfig,
    WindowProblem,
    run_shadow_comparison_on_graph,
    solve_window_dag,
    solve_window_exhaustive_oracle,
)
from panflat.models import BuildConfig, Step
from tests.e2e.helpers import SyntheticInputBuilder, make_complex_seq


def _mk_steps(spec: str, cmap: dict[str, str] | None = None) -> tuple[Step, ...]:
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
        nid = cmap[ch] if cmap is not None else ch
        tokens.append(Step(nid, ori))  # type: ignore[arg-type]
    return tuple(tokens)


def test_exhaustive_oracle_and_dag_exact_parity_on_canonical_and_tricky_windows() -> None:
    """
    Tier A (`<= 8` steps) exhaustive brute-force oracle and Tier B production DAG
    must agree 100% on optimal score, CNV calls, DEL intervals, ambiguity flags,
    single-consumption, and exact sequence/token replay.
    """
    seq_same = make_complex_seq(80, seed=101)
    nodes = {
        "A": make_complex_seq(80, seed=11),
        "B": make_complex_seq(80, seed=12),
        "C": make_complex_seq(80, seed=13),
        "D": make_complex_seq(80, seed=14),
        "U": seq_same,
        "H": seq_same,  # distinct node ID, identical sequence to U
        "X": seq_same,  # another distinct node ID, identical sequence to U/H
        "Z": make_complex_seq(80, seed=15),
    }
    cfg = ShadowSolverConfig(min_sv_len=50)

    cases = [
        # (label, ref_spec, br_spec)
        ("graph_tandem_priority_left_hom", "HU", "UU"),
        ("graph_tandem_priority_right_hom", "UH", "UU"),
        ("homolog_non_tandem_replacement", "HU", "XU"),
        ("homolog_3to2_copy_loss", "HUU", "UU"),
        ("homolog_2to3_plus_del", "HUU", "UUU"),
        ("composite_1to2_aab", "AAB", "AABAAB"),
        ("composite_1to2_baa", "BAA", "BAABAA"),
        ("composite_2to1_ab", "ABAB", "AB"),
        ("r1_abab_to_bab_del_first_a", "ABAB", "BAB"),
        ("subinterval_cnv_aabb_to_abb", "AABB", "ABB"),
        ("dual_cnv_in_one_window", "AABB", "AAAB"),
        ("flanking_ins_before_and_after_cnv", "U", "ZUUZ"),
        ("split_array_not_cnv", "U", "UZU"),
        ("split_array_1_plus_2_not_cnv", "U", "UZUU"),
        ("opposite_orient_not_cnv", "UU", "UZU-"),
        ("cyclic_rotation_2to3_ab_vs_ba", "ABAB", "BABABA"),
        ("split_composite_aab_x_aab_no_sub_a_cnv", "AAB", "AABZAAB"),
        ("ambiguous_two_u_loci_merged", "UAU", "UUU"),
        ("unnormalized_local_inversion", "AB", "B-A-"),
    ]

    for label, ref_s, br_s in cases:
        prob = WindowProblem(
            ref_steps=_mk_steps(ref_s),
            branch_steps=_mk_steps(br_s),
            nodes=nodes,
            ref_rank_offset=1,
            ref_bp_offset=80,
        )
        ex = solve_window_exhaustive_oracle(prob, cfg)
        dag = solve_window_dag(prob, cfg)
        assert ex.replay_verified and dag.replay_verified, label
        assert ex.single_consumption_verified and dag.single_consumption_verified, label
        assert dag.optimal_score == ex.optimal_score, f"{label}: {dag.optimal_score} != {ex.optimal_score}"
        assert dag.unambiguous_cnvs == ex.unambiguous_cnvs, f"{label}: {dag.unambiguous_cnvs} != {ex.unambiguous_cnvs}"
        assert dag.ambiguous_cnv_loci == ex.ambiguous_cnv_loci, f"{label}: {dag.ambiguous_cnv_loci} != {ex.ambiguous_cnv_loci}"
        assert dag.unambiguous_dels == ex.unambiguous_dels, f"{label}: {dag.unambiguous_dels} != {ex.unambiguous_dels}"
        assert dag.has_del_ambiguity == ex.has_del_ambiguity, f"{label}: del ambiguity mismatch"


def test_exhaustive_oracle_vs_dag_randomized_small_window_fuzz() -> None:
    """
    Fuzz 250 random small windows (`0..6` steps per side) over an alphabet
    including shared nodes, composite repeats, opposite orientations, and
    homologous distinct-ID nodes; verify 100% exact parity with brute-force oracle.
    """
    hom_seq = make_complex_seq(60, seed=301)
    nodes = {
        "A": make_complex_seq(60, seed=302),
        "B": make_complex_seq(60, seed=303),
        "C": make_complex_seq(25, seed=304),  # sub-min_sv_len node
        "H": hom_seq,
        "K": hom_seq,  # seq(K) == seq(H)
    }
    alphabet = [
        Step("A", "+"),
        Step("B", "+"),
        Step("C", "+"),
        Step("H", "+"),
        Step("K", "+"),
        Step("A", "-"),
    ]
    cfg = ShadowSolverConfig(min_sv_len=50)
    rng = random.Random(20261211)

    for trial in range(250):
        m = rng.randint(0, 6)
        n = rng.randint(0, 6)
        if m == 0 and n == 0:
            continue
        ref_st = tuple(rng.choice(alphabet) for _ in range(m))
        br_st = tuple(rng.choice(alphabet) for _ in range(n))
        prob = WindowProblem(
            ref_steps=ref_st,
            branch_steps=br_st,
            nodes=nodes,
            ref_rank_offset=0,
            ref_bp_offset=0,
        )
        ex = solve_window_exhaustive_oracle(prob, cfg)
        dag = solve_window_dag(prob, cfg)
        assert dag.replay_verified and dag.single_consumption_verified
        assert dag.optimal_score == ex.optimal_score, f"trial={trial} ref={ref_st} br={br_st}"
        assert dag.unambiguous_cnvs == ex.unambiguous_cnvs, f"trial={trial} ref={ref_st} br={br_st}"
        assert dag.ambiguous_cnv_loci == ex.ambiguous_cnv_loci, f"trial={trial} ref={ref_st} br={br_st}"
        assert dag.unambiguous_dels == ex.unambiguous_dels, f"trial={trial} ref={ref_st} br={br_st}"
        assert dag.has_del_ambiguity == ex.has_del_ambiguity, f"trial={trial} ref={ref_st} br={br_st}"


def test_event_selection_rules_and_event_level_ambiguity_projection() -> None:
    """
    Verify:
    1. Graph-path tandem priority (`seq(D) == seq(U)`): `D U -> U U` calls `DEL(D) + CNV(U: 1->2)`,
       whereas `D U -> X U` (`seq(X) == seq(D)`) calls `0 DEL, 0 CNV`.
    2. Event-level (not path-level!) ambiguity:
       - `D1 D2 U -> X U U` with `seq(D1) == seq(D2) == seq(X)` has 2 tied optimal paths
         (differing on whether `D1` or `D2` is deleted), yet BOTH paths agree on
         `CNV(U: 1->2)`, so `CNV(U)` MUST be called `2` unambiguously!
       - `U A U -> U U U` has 2 tied optimal paths disagreeing on WHICH `U` locus expanded,
         so `DEL(A)` is called unambiguously while BOTH `U` CNV loci are marked ambiguous!
    3. Multi-repeat window `A A B B -> A A A B` calls BOTH `CNV(A+: 2->3)` and `CNV(B+: 2->1)`.
    4. Partial-node homologous replacement `B1(90)+B2(110) -> X1(90+75)` calls DEL on `B2` only.
    """
    hom_d = make_complex_seq(80, seed=401)
    seq_u = make_complex_seq(80, seed=402)
    flank90 = make_complex_seq(90, seed=403)
    lost110 = "A" + make_complex_seq(109, seed=404)
    alt75 = "C" + make_complex_seq(74, seed=405)
    nodes = {
        "A": make_complex_seq(80, seed=406),
        "B": make_complex_seq(80, seed=407),
        "D": seq_u,   # homologous to U for Rule 1 check
        "U": seq_u,
        "Y": seq_u,   # non-U node homologous to D
        "1": hom_d,   # D1
        "2": hom_d,   # D2 (seq == D1)
        "X": hom_d,   # X  (seq == D1 == D2)
        "P": flank90 + lost110,
        "Q": flank90 + alt75,
    }
    cfg = ShadowSolverConfig(min_sv_len=50)

    # 1a. D U -> U U with seq(D) == seq(U): DEL(D) + CNV(U: 1->2)
    r_tandem = solve_window_dag(
        WindowProblem(_mk_steps("DU"), _mk_steps("UU"), nodes, ref_rank_offset=1, ref_bp_offset=80),
        cfg,
    )
    assert r_tandem.unambiguous_dels == ((80, 160),)
    assert len(r_tandem.unambiguous_cnvs) == 1
    c_u = r_tandem.unambiguous_cnvs[0]
    assert (c_u.r_lo, c_u.r_hi, c_u.unit_tokens, c_u.k_ref, c_u.k_alt) == (
        2,
        3,
        (("U", "+"),),
        1,
        2,
    )

    # 1b. D U -> Y U with seq(Y) == seq(D): 0 DEL, 0 CNV
    r_hom = solve_window_dag(
        WindowProblem(_mk_steps("DU"), _mk_steps("YU"), nodes, ref_rank_offset=1, ref_bp_offset=80),
        cfg,
    )
    assert r_hom.unambiguous_dels == ()
    assert r_hom.unambiguous_cnvs == ()
    assert not r_hom.has_del_ambiguity

    # 2a. Event-level ambiguity independence: D1 D2 U -> X U U (2 optimal paths, CNV(U)=2 unambiguous!)
    r_tie_del = solve_window_dag(
        WindowProblem(_mk_steps("12U"), _mk_steps("XUU"), nodes, ref_rank_offset=1, ref_bp_offset=80),
        cfg,
    )
    assert r_tie_del.n_optimal_paths == 2
    assert r_tie_del.has_del_ambiguity
    assert r_tie_del.ambiguous_cnv_loci == ()
    assert len(r_tie_del.unambiguous_cnvs) == 1
    assert (
        r_tie_del.unambiguous_cnvs[0].r_lo,
        r_tie_del.unambiguous_cnvs[0].r_hi,
        r_tie_del.unambiguous_cnvs[0].k_alt,
    ) == (3, 4, 2)
    assert r_tie_del == solve_window_exhaustive_oracle(
        WindowProblem(_mk_steps("12U"), _mk_steps("XUU"), nodes, ref_rank_offset=1, ref_bp_offset=80),
        cfg,
    ) or (
        r_tie_del.unambiguous_cnvs
        == solve_window_exhaustive_oracle(
            WindowProblem(_mk_steps("12U"), _mk_steps("XUU"), nodes, ref_rank_offset=1, ref_bp_offset=80),
            cfg,
        ).unambiguous_cnvs
    )

    # 2b. Genuine CNV attribution ambiguity: U A U -> U U U (DEL(A) unambiguous, both U loci ambiguous!)
    r_amb_cnv = solve_window_dag(
        WindowProblem(_mk_steps("UAU"), _mk_steps("UUU"), nodes, ref_rank_offset=1, ref_bp_offset=80),
        cfg,
    )
    assert r_amb_cnv.n_optimal_paths == 2
    assert r_amb_cnv.unambiguous_dels == ((160, 240),)
    assert not r_amb_cnv.has_del_ambiguity
    assert r_amb_cnv.unambiguous_cnvs == ()
    assert set(r_amb_cnv.ambiguous_cnv_loci) == {
        (1, 2, (("U", "+"),)),
        (3, 4, (("U", "+"),)),
    }

    # 3. Dual tandem repeat in one window: A A B B -> A A A B
    r_dual = solve_window_dag(
        WindowProblem(_mk_steps("AABB"), _mk_steps("AAAB"), nodes, ref_rank_offset=1, ref_bp_offset=80),
        cfg,
    )
    assert r_dual.unambiguous_dels == ()
    assert [
        (c.r_lo, c.r_hi, c.unit_tokens, c.k_ref, c.k_alt)
        for c in r_dual.unambiguous_cnvs
    ] == [
        (1, 3, (("A", "+"),), 2, 3),
        (3, 5, (("B", "+"),), 2, 1),
    ]

    # 4. Partial single-node homologous coverage: P(200 = 90+110) -> Q(165 = 90+75) calls DEL [170, 280)
    r_part = solve_window_dag(
        WindowProblem(_mk_steps("P"), _mk_steps("Q"), nodes, ref_rank_offset=1, ref_bp_offset=80),
        cfg,
    )
    assert r_part.unambiguous_dels == ((170, 280),)

    # 5. Transposed [A+, B+] vs [B+, A+]: 1-to-1 residual base conservation suppresses false DEL
    r_trans = solve_window_dag(
        WindowProblem(_mk_steps("AB"), _mk_steps("BA"), nodes, ref_rank_offset=1, ref_bp_offset=80),
        cfg,
    )
    assert r_trans.unambiguous_dels == ()
    assert r_trans.unambiguous_dels == solve_window_exhaustive_oracle(
        WindowProblem(_mk_steps("AB"), _mk_steps("BA"), nodes, ref_rank_offset=1, ref_bp_offset=80),
        cfg,
    ).unambiguous_dels

    # 6. 1-bp micro-node "A" between 50bp and 49bp nodes must NOT split a 100bp deletion in half
    micro_nodes = {
        "L": make_complex_seq(50, seed=601),
        "S": "A",
        "R": make_complex_seq(49, seed=602),
        "N": make_complex_seq(100, seed=603),
    }
    r_micro = solve_window_dag(
        WindowProblem(
            _mk_steps("LSR"),
            _mk_steps("N"),
            micro_nodes,
            ref_rank_offset=1,
            ref_bp_offset=100,
        ),
        cfg,
    )
    assert r_micro.unambiguous_dels == ((100, 200),)
    assert r_micro.unambiguous_dels == solve_window_exhaustive_oracle(
        WindowProblem(
            _mk_steps("LSR"),
            _mk_steps("N"),
            micro_nodes,
            ref_rank_offset=1,
            ref_bp_offset=100,
        ),
        cfg,
    ).unambiguous_dels

    # 7. Cyclic rotation on multi-copy tandem arrays ((B+, A+)*2 -> (A+, B+)*3) canonicalizes to (A+, B+) 2->3,
    #    while split arrays (U -> U A U U) and opposite-orientation splits (U+ U+ -> U+ A U-) emit 0 CNVs
    r_rot = solve_window_dag(
        WindowProblem(_mk_steps("BABA"), _mk_steps("ABABAB"), nodes, ref_rank_offset=1, ref_bp_offset=80),
        cfg,
    )
    assert len(r_rot.unambiguous_cnvs) == 1
    assert (
        r_rot.unambiguous_cnvs[0].unit_tokens,
        r_rot.unambiguous_cnvs[0].k_ref,
        r_rot.unambiguous_cnvs[0].k_alt,
    ) == ((("A", "+"), ("B", "+")), 2, 3)

    for split_ref, split_br in [("U", "UAUU"), ("UU", "UAU-"), ("AAB", "AABAAB")]:
        r_sp = solve_window_dag(
            WindowProblem(_mk_steps(split_ref), _mk_steps(split_br), nodes, ref_rank_offset=1, ref_bp_offset=80),
            cfg,
        )
        if split_br == "AABAAB":
            assert len(r_sp.unambiguous_cnvs) == 1
            assert r_sp.unambiguous_cnvs[0].unit_tokens == (("A", "+"), ("A", "+"), ("B", "+"))
        else:
            assert r_sp.unambiguous_cnvs == ()


@pytest.mark.parametrize("use_ints", [False, True])
def test_shadow_graph_comparison_covers_multisample_p1s_and_atomic_fallback(
    tmp_path: Path, use_ints: bool
) -> None:
    """
    Verify `run_shadow_comparison_on_graph` builds atomic competition windows,
    resolves multi-sample genotypes (T1/U2/V1/W1 + dual-CNV enhancement) without
    mutating production outputs, and falls back atomically per competition window
    when window budget is exceeded.
    """
    cmap = (
        {ch: str(idx + 1) for idx, ch in enumerate("ABDLRUX")}
        if use_ints
        else {ch: ch for ch in "ABDLRUX"}
    )
    nodes = {
        cmap[ch]: make_complex_seq(80, seed=500 + idx)
        for idx, ch in enumerate("ABDLRUX")
    }

    # 1. Combined T1/U2/V1/W1 stress graph on Ref = L D U R
    b1 = SyntheticInputBuilder(tmp_path / f"w1_v1_joint_{use_ints}")
    for nid, s in nodes.items():
        b1.add_node(nid, s)
    b1.set_ref_path("Ref#1#Chr01", [f"{cmap[c]}+" for c in "LDUR"])
    for h_name, path_s in [
        ("F#1#Chr01", "LDUUR"),
        ("Left#1#Chr01", "LDXUUR"),
        ("Right#1#Chr01", "LDUUXR"),
        ("Del#1#Chr01", "LUUR"),
        ("Ctrl#1#Chr01", "LUR"),
        ("Conf#1#Chr01_c1", "LDUUR"),
        ("Conf#1#Chr01_c2", "LUR"),
        ("Split#1#Chr01", "LUXUR"),
    ]:
        b1.add_path(h_name, [f"{cmap[c]}+" for c in path_s])
    in1 = b1.write()
    bcfg1 = BuildConfig(
        gfa=str(in1.gfa_path),
        ref_fa=str(in1.ref_fa_path),
        backbone_prefix=in1.backbone_prefix,
        out_prefix=str(in1.out_prefix),
    )
    g1 = load_and_validate_inputs(bcfg1)
    prod1 = run_chromosome_pipeline(g1, bcfg1)
    rep1 = run_shadow_comparison_on_graph(g1, bcfg1, prod_result=prod1)
    assert rep1.total_windows > 0
    assert rep1.fallback_windows == 0
    assert rep1.all_replays_verified
    assert rep1.cnv_diffs == ()
    assert rep1.del_diffs == ()

    # 2. Dual-CNV window `L A A B B R -> L A A A B R`: Step 2 production pipeline
    #    and shadow solver now BOTH emit the 2 CNVs and 0 DELs with 0 diffs!
    b2 = SyntheticInputBuilder(tmp_path / f"dual_cnv_{use_ints}")
    for nid, s in nodes.items():
        b2.add_node(nid, s)
    b2.set_ref_path("Ref#1#Chr01", [f"{cmap[c]}+" for c in "LAABBR"])
    b2.add_path("Alt#1#Chr01", [f"{cmap[c]}+" for c in "LAAABR"])
    in2 = b2.write()
    bcfg2 = BuildConfig(
        gfa=str(in2.gfa_path),
        ref_fa=str(in2.ref_fa_path),
        backbone_prefix=in2.backbone_prefix,
        out_prefix=str(in2.out_prefix),
    )
    g2 = load_and_validate_inputs(bcfg2)
    prod2 = run_chromosome_pipeline(g2, bcfg2)
    rep2 = run_shadow_comparison_on_graph(g2, bcfg2, prod_result=prod2)
    assert len(rep2.shadow_cnv_events) == 2
    assert len(rep2.shadow_del_events) == 0
    assert rep2.cnv_diffs == ()
    assert rep2.del_diffs == ()

    # 3. Atomic window fallback when max_steps_per_side=2 on the 4-step `LAABBR` window
    rep2_fb = run_shadow_comparison_on_graph(
        g2,
        bcfg2,
        prod_result=prod2,
        solver_config=ShadowSolverConfig(
            min_sv_len=bcfg2.min_sv_len,
            dag_max_steps_per_side=2,
        ),
    )
    assert rep2_fb.fallback_windows == 1

    # 4. Cross-anchor-group DEL unification (`A D M U` vs `A M U` + `A M_snp U`):
    #    Step 2 production pipeline and shadow solver BOTH emit 1 unified DEL row with both carriers = '1'
    m_seq = nodes[cmap["B"]]
    ms_seq = ("C" if m_seq[40] == "A" else "A").join([m_seq[:40], m_seq[41:]])
    ms_id = "99" if use_ints else "MS"
    b3 = SyntheticInputBuilder(tmp_path / f"dup_del_{use_ints}")
    for nid, s in nodes.items():
        b3.add_node(nid, s)
    b3.add_node(ms_id, ms_seq)
    b3.set_ref_path(
        "Ref#1#Chr01",
        [f"{cmap['L']}+", f"{cmap['D']}+", f"{cmap['B']}+", f"{cmap['R']}+"],
    )
    b3.add_path(
        "PureDel#1#Chr01",
        [f"{cmap['L']}+", f"{cmap['B']}+", f"{cmap['R']}+"],
    )
    b3.add_path(
        "SnpDel#1#Chr01",
        [f"{cmap['L']}+", f"{ms_id}+", f"{cmap['R']}+"],
    )
    in3 = b3.write()
    bcfg3 = BuildConfig(
        gfa=str(in3.gfa_path),
        ref_fa=str(in3.ref_fa_path),
        backbone_prefix=in3.backbone_prefix,
        out_prefix=str(in3.out_prefix),
    )
    g3 = load_and_validate_inputs(bcfg3)
    prod3 = run_chromosome_pipeline(g3, bcfg3)
    rep3 = run_shadow_comparison_on_graph(g3, bcfg3, prod_result=prod3)
    assert len(rep3.shadow_del_events) == 1
    assert rep3.shadow_del_events[0].genotypes == {
        "Ref#1": "0",
        "PureDel#1": "1",
        "SnpDel#1": "1",
    }
    assert rep3.del_diffs == ()


def test_overlapping_del_tie_uses_full_interval_intersection_and_opt_path_limit_falls_back() -> None:
    """
    When two tied optimal explanations delete `[a, c)` vs `[b, d)` with `a < b < c < d`
    and `c - b >= min_sv_len` (`Ref = D1 M D2 -> Alt = X` with `seq(D1) == seq(D2) == seq(X)`),
    step-wise intersection would falsely fabricate `DEL [b, c)`, whereas full-interval
    event projection must emit `unambiguous_dels == ()` and `has_del_ambiguity == True`.
    When `n_optimal_paths > max_enumerated_optimal_paths`, the window falls back atomically.
    """
    hom_seq = make_complex_seq(80, seed=701)
    mid_seq = make_complex_seq(80, seed=702)
    nodes = {
        "1": hom_seq,  # D1: [80, 160)
        "M": mid_seq,  # M:  [160, 240)
        "2": hom_seq,  # D2: [240, 320)
        "X": hom_seq,  # X homologous to both D1 and D2
    }
    prob = WindowProblem(
        ref_steps=_mk_steps("1M2"),
        branch_steps=_mk_steps("X"),
        nodes=nodes,
        ref_rank_offset=1,
        ref_bp_offset=80,
    )
    cfg = ShadowSolverConfig(min_sv_len=50)
    ex = solve_window_exhaustive_oracle(prob, cfg)
    dag = solve_window_dag(prob, cfg)
    assert dag.n_optimal_paths == 2
    assert dag.unambiguous_dels == ()
    assert dag.has_del_ambiguity is True
    assert dag.ambiguous_del_alternatives == (((80, 240),), ((160, 320),))
    assert ex.unambiguous_dels == dag.unambiguous_dels
    assert ex.has_del_ambiguity == dag.has_del_ambiguity
    assert ex.ambiguous_del_alternatives == dag.ambiguous_del_alternatives

    fb_res = solve_window_dag(
        prob,
        ShadowSolverConfig(min_sv_len=50, max_enumerated_optimal_paths=1),
    )
    assert fb_res.fallback_reason == "opt_path_limit(2>1)"


@pytest.mark.parametrize("use_ints", [False, True])
def test_step2_production_takeover_all_four_adjudicated_categories(
    tmp_path: Path, use_ints: bool
) -> None:
    """
    End-to-end verification of Step 2 Stage 6c/6d production takeover across all 4
    adjudicated categories (serial & --threads 2 fork IPC) with full global invariant QC:
      1. Side-by-side tandem arrays + adjacent private INS (single-consumption across CNV/DEL/INS).
      2. Cross-anchor-group identical DEL unified into 1 row + multi-contig conflict -> '.'.
      3. Adjacent disjoint DEL/replacement calls '0' on retained half-open interval.
      4. Overlapping distinct-span DELs [80, 160) vs [80, 240) call '.' on each other's row,
         invariant to an adjacent 1-bp SNP.
    """
    from tests.e2e.helpers import assert_all_global_invariants, run_build

    chars = ("L", "1", "2", "D", "M", "S", "X", "R")
    cmap = (
        {c: str(i + 1) for i, c in enumerate(chars)}
        if use_ints
        else {c: f"n_{c}" for c in chars}
    )
    m_seq = make_complex_seq(80, seed=805)
    ms_seq = ("C" if m_seq[35] == "A" else "A").join([m_seq[:35], m_seq[36:]])
    seqs = {
        cmap["L"]: make_complex_seq(80, seed=801),
        cmap["1"]: make_complex_seq(80, seed=802),
        cmap["2"]: make_complex_seq(80, seed=803),
        cmap["D"]: make_complex_seq(80, seed=804),
        cmap["M"]: m_seq,
        cmap["S"]: ms_seq,
        cmap["X"]: make_complex_seq(90, seed=806),
        cmap["R"]: make_complex_seq(80, seed=807),
    }

    def _toks(spec: str) -> list[str]:
        return [f"{cmap[ch]}+" for ch in spec]

    # Category 1: Ref = L 1 1 2 2 R -> Alt = L X 1 1 1 2 R (2 CNVs + 1 private INS X, 0 DEL)
    b1 = SyntheticInputBuilder(tmp_path / f"cat1_{use_ints}")
    for nid, sq in seqs.items():
        b1.add_node(nid, sq)
    b1.set_ref_path("Ref#1#Chr01", _toks("L1122R"))
    b1.add_path("Alt#1#Chr01", _toks("LX1112R"))
    in1 = b1.write("cat1")
    _, bun1 = run_build(in1, extra_args=["--threads", "2"])
    assert bun1 is not None
    assert_all_global_invariants(bun1, in1.gfa_path, in1.ref_fa_path)
    cnvs1 = sorted(
        [r for r in bun1.sv_rows if r["type"] == "CNV"],
        key=lambda r: int(r["ref_start"]),
    )
    inss1 = [r for r in bun1.sv_rows if r["type"] == "INS"]
    dels1 = [r for r in bun1.sv_rows if r["type"] == "DEL"]
    assert len(cnvs1) == 2
    assert (int(cnvs1[0]["ref_start"]), int(cnvs1[0]["ref_end"])) == (80, 240)
    assert f"unit={cmap['1']}+,k_ref=2,k_alt=3" in str(cnvs1[0]["alleles"])
    assert bun1.genotypes[cnvs1[0]["event_id"]] == {"Ref#1": "2", "Alt#1": "3"}
    assert (int(cnvs1[1]["ref_start"]), int(cnvs1[1]["ref_end"])) == (240, 400)
    assert f"unit={cmap['2']}+,k_ref=2,k_alt=1" in str(cnvs1[1]["alleles"])
    assert bun1.genotypes[cnvs1[1]["event_id"]] == {"Ref#1": "2", "Alt#1": "1"}
    assert dels1 == []
    assert len(inss1) == 1
    assert "len=90" in str(inss1[0]["alleles"])

    # Category 2: Cross-group DEL [80, 160) unified into 1 row + multi-contig conflict -> '.'
    b2 = SyntheticInputBuilder(tmp_path / f"cat2_{use_ints}")
    for nid, sq in seqs.items():
        b2.add_node(nid, sq)
    b2.set_ref_path("Ref#1#Chr01", _toks("LDMR"))
    b2.add_path("PureDel#1#Chr01", _toks("LMR"))
    b2.add_path("SnpDel#1#Chr01", _toks("LSR"))
    b2.add_path("Conflict#1#ctg1", _toks("LMR"))
    b2.add_path("Conflict#1#ctg2", _toks("LDMR"))
    in2 = b2.write("cat2")
    _, bun2 = run_build(in2)
    assert bun2 is not None
    assert_all_global_invariants(bun2, in2.gfa_path, in2.ref_fa_path)
    dels2 = [r for r in bun2.sv_rows if r["type"] == "DEL"]
    assert len(dels2) == 1
    assert (int(dels2[0]["ref_start"]), int(dels2[0]["ref_end"])) == (80, 160)
    assert bun2.genotypes[dels2[0]["event_id"]] == {
        "Ref#1": "0",
        "PureDel#1": "1",
        "SnpDel#1": "1",
        "Conflict#1": ".",
    }

    # Category 3: Adjacent disjoint events [80, 160) vs [160, 240) call '0' on retained half-open span
    b3 = SyntheticInputBuilder(tmp_path / f"cat3_{use_ints}")
    for nid, sq in seqs.items():
        b3.add_node(nid, sq)
    b3.set_ref_path("Ref#1#Chr01", _toks("LDMR"))
    b3.add_path("HapDel1#1#Chr01", _toks("LMR"))
    b3.add_path("HapRep2#1#Chr01", _toks("LDXR"))
    in3 = b3.write("cat3")
    _, bun3 = run_build(in3)
    assert bun3 is not None
    assert_all_global_invariants(bun3, in3.gfa_path, in3.ref_fa_path)
    dels3 = sorted(
        [r for r in bun3.sv_rows if r["type"] == "DEL"],
        key=lambda r: int(r["ref_start"]),
    )
    assert len(dels3) == 2
    assert (int(dels3[0]["ref_start"]), int(dels3[0]["ref_end"])) == (80, 160)
    assert bun3.genotypes[dels3[0]["event_id"]] == {
        "Ref#1": "0",
        "HapDel1#1": "1",
        "HapRep2#1": "0",
    }
    assert (int(dels3[1]["ref_start"]), int(dels3[1]["ref_end"])) == (160, 240)
    assert bun3.genotypes[dels3[1]["event_id"]] == {
        "Ref#1": "0",
        "HapDel1#1": "0",
        "HapRep2#1": "1",
    }

    # Category 4: Overlapping distinct-span DELs [80, 160) vs [80, 240) invariant to adjacent 1-bp SNP
    for sub_lbl, sub_spec in [("exact_m", "LMR"), ("snp_m", "LSR")]:
        b4 = SyntheticInputBuilder(tmp_path / f"cat4_{sub_lbl}_{use_ints}")
        for nid, sq in seqs.items():
            b4.add_node(nid, sq)
        b4.set_ref_path("Ref#1#Chr01", _toks("LDMR"))
        b4.add_path("SubDel#1#Chr01", _toks(sub_spec))
        b4.add_path("WideDel#1#Chr01", _toks("LXR"))
        in4 = b4.write(f"cat4_{sub_lbl}")
        _, bun4 = run_build(in4)
        assert bun4 is not None
        assert_all_global_invariants(bun4, in4.gfa_path, in4.ref_fa_path)
        dels4 = sorted(
            [r for r in bun4.sv_rows if r["type"] == "DEL"],
            key=lambda r: (int(r["ref_start"]), int(r["ref_end"])),
        )
        assert len(dels4) == 2
        assert (int(dels4[0]["ref_start"]), int(dels4[0]["ref_end"])) == (80, 160)
        assert bun4.genotypes[dels4[0]["event_id"]] == {
            "Ref#1": "0",
            "SubDel#1": "1",
            "WideDel#1": ".",
        }
        assert (int(dels4[1]["ref_start"]), int(dels4[1]["ref_end"])) == (80, 240)
        assert bun4.genotypes[dels4[1]["event_id"]] == {
            "Ref#1": "0",
            "SubDel#1": ".",
            "WideDel#1": "1",
        }

    # Mixed chromosome with a natural `opt_path_limit(128>64)` fallback window (7 independent
    # 2-way `INV_STEP_MATCH` `[Tk-, Tk-] <-> [Tk+]` blocks separated by `S- <-> S+` ->
    # exact 2^7 = 128 > 64 tied optimal paths in < 5 ms) alongside a DAG-solved CNV window
    b5 = SyntheticInputBuilder(tmp_path / f"mixed_opt_fb_{use_ints}")
    id_seq = 1
    def _next_nid(tag: str) -> str:
        nonlocal id_seq
        out = str(id_seq) if use_ints else tag
        id_seq += 1
        return out

    anc0 = _next_nid("A0")
    anc1 = _next_nid("A1")
    anc2 = _next_nid("A2")
    u_nid = _next_nid("U")
    sep_nid = _next_nid("SEP")
    b5.add_node(anc0, make_complex_seq(100, seed=901))
    b5.add_node(anc1, make_complex_seq(100, seed=902))
    b5.add_node(anc2, make_complex_seq(100, seed=903))
    b5.add_node(u_nid, make_complex_seq(70, seed=904))
    b5.add_node(sep_nid, make_complex_seq(60, seed=905))

    ref_w1: list[str] = []
    alt_w1: list[str] = []
    for blk in range(7):
        if blk > 0:
            ref_w1.append(f"{sep_nid}-")
            alt_w1.append(f"{sep_nid}+")
        t_nid = _next_nid(f"TK{blk}")
        b5.add_node(t_nid, make_complex_seq(60, seed=920 + blk))
        ref_w1.extend([f"{t_nid}-", f"{t_nid}-"])
        alt_w1.append(f"{t_nid}+")

    b5.set_ref_path(
        "Ref#1#Chr01",
        [f"{anc0}+"] + ref_w1 + [f"{anc1}+", f"{u_nid}+", f"{u_nid}+", f"{anc2}+"],
    )
    b5.add_path(
        "AltMix#1#Chr01",
        [f"{anc0}+"] + alt_w1 + [f"{anc1}+", f"{u_nid}+", f"{u_nid}+", f"{u_nid}+", f"{anc2}+"],
    )
    in5 = b5.write("mixed_fb")
    _, bun5 = run_build(in5)
    assert bun5 is not None
    assert_all_global_invariants(bun5, in5.gfa_path, in5.ref_fa_path)
    cnvs5 = [r for r in bun5.sv_rows if r["type"] == "CNV"]
    assert len(cnvs5) == 1
    assert bun5.genotypes[cnvs5[0]["event_id"]] == {"Ref#1": "2", "AltMix#1": "3"}

    bcfg5 = BuildConfig(
        gfa=str(in5.gfa_path),
        ref_fa=str(in5.ref_fa_path),
        backbone_prefix=in5.backbone_prefix,
        out_prefix=str(in5.out_prefix),
    )
    g5 = load_and_validate_inputs(bcfg5)
    rep5 = run_shadow_comparison_on_graph(g5, bcfg5)
    assert rep5.total_windows == 2
    assert rep5.solved_windows == 1
    assert rep5.fallback_windows == 1
    assert any(
        w.fallback_reason == "opt_path_limit(128>64)"
        for w in rep5.window_telemetries
    )


@pytest.mark.parametrize("use_ints", [False, True])
def test_stage2_review_s1_arbitrary_resegmentation_and_negative_controls(
    tmp_path: Path, use_ints: bool
) -> None:
    """
    S1 (STAGE2_ALGORITHM_REVIEW_2026-12-11.md):
    1. Arbitrary cross-node re-segmentations of identical or SNP-homologous non-tandem
       sequence (5-to-1 with unequal/equal lengths, 1-to-5, 3-to-5, 15-to-1, and
       forced `homolog_align_limit` fallback) emit 0 SVs, with Tier A vs Tier B parity
       on `<= 8`-step splits.
    2. Negative controls: genuinely missing one 80 bp node emits DEL [90, 170) = '1',
       and graph-path tandem priority (`L D U R -> L U U R` with `seq(D) == seq(U)`)
       continues to emit DEL(D) + CNV(U: 1->2).
    """
    from tests.e2e.helpers import assert_all_global_invariants, run_build

    id_counter = 1

    def _nid(lbl: str) -> str:
        nonlocal id_counter
        res = str(id_counter) if use_ints else lbl
        id_counter += 1
        return res

    l_seq = make_complex_seq(90, 601)
    r_seq = make_complex_seq(90, 602)

    # 1a. 5-to-1 (unequal 80..84 bp AND equal 5x80 bp) and 1-to-5 exact + 1-SNP re-segmentation
    for mode_lbl, lens, add_snp in [
        ("5to1_unequal", (80, 81, 82, 83, 84), False),
        ("5to1_equal", (80, 80, 80, 80, 80), False),
        ("5to1_snp", (80, 81, 82, 83, 84), True),
        ("1to5_exact", (80, 81, 82, 83, 84), False),
        ("3to5_exact", (80, 81, 82, 83, 84), False),
        ("15to1_exact", tuple([60] * 15), False),
    ]:
        b = SyntheticInputBuilder(tmp_path / f"s1_{mode_lbl}_{use_ints}")
        nl = _nid("L")
        nr = _nid("R")
        b.add_node(nl, l_seq)
        b.add_node(nr, r_seq)
        parts = [make_complex_seq(ln, 500 + i) for i, ln in enumerate(lens)]
        part_ids = [_nid(f"P{i}") for i in range(len(parts))]
        for pid, pseq in zip(part_ids, parts):
            b.add_node(pid, pseq)
        concat_seq = "".join(parts)
        if add_snp:
            mid_p = len(concat_seq) // 2
            alt_ch = "C" if concat_seq[mid_p] == "A" else "A"
            concat_seq = concat_seq[:mid_p] + alt_ch + concat_seq[mid_p + 1 :]

        if mode_lbl == "1to5_exact":
            nx = _nid("X")
            b.add_node(nx, concat_seq)
            ref_p = [f"{nl}+", f"{nx}+", f"{nr}+"]
            alt_p = [f"{nl}+"] + [f"{pid}+" for pid in part_ids] + [f"{nr}+"]
        elif mode_lbl == "3to5_exact":
            c1, c2 = 130, 275
            q_parts = [concat_seq[:c1], concat_seq[c1:c2], concat_seq[c2:]]
            q_ids = [_nid(f"Q{i}") for i in range(3)]
            for qid, qseq in zip(q_ids, q_parts):
                b.add_node(qid, qseq)
            ref_p = [f"{nl}+"] + [f"{qid}+" for qid in q_ids] + [f"{nr}+"]
            alt_p = [f"{nl}+"] + [f"{pid}+" for pid in part_ids] + [f"{nr}+"]
        else:
            nx = _nid("X")
            b.add_node(nx, concat_seq)
            ref_p = [f"{nl}+"] + [f"{pid}+" for pid in part_ids] + [f"{nr}+"]
            alt_p = [f"{nl}+", f"{nx}+", f"{nr}+"]

        b.set_ref_path("Ref#1#Chr01", ref_p)
        b.add_path("Same#1#Chr01", alt_p)
        inp = b.write(mode_lbl)
        _, bun = run_build(inp)
        assert bun is not None
        assert_all_global_invariants(bun, inp.gfa_path, inp.ref_fa_path)
        assert bun.sv_rows == [], f"{mode_lbl}: unexpected SVs {bun.sv_rows}"

        # Tier A vs Tier B parity on <= 8-step windows + forced homolog_align_limit fallback test
        if len(lens) <= 8:
            w_prob = WindowProblem(
                ref_steps=tuple(Step(tok[:-1], "+") for tok in ref_p[1:-1]),
                branch_steps=tuple(Step(tok[:-1], "+") for tok in alt_p[1:-1]),
                nodes=b.nodes,
                ref_rank_offset=1,
                ref_bp_offset=90,
            )
            ex_r = solve_window_exhaustive_oracle(w_prob, ShadowSolverConfig(min_sv_len=50))
            dag_r = solve_window_dag(w_prob, ShadowSolverConfig(min_sv_len=50))
            assert ex_r.unambiguous_dels == () and dag_r.unambiguous_dels == ()
            assert ex_r.has_del_ambiguity is False and dag_r.has_del_ambiguity is False
            assert ex_r.optimal_score == dag_r.optimal_score
            if add_snp:
                fb_hom = solve_window_dag(
                    w_prob,
                    ShadowSolverConfig(min_sv_len=50, max_homolog_align_calls=2),
                )
                assert fb_hom.fallback_reason is not None
                assert fb_hom.fallback_reason.startswith("homolog_align_limit(")

    # 2a. Negative control: genuinely missing first 80 bp node out of 5 -> DEL [90, 170) = '1'
    b_miss = SyntheticInputBuilder(tmp_path / f"s1_miss_{use_ints}")
    nl_m, nr_m, ny_m = _nid("LM"), _nid("RM"), _nid("YM")
    b_miss.add_node(nl_m, l_seq)
    b_miss.add_node(nr_m, r_seq)
    m_parts = [make_complex_seq(80 + i, 500 + i) for i in range(5)]
    m_ids = [_nid(f"MP{i}") for i in range(5)]
    for pid, pseq in zip(m_ids, m_parts):
        b_miss.add_node(pid, pseq)
    b_miss.add_node(ny_m, "".join(m_parts[1:]))  # missing m_parts[0] (80 bp)!
    b_miss.set_ref_path("Ref#1#Chr01", [f"{nl_m}+"] + [f"{pid}+" for pid in m_ids] + [f"{nr_m}+"])
    b_miss.add_path("Miss#1#Chr01", [f"{nl_m}+", f"{ny_m}+", f"{nr_m}+"])
    in_miss = b_miss.write("s1_miss")
    _, bun_miss = run_build(in_miss)
    assert bun_miss is not None
    assert_all_global_invariants(bun_miss, in_miss.gfa_path, in_miss.ref_fa_path)
    assert len(bun_miss.sv_rows) == 1
    assert (
        bun_miss.sv_rows[0]["type"],
        int(bun_miss.sv_rows[0]["ref_start"]),
        int(bun_miss.sv_rows[0]["ref_end"]),
    ) == ("DEL", 90, 170)
    assert bun_miss.genotypes[bun_miss.sv_rows[0]["event_id"]] == {
        "Ref#1": "0",
        "Miss#1": "1",
    }

    # 2b. Negative control: graph-path tandem priority (`L D U R -> L U U R`, seq(D) == seq(U))
    b_tan = SyntheticInputBuilder(tmp_path / f"s1_tandem_prio_{use_ints}")
    nl_t, nd_t, nu_t, nr_t = _nid("LT"), _nid("DT"), _nid("UT"), _nid("RT")
    u_hom_seq = make_complex_seq(80, 599)
    b_tan.add_node(nl_t, l_seq)
    b_tan.add_node(nd_t, u_hom_seq)
    b_tan.add_node(nu_t, u_hom_seq)
    b_tan.add_node(nr_t, r_seq)
    b_tan.set_ref_path("Ref#1#Chr01", [f"{nl_t}+", f"{nd_t}+", f"{nu_t}+", f"{nr_t}+"])
    b_tan.add_path("Tan#1#Chr01", [f"{nl_t}+", f"{nu_t}+", f"{nu_t}+", f"{nr_t}+"])
    in_tan = b_tan.write("s1_tan")
    _, bun_tan = run_build(in_tan)
    assert bun_tan is not None
    assert_all_global_invariants(bun_tan, in_tan.gfa_path, in_tan.ref_fa_path)
    assert sorted(r["type"] for r in bun_tan.sv_rows) == ["CNV", "DEL"]


@pytest.mark.parametrize("use_ints", [False, True])
def test_stage2_review_s2_s3_and_step3_fallback_contracts(
    tmp_path: Path, use_ints: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    S2, S3 & Step 3 fallback contracts (STAGE2_ALGORITHM_REVIEW_2026-12-11.md):
    - S2: Array contraction vs full-array DEL across n=64 (DAG), n=65 (cell_limit),
      n=129 (step_limit), forced small-graph DAG vs fallback parity, and preserved
      flanking DEL sub-segment inside a fallback window (`ConKeepD1 = '0'`).
    - S3: Confirmed normalized INV [300, 600) calls '.' on internal DEL [400, 500),
      '1' when the inverted contig itself carries DEL [400, 500), and '0' on adjacent
      endpoint-touching DELs [200, 300) and [600, 700).
    - Step 3 guardrails: `L A B B R -> L B^129 R` (`seq(A)==seq(B)`) + mirror `L B B A R`,
      and `L D U R -> L U^129 R` (`seq(D)==seq(U)`), both emit DEL + CNV on real
      over-budget fallback windows.
    """
    import panflat.linearizer as lin_mod
    from tests.e2e.helpers import assert_all_global_invariants, run_build

    id_seq = 1

    def _nid(tag: str) -> str:
        nonlocal id_seq
        res = str(id_seq) if use_ints else tag
        id_seq += 1
        return res

    # --- S2a: Natural boundary n in (64, 65, 129) ---
    s_l = make_complex_seq(80, 501)
    s_u = make_complex_seq(80, 502)
    s_r = make_complex_seq(80, 503)
    for n_copies in (64, 65, 129):
        b_s2 = SyntheticInputBuilder(tmp_path / f"s2_n{n_copies}_{use_ints}")
        nl, nu, nr = _nid("L"), _nid("U"), _nid("R")
        b_s2.add_node(nl, s_l).add_node(nu, s_u).add_node(nr, s_r)
        b_s2.set_ref_path("Ref#1#Chr01", [f"{nl}+"] + [f"{nu}+"] * n_copies + [f"{nr}+"])
        b_s2.add_path("Con#1#Chr01", [f"{nl}+"] + [f"{nu}+"] * (n_copies - 1) + [f"{nr}+"])
        b_s2.add_path("Del#1#Chr01", [f"{nl}+", f"{nr}+"])
        in_s2 = b_s2.write(f"s2_{n_copies}")
        _, bun_s2 = run_build(in_s2)
        assert bun_s2 is not None
        assert_all_global_invariants(bun_s2, in_s2.gfa_path, in_s2.ref_fa_path)
        by_t = {r["type"]: r for r in bun_s2.sv_rows}
        assert set(by_t.keys()) == {"CNV", "DEL"}
        assert bun_s2.genotypes[by_t["CNV"]["event_id"]] == {
            "Ref#1": str(n_copies),
            "Con#1": str(n_copies - 1),
            "Del#1": ".",
        }
        assert bun_s2.genotypes[by_t["DEL"]["event_id"]] == {
            "Ref#1": "0",
            "Con#1": ".",
            "Del#1": "1",
        }

    # --- S2b: Same small n=4 graph under normal DAG vs forced fallback (`dag_max_steps_per_side=2`) ---
    b_sm = SyntheticInputBuilder(tmp_path / f"s2_small_{use_ints}")
    nl_s, nu_s, nr_s = _nid("LS"), _nid("US"), _nid("RS")
    b_sm.add_node(nl_s, s_l).add_node(nu_s, s_u).add_node(nr_s, s_r)
    b_sm.set_ref_path("Ref#1#Chr01", [f"{nl_s}+"] + [f"{nu_s}+"] * 4 + [f"{nr_s}+"])
    b_sm.add_path("Con#1#Chr01", [f"{nl_s}+"] + [f"{nu_s}+"] * 3 + [f"{nr_s}+"])
    b_sm.add_path("Del#1#Chr01", [f"{nl_s}+", f"{nr_s}+"])
    in_sm = b_sm.write("s2_sm")
    bcfg_sm = BuildConfig(
        gfa=str(in_sm.gfa_path),
        ref_fa=str(in_sm.ref_fa_path),
        backbone_prefix=in_sm.backbone_prefix,
        out_prefix=str(in_sm.out_prefix),
    )
    g_sm = load_and_validate_inputs(bcfg_sm)
    res_dag_sm = run_chromosome_pipeline(g_sm, bcfg_sm)

    orig_cfg_cls = lin_mod.ShadowSolverConfig
    monkeypatch.setattr(
        lin_mod,
        "ShadowSolverConfig",
        lambda **kw: orig_cfg_cls(**{**kw, "dag_max_steps_per_side": 2}),
    )
    res_fb_sm = run_chromosome_pipeline(g_sm, bcfg_sm)
    monkeypatch.setattr(lin_mod, "ShadowSolverConfig", orig_cfg_cls)
    assert [
        (e.event_type, e.ref_start, e.ref_end, e.genotypes)
        for e in res_dag_sm.sv_events
    ] == [
        (e.event_type, e.ref_start, e.ref_end, e.genotypes)
        for e in res_fb_sm.sv_events
    ]

    # --- S2c: Preserved segment D1 inside a fallback window `L D1 U^129 R` still calls '0' on DEL(D1) ---
    b_keep = SyntheticInputBuilder(tmp_path / f"s2_keep_d1_{use_ints}")
    nl_k, nd_k, nu_k, nr_k = _nid("LK"), _nid("DK"), _nid("UK"), _nid("RK")
    b_keep.add_node(nl_k, s_l).add_node(nd_k, make_complex_seq(80, 504))
    b_keep.add_node(nu_k, s_u).add_node(nr_k, s_r)
    b_keep.set_ref_path(
        "Ref#1#Chr01", [f"{nl_k}+", f"{nd_k}+"] + [f"{nu_k}+"] * 129 + [f"{nr_k}+"]
    )
    b_keep.add_path(
        "ConKeepD1#1#Chr01",
        [f"{nl_k}+", f"{nd_k}+"] + [f"{nu_k}+"] * 128 + [f"{nr_k}+"],
    )
    b_keep.add_path(
        "DelD1#1#Chr01", [f"{nl_k}+"] + [f"{nu_k}+"] * 129 + [f"{nr_k}+"]
    )
    in_keep = b_keep.write("s2_keep")
    _, bun_keep = run_build(in_keep)
    assert bun_keep is not None
    assert_all_global_invariants(bun_keep, in_keep.gfa_path, in_keep.ref_fa_path)
    del_d1 = next(r for r in bun_keep.sv_rows if r["type"] == "DEL")
    assert (int(del_d1["ref_start"]), int(del_d1["ref_end"])) == (80, 160)
    assert bun_keep.genotypes[del_d1["event_id"]] == {
        "Ref#1": "0",
        "ConKeepD1#1": "0",
        "DelD1#1": "1",
    }

    # --- S3: Normalized INV [300, 600) vs internal DEL [400, 500) & endpoint-touching DELs [200, 300), [600, 700) ---
    b_s3 = SyntheticInputBuilder(tmp_path / f"s3_inv_del_{use_ints}")
    s3_map = {ch: _nid(f"N_{ch}") for ch in "LPQABCRST"}
    for idx_c, ch in enumerate("LPQABCRST"):
        b_s3.add_node(s3_map[ch], make_complex_seq(100, 401 + idx_c))
    b_s3.set_ref_path("Ref#1#Chr01", [f"{s3_map[c]}+" for c in "LPQABCRST"])
    b_s3.add_path(
        "Inv#1#Chr01",
        [f"{s3_map[c]}+" for c in "LPQ"]
        + [f"{s3_map['C']}-", f"{s3_map['B']}-", f"{s3_map['A']}-"]
        + [f"{s3_map[c]}+" for c in "RST"],
    )
    b_s3.add_path(
        "InvAndDel#1#Chr01",
        [f"{s3_map[c]}+" for c in "LPQ"]
        + [f"{s3_map['C']}-", f"{s3_map['A']}-"]
        + [f"{s3_map[c]}+" for c in "RST"],
    )
    b_s3.add_path("DelMid#1#Chr01", [f"{s3_map[c]}+" for c in "LPQACRST"])
    b_s3.add_path("AdjLeft#1#Chr01", [f"{s3_map[c]}+" for c in "LPABCRST"])
    b_s3.add_path("AdjRight#1#Chr01", [f"{s3_map[c]}+" for c in "LPQABCST"])
    in_s3 = b_s3.write("s3")
    _, bun_s3 = run_build(in_s3)
    assert bun_s3 is not None
    assert_all_global_invariants(bun_s3, in_s3.gfa_path, in_s3.ref_fa_path)
    dels_s3 = {
        (int(r["ref_start"]), int(r["ref_end"])): bun_s3.genotypes[r["event_id"]]
        for r in bun_s3.sv_rows
        if r["type"] == "DEL"
    }
    assert dels_s3[(400, 500)]["DelMid#1"] == "1"
    assert dels_s3[(400, 500)]["InvAndDel#1"] == "1"
    assert dels_s3[(400, 500)]["Inv#1"] == "."
    assert dels_s3[(200, 300)]["AdjLeft#1"] == "1"
    assert dels_s3[(200, 300)]["Inv#1"] == "0"
    assert dels_s3[(600, 700)]["AdjRight#1"] == "1"
    assert dels_s3[(600, 700)]["Inv#1"] == "0"

    # --- Step 3 Fallback Guardrails: L A B B R / L B B A R -> L B^129 R and L D U R -> L U^129 R ---
    import inspect

    assert not hasattr(lin_mod, "_detect_boundary_absorbed_cnvs_for_fragment")
    sig_params = inspect.signature(lin_mod._align_shared_step_instances).parameters
    assert "claimed_b_span" not in sig_params
    assert "claimed_br_span" not in sig_params

    hom80 = make_complex_seq(80, 777)
    for fb_lbl, ref_pat, exp_del_iv, exp_cnv_iv, exp_k_ref in [
        ("labbr_129", "LABBR", (80, 160), (160, 320), "2"),
        ("lbbar_129", "LBBAR", (240, 320), (80, 240), "2"),
        ("ldur_129", "LDUR", (80, 160), (160, 240), "1"),
    ]:
        b_g = SyntheticInputBuilder(tmp_path / f"fb_{fb_lbl}_{use_ints}")
        g_map = {c: _nid(f"G_{fb_lbl}_{c}") for c in set(ref_pat)}
        b_g.add_node(g_map["L"], s_l).add_node(g_map["R"], s_r)
        rep_ch = "B" if "B" in g_map else "U"
        hom_ch = "A" if "A" in g_map else "D"
        b_g.add_node(g_map[rep_ch], hom80).add_node(g_map[hom_ch], hom80)
        b_g.set_ref_path("Ref#1#Chr01", [f"{g_map[c]}+" for c in ref_pat])
        b_g.add_path(
            "Alt#1#Chr01",
            [f"{g_map['L']}+"] + [f"{g_map[rep_ch]}+"] * 129 + [f"{g_map['R']}+"],
        )
        in_g = b_g.write(fb_lbl)
        _, bun_g = run_build(in_g)
        assert bun_g is not None
        assert_all_global_invariants(bun_g, in_g.gfa_path, in_g.ref_fa_path)
        by_tg = {r["type"]: r for r in bun_g.sv_rows}
        assert set(by_tg.keys()) == {"CNV", "DEL"}
        assert (
            int(by_tg["DEL"]["ref_start"]),
            int(by_tg["DEL"]["ref_end"]),
        ) == exp_del_iv
        assert bun_g.genotypes[by_tg["DEL"]["event_id"]]["Alt#1"] == "1"
        assert (
            int(by_tg["CNV"]["ref_start"]),
            int(by_tg["CNV"]["ref_end"]),
        ) == exp_cnv_iv
        assert bun_g.genotypes[by_tg["CNV"]["event_id"]] == {
            "Ref#1": exp_k_ref,
            "Alt#1": "129",
        }

    # Over-budget 1->129 CNV with non-tandem homologous replacement `L D U R -> L X_hom U^129 R` (`0 DEL`)
    b_hom_fb = SyntheticInputBuilder(tmp_path / f"fb_ldur_xhom_129_{use_ints}")
    hm = {c: _nid(f"GH_{c}") for c in "LDUXR"}
    d_seq_h = make_complex_seq(80, 788)
    b_hom_fb.add_node(hm["L"], s_l).add_node(hm["R"], s_r)
    b_hom_fb.add_node(hm["D"], d_seq_h).add_node(hm["X"], d_seq_h)
    b_hom_fb.add_node(hm["U"], hom80)
    b_hom_fb.set_ref_path(
        "Ref#1#Chr01", [f"{hm['L']}+", f"{hm['D']}+", f"{hm['U']}+", f"{hm['R']}+"]
    )
    b_hom_fb.add_path(
        "Alt#1#Chr01",
        [f"{hm['L']}+", f"{hm['X']}+"] + [f"{hm['U']}+"] * 129 + [f"{hm['R']}+"],
    )
    in_hfb = b_hom_fb.write("ldur_xhom_129")
    _, bun_hfb = run_build(in_hfb)
    assert bun_hfb is not None
    assert_all_global_invariants(bun_hfb, in_hfb.gfa_path, in_hfb.ref_fa_path)
    assert [r["type"] for r in bun_hfb.sv_rows if r["type"] == "DEL"] == []
    cnvs_hfb = [r for r in bun_hfb.sv_rows if r["type"] == "CNV"]
    assert len(cnvs_hfb) == 1
    assert bun_hfb.genotypes[cnvs_hfb[0]["event_id"]] == {
        "Ref#1": "1",
        "Alt#1": "129",
    }


def test_stage2_review_s4_configurable_cluster_id_seed_filter_and_transposition(
    tmp_path: Path,
) -> None:
    """
    S4 (STAGE2_ALGORITHM_REVIEW_2026-12-11.md):
    1. Production CLI parity on 31 bp 1-SNP arm (30/31 = 96.77%) with 24 bp prefix
       (event existence) and 60 bp prefix (exact right breakpoint) across
       `--cluster-id` in (0.95, 0.96, 0.97).
    2. Residual transposition seed filter (`_project_single_path_observables`) parity
       when the 31 bp 1-SNP arm is transposed across a matched step `M`.
    3. Tier A vs Tier B property check across configurable `cluster_id` thresholds
       (0.80..0.99) and varying arm lengths (19..65 bp) with central SNP / indel edits.
    """
    from tests.e2e.helpers import assert_all_global_invariants, run_build

    arm = make_complex_seq(31, 500)
    alt_arm = arm[:15] + ("C" if arm[15] == "A" else "A") + arm[16:]
    expected_by_prefix_id = {
        (24, "0.95"): [],
        (24, "0.96"): [],
        (24, "0.97"): [("DEL", 90, 145)],
        (60, "0.95"): [("DEL", 90, 150)],
        (60, "0.96"): [("DEL", 90, 150)],
        (60, "0.97"): [("DEL", 90, 181)],
    }

    for prefix_length in (24, 60):
        b = SyntheticInputBuilder(tmp_path / f"s4_cli_{prefix_length}")
        b.add_node("L", make_complex_seq(90, 601))
        b.add_node("R", make_complex_seq(90, 602))
        b.add_node("D", make_complex_seq(prefix_length, 800) + arm)
        b.add_node("X", alt_arm)
        b.set_ref_path("Ref#1#Chr01", ["L+", "D+", "R+"])
        b.add_path("Alt#1#Chr01", ["L+", "X+", "R+"])
        inp = b.write(f"seed_{prefix_length}")
        for identity in ("0.95", "0.96", "0.97"):
            _, bundle = run_build(inp, extra_args=["--cluster-id", identity])
            assert bundle is not None
            assert_all_global_invariants(bundle, inp.gfa_path, inp.ref_fa_path)
            got = [
                (r["type"], int(r["ref_start"]), int(r["ref_end"]))
                for r in bundle.sv_rows
            ]
            assert got == expected_by_prefix_id[(prefix_length, identity)]

        # Transposition residual path (`D M -> M X` inside one window):
        tr_nodes = {
            "D": make_complex_seq(prefix_length, 800) + arm,
            "M": make_complex_seq(80, 801),
            "X": alt_arm,
        }
        tr_prob = WindowProblem(
            ref_steps=_mk_steps("DM"),
            branch_steps=_mk_steps("MX"),
            nodes=tr_nodes,
            ref_rank_offset=1,
            ref_bp_offset=90,
        )
        for identity in ("0.95", "0.96", "0.97"):
            scfg_tr = ShadowSolverConfig(
                min_sv_len=50, cluster_id=float(identity)
            )
            ex_tr = solve_window_exhaustive_oracle(tr_prob, scfg_tr)
            dag_tr = solve_window_dag(tr_prob, scfg_tr)
            exp_dels = tuple(
                (s, e)
                for _, s, e in expected_by_prefix_id[(prefix_length, identity)]
            )
            assert dag_tr.unambiguous_dels == exp_dels
            assert ex_tr.unambiguous_dels == dag_tr.unambiguous_dels

    # 3. Tier A vs Tier B property sweep across thresholds and arm lengths
    for arm_len in (19, 24, 25, 31, 34, 49, 65):
        base_arm = make_complex_seq(arm_len, 1200 + arm_len)
        mid = arm_len // 2
        snp1 = (
            base_arm[:mid]
            + ("C" if base_arm[mid] == "A" else "A")
            + base_arm[mid + 1 :]
        )
        del1 = base_arm[:mid] + base_arm[mid + 1 :]
        p1, p2 = arm_len // 3, (2 * arm_len) // 3
        snp2 = (
            base_arm[:p1]
            + ("C" if base_arm[p1] == "A" else "A")
            + base_arm[p1 + 1 : p2]
            + ("G" if base_arm[p2] == "T" else "T")
            + base_arm[p2 + 1 :]
        )
        for v_idx, variant_q in enumerate((snp1, del1, snp2)):
            p_nodes = {
                "P": make_complex_seq(60, 1400 + arm_len) + base_arm,
                "Q": variant_q,
                "M": make_complex_seq(70, 1500 + arm_len),
            }
            for ref_s, br_s in [("P", "Q"), ("PM", "MQ")]:
                wp = WindowProblem(
                    ref_steps=_mk_steps(ref_s),
                    branch_steps=_mk_steps(br_s),
                    nodes=p_nodes,
                    ref_rank_offset=1,
                    ref_bp_offset=90,
                )
                for cid in (0.80, 0.88, 0.92, 0.95, 0.96, 0.97, 0.98, 0.99):
                    sc = ShadowSolverConfig(min_sv_len=50, cluster_id=cid)
                    ex_p = solve_window_exhaustive_oracle(wp, sc)
                    dag_p = solve_window_dag(wp, sc)
                    assert dag_p.optimal_score == ex_p.optimal_score, (
                        f"arm={arm_len} v={v_idx} {ref_s}->{br_s} cid={cid}"
                    )
                    assert dag_p.unambiguous_dels == ex_p.unambiguous_dels


@pytest.mark.parametrize("length", [4_096, 400_000])
def test_homolog_index_respects_budget_with_long_slices(length: int) -> None:
    import tracemalloc
    from panflat.local_sv_solver import (
        _compute_homolog_blocks,
        _estimate_homolog_index_peak_bytes,
    )

    sequence = "".join(random.Random(99).choices("ACGT", k=length))
    mid = length // 2
    replacement = "A" if sequence[mid] != "A" else "C"
    mutated = sequence[:mid] + replacement + sequence[mid + 1:]
    offsets = [i * length // 4 for i in range(5)]
    ref = tuple(Step(f"r{i}", "+") for i in range(4))
    alt = tuple(Step(f"q{i}", "+") for i in range(4))
    nodes = {
        step.node_id: seq[offsets[i]:offsets[i + 1]]
        for path, seq in ((ref, sequence), (alt, mutated))
        for i, step in enumerate(path)
    }
    problem = WindowProblem(ref, alt, nodes)
    budget = _estimate_homolog_index_peak_bytes(length, length, 4, 4)
    config = ShadowSolverConfig(max_homolog_index_bytes=budget, max_homolog_pair_checks=0)
    tracemalloc.start()
    try:
        _, _, reason = _compute_homolog_blocks(problem, [length // 4] * 4, offsets, config)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert reason == "homolog_pair_limit(1>0)"
    assert peak <= budget


def test_stage2_review_s5_bounded_homolog_index_memory() -> None:
    """
    S5 (STAGE2_ALGORITHM_REVIEW_2026-12-11.md):
    1. 1x1 40,000 bp window (equal sequence AND central 1-SNP) with
       `max_homolog_align_calls=0` allocates < 1 MiB (down from 102.8 MiB) and
       immediately triggers `homolog_align_limit(1>0)` on the 1-SNP case.
    2. Multi-step 4x4 40,000 bp window with central 1-SNP stays bounded under both
       `max_homolog_align_calls=0` (< 1 MiB) and `max_homolog_align_calls=1024`
       (< 12 MiB, fixed-width 256-bit signatures instead of O(U^2) big-ints), and
       respects `max_homolog_index_bytes` pre-allocation fallback.
    """
    import tracemalloc

    seq40 = "".join(random.Random(99).choices("ACGT", k=40_000))
    mut40 = (
        seq40[:20_000]
        + ("C" if seq40[20_000] == "A" else "A")
        + seq40[20_001:]
    )

    for lbl, q_s, exp_fb in [
        ("equal", seq40, None),
        ("1snp", mut40, "homolog_align_limit(1>0)"),
    ]:
        prob1 = WindowProblem(
            (Step("B", "+"),), (Step("Q", "+"),), {"B": seq40, "Q": q_s}
        )
        cfg0 = ShadowSolverConfig(
            max_homolog_align_calls=0, max_homolog_pair_checks=1
        )
        tracemalloc.start()
        res1 = solve_window_dag(prob1, cfg0)
        _, peak1 = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert res1.fallback_reason == exp_fb, lbl
        assert peak1 < 1_048_576, f"1x1 40kb ({lbl}) allocated {peak1} bytes"
        if exp_fb is None:
            assert res1.unambiguous_dels == ()

    # Multi-step 4x4 40,000 bp window with 1 SNP
    nodes4 = {f"B{i}": seq40[i * 10_000 : (i + 1) * 10_000] for i in range(4)}
    nodes4.update(
        {f"Q{i}": mut40[i * 10_000 : (i + 1) * 10_000] for i in range(4)}
    )
    prob4 = WindowProblem(
        tuple(Step(f"B{i}", "+") for i in range(4)),
        tuple(Step(f"Q{i}", "+") for i in range(4)),
        nodes4,
    )

    tracemalloc.start()
    res4_zero = solve_window_dag(
        prob4, ShadowSolverConfig(max_homolog_align_calls=0)
    )
    _, peak4_zero = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert res4_zero.fallback_reason == "homolog_align_limit(1>0)"
    assert peak4_zero < 1_048_576

    tracemalloc.start()
    res4_mem = solve_window_dag(
        prob4, ShadowSolverConfig(max_homolog_index_bytes=65_536)
    )
    _, peak4_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert res4_mem.fallback_reason is not None
    assert res4_mem.fallback_reason.startswith("homolog_index_mem_limit(")
    assert peak4_mem < 1_048_576

    # Stage 3 review calibration check: index-only construction peak on 4x4 40kb must stay
    # strictly <= calibrated `_estimate_homolog_index_peak_bytes` <= default 2 MiB budget
    from panflat.local_sv_solver import (
        _compute_homolog_blocks,
        _estimate_homolog_index_peak_bytes,
    )

    est4 = _estimate_homolog_index_peak_bytes(40_000, 40_000, 4, 4)
    assert est4 <= 2_097_152
    tracemalloc.start()
    _, _, fb4_idx = _compute_homolog_blocks(
        prob4,
        [10_000] * 4,
        [0, 10_000, 20_000, 30_000, 40_000],
        ShadowSolverConfig(
            max_homolog_align_calls=1,
            max_homolog_pair_checks=0,
            max_homolog_index_bytes=2_097_152,
        ),
    )
    _, peak4_idx = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert fb4_idx == "homolog_pair_limit(1>0)"
    assert peak4_idx <= est4, f"index peak {peak4_idx} > est {est4}"

    tracemalloc.start()
    res4_full = solve_window_dag(
        prob4, ShadowSolverConfig(max_homolog_align_calls=1024)
    )
    _, peak4_full = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert res4_full.fallback_reason is None
    assert res4_full.unambiguous_dels == ()
    assert peak4_full < 12 * 1_048_576


@pytest.mark.parametrize("use_ints", [False, True])
def test_stage3_review_multi_array_and_phase_eligibility_backend_equivalence(
    tmp_path: Path, use_ints: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Stage 3 review P1 regressions (default-budget fallback vs relaxed-budget DAG equivalence):
      1. `L A^63 B^2 R -> L A^62 B^3 R` (`cell_limit` fallback): emits both CNVs (`A: 63->62`,
         `B: 2->3`) and `0 DEL`, identical to relaxed-budget DAG (plus composite+single and
         homologous-flank `D A^63 B^2 -> X A^62 Y B^3` variants).
      2. `Ref = L A B R`, `InPhase = L (A B)^2 R`, `OutPhase = L (B A)^65 R` (`step_limit`
         fallback): `min(k_ref, k_alt) == 1` phase rejection applies uniformly to threshold and
         subthreshold observations so `OutPhase` calls `.` (not `65`), identical to relaxed-budget
         DAG (plus partial-window `Ref = L D A B R` variant).
    """
    import panflat.linearizer as lin_mod
    from tests.e2e.helpers import assert_all_global_invariants, run_build

    id_seq = 1

    def _nid(tag: str) -> str:
        nonlocal id_seq
        res = str(id_seq) if use_ints else tag
        id_seq += 1
        return res

    def _assert_default_matches_relaxed_dag(inp: Any) -> Any:
        _, bun = run_build(inp)
        assert bun is not None
        assert_all_global_invariants(bun, inp.gfa_path, inp.ref_fa_path)
        cli_summary = [
            (
                r["type"],
                int(r["ref_start"]),
                int(r["ref_end"]),
                bun.genotypes[r["event_id"]],
            )
            for r in bun.sv_rows
        ]
        bcfg = BuildConfig(
            gfa=str(inp.gfa_path),
            ref_fa=str(inp.ref_fa_path),
            backbone_prefix=inp.backbone_prefix,
            out_prefix=str(inp.out_prefix),
        )
        gr = load_and_validate_inputs(bcfg)
        orig_cls = lin_mod.ShadowSolverConfig
        orig_solve_dag = lin_mod.solve_window_dag
        relaxed_fallbacks: list[str] = []

        def _checked_relaxed_dag(prob_w: Any, cfg_w: Any) -> Any:
            r_w = orig_solve_dag(prob_w, cfg_w)
            if r_w.fallback_reason is not None:
                relaxed_fallbacks.append(r_w.fallback_reason)
            return r_w

        monkeypatch.setattr(
            lin_mod,
            "ShadowSolverConfig",
            lambda **kw: orig_cls(
                **{
                    **kw,
                    "dag_max_steps_per_side": 200,
                    "dag_max_state_cells": 25_000,
                    "dag_max_edges": 150_000,
                    "max_homolog_align_calls": 10_000,
                    "max_enumerated_optimal_paths": 5_000,
                }
            ),
        )
        monkeypatch.setattr(lin_mod, "solve_window_dag", _checked_relaxed_dag)
        res_dag = run_chromosome_pipeline(gr, bcfg)
        monkeypatch.setattr(lin_mod, "solve_window_dag", orig_solve_dag)
        monkeypatch.setattr(lin_mod, "ShadowSolverConfig", orig_cls)
        assert relaxed_fallbacks == [], (
            f"Relaxed DAG unexpectedly fell back: {relaxed_fallbacks}"
        )
        dag_summary = [
            (e.event_type, e.ref_start, e.ref_end, e.genotypes)
            for e in res_dag.sv_events
        ]
        assert cli_summary == dag_summary
        return bun, cli_summary

    # 1a. L A^63 B^2 R -> L A^62 B^3 R
    b1 = SyntheticInputBuilder(tmp_path / f"t3_multi_{use_ints}")
    nl1, na1, nb1, nr1 = _nid("L"), _nid("A"), _nid("B"), _nid("R")
    for nd, sd in [(nl1, 1), (na1, 2), (nb1, 3), (nr1, 4)]:
        b1.add_node(nd, make_complex_seq(80, 1800 + sd))
    b1.set_ref_path(
        "Ref#1#Chr01", [f"{nl1}+"] + [f"{na1}+"] * 63 + [f"{nb1}+"] * 2 + [f"{nr1}+"]
    )
    b1.add_path(
        "Alt#1#Chr01", [f"{nl1}+"] + [f"{na1}+"] * 62 + [f"{nb1}+"] * 3 + [f"{nr1}+"]
    )
    _, sum1 = _assert_default_matches_relaxed_dag(b1.write("t3_1a"))
    assert sum1 == [
        ("CNV", 80, 5120, {"Ref#1": "63", "Alt#1": "62"}),
        ("CNV", 5120, 5280, {"Ref#1": "2", "Alt#1": "3"}),
    ]

    # 1b. Homologous flanking DEL + private INS + dual arrays: L D A^63 B^2 R -> L X A^62 Y B^3 R
    b1b = SyntheticInputBuilder(tmp_path / f"t3_multi_hom_{use_ints}")
    nl_h, nd_h, na_h, nb_h, nx_h, ny_h, nr_h = (
        _nid("LH"),
        _nid("DH"),
        _nid("AH"),
        _nid("BH"),
        _nid("XH"),
        _nid("YH"),
        _nid("RH"),
    )
    seq_ah = make_complex_seq(80, 1810)
    b1b.add_node(nl_h, make_complex_seq(80, 1811))
    b1b.add_node(nd_h, seq_ah)  # seq(D) == seq(A)
    b1b.add_node(na_h, seq_ah)
    b1b.add_node(nb_h, make_complex_seq(80, 1812))
    b1b.add_node(nx_h, make_complex_seq(85, 1813))
    b1b.add_node(ny_h, make_complex_seq(90, 1814))
    b1b.add_node(nr_h, make_complex_seq(80, 1815))
    b1b.set_ref_path(
        "Ref#1#Chr01",
        [f"{nl_h}+", f"{nd_h}+"]
        + [f"{na_h}+"] * 63
        + [f"{nb_h}+"] * 2
        + [f"{nr_h}+"],
    )
    b1b.add_path(
        "Alt#1#Chr01",
        [f"{nl_h}+", f"{nx_h}+"]
        + [f"{na_h}+"] * 62
        + [f"{ny_h}+"]
        + [f"{nb_h}+"] * 3
        + [f"{nr_h}+"],
    )
    _, sum1b = _assert_default_matches_relaxed_dag(b1b.write("t3_1b"))
    assert [t for t, _, _, _ in sum1b].count("CNV") == 2
    assert ("DEL", 80, 160, {"Ref#1": "0", "Alt#1": "1"}) in sum1b

    # 1c. Composite + single side-by-side arrays: L (A, B)^35 C^2 R -> L (B, A)^34 C^3 R
    b1c = SyntheticInputBuilder(tmp_path / f"t3_comp_multi_{use_ints}")
    nl_c, na_c, nb_c, nc_c, nr_c = (
        _nid("LC"),
        _nid("AC"),
        _nid("BC"),
        _nid("CC"),
        _nid("RC"),
    )
    for nd, sd in [(nl_c, 21), (na_c, 22), (nb_c, 23), (nc_c, 24), (nr_c, 25)]:
        b1c.add_node(nd, make_complex_seq(60, 1800 + sd))
    b1c.set_ref_path(
        "Ref#1#Chr01",
        [f"{nl_c}+"]
        + [f"{na_c}+", f"{nb_c}+"] * 35
        + [f"{nc_c}+"] * 2
        + [f"{nr_c}+"],
    )
    b1c.add_path(
        "Alt#1#Chr01",
        [f"{nl_c}+"]
        + [f"{nb_c}+", f"{na_c}+"] * 34
        + [f"{nc_c}+"] * 3
        + [f"{nr_c}+"],
    )
    _, sum1c = _assert_default_matches_relaxed_dag(b1c.write("t3_1c"))
    assert len(sum1c) == 2 and all(t == "CNV" for t, _, _, _ in sum1c)

    # 2a. Out-of-phase (BA)^65 vs in-phase (AB)^2 on Ref = L A B R
    b2 = SyntheticInputBuilder(tmp_path / f"t3_phase_{use_ints}")
    nl2, na2, nb2, nr2 = _nid("L2"), _nid("A2"), _nid("B2"), _nid("R2")
    for nd, sd in [(nl2, 31), (na2, 32), (nb2, 33), (nr2, 34)]:
        b2.add_node(nd, make_complex_seq(80, 1800 + sd))
    b2.set_ref_path("Ref#1#Chr01", [f"{nl2}+", f"{na2}+", f"{nb2}+", f"{nr2}+"])
    b2.add_path(
        "InPhase#1#Chr01",
        [f"{nl2}+"] + [f"{na2}+", f"{nb2}+"] * 2 + [f"{nr2}+"],
    )
    b2.add_path(
        "OutPhase#1#Chr01",
        [f"{nl2}+"] + [f"{nb2}+", f"{na2}+"] * 65 + [f"{nr2}+"],
    )
    _, sum2 = _assert_default_matches_relaxed_dag(b2.write("t3_2a"))
    assert sum2 == [
        ("CNV", 80, 240, {"Ref#1": "1", "InPhase#1": "2", "OutPhase#1": "."})
    ]

    # 2b. Partial-window out-of-phase (BA)^65 + DEL(D) on Ref = L D A B R
    b2b = SyntheticInputBuilder(tmp_path / f"t3_phase_part_{use_ints}")
    nl2b, nd2b, na2b, nb2b, nr2b = (
        _nid("L2B"),
        _nid("D2B"),
        _nid("A2B"),
        _nid("B2B"),
        _nid("R2B"),
    )
    for nd, sd in [(nl2b, 41), (nd2b, 42), (na2b, 43), (nb2b, 44), (nr2b, 45)]:
        b2b.add_node(nd, make_complex_seq(80, 1800 + sd))
    b2b.set_ref_path(
        "Ref#1#Chr01",
        [f"{nl2b}+", f"{nd2b}+", f"{na2b}+", f"{nb2b}+", f"{nr2b}+"],
    )
    b2b.add_path(
        "InPhase#1#Chr01",
        [f"{nl2b}+", f"{nd2b}+"] + [f"{na2b}+", f"{nb2b}+"] * 2 + [f"{nr2b}+"],
    )
    b2b.add_path(
        "OutPhase#1#Chr01",
        [f"{nl2b}+"] + [f"{nb2b}+", f"{na2b}+"] * 65 + [f"{nr2b}+"],
    )
    _, sum2b = _assert_default_matches_relaxed_dag(b2b.write("t3_2b"))
    assert sum2b == [
        ("DEL", 80, 160, {"Ref#1": "0", "InPhase#1": "0", "OutPhase#1": "1"}),
        ("CNV", 160, 320, {"Ref#1": "1", "InPhase#1": "2", "OutPhase#1": "."}),
    ]
