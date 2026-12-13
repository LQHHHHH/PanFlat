from __future__ import annotations

import ast
from pathlib import Path
import random

import pytest

from panflat.gfa_io import load_and_validate_inputs
from panflat.linearizer import run_chromosome_pipeline
from panflat.models import BuildConfig, LazyStepTuple
from panflat.repeat_intervals import (
    REASON_CODES,
    REPEAT_INTERVAL_COLUMNS,
    REPEAT_UNIT_COUNT_COLUMNS,
    CandidateIntervalSeed,
    RepeatIntervalAnalysisResult,
    RepeatIntervalRecord,
    RepeatRegionSummary,
    RepeatUnitCountRecord,
    analyze_repeat_intervals_from_graph,
    format_repeat_intervals_tsv,
    format_repeat_unit_counts_tsv,
    parse_repeat_intervals_tsv,
    parse_repeat_unit_counts_tsv,
    write_repeat_interval_tsvs,
)
from panflat.writers import write_build_outputs
from tests.e2e.helpers import SyntheticInputBuilder, make_complex_seq

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPEAT_INTERVALS_PATH = PROJECT_ROOT / "panflat" / "repeat_intervals.py"


def _build_loaded_graph(
    tmp_path: Path,
    name: str,
    node_seqs: dict[str, str],
    ref_steps: list[str],
    alt_paths: dict[str, list[str]],
    *,
    min_sv_len: int = 50,
    max_jump: int = 500_000,
    threads: int = 1,
    all_haps_override: tuple[str, ...] | None = None,
    alt_frags_shuffle_seed: int | None = None,
):
    b = SyntheticInputBuilder(tmp_path / name)
    for nid, seq in node_seqs.items():
        b.add_node(nid, seq)
    b.set_ref_path("Ref#1#Chr01", ref_steps)
    for p_name, p_steps in alt_paths.items():
        b.add_path(p_name, p_steps)
    inputs = b.write(name)
    cfg = BuildConfig(
        gfa=str(inputs.gfa_path),
        ref_fa=str(inputs.ref_fa_path),
        backbone_prefix=inputs.backbone_prefix,
        out_prefix=str(inputs.out_prefix),
        min_sv_len=min_sv_len,
        max_jump=max_jump,
        threads=threads,
    )
    graph = load_and_validate_inputs(cfg)
    if all_haps_override is not None or alt_frags_shuffle_seed is not None:
        from dataclasses import replace

        rng = random.Random(alt_frags_shuffle_seed or 0)
        frags = list(graph.alt_fragments)
        if alt_frags_shuffle_seed is not None:
            rng.shuffle(frags)
        haps = all_haps_override if all_haps_override is not None else graph.all_haplotypes
        graph = replace(graph, alt_fragments=tuple(frags), all_haplotypes=tuple(haps))
    return graph, cfg


def _std_nodes(names: str, *, bp: int = 80, extra: dict[str, str] | None = None) -> dict[str, str]:
    nodes: dict[str, str] = {}
    for idx, ch in enumerate(sorted(set(names))):
        if extra and ch in extra:
            nodes[ch] = extra[ch]
        else:
            nodes[ch] = make_complex_seq(bp, seed=1000 + idx * 37)
    return nodes


def _steps(spec: str) -> list[str]:
    out: list[str] = []
    i = 0
    while i < len(spec):
        ch = spec[i]
        if ch.isspace():
            i += 1
            continue
        if i + 1 < len(spec) and spec[i + 1] in ("+", "-"):
            out.append(f"{ch}{spec[i + 1]}")
            i += 2
        else:
            out.append(f"{ch}+")
            i += 1
    return out


def _iv_by_hap(res: RepeatIntervalAnalysisResult, region_id: str | None = None) -> dict[str, RepeatIntervalRecord]:
    rid = region_id or res.regions[0].region_id
    return {r.hap: r for r in res.intervals if r.region_id == rid}


def _uc_by_hap(
    res: RepeatIntervalAnalysisResult, region_id: str | None = None
) -> dict[tuple[str, str, str], RepeatUnitCountRecord]:
    rid = region_id or res.regions[0].region_id
    return {(r.hap, r.unit_id, r.unit_orient): r for r in res.unit_counts if r.region_id == rid}


def _core_regions(res: RepeatIntervalAnalysisResult) -> list[RepeatRegionSummary]:
    return [r for r in res.regions if r.role == "core"]


# ---------------------------------------------------------------------------
# 1. AST & Schema / TSV Tests
# ---------------------------------------------------------------------------


def test_ast_max_function_length_redline() -> None:
    src = REPEAT_INTERVALS_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src)
    violations: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            assert node.end_lineno is not None
            length = node.end_lineno - node.lineno + 1
            if length > 120:
                violations.append((node.name, length))
    assert violations == [], f"Functions exceeding 120 lines (§2 redline): {violations}"


def test_schema_and_tsv_roundtrip(tmp_path: Path) -> None:
    assert len(REPEAT_INTERVAL_COLUMNS) == 17
    assert len(REPEAT_UNIT_COUNT_COLUMNS) == 9
    assert REASON_CODES == {
        "not_spanned",
        "anchor_missing",
        "structural_conflict",
        "optimal_tie",
        "budget_exhausted",
    }

    nodes = _std_nodes("LAR")
    graph, cfg = _build_loaded_graph(
        tmp_path,
        "tsv_rt",
        nodes,
        _steps("L" + "A" * 10 + "R"),
        {
            "Alt1#1#Chr01": _steps("L" + "A" * 11 + "R"),
            "AltMiss#1#Chr01": _steps("L" + "A" * 10),
        },
    )
    res = analyze_repeat_intervals_from_graph(graph, cfg)
    written = write_repeat_interval_tsvs(res, tmp_path / "out")

    iv_txt = Path(written["repeat_intervals_tsv"]).read_text(encoding="utf-8")
    uc_txt = Path(written["repeat_unit_counts_tsv"]).read_text(encoding="utf-8")
    assert iv_txt == format_repeat_intervals_tsv(res.intervals)
    assert uc_txt == format_repeat_unit_counts_tsv(res.unit_counts)

    # '.' != ref; unknown path_bp/delta_bp serialized as '.'
    assert "\t.\t.\tanchor_missing\t" in iv_txt
    assert parse_repeat_intervals_tsv(iv_txt) == list(res.intervals)
    assert parse_repeat_unit_counts_tsv(uc_txt) == list(res.unit_counts)


# ---------------------------------------------------------------------------
# 2. All 10 Counterexamples from docs/PANFLAT_INTERVAL_CNV_PLAN.md §5
# ---------------------------------------------------------------------------


def test_s5_row1_pure_array_a10_to_a11(tmp_path: Path) -> None:
    nodes = _std_nodes("LAR")
    graph, cfg = _build_loaded_graph(
        tmp_path, "r1", nodes, _steps("L" + "A" * 10 + "R"), {"Alt#1#Chr01": _steps("L" + "A" * 11 + "R")}
    )
    res = analyze_repeat_intervals_from_graph(graph, cfg)
    assert len(res.regions) == 1
    ivs = _iv_by_hap(res)
    assert (ivs["Ref#1"].ref_bp, ivs["Ref#1"].path_bp, ivs["Ref#1"].delta_bp) == (800, 800, 0)
    assert (ivs["Alt#1"].ref_bp, ivs["Alt#1"].path_bp, ivs["Alt#1"].delta_bp) == (800, 880, 80)
    assert ivs["Alt#1"].span_status == "measurable"
    assert ivs["Alt#1"].unit_status == "exact"
    assert ivs["Alt#1"].exact_cn_status == "exact"
    assert ivs["Alt#1"].structure_status == "pure_tandem"
    ucs = _uc_by_hap(res)
    assert ucs[("Ref#1", "A+", "+")].exact_unit_copies == 10
    assert ucs[("Alt#1", "A+", "+")].exact_unit_copies == 11
    assert ucs[("Alt#1", "A+", "+")].unassigned_bp == 0
    assert not ucs[("Alt#1", "A+", "+")].interrupted


def test_s5_row2_ab5_d_ab46_to_ab52(tmp_path: Path) -> None:
    nodes = _std_nodes("LABDR")
    ref_spec = "L" + "AB" * 5 + "D" + "AB" * 46 + "R"
    alt_spec = "L" + "AB" * 52 + "R"
    graph, cfg = _build_loaded_graph(
        tmp_path, "r2", nodes, _steps(ref_spec), {"Alt#1#Chr01": _steps(alt_spec)}
    )
    res = analyze_repeat_intervals_from_graph(graph, cfg)
    ivs = _iv_by_hap(res)
    assert ivs["Ref#1"].ref_bp == 51 * 160 + 80
    assert ivs["Alt#1"].path_bp == 52 * 160
    assert ivs["Alt#1"].delta_bp == 80
    assert ivs["Alt#1"].span_status == "measurable"
    assert ivs["Alt#1"].exact_cn_status == "unknown"

    ucs = _uc_by_hap(res)
    assert ucs[("Ref#1", "A+,B+", "+")].exact_unit_copies == 51
    assert ucs[("Ref#1", "A+,B+", "+")].unassigned_bp == 80
    assert ucs[("Ref#1", "A+,B+", "+")].interrupted is True
    assert ucs[("Alt#1", "A+,B+", "+")].exact_unit_copies == 52
    assert ucs[("Alt#1", "A+,B+", "+")].unassigned_bp == 0

    # 30-hap majority D variant: 29 haps keep D, 1 deletes D -> core tight children + linked parent
    alts30 = {f"Hap{i:02d}#1#Chr01": _steps(ref_spec) for i in range(1, 29)}
    alts30["Hap29#1#Chr01"] = _steps(alt_spec)
    g30, c30 = _build_loaded_graph(tmp_path, "r2_30", nodes, _steps(ref_spec), alts30)
    res30 = analyze_repeat_intervals_from_graph(g30, c30)
    cores30 = _core_regions(res30)
    assert any(r.ref_start == 80 and r.ref_end == 880 and r.parent_region_id != "." for r in cores30)
    assert any(r.ref_start == 960 and r.ref_end == 8320 and r.parent_region_id != "." for r in cores30)


def test_s5_row3_a5_d_a59_to_a64_no_a_contraction(tmp_path: Path) -> None:
    nodes = _std_nodes("LADR")
    graph, cfg = _build_loaded_graph(
        tmp_path,
        "r3",
        nodes,
        _steps("L" + "A" * 5 + "D" + "A" * 59 + "R"),
        {"Alt#1#Chr01": _steps("L" + "A" * 64 + "R")},
    )
    res = analyze_repeat_intervals_from_graph(graph, cfg)
    ivs = _iv_by_hap(res)
    assert ivs["Alt#1"].delta_bp == -80
    assert ivs["Alt#1"].span_status == "measurable"
    # Must NOT emit A contraction: exact_unit_copies stays 64 -> 64 and D drops 80 -> 0
    assert ivs["Alt#1"].exact_cn_status == "unknown"
    ucs = _uc_by_hap(res)
    assert ucs[("Ref#1", "A+", "+")].exact_unit_copies == 64
    assert ucs[("Ref#1", "A+", "+")].unassigned_bp == 80
    assert ucs[("Ref#1", "A+", "+")].interrupted is True
    assert ucs[("Alt#1", "A+", "+")].exact_unit_copies == 64
    assert ucs[("Alt#1", "A+", "+")].unassigned_bp == 0
    assert ucs[("Alt#1", "A+", "+")].interrupted is False


def test_s5_row4_a68_to_a30_x_a30_optimal_tie(tmp_path: Path) -> None:
    nodes = _std_nodes("LAXR", extra={"X": "G"})
    graph, cfg = _build_loaded_graph(
        tmp_path,
        "r4",
        nodes,
        _steps("L" + "A" * 68 + "R"),
        {"Alt#1#Chr01": _steps("L" + "A" * 30 + "X" + "A" * 30 + "R")},
    )
    res = analyze_repeat_intervals_from_graph(graph, cfg)
    ivs = _iv_by_hap(res)
    assert ivs["Alt#1"].ref_bp == 68 * 80
    assert ivs["Alt#1"].path_bp == 60 * 80 + 1
    assert ivs["Alt#1"].delta_bp == -639
    assert ivs["Alt#1"].span_status == "measurable"
    assert ivs["Alt#1"].exact_cn_status == "unknown"
    assert ivs["Alt#1"].reason == "optimal_tie"
    ucs = _uc_by_hap(res)
    assert ucs[("Ref#1", "A+", "+")].exact_unit_copies == 68
    assert ucs[("Alt#1", "A+", "+")].exact_unit_copies == 60
    assert ucs[("Alt#1", "A+", "+")].unassigned_bp == 1
    assert ucs[("Alt#1", "A+", "+")].interrupted is True


def test_s5_row5_ax31_bb_to_bbb_ay31_order_crossing(tmp_path: Path) -> None:
    nodes = _std_nodes("LABXYR", extra={"A": make_complex_seq(10, seed=55), "X": "C", "Y": "G"})
    graph, cfg = _build_loaded_graph(
        tmp_path,
        "r5",
        nodes,
        _steps("L" + "AX" * 31 + "BB" + "R"),
        {"Alt#1#Chr01": _steps("L" + "BBB" + "AY" * 31 + "R")},
    )
    res = analyze_repeat_intervals_from_graph(graph, cfg)
    ivs = _iv_by_hap(res)
    assert ivs["Alt#1"].delta_bp == 80
    assert ivs["Alt#1"].span_status == "measurable"
    assert ivs["Alt#1"].structure_status == "rearranged"
    assert ivs["Alt#1"].exact_cn_status == "unknown"
    assert ivs["Alt#1"].reason == "structural_conflict"
    ucs = _uc_by_hap(res)
    assert ucs[("Ref#1", "B+", "+")].exact_unit_copies == 2
    assert ucs[("Alt#1", "B+", "+")].exact_unit_copies == 3


def test_s5_row6_a10_d_to_a11_delta_zero_never_ref(tmp_path: Path) -> None:
    nodes = _std_nodes("LADR")
    graph, cfg = _build_loaded_graph(
        tmp_path,
        "r6",
        nodes,
        _steps("L" + "A" * 10 + "D" + "R"),
        {"Alt#1#Chr01": _steps("L" + "A" * 11 + "R")},
    )
    res = analyze_repeat_intervals_from_graph(graph, cfg)
    ivs = _iv_by_hap(res)
    assert ivs["Alt#1"].ref_bp == 880
    assert ivs["Alt#1"].path_bp == 880
    assert ivs["Alt#1"].delta_bp == 0
    assert ivs["Alt#1"].structure_status != "reference"
    assert ivs["Alt#1"].exact_cn_status == "unknown"
    ucs = _uc_by_hap(res)
    assert ucs[("Ref#1", "A+", "+")].exact_unit_copies == 10
    assert ucs[("Ref#1", "A+", "+")].unassigned_bp == 80
    assert ucs[("Alt#1", "A+", "+")].exact_unit_copies == 11
    assert ucs[("Alt#1", "A+", "+")].unassigned_bp == 0


def test_s5_row7_internal_1bp_snp_bubble_and_mutated_counts(tmp_path: Path) -> None:
    a_seq = make_complex_seq(80, seed=701)
    # Force rotation edge case: node IDs ordered so canonical rotation rotates to '1' (r)
    nodes = {
        "L": make_complex_seq(80, seed=700),
        "3": a_seq[:40],
        "1": a_seq[40:41],
        "4": "T" if a_seq[40:41] != "T" else "C",
        "2": a_seq[41:],
        "R": make_complex_seq(80, seed=702),
    }
    ref_u = ["3+", "1+", "2+"]
    alt_u = ["3+", "4+", "2+"]
    graph, cfg = _build_loaded_graph(
        tmp_path,
        "r7",
        nodes,
        ["L+"] + ref_u * 10 + ["R+"],
        # Put SNP at copy #1 to exercise rotation-aware mutated unit matching
        {"AltSNP#1#Chr01": ["L+"] + alt_u + ref_u * 9 + ["R+"]},
    )
    res = analyze_repeat_intervals_from_graph(graph, cfg)
    ivs = _iv_by_hap(res)
    assert ivs["AltSNP#1"].delta_bp == 0
    assert ivs["AltSNP#1"].span_status == "measurable"
    assert ivs["AltSNP#1"].exact_cn_status == "unknown"
    ucs = _uc_by_hap(res)
    ref_uid = next(uid for (h, uid, _) in ucs if h == "Ref#1")
    assert ucs[("Ref#1", ref_uid, "+")].exact_unit_copies == 10
    assert ucs[("Ref#1", ref_uid, "+")].mutated_unit_copies == 0
    assert ucs[("Ref#1", ref_uid, "+")].has_internal_snp is False
    assert ucs[("AltSNP#1", ref_uid, "+")].exact_unit_copies == 9
    assert ucs[("AltSNP#1", ref_uid, "+")].mutated_unit_copies == 1
    assert ucs[("AltSNP#1", ref_uid, "+")].has_internal_snp is True
    assert ucs[("AltSNP#1", ref_uid, "+")].unassigned_bp == 0
    assert ucs[("AltSNP#1", ref_uid, "+")].interrupted is True


def test_s5_row8_missing_or_nonunique_outer_anchor_unknown(tmp_path: Path) -> None:
    nodes = _std_nodes("LAR")
    graph, cfg = _build_loaded_graph(
        tmp_path,
        "r8",
        nodes,
        _steps("L" + "A" * 10 + "R"),
        {
            "AltMissingR#1#Chr01": _steps("L" + "A" * 11),
            "AltDupR#1#Chr01": _steps("L" + "A" * 10 + "RAAR"),
        },
    )
    res = analyze_repeat_intervals_from_graph(graph, cfg)
    ivs = _iv_by_hap(res)
    for bad_hap in ("AltMissingR#1", "AltDupR#1"):
        rec = ivs[bad_hap]
        assert rec.span_status == "anchor_missing"
        assert rec.reason == "anchor_missing"
        assert rec.path_bp is None
        assert rec.delta_bp is None
        assert rec.exact_cn_status == "unknown"
        assert rec.unit_status == "unknown"


def test_s5_row9_adding_unrelated_sample_with_1bp_snp_splitting_repeat_node(tmp_path: Path) -> None:
    a_seq = make_complex_seq(80, seed=901)
    # Graph 1: unsplit A^10 -> A^11
    nodes1 = {
        "L": make_complex_seq(80, seed=900),
        "A": a_seq,
        "R": make_complex_seq(80, seed=902),
    }
    g1, c1 = _build_loaded_graph(
        tmp_path,
        "r9_g1",
        nodes1,
        _steps("L" + "A" * 10 + "R"),
        {"Alt1#1#Chr01": _steps("L" + "A" * 11 + "R")},
    )
    res1 = analyze_repeat_intervals_from_graph(g1, c1)

    # Graph 2: S3 has private 1 bp SNP splitting A into A1 + {r/a} + A2 synchronously
    nodes2 = {
        "L": nodes1["L"],
        "A1": a_seq[:40],
        "r": a_seq[40:41],
        "a": "T" if a_seq[40:41] != "T" else "G",
        "A2": a_seq[41:],
        "R": nodes1["R"],
    }
    u_ref = ["A1+", "r+", "A2+"]
    u_alt = ["A1+", "a+", "A2+"]
    g2, c2 = _build_loaded_graph(
        tmp_path,
        "r9_g2",
        nodes2,
        ["L+"] + u_ref * 10 + ["R+"],
        {
            "Alt1#1#Chr01": ["L+"] + u_ref * 11 + ["R+"],
            "S3#1#Chr01": ["L+"] + u_ref * 9 + u_alt + ["R+"],
        },
    )
    res2 = analyze_repeat_intervals_from_graph(g2, c2)

    ivs1 = _iv_by_hap(res1)
    ivs2 = _iv_by_hap(res2)
    for h in ("Ref#1", "Alt1#1"):
        for attr in (
            "ref_start",
            "ref_end",
            "ref_bp",
            "path_bp",
            "delta_bp",
            "span_status",
            "unit_status",
            "exact_cn_status",
            "structure_status",
        ):
            assert getattr(ivs2[h], attr) == getattr(ivs1[h], attr)
    assert ivs2["S3#1"].delta_bp == 0
    assert ivs2["S3#1"].exact_cn_status == "unknown"

    ucs1 = _uc_by_hap(res1)
    ucs2 = _uc_by_hap(res2)
    uid2 = next(uid for (h, uid, _) in ucs2 if h == "Ref#1")
    assert ucs2[("Ref#1", uid2, "+")].exact_unit_copies == ucs1[("Ref#1", "A+", "+")].exact_unit_copies == 10
    assert ucs2[("Alt1#1", uid2, "+")].exact_unit_copies == ucs1[("Alt1#1", "A+", "+")].exact_unit_copies == 11
    assert ucs2[("S3#1", uid2, "+")].exact_unit_copies == 9
    assert ucs2[("S3#1", uid2, "+")].mutated_unit_copies == 1
    assert ucs2[("S3#1", uid2, "+")].has_internal_snp is True

    # Also verify k_ref = 1 split invariance (L A R -> L A^2 R vs S3 = L A1 a A2 R)
    g3, c3 = _build_loaded_graph(
        tmp_path, "r9_k1_base", nodes1, _steps("LAR"), {"Alt1#1#Chr01": _steps("LAAR")}
    )
    g4, c4 = _build_loaded_graph(
        tmp_path,
        "r9_k1_snp",
        nodes2,
        ["L+"] + u_ref + ["R+"],
        {
            "Alt1#1#Chr01": ["L+"] + u_ref * 2 + ["R+"],
            "S3#1#Chr01": ["L+"] + u_alt + ["R+"],
        },
    )
    r3 = analyze_repeat_intervals_from_graph(g3, c3)
    r4 = analyze_repeat_intervals_from_graph(g4, c4)
    assert _iv_by_hap(r4)["Ref#1"].ref_bp == _iv_by_hap(r3)["Ref#1"].ref_bp == 80
    assert _iv_by_hap(r4)["Alt1#1"].path_bp == _iv_by_hap(r3)["Alt1#1"].path_bp == 160
    assert _iv_by_hap(r4)["Alt1#1"].exact_cn_status == "exact"
    assert _iv_by_hap(r4)["S3#1"].exact_cn_status == "unknown"

    # Also verify unsplit 80 bp A_snp (1 bp mismatch) & unrelated SNP outside (L, R)
    a_mut = ("C" if a_seq[40] != "C" else "G").join([a_seq[:40], a_seq[41:]])
    u_seq = make_complex_seq(80, seed=909)
    nodes_ext = {
        **nodes1,
        "M": a_mut,
        "U1": u_seq[:40],
        "x": u_seq[40:41],
        "y": "T" if u_seq[40:41] != "T" else "A",
        "U2": u_seq[41:],
    }
    g_ext, c_ext = _build_loaded_graph(
        tmp_path,
        "r9_ext",
        nodes_ext,
        _steps("L" + "A" * 10 + "R") + ["U1+", "x+", "U2+"],
        {
            "Alt1#1#Chr01": _steps("L" + "A" * 11 + "R") + ["U1+", "x+", "U2+"],
            "S_unsplit_snp#1#Chr01": _steps("L" + "A" * 4 + "M" + "A" * 5 + "R") + ["U1+", "x+", "U2+"],
            "S_out_snp#1#Chr01": _steps("L" + "A" * 10 + "R") + ["U1+", "y+", "U2+"],
        },
    )
    r_ext = analyze_repeat_intervals_from_graph(g_ext, c_ext)
    assert len(r_ext.regions) == 1
    ucs_ext = _uc_by_hap(r_ext)
    assert ucs_ext[("S_unsplit_snp#1", "A+", "+")].exact_unit_copies == 9
    assert ucs_ext[("S_unsplit_snp#1", "A+", "+")].mutated_unit_copies == 1
    assert ucs_ext[("S_unsplit_snp#1", "A+", "+")].has_internal_snp is True
    assert ucs_ext[("S_out_snp#1", "A+", "+")].exact_unit_copies == 10
    assert ucs_ext[("S_out_snp#1", "A+", "+")].has_internal_snp is False


def test_s5_row10_one_of_30_breaks_tight_anchor_two_tier_parent_and_cap(tmp_path: Path) -> None:
    nodes = _std_nodes("PQLRABCZ")
    # Ref: Q(parent_l) L(tight_l) A^10 R(tight_r) P(parent_r) Z^3 C(far)
    ref_sp = _steps("QL" + "A" * 10 + "RP" + "ZZZ" + "C")
    alts: dict[str, list[str]] = {}
    for i in range(1, 29):
        k = 11 if i % 2 == 0 else 10
        alts[f"Hap{i:02d}#1#Chr01"] = _steps("QL" + "A" * k + "RP" + "ZZZ" + "C")
    # Hap29 breaks R(tight_r), intact at P(parent_r); unrelated adjacent Z^3->Z^4 stays separate
    alts["Hap29#1#Chr01"] = _steps("QL" + "A" * 12 + "P" + "ZZZZ" + "C")

    graph, cfg = _build_loaded_graph(tmp_path, "r10", nodes, ref_sp, alts, max_jump=500_000)
    res = analyze_repeat_intervals_from_graph(graph, cfg)

    cores = _core_regions(res)
    # Two distinct core regions: A array (L..R, 800 bp) and Z array (P..C, 240 bp)
    a_core = next(r for r in cores if r.ref_start == 160 and r.ref_end == 960)
    assert a_core.left_anchor == "1:L+"
    assert a_core.right_anchor == "12:R+"
    assert a_core.parent_region_id != "."

    a_ivs = _iv_by_hap(res, a_core.region_id)
    assert a_ivs["Hap29#1"].span_status == "anchor_missing"
    assert a_ivs["Hap29#1"].path_bp is None
    assert a_ivs["Hap29#1"].delta_bp is None
    for i in range(1, 29):
        assert a_ivs[f"Hap{i:02d}#1"].span_status == "measurable"

    parent_ivs = _iv_by_hap(res, a_core.parent_region_id)
    assert parent_ivs["Hap29#1"].span_status == "measurable"
    assert parent_ivs["Hap29#1"].path_bp == 12 * 80
    assert parent_ivs["Hap29#1"].ref_bp == 10 * 80 + 80
    assert parent_ivs["Hap29#1"].delta_bp == 80

    # Adjacent Z array core boundary was NOT swallowed by A's parent widening
    z_core = next(r for r in cores if r.ref_start == 1120)
    assert z_core.ref_end == 1360

    # Now enforce max_interval_bp = 820 (smaller than parent L..P = 880): Hap29 must become budget_exhausted
    res_cap = analyze_repeat_intervals_from_graph(graph, cfg, max_interval_bp=820)
    a_core_cap = next(r for r in _core_regions(res_cap) if r.ref_start == 160 and r.ref_end == 960)
    cap_ivs = _iv_by_hap(res_cap, a_core_cap.region_id)
    assert cap_ivs["Hap29#1"].span_status == "anchor_missing"
    assert cap_ivs["Hap29#1"].reason == "budget_exhausted"
    assert cap_ivs["Hap29#1"].path_bp is None


# ---------------------------------------------------------------------------
# 3. Phase 2 Population Invariance Matrix & Shadow Parity
# ---------------------------------------------------------------------------


def test_p2_adjacent_same_unit_arrays_no_transitive_merge(tmp_path: Path) -> None:
    nodes = _std_nodes("LAMR")
    graph, cfg = _build_loaded_graph(
        tmp_path,
        "adj",
        nodes,
        _steps("L" + "A" * 5 + "M" + "A" * 5 + "R"),
        {
            "AltLeft#1#Chr01": _steps("L" + "A" * 6 + "M" + "A" * 5 + "R"),
            "AltRight#1#Chr01": _steps("L" + "A" * 5 + "M" + "A" * 6 + "R"),
            "AltBridge#1#Chr01": _steps("L" + "A" * 12 + "R"),
        },
    )
    res = analyze_repeat_intervals_from_graph(graph, cfg)
    cores = _core_regions(res)
    coords = {(r.ref_start, r.ref_end) for r in cores}
    # Left array [80, 480) and right array [560, 960) MUST stay separate despite AltBridge spanning [80, 960)
    assert (80, 480) in coords
    assert (560, 960) in coords
    assert (80, 960) in coords


def test_p2_overlapping_non_same_locus_and_zero_width_ins(tmp_path: Path) -> None:
    nodes = _std_nodes("LMKABCRZ")
    # Ref: L A^4 M K B^4 C R -> zero-width INS Z between M and K at pos 480;
    # overlapping non-same-locus spans: (L, K) [80, 480) vs (M, R) [480, 960), plus (L, B-free? -> (L, R) vs (M, R))
    # Use L A^4 M B^4 N C^4 R so (L, N) [80, 800) overlaps (M, R) [480, 1200) partially on [480, 800)
    nodes2 = _std_nodes("LMNKABCRZ")
    graph, cfg = _build_loaded_graph(
        tmp_path,
        "ov_ins",
        nodes2,
        _steps("L" + "A" * 4 + "MK" + "B" * 4 + "N" + "C" * 4 + "R"),
        {
            "AltA#1#Chr01": _steps("L" + "A" * 5 + "MK" + "B" * 4 + "N" + "C" * 4 + "R"),
            "AltIns#1#Chr01": _steps("L" + "A" * 4 + "MZK" + "B" * 4 + "N" + "C" * 4 + "R"),
            # Overlaps [80, 880) (L..N)
            "AltDelMK#1#Chr01": _steps("L" + "A" * 4 + "B" * 4 + "N" + "C" * 4 + "R"),
            # Overlaps [480, 1280) (M..R), partially overlapping [80, 880) on [480, 880)
            "AltDelKN#1#Chr01": _steps("L" + "A" * 4 + "M" + "B" * 4 + "C" * 4 + "R"),
        },
    )
    res = analyze_repeat_intervals_from_graph(graph, cfg)
    cores = _core_regions(res)
    ins_regs = [r for r in cores if r.ref_start == r.ref_end]
    assert len(ins_regs) == 1
    ins_reg = ins_regs[0]
    assert ins_reg.ref_start == 480
    ins_ivs = _iv_by_hap(res, ins_reg.region_id)
    assert ins_ivs["AltIns#1"].ref_bp == 0
    assert ins_ivs["AltIns#1"].path_bp == 80
    assert ins_ivs["AltIns#1"].delta_bp == 80

    coords = {(r.ref_start, r.ref_end) for r in cores}
    # Overlapping non-same-locus intervals [80, 880) and [480, 1280) remain strictly unmerged
    assert (80, 880) in coords
    assert (480, 1280) in coords
    point_segs = [s for s in res.breakpoint_index.segments if s.is_point]
    assert any(s.start == s.end == 480 and ins_reg.region_id in s.region_ids for s in point_segs)
    overlap_segs = [s for s in res.breakpoint_index.segments if not s.is_point and s.start == 480 and s.end == 560]
    assert overlap_segs and len(overlap_segs[0].region_ids) >= 2


def test_p2_third_sample_activation_preserves_prior_calls(tmp_path: Path) -> None:
    # Unit 40 bp: A^2 -> A^3 (delta=40 < min_sv_len=50) activated by Alt2 A^2 -> A^4 (delta=80 >= 50)
    nodes = _std_nodes("LAR", bp=80, extra={"A": make_complex_seq(40, seed=1100)})
    g_two, c_two = _build_loaded_graph(
        tmp_path,
        "act_2",
        nodes,
        _steps("LAAR"),
        {"AltSub#1#Chr01": _steps("LAAAR")},
    )
    g_three, c_three = _build_loaded_graph(
        tmp_path,
        "act_3",
        nodes,
        _steps("LAAR"),
        {
            "AltSub#1#Chr01": _steps("LAAAR"),
            "AltAct#1#Chr01": _steps("LAAAAR"),
        },
    )
    r2 = analyze_repeat_intervals_from_graph(g_two, c_two)
    r3 = analyze_repeat_intervals_from_graph(g_three, c_three)
    assert (r2.regions[0].ref_start, r2.regions[0].ref_end) == (r3.regions[0].ref_start, r3.regions[0].ref_end)
    for h in ("Ref#1", "AltSub#1"):
        assert _iv_by_hap(r2)[h].path_bp == _iv_by_hap(r3)[h].path_bp
        assert _iv_by_hap(r2)[h].exact_cn_status == _iv_by_hap(r3)[h].exact_cn_status == "exact"
    assert _uc_by_hap(r3)[("AltSub#1", "A+", "+")].exact_unit_copies == 3
    assert _uc_by_hap(r3)[("AltAct#1", "A+", "+")].exact_unit_copies == 4


def test_p2_unprojectable_internal_ref_breakpoint_no_delta_splitting(tmp_path: Path) -> None:
    nodes = _std_nodes("LAMR")
    # 3 core haps with internal ref breakpoint M, 1 hap deleting M with A^12
    graph, cfg = _build_loaded_graph(
        tmp_path,
        "unproj",
        nodes,
        _steps("L" + "A" * 5 + "M" + "A" * 5 + "R"),
        {
            "Core1#1#Chr01": _steps("L" + "A" * 5 + "M" + "A" * 5 + "R"),
            "Core2#1#Chr01": _steps("L" + "A" * 6 + "M" + "A" * 5 + "R"),
            "NoM#1#Chr01": _steps("L" + "A" * 12 + "R"),
        },
    )
    res = analyze_repeat_intervals_from_graph(graph, cfg)
    cores = _core_regions(res)
    left_c = next(r for r in cores if r.ref_start == 80 and r.ref_end == 480)
    right_c = next(r for r in cores if r.ref_start == 560 and r.ref_end == 960)
    for child in (left_c, right_c):
        c_ivs = _iv_by_hap(res, child.region_id)
        assert c_ivs["NoM#1"].span_status == "anchor_missing"
        assert c_ivs["NoM#1"].delta_bp is None
        assert child.parent_region_id != "."
    p_ivs = _iv_by_hap(res, left_c.parent_region_id)
    assert p_ivs["NoM#1"].span_status == "measurable"
    assert p_ivs["NoM#1"].ref_bp == 880
    assert p_ivs["NoM#1"].path_bp == 960
    assert p_ivs["NoM#1"].delta_bp == 80


def test_p2_synchronous_node_resegmentation_bp_invariance(tmp_path: Path) -> None:
    l_s, a_s, r_s = make_complex_seq(80, 1201), make_complex_seq(80, 1202), make_complex_seq(80, 1203)
    g1, c1 = _build_loaded_graph(
        tmp_path,
        "reseg_1",
        {"L": l_s, "A": a_s, "R": r_s},
        _steps("L" + "A" * 8 + "R"),
        {"Alt#1#Chr01": _steps("L" + "A" * 10 + "R")},
    )
    g2, c2 = _build_loaded_graph(
        tmp_path,
        "reseg_2",
        {
            "L1": l_s[:50],
            "L2": l_s[50:],
            "A1": a_s[:35],
            "A2": a_s[35:],
            "R1": r_s[:25],
            "R2": r_s[25:],
        },
        ["L1+", "L2+"] + ["A1+", "A2+"] * 8 + ["R1+", "R2+"],
        {"Alt#1#Chr01": ["L1+", "L2+"] + ["A1+", "A2+"] * 10 + ["R1+", "R2+"]},
    )
    r1 = analyze_repeat_intervals_from_graph(g1, c1)
    r2 = analyze_repeat_intervals_from_graph(g2, c2)
    for h in ("Ref#1", "Alt#1"):
        iv1, iv2 = _iv_by_hap(r1)[h], _iv_by_hap(r2)[h]
        assert (iv1.ref_start, iv1.ref_end, iv1.ref_bp, iv1.path_bp, iv1.delta_bp) == (
            iv2.ref_start,
            iv2.ref_end,
            iv2.ref_bp,
            iv2.path_bp,
            iv2.delta_bp,
        )
        assert iv1.exact_cn_status == iv2.exact_cn_status == "exact"


def test_p2_orientation_flips_contig_vs_local_inversion(tmp_path: Path) -> None:
    nodes = _std_nodes("LAR")
    graph, cfg = _build_loaded_graph(
        tmp_path,
        "orient",
        nodes,
        _steps("L" + "A" * 10 + "R"),
        {
            # Whole contig reverse-complemented: normalized cleanly to exact A^11
            "AltWholeRC#1#Chr01": _steps("R-" + "A-" * 11 + "L-"),
            # Internal local inversion of repeat inside (L, R): measurable length, rearranged structure
            "AltLocalInv#1#Chr01": _steps("L+" + "A-" * 10 + "R+"),
        },
    )
    res = analyze_repeat_intervals_from_graph(graph, cfg)
    ivs = _iv_by_hap(res)
    assert ivs["AltWholeRC#1"].span_status == "measurable"
    assert ivs["AltWholeRC#1"].path_bp == 880
    assert ivs["AltWholeRC#1"].exact_cn_status == "exact"
    assert ivs["AltLocalInv#1"].span_status == "measurable"
    assert ivs["AltLocalInv#1"].path_bp == 800
    assert ivs["AltLocalInv#1"].delta_bp == 0
    assert ivs["AltLocalInv#1"].structure_status == "rearranged"
    assert ivs["AltLocalInv#1"].exact_cn_status == "unknown"


def test_p2_assembly_gap_contig_break_and_multi_fragment_conflict(tmp_path: Path) -> None:
    nodes = _std_nodes(
        "LARG",
        extra={"G": make_complex_seq(30, seed=1301) + "N" * 20 + make_complex_seq(30, seed=1302)},
    )
    graph, cfg = _build_loaded_graph(
        tmp_path,
        "gap_break",
        nodes,
        _steps("L" + "A" * 10 + "R"),
        {
            "AltGap#1#Chr01": _steps("L" + "A" * 5 + "G" + "A" * 4 + "R"),
            "AltSplit#1#ctg1": _steps("L" + "A" * 5),
            "AltSplit#1#ctg2": _steps("A" * 5 + "R"),
            "AltMultiFrag#1#ctg1": _steps("L" + "A" * 10 + "R"),
            "AltMultiFrag#1#ctg2": _steps("L" + "A" * 11 + "R"),
        },
    )
    res = analyze_repeat_intervals_from_graph(graph, cfg)
    ivs = _iv_by_hap(res)
    assert ivs["AltGap#1"].span_status == "not_spanned"
    assert ivs["AltGap#1"].path_bp is None
    assert ivs["AltSplit#1"].span_status == "not_spanned"
    assert ivs["AltSplit#1"].path_bp is None
    assert ivs["AltMultiFrag#1"].span_status in ("anchor_missing", "structural_conflict")
    assert ivs["AltMultiFrag#1"].path_bp is None
    assert ivs["AltMultiFrag#1"].delta_bp is None

    # Conflict where ctg1 spans (L, R) and ctg2 has an extra partial hit on L or R
    nodes2 = _std_nodes("LMAR")
    g2, c2 = _build_loaded_graph(
        tmp_path,
        "mfrag_conf",
        nodes2,
        _steps("L" + "A" * 5 + "M" + "A" * 5 + "R"),
        {
            "Conf#1#ctg1": _steps("L" + "A" * 5 + "M" + "A" * 5 + "R"),
            "Conf#1#ctg2": _steps("A" * 2 + "M" + "A" * 2),
        },
    )
    res2 = analyze_repeat_intervals_from_graph(g2, c2)
    for reg in _core_regions(res2):
        rec = _iv_by_hap(res2, reg.region_id)["Conf#1"]
        assert rec.span_status in ("anchor_missing", "structural_conflict")
        assert rec.path_bp is None


def test_p2_centromere_and_budget_exhausted_retention(tmp_path: Path) -> None:
    nodes = _std_nodes("PQLARC")
    graph, cfg = _build_loaded_graph(
        tmp_path,
        "cen_budget",
        nodes,
        _steps("PQ" + "L" + "A" * 6 + "R" + "C"),
        {"Alt#1#Chr01": _steps("PQ" + "L" + "A" * 7 + "R" + "C")},
        max_jump=10_000,
    )
    # Centromere covers L..R [160, 800): outer anchors expand outside centromere to Q..C [160, 800)
    res_cen = analyze_repeat_intervals_from_graph(
        graph, cfg, centromere_ranges=[(160, 800)]
    )
    assert res_cen.regions
    assert res_cen.regions[0].in_centromere is True
    assert res_cen.regions[0].anchor_diag.left_anchor_bp == 80

    # Also test BED-driven centromere_bed integration via BuildConfig
    bed_path = tmp_path / "cen.bed"
    bed_path.write_text("Chr01\t160\t800\tCEN1\n", encoding="utf-8")
    cfg_bed = BuildConfig(
        gfa=cfg.gfa,
        ref_fa=cfg.ref_fa,
        backbone_prefix=cfg.backbone_prefix,
        out_prefix=cfg.out_prefix,
        centromere_bed=str(bed_path),
        centromere_mode="bypass",
    )
    res_bed = analyze_repeat_intervals_from_graph(graph, cfg_bed)
    assert res_bed.regions[0].in_centromere is True
    assert res_bed.regions[0].anchor_diag == res_cen.regions[0].anchor_diag
    # When max_interval_bp is too tight and extra seed exceeds cap, candidate is retained as budget_exhausted
    res_bud = analyze_repeat_intervals_from_graph(
        graph,
        cfg,
        max_interval_bp=200,
        extra_intervals=[CandidateIntervalSeed(r_lo=3, r_hi=9, cand_id="SEED_BIG")],
    )
    assert any(r.reason == "budget_exhausted" and r.path_bp is None for r in res_bud.intervals)


def test_p2_permutation_add_remove_and_thread_determinism(tmp_path: Path) -> None:
    nodes = _std_nodes("LARUB")
    alt_paths = {
        "Alt1#1#Chr01": _steps("L" + "A" * 11 + "R" + "UU"),
        "Alt2#1#Chr01": _steps("L" + "A" * 9 + "R" + "UU"),
        "Alt3#1#Chr01": _steps("L" + "A" * 10 + "R" + "UUU"),
    }
    base_g, base_c = _build_loaded_graph(
        tmp_path, "perm_base", nodes, _steps("L" + "A" * 10 + "R" + "UU"), alt_paths, threads=1
    )
    base_res = analyze_repeat_intervals_from_graph(base_g, base_c)
    base_iv_tsv = format_repeat_intervals_tsv(base_res.intervals)
    base_uc_tsv = format_repeat_unit_counts_tsv(base_res.unit_counts)

    # Sample arrival permutation invariance across 5 shuffles
    haps_orig = list(base_g.all_haplotypes)
    for seed in range(5):
        rng = random.Random(2026 + seed)
        shuffled_haps = list(haps_orig)
        rng.shuffle(shuffled_haps)
        pg, pc = _build_loaded_graph(
            tmp_path,
            f"perm_{seed}",
            nodes,
            _steps("L" + "A" * 10 + "R" + "UU"),
            alt_paths,
            all_haps_override=tuple(shuffled_haps),
            alt_frags_shuffle_seed=100 + seed,
        )
        pres = analyze_repeat_intervals_from_graph(pg, pc)
        assert format_repeat_intervals_tsv(pres.intervals) == base_iv_tsv
        assert format_repeat_unit_counts_tsv(pres.unit_counts) == base_uc_tsv

    # Thread determinism (threads=1 vs threads=4)
    res_t4 = analyze_repeat_intervals_from_graph(base_g, base_c, threads=4)
    assert format_repeat_intervals_tsv(res_t4.intervals) == base_iv_tsv
    assert format_repeat_unit_counts_tsv(res_t4.unit_counts) == base_uc_tsv

    # Adding/removing an unrelated sample with variation elsewhere keeps A locus strictly invariant
    nodes_unrel = {**nodes, "K": make_complex_seq(80, seed=9999)}
    alt_with_unrel = {
        **alt_paths,
        "Unrel#1#Chr01": _steps("L" + "A" * 10 + "R" + "UUK"),
    }
    g_unrel, c_unrel = _build_loaded_graph(
        tmp_path, "unrel_add", nodes_unrel, _steps("L" + "A" * 10 + "R" + "UU"), alt_with_unrel
    )
    res_unrel = analyze_repeat_intervals_from_graph(g_unrel, c_unrel)
    a_base = next(r for r in base_res.regions if r.ref_start == 80 and r.ref_end == 880)
    a_unrel = next(r for r in res_unrel.regions if r.ref_start == 80 and r.ref_end == 880)
    for h in ("Ref#1", "Alt1#1", "Alt2#1", "Alt3#1"):
        assert _iv_by_hap(base_res, a_base.region_id)[h].path_bp == _iv_by_hap(res_unrel, a_unrel.region_id)[h].path_bp
        assert _iv_by_hap(base_res, a_base.region_id)[h].exact_cn_status == _iv_by_hap(res_unrel, a_unrel.region_id)[h].exact_cn_status


def test_p2_shadow_on_off_bit_for_bit_production_parity(tmp_path: Path) -> None:
    nodes = _std_nodes("LAZDR", extra={"X": "G"})
    graph, cfg = _build_loaded_graph(
        tmp_path,
        "parity",
        nodes,
        _steps("L" + "A" * 10 + "R"),
        {
            "Alt1#1#Chr01": _steps("L" + "A" * 11 + "R"),
            "AltIns#1#Chr01": _steps("L" + "A" * 10 + "Z" + "R"),
        },
    )
    cfg_off = BuildConfig(
        gfa=cfg.gfa,
        ref_fa=cfg.ref_fa,
        backbone_prefix=cfg.backbone_prefix,
        out_prefix=str(tmp_path / "prod_off"),
    )
    cfg_on = BuildConfig(
        gfa=cfg.gfa,
        ref_fa=cfg.ref_fa,
        backbone_prefix=cfg.backbone_prefix,
        out_prefix=str(tmp_path / "prod_on"),
    )
    prod_off = run_chromosome_pipeline(graph, cfg_off)
    files_off = write_build_outputs(prod_off, cfg_off)

    # Shadow interval analysis runs strictly read-only on raw pre-mount, pre-dedup graph
    shadow_res = analyze_repeat_intervals_from_graph(graph, cfg_on)
    assert shadow_res.intervals

    prod_on = run_chromosome_pipeline(graph, cfg_on)
    files_on = write_build_outputs(prod_on, cfg_on)

    assert prod_on.pan_seq == prod_off.pan_seq
    assert prod_on.sv_events == prod_off.sv_events
    assert prod_on.inserts_rows == prod_off.inserts_rows
    assert prod_on.unresolved_records == prod_off.unresolved_records
    for key in ("pan_fa", "offsets_tsv", "chain", "sv_tsv", "genotypes_tsv", "inserts_tsv"):
        assert Path(files_on[key]).read_bytes() == Path(files_off[key]).read_bytes()


def test_p2_w_line_paths_full_array_del_and_empty_graph(tmp_path: Path) -> None:
    nodes = _std_nodes("LAR")
    b = SyntheticInputBuilder(tmp_path / "wline")
    for nid, seq in nodes.items():
        b.add_node(nid, seq)
    b.set_ref_path("Ref#1#Chr01", _steps("L" + "A" * 10 + "R"))
    b.add_walk("AltFullDel", "1", "Chr01", 0, 160, _steps("LR"))
    # Disjoint W-line segments leaving a gap across the array -> not_spanned
    b.add_walk("AltWGap", "1", "Chr01", 0, 320, _steps("LAAA"))
    b.add_walk("AltWGap", "1", "Chr01", 500, 820, _steps("AAAR"))
    inputs = b.write("wline")
    cfg = BuildConfig(
        gfa=str(inputs.gfa_path),
        ref_fa=str(inputs.ref_fa_path),
        backbone_prefix=inputs.backbone_prefix,
        out_prefix=str(inputs.out_prefix),
    )
    graph = load_and_validate_inputs(cfg)
    res = analyze_repeat_intervals_from_graph(graph, cfg)
    ivs = _iv_by_hap(res)
    assert ivs["AltFullDel#1"].span_status == "measurable"
    assert ivs["AltFullDel#1"].path_bp == 0
    assert ivs["AltFullDel#1"].delta_bp == -800
    assert ivs["AltFullDel#1"].exact_cn_status == "exact"
    assert _uc_by_hap(res)[("AltFullDel#1", "A+", "+")].exact_unit_copies == 0
    assert ivs["AltWGap#1"].span_status == "not_spanned"
    assert ivs["AltWGap#1"].path_bp is None

    # No-repeat, no-alt graph runs cleanly
    g_empty, c_empty = _build_loaded_graph(
        tmp_path, "empty_no_alt", _std_nodes("LR"), _steps("LR"), {}
    )
    res_empty = analyze_repeat_intervals_from_graph(g_empty, c_empty)
    assert res_empty.regions == ()
    assert res_empty.intervals == ()
    assert res_empty.unit_counts == ()

    # End-of-ref zero-width seed (r_lo == r_hi == len(ref_steps)) must not raise IndexError
    res_end_seed = analyze_repeat_intervals_from_graph(
        g_empty,
        c_empty,
        extra_intervals=[CandidateIntervalSeed(r_lo=len(g_empty.ref_fragment.steps), r_hi=len(g_empty.ref_fragment.steps), cand_id="END_SEED")],
    )
    assert len(res_end_seed.regions) == 1
    assert res_end_seed.intervals[0].reason == "anchor_missing"


def test_p2_internal_inversion_inverted_outer_anchor_and_minus_canonical_unit(tmp_path: Path) -> None:
    # 1. Strictly internal normalized inversion on contiguous path:
    #    Ref = L A^3 U V A^3 R vs AltInv = L A^3 V- U- A^3 R -> measurable + rearranged/structural_conflict
    nodes = _std_nodes("LAUVR")
    g_int, c_int = _build_loaded_graph(
        tmp_path,
        "int_inv",
        nodes,
        _steps("LAAAUVAAAR"),
        {
            "Core#1#Chr01": _steps("LAAAUVAAAR"),
            "AltInv#1#Chr01": _steps("LAAAV-U-AAAR"),
        },
    )
    res_int = analyze_repeat_intervals_from_graph(
        g_int,
        c_int,
        extra_intervals=[CandidateIntervalSeed(r_lo=1, r_hi=9, cand_id="SEED_LR")],
    )
    lr_reg = next(r for r in res_int.regions if r.left_anchor == "0:L+" and r.right_anchor == "9:R+")
    lr_ivs = _iv_by_hap(res_int, lr_reg.region_id)
    assert lr_ivs["AltInv#1"].span_status == "measurable"
    assert lr_ivs["AltInv#1"].path_bp == 8 * 80
    assert lr_ivs["AltInv#1"].delta_bp == 0
    assert lr_ivs["AltInv#1"].structure_status == "rearranged"
    assert lr_ivs["AltInv#1"].exact_cn_status == "unknown"
    assert lr_ivs["AltInv#1"].reason == "structural_conflict"

    # 2. Inverted outer anchor (L, U):
    #    - With majority (L, U) intact + parent (L, R): AltInv gets anchor_missing on (L, U) and measurable on (L, R)
    res_lu = analyze_repeat_intervals_from_graph(
        g_int,
        c_int,
        extra_intervals=[CandidateIntervalSeed(r_lo=1, r_hi=4, cand_id="SEED_LU")],
    )
    lu_reg = next(r for r in _core_regions(res_lu) if r.left_anchor == "0:L+" and r.right_anchor == "4:U+")
    lu_ivs = _iv_by_hap(res_lu, lu_reg.region_id)
    assert lu_ivs["AltInv#1"].span_status == "anchor_missing"
    assert lu_ivs["AltInv#1"].path_bp is None
    assert lu_reg.parent_region_id != "."
    assert _iv_by_hap(res_lu, lu_reg.parent_region_id)["AltInv#1"].span_status == "measurable"

    #    - Without wider right anchor (Ref = K L A^3 U V, AltInv = K L A^3 V- U-): (L, U) must fail closed as structural_conflict
    g_no_par, c_no_par = _build_loaded_graph(
        tmp_path,
        "inv_anc_nopar",
        _std_nodes("KLAUV", bp=100),
        _steps("KLAAAUV"),
        {"AltInv#1#Chr01": _steps("KLAAAV-U-")},
    )
    res_no_par = analyze_repeat_intervals_from_graph(
        g_no_par,
        c_no_par,
        extra_intervals=[CandidateIntervalSeed(r_lo=2, r_hi=5, cand_id="SEED_LU_ONLY")],
    )
    lu_only_reg = next(r for r in _core_regions(res_no_par) if r.left_anchor == "1:L+" and r.right_anchor == "5:U+")
    lu_only_ivs = _iv_by_hap(res_no_par, lu_only_reg.region_id)
    assert lu_only_ivs["AltInv#1"].span_status == "structural_conflict"
    assert lu_only_ivs["AltInv#1"].reason == "structural_conflict"
    assert lu_only_ivs["AltInv#1"].path_bp is None

    # 3. Canonical unit has '-' orientation on Ref ((A- B+)^5 -> 'A+,B-' orient='-'):
    #    AltFlip ((B- A+)^5 -> orient='+') MUST be flagged rearranged/structural_conflict,
    #    while AltExp ((A- B+)^6 -> orient='-') remains exact CNV.
    nodes_m = _std_nodes("LABR")
    g_min, c_min = _build_loaded_graph(
        tmp_path,
        "minus_canon",
        nodes_m,
        _steps("L" + "A-B+" * 5 + "R"),
        {
            "AltFlip#1#Chr01": _steps("L" + "B-A+" * 5 + "R"),
            "AltExp#1#Chr01": _steps("L" + "A-B+" * 6 + "R"),
        },
    )
    res_min = analyze_repeat_intervals_from_graph(g_min, c_min)
    min_ivs = _iv_by_hap(res_min)
    min_ucs = _uc_by_hap(res_min)
    assert min_ucs[("Ref#1", "A+,B-", "-")].exact_unit_copies == 5
    assert min_ucs[("AltFlip#1", "A+,B-", "+")].exact_unit_copies == 5
    assert min_ivs["AltFlip#1"].span_status == "measurable"
    assert min_ivs["AltFlip#1"].structure_status == "rearranged"
    assert min_ivs["AltFlip#1"].exact_cn_status == "unknown"
    assert min_ivs["AltFlip#1"].reason == "structural_conflict"
    assert min_ucs[("AltExp#1", "A+,B-", "-")].exact_unit_copies == 6
    assert min_ivs["AltExp#1"].exact_cn_status == "exact"
    assert min_ivs["AltExp#1"].structure_status == "pure_tandem"


def _scale_dna(idx: int, length: int = 32) -> str:
    bases = "ACGT"
    chars = [bases[(idx >> (2 * shift)) & 3] for shift in range(8)]
    while len(chars) < length:
        chars.append(bases[(idx + len(chars) * 3) & 3])
    return "".join(chars)


def test_chromosome_scale_lazy_compact_scaling(tmp_path: Path) -> None:
    """Exercise lazy/compact scaling paths with >=12k integer nodes and 11 haplotypes."""
    b = SyntheticInputBuilder(tmp_path / "scale", chrom="Chr01", backbone_prefix="Ref#1#")
    next_id = 1

    def _new_node(length: int = 32) -> str:
        nonlocal next_id
        nid = str(next_id)
        b.add_node(nid, _scale_dna(next_id, length))
        next_id += 1
        return nid

    def _tok(nid: str) -> str:
        return f"{nid}+"

    ref_prefix_1 = [_new_node() for _ in range(400)]
    cnv_l = _new_node()
    cnv_a = _new_node(40)
    cnv_r = _new_node()

    ref_mid_1 = [_new_node() for _ in range(400)]
    par_l = _new_node()
    core_l = _new_node()
    dev_ref = _new_node(80)
    dev_alt = _new_node(80)
    core_r = _new_node()
    alt_ko_r = _new_node(80)
    par_r = _new_node()

    ref_snp_seg: list[str] = []
    alt1_snp_seg: list[str] = []
    for _ in range(60):
        anc_seg = [_new_node() for _ in range(130)]
        snp_r = _new_node(1)
        snp_a = _new_node(1)
        b.nodes[snp_r] = "A"
        b.nodes[snp_a] = "T"
        ref_snp_seg.extend(anc_seg)
        ref_snp_seg.append(snp_r)
        alt1_snp_seg.extend(anc_seg)
        alt1_snp_seg.append(snp_a)

    rearr_l = _new_node()
    rearr_mid = [_new_node() for _ in range(500)]
    rearr_r = _new_node()
    ref_tail = [_new_node() for _ in range(3000)]
    assert len(b.nodes) >= 12_000

    cnv_ref_blk = [cnv_l] + [cnv_a] * 10 + [cnv_r]
    cnv_alt_blk = [cnv_l] + [cnv_a] * 12 + [cnv_r]
    brk_ref_blk = [par_l, core_l, dev_ref, core_r, par_r]
    brk_ok_blk = [par_l, core_l, dev_alt, core_r, par_r]
    brk_ko_blk = [par_l, core_l, dev_alt, alt_ko_r, par_r]
    rearr_ref_blk = [rearr_l] + rearr_mid + [rearr_r]
    rearr_alt_blk = [rearr_l] + rearr_mid[250:] + rearr_mid[:250] + [rearr_r]

    ref_nids = ref_prefix_1 + cnv_ref_blk + ref_mid_1 + brk_ref_blk + ref_snp_seg + rearr_ref_blk + ref_tail
    b.set_ref_path("Ref#1#Chr01", [_tok(x) for x in ref_nids])

    alt_specs = {
        "AltCNV#1#Chr01": ref_prefix_1 + cnv_alt_blk + ref_mid_1 + brk_ok_blk + alt1_snp_seg + rearr_ref_blk + ref_tail,
        "AltBroken#1#Chr01": ref_prefix_1 + cnv_ref_blk + ref_mid_1 + brk_ko_blk + ref_snp_seg + rearr_ref_blk + ref_tail,
        "AltRearr#1#Chr01": ref_prefix_1 + cnv_ref_blk + ref_mid_1 + brk_ok_blk + ref_snp_seg + rearr_alt_blk + ref_tail,
    }
    for k in range(1, 8):
        alt_specs[f"AltOK{k}#1#Chr01"] = (
            ref_prefix_1 + cnv_ref_blk + ref_mid_1 + brk_ok_blk + ref_snp_seg + rearr_ref_blk + ref_tail
        )
    for name, nids in alt_specs.items():
        b.add_path(name, [_tok(x) for x in nids])

    paths = b.write("scale")
    cfg = BuildConfig(
        gfa=str(paths.gfa_path),
        ref_fa=str(paths.ref_fa_path),
        backbone_prefix="Ref#1#Chr01",
        out_prefix=str(paths.out_prefix),
    )
    graph = load_and_validate_inputs(cfg)
    assert isinstance(graph.ref_fragment.steps, LazyStepTuple)

    rearr_r_lo = len(ref_prefix_1) + len(cnv_ref_blk) + len(ref_mid_1) + len(brk_ref_blk) + len(ref_snp_seg) + 1
    rearr_r_hi = rearr_r_lo + len(rearr_mid)
    res = analyze_repeat_intervals_from_graph(
        graph,
        cfg,
        extra_intervals=[CandidateIntervalSeed(r_lo=rearr_r_lo, r_hi=rearr_r_hi, cand_id="SEED_REARR_500")],
    )
    assert len(res.regions) < 15  # 60 scattered 1bp non-repeat SNPs must not emit spurious regions

    cnv_reg = next(
        r for r in res.regions
        if r.left_anchor.endswith(f":{cnv_l}+") and r.right_anchor.endswith(f":{cnv_r}+")
    )
    cnv_ivs = _iv_by_hap(res, cnv_reg.region_id)
    cnv_ucs = _uc_by_hap(res, cnv_reg.region_id)
    assert cnv_ivs["AltCNV#1"].exact_cn_status == "exact"
    assert cnv_ivs["AltCNV#1"].structure_status == "pure_tandem"
    assert cnv_ucs[("Ref#1", f"{cnv_a}+", "+")].exact_unit_copies == 10
    assert cnv_ucs[("AltCNV#1", f"{cnv_a}+", "+")].exact_unit_copies == 12

    brk_core = next(
        r for r in _core_regions(res)
        if r.left_anchor.endswith(f":{core_l}+") and r.right_anchor.endswith(f":{core_r}+")
    )
    assert brk_core.parent_region_id != "."
    assert _iv_by_hap(res, brk_core.region_id)["AltBroken#1"].span_status == "anchor_missing"
    assert _iv_by_hap(res, brk_core.parent_region_id)["AltBroken#1"].span_status == "measurable"

    rearr_reg = next(
        r for r in res.regions
        if r.left_anchor.endswith(f":{rearr_l}+") and r.right_anchor.endswith(f":{rearr_r}+")
    )
    rearr_ivs = _iv_by_hap(res, rearr_reg.region_id)
    assert rearr_ivs["AltRearr#1"].span_status == "measurable"
    assert rearr_ivs["AltRearr#1"].delta_bp == 0
    assert rearr_ivs["AltRearr#1"].structure_status == "rearranged"
    assert rearr_ivs["AltRearr#1"].exact_cn_status == "unknown"
    assert rearr_ivs["AltRearr#1"].reason == "structural_conflict"
