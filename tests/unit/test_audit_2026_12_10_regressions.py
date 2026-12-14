from __future__ import annotations

import itertools
from pathlib import Path
import random
from typing import Any

import numpy as np
import pytest

from panflat.cli import main as cli_main
from panflat.gfa_io import load_and_validate_inputs, revcomp, validate_build_config
from panflat.gff_liftover import liftover_gff3_lines
from panflat.linearizer import _align_shared_step_instances, run_chromosome_pipeline
from panflat.models import (
    BuildConfig,
    CLIArgumentError,
    LazyStepTuple,
    SVEvent,
    Step,
    StepOffsetRow,
)
from panflat.normalizer import (
    _extract_full_period,
    canonical_rotation,
    detect_canonical_cnv,
)
from panflat.repeat_guard import (
    check_similarity_merge,
    covered_ref_intervals_from_branch,
    subtract_intervals,
)
from panflat.verify_qc import verify_build_outputs
from tests.e2e.helpers import SyntheticInputBuilder, make_complex_seq, run_build


def _assert_verified(inputs: Any, out: Any) -> None:
    rep = verify_build_outputs(
        out.prefix,
        inputs.gfa_path,
        inputs.ref_fa_path,
        ref_gff_path=inputs.gff_path,
        centromere_bed_path=inputs.bed_path,
        backbone_prefix=inputs.backbone_prefix,
        raise_on_error=False,
    )
    assert rep.passed, f"Verification failed: {rep.errors}"


def _make_sv_event(
    *,
    event_id: str,
    event_type: str,
    ref_start: int,
    ref_end: int,
    pan_start: int = 0,
    pan_end: int = 0,
) -> SVEvent:
    return SVEvent(
        chrom="Chr01",
        pan_start=pan_start,
        pan_end=pan_end,
        event_id=event_id,
        event_type=event_type,  # type: ignore[arg-type]
        ref_start=ref_start,
        ref_end=ref_end,
        anchors="0..1",
        alleles_str=f"1:len={max(1, pan_end - pan_start)},src=Alt#1,n=1",
        n_carrier=1,
        n_called=2,
        region_id="Chr01_REG_1",
        genotypes={"Ref#1": "0", "Alt#1": "1"},
        pieces=(),
    )


# ---------------------------------------------------------------------------
# Item 1: Homologous sequence DEL false positive vs real / partial DELs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_ints", [False, True])
@pytest.mark.parametrize("dedup_mode", ["off", "ref", "pan"])
def test_item1_homologous_distinct_node_suppresses_false_del(
    tmp_path: Path, use_ints: bool, dedup_mode: str
) -> None:
    b = SyntheticInputBuilder(tmp_path)
    a, mid_ref, c, mid_alt = ("1", "2", "3", "4") if use_ints else ("A", "B", "C", "X")
    seq_mid = make_complex_seq(200, seed=101)
    b.add_node(a, make_complex_seq(120, seed=102))
    b.add_node(mid_ref, seq_mid)
    b.add_node(c, make_complex_seq(120, seed=103))
    b.add_node(mid_alt, seq_mid)
    b.set_ref_path("Ref#1#Chr01", [f"{a}+", f"{mid_ref}+", f"{c}+"])
    b.add_path("AltHom#1#Chr01", [f"{a}+", f"{mid_alt}+", f"{c}+"])
    inputs = b.write()

    _, out = run_build(inputs, extra_args=["--dedup-mode", dedup_mode])
    assert out.sv_rows == []
    _assert_verified(inputs, out)


def test_item1_preserves_real_del_carrier_alongside_homolog_and_partial_del(
    tmp_path: Path,
) -> None:
    # Co-existing real DEL carrier (h1: A C) alongside homologous replacement (h2: A X C)
    b = SyntheticInputBuilder(tmp_path / "coexist")
    b.add_node("A", make_complex_seq(120, seed=11))
    b.add_node("B", make_complex_seq(200, seed=12))
    b.add_node("C", make_complex_seq(120, seed=13))
    b.add_node("X", b.nodes["B"])
    b.set_ref_path("Ref#1#Chr01", ["A+", "B+", "C+"])
    b.add_path("AltDel#1#Chr01", ["A+", "C+"])
    b.add_path("AltHom#1#Chr01", ["A+", "X+", "C+"])
    inputs = b.write()

    _, out = run_build(inputs, extra_args=["--dedup-mode", "off"])
    dels = [e for e in out.sv_rows if e["type"] == "DEL"]
    assert len(dels) == 1
    ev = dels[0]
    assert (int(ev["ref_start"]), int(ev["ref_end"])) == (120, 320)
    assert out.genotypes[ev["event_id"]] == {
        "Ref#1": "0",
        "AltDel#1": "1",
        "AltHom#1": "0",
    }
    _assert_verified(inputs, out)


def test_item1_partial_replacement_and_repeat_contraction_del_coverage(
    tmp_path: Path,
) -> None:
    # Partial replacement: 90 bp conserved prefix + 110 bp deleted suffix -> only [0, 90) covered
    flank = make_complex_seq(90, seed=21)
    lost = make_complex_seq(110, seed=22)
    alt_suffix = make_complex_seq(75, seed=23)
    cov_partial = covered_ref_intervals_from_branch(
        branch_seq_up=flank + alt_suffix,
        backbone_seq_up=flank + lost,
        min_sv_len=50,
    )
    assert cov_partial == [(0, 90)]

    # End-to-end: conserved homologous flank + >=50 bp lost suffix calls DEL on lost interval only
    b_p = SyntheticInputBuilder(tmp_path / "partial_del")
    b_p.add_node("A", make_complex_seq(120, seed=25))
    b_p.add_node("B1", flank)
    b_p.add_node("B2", lost)
    b_p.add_node("C", make_complex_seq(120, seed=26))
    b_p.add_node("X1", flank + alt_suffix)
    b_p.set_ref_path("Ref#1#Chr01", ["A+", "B1+", "B2+", "C+"])
    b_p.add_path("Alt#1#Chr01", ["A+", "X1+", "C+"])
    in_p = b_p.write()
    _, out_p = run_build(in_p)
    dels_p = [e for e in out_p.sv_rows if e["type"] == "DEL"]
    assert len(dels_p) == 1
    assert dels_p[0]["ref_start"] == 210  # 120 + 90
    assert dels_p[0]["ref_end"] == 320    # 120 + 90 + 110
    _assert_verified(in_p, out_p)

    # 1-copy vs 2-copy repeat contraction leaves 1 copy uncovered
    unit = make_complex_seq(100, seed=24)
    cov_repeat = covered_ref_intervals_from_branch(
        branch_seq_up=unit,
        backbone_seq_up=unit + unit,
        min_sv_len=50,
    )
    assert len(cov_repeat) == 1
    assert cov_repeat[0][1] - cov_repeat[0][0] == 100


# ---------------------------------------------------------------------------
# Item 3 & Item 2: KMP period extraction & boundary-absorbed tandem CNVs
# ---------------------------------------------------------------------------


def test_item3_extract_full_period_kmp_and_negative_cases() -> None:
    for unit_names in (["A", "A", "B"], ["A", "A", "A", "B"]):
        unit = [Step(n, "+") for n in unit_names]
        nodes = {n: make_complex_seq(40, seed=300 + i) for i, n in enumerate(set(unit_names))}
        ref_2 = unit * 2
        alt_3 = unit * 3
        p2 = _extract_full_period(ref_2)
        p3 = _extract_full_period(alt_3)
        assert p2 is not None and p2[1] == 2 and len(p2[0]) == len(unit_names)
        assert p3 is not None and p3[1] == 3 and p3[0] == p2[0]
        cnv = detect_canonical_cnv(ref_2, alt_3, nodes, min_sv_len=50)
        assert cnv is not None and (cnv.k_ref, cnv.k_alt) == (2, 3)

    # Trailing incomplete remainder -> None
    assert _extract_full_period([Step(n, "+") for n in ["A", "A", "B", "A", "A", "B", "A"]]) is None
    # Internal prefix + repeat -> None
    assert _extract_full_period([Step(n, "+") for n in ["X", "A", "B", "A", "B"]]) is None
    # Partial step present -> None
    assert _extract_full_period(
        [
            Step("A", "+", is_partial=True, slice_start=0, slice_end=10),
            Step("B", "+"),
            Step("A", "+"),
            Step("B", "+"),
        ]
    ) is None


@pytest.mark.parametrize("use_ints", [False, True])
@pytest.mark.parametrize("threads", [1, 2])
def test_item2_boundary_absorbed_single_and_multinode_cnv(
    tmp_path: Path, use_ints: bool, threads: int
) -> None:
    b = SyntheticInputBuilder(tmp_path)
    l_id, u_id, r_id = ("1", "2", "3") if use_ints else ("L", "U", "R")
    b.add_node(l_id, make_complex_seq(120, seed=41))
    b.add_node(u_id, make_complex_seq(80, seed=42))
    b.add_node(r_id, make_complex_seq(120, seed=43))
    b.set_ref_path("Ref#1#Chr01", [f"{l_id}+", f"{u_id}+", f"{r_id}+"])
    b.add_path("AltDup#1#Chr01", [f"{l_id}+", f"{u_id}+", f"{u_id}+", f"{r_id}+"])
    b.add_path("AltDel#1#Chr01", [f"{l_id}+", f"{r_id}+"])
    inputs = b.write()

    _, out = run_build(inputs, extra_args=["--threads", str(threads)])
    cnvs = [e for e in out.sv_rows if e["type"] == "CNV"]
    assert len(cnvs) == 1
    ev = cnvs[0]
    assert (int(ev["ref_start"]), int(ev["ref_end"])) == (120, 200)
    assert f"unit={u_id}+,k_ref=1,k_alt=2" in ev["alleles"]
    assert out.genotypes[ev["event_id"]] == {
        "Ref#1": "1",
        "AltDup#1": "2",
        "AltDel#1": ".",
    }
    _assert_verified(inputs, out)


def test_item2_multinode_unit_threshold_and_negative_controls(tmp_path: Path) -> None:
    # Multi-node unit L U1 U2 R -> L U1 U2 U1 U2 R
    b1 = SyntheticInputBuilder(tmp_path / "multinode")
    b1.add_node("L", make_complex_seq(120, seed=51))
    b1.add_node("U1", make_complex_seq(45, seed=52))
    b1.add_node("U2", make_complex_seq(45, seed=53))
    b1.add_node("R", make_complex_seq(120, seed=54))
    b1.set_ref_path("Ref#1#Chr01", ["L+", "U1+", "U2+", "R+"])
    b1.add_path("Alt#1#Chr01", ["L+", "U1+", "U2+", "U1+", "U2+", "R+"])
    in1 = b1.write()
    _, out1 = run_build(in1)
    cnvs1 = [e for e in out1.sv_rows if e["type"] == "CNV"]
    assert len(cnvs1) == 1
    assert "unit=U1+,U2+,k_ref=1,k_alt=2" in cnvs1[0]["alleles"]
    _assert_verified(in1, out1)

    # Sub-threshold boundary CNV (< min_sv_len=50) -> suppressed
    b2 = SyntheticInputBuilder(tmp_path / "subthresh")
    b2.add_node("L", make_complex_seq(120, seed=55))
    b2.add_node("U", make_complex_seq(40, seed=56))
    b2.add_node("R", make_complex_seq(120, seed=57))
    b2.set_ref_path("Ref#1#Chr01", ["L+", "U+", "R+"])
    b2.add_path("Alt#1#Chr01", ["L+", "U+", "U+", "R+"])
    _, out2 = run_build(b2.write())
    assert [e for e in out2.sv_rows if e["type"] == "CNV"] == []

    # Negative control 1: ectopic L U M U R -> not a tandem CNV
    b3 = SyntheticInputBuilder(tmp_path / "ectopic")
    b3.add_node("L", make_complex_seq(120, seed=58))
    b3.add_node("U", make_complex_seq(80, seed=59))
    b3.add_node("M", make_complex_seq(70, seed=60))
    b3.add_node("R", make_complex_seq(120, seed=61))
    b3.set_ref_path("Ref#1#Chr01", ["L+", "U+", "R+"])
    b3.add_path("Alt#1#Chr01", ["L+", "U+", "M+", "U+", "R+"])
    _, out3 = run_build(b3.write())
    assert [e for e in out3.sv_rows if e["type"] == "CNV"] == []

    # Negative control 2: inverted copy L+ U+ U- R+ -> INV_DISPLACED, no CNV
    b4 = SyntheticInputBuilder(tmp_path / "inv_copy")
    b4.add_node("L", make_complex_seq(120, seed=62))
    b4.add_node("U", make_complex_seq(80, seed=63))
    b4.add_node("R", make_complex_seq(120, seed=64))
    b4.set_ref_path("Ref#1#Chr01", ["L+", "U+", "R+"])
    b4.add_path("Alt#1#Chr01", ["L+", "U+", "U-", "R+"])
    in4 = b4.write()
    _, out4 = run_build(in4)
    assert [e for e in out4.sv_rows if e["type"] == "CNV"] == []
    assert [e["type"] for e in out4.sv_rows] == ["INV_DISPLACED"]
    _assert_verified(in4, out4)


# ---------------------------------------------------------------------------
# Item 4 & Item 9: Short-query-on-long-target parity & --cluster-cov
# ---------------------------------------------------------------------------


def test_item4_short_query_clustering_parity_across_1000bp_boundary(
    tmp_path: Path,
) -> None:
    target = make_complex_seq(1001, seed=7)
    query = target[400:520]

    for length in (999, 1000, 1001):
        assert check_similarity_merge(query, target[:length], min_sv_len=50)

        b = SyntheticInputBuilder(tmp_path / f"len_{length}")
        b.add_node("A", make_complex_seq(180, seed=71))
        b.add_node("B", make_complex_seq(180, seed=72))
        b.add_node("long", target[:length])
        b.add_node("short", query)
        b.set_ref_path("Ref#1#Chr01", ["A+", "B+"])
        b.add_path("Long#1#Chr01", ["A+", "long+", "B+"])
        b.add_path("Short#1#Chr01", ["A+", "short+", "B+"])
        in_l = b.write()
        _, out = run_build(in_l, ["--dedup-mode", "off"])
        assert len(out.sv_rows) == 1
        assert out.sv_rows[0]["n_carrier"] == 2
        assert len(out.pan_seq) == 360 + length
        _assert_verified(in_l, out)

    # Negative controls above 1000 bp: 2 forward copies or forward + RC copy -> False
    rng = random.Random(77)
    fl = lambda n: "".join(rng.choice("ACGT") for _ in range(n))
    rc_q = query.translate(str.maketrans("ACGT", "TGCA"))[::-1]
    assert not check_similarity_merge(query, fl(380) + query + fl(200) + query + fl(181))
    assert not check_similarity_merge(query, fl(380) + query + fl(200) + rc_q + fl(181))


def test_item9_cluster_cov_default_threshold_and_validation(tmp_path: Path) -> None:
    target = make_complex_seq(1001, seed=7)
    # 100 bp exact match + 20 bp non-matching prefix => coverage = 100 / 120 = 0.833333...
    query_ov = ("A" * 20) + target[420:520]
    assert check_similarity_merge(query_ov, target[:1000], min_sv_len=50, cluster_cov=None)
    assert check_similarity_merge(query_ov, target, min_sv_len=50, cluster_cov=None)
    assert check_similarity_merge(query_ov, target, min_sv_len=50, cluster_cov=0.833)
    assert not check_similarity_merge(query_ov, target, min_sv_len=50, cluster_cov=0.834)

    # CLI default None merges; --cluster-cov 0.90 separates into 2 alleles
    for label, extra in [("default", ["--dedup-mode", "off"]), ("cov90", ["--cluster-cov", "0.90", "--dedup-mode", "off"])]:
        b = SyntheticInputBuilder(tmp_path / f"cli_{label}")
        b.add_node("A", make_complex_seq(180, seed=81))
        b.add_node("B", make_complex_seq(180, seed=82))
        b.add_node("long", target)
        b.add_node("short", query_ov)
        b.set_ref_path("Ref#1#Chr01", ["A+", "B+"])
        b.add_path("Long#1#Chr01", ["A+", "long+", "B+"])
        b.add_path("Short#1#Chr01", ["A+", "short+", "B+"])
        inputs = b.write()
        _, out = run_build(inputs, extra_args=extra)
        if label == "default":
            assert out.sv_rows[0]["n_carrier"] == 2
            assert ";" not in out.sv_rows[0]["alleles"]
        else:
            assert out.sv_rows[0]["n_carrier"] == 2
            assert ";" in out.sv_rows[0]["alleles"]
        _assert_verified(inputs, out)

    # Validation bounds check in both Python API and CLI
    cfg_bad = BuildConfig(
        gfa="a.gfa",
        ref_fa="r.fa",
        backbone_prefix="Ref#1",
        out_prefix=str(tmp_path / "bad"),
        cluster_cov=0.0,
    )
    with pytest.raises(CLIArgumentError):
        validate_build_config(cfg_bad)
    rc_bad = cli_main(
        [
            "build",
            "--gfa",
            "a.gfa",
            "--ref-fa",
            "r.fa",
            "--backbone-prefix",
            "Ref#1",
            "--out-prefix",
            str(tmp_path / "bad_cli"),
            "--cluster-cov",
            "1.2",
        ]
    )
    assert rc_bad != 0


# ---------------------------------------------------------------------------
# Item 5: Conflicting haplotype '.' resolves n=0 in sv.tsv and passes verify
# ---------------------------------------------------------------------------


def test_item5_conflicting_haplotype_counts_across_types_and_verify(
    tmp_path: Path,
) -> None:
    # 1. DEL conflict + tampered sv.tsv check
    b_del = SyntheticInputBuilder(tmp_path / "del")
    b_del.add_node("A", make_complex_seq(100, seed=91))
    b_del.add_node("B", make_complex_seq(70, seed=92))
    b_del.add_node("C", make_complex_seq(100, seed=93))
    b_del.set_ref_path("Ref#1#Chr01", ["A+", "B+", "C+"])
    b_del.add_walk("Alt", "1", "ctg1", 0, None, ["A+", "C+"])
    b_del.add_walk("Alt", "1", "ctg2", 0, None, ["A+", "B+", "C+"])
    in_del = b_del.write()
    _, out_del = run_build(in_del)
    ev_del = out_del.sv_rows[0]
    assert ev_del["type"] == "DEL"
    assert ev_del["n_carrier"] == 0
    assert ",n=0" in ev_del["alleles"]
    assert out_del.genotypes[ev_del["event_id"]] == {"Ref#1": "0", "Alt#1": "."}
    _assert_verified(in_del, out_del)

    # Tamper n=0 -> n=1 while genotypes remain '.': verify_build_outputs must reject
    tampered_sv = out_del.sv_path.read_text().replace(",n=0", ",n=1")
    out_del.sv_path.write_text(tampered_sv)
    rep_bad = verify_build_outputs(
        out_del.prefix,
        in_del.gfa_path,
        in_del.ref_fa_path,
        backbone_prefix=in_del.backbone_prefix,
        raise_on_error=False,
    )
    assert not rep_bad.passed
    assert not rep_bad.invariant_2_passed

    # 2. INV conflict
    b_inv = SyntheticInputBuilder(tmp_path / "inv")
    b_inv.add_node("A", make_complex_seq(100, seed=94))
    b_inv.add_node("U", make_complex_seq(80, seed=95))
    b_inv.add_node("C", make_complex_seq(100, seed=96))
    b_inv.set_ref_path("Ref#1#Chr01", ["A+", "U+", "C+"])
    b_inv.add_walk("Alt", "1", "ctg1", 0, None, ["A+", "U-", "C+"])
    b_inv.add_walk("Alt", "1", "ctg2", 0, None, ["A+", "U+", "C+"])
    in_inv = b_inv.write()
    _, out_inv = run_build(in_inv)
    ev_inv = out_inv.sv_rows[0]
    assert ev_inv["type"] == "INV"
    assert ev_inv["n_carrier"] == 0
    assert ",n=0" in ev_inv["alleles"]
    _assert_verified(in_inv, out_inv)

    # 3. CNV conflict (both full CNV and boundary-absorbed CNV)
    b_cnv = SyntheticInputBuilder(tmp_path / "cnv")
    b_cnv.add_node("L", make_complex_seq(100, seed=97))
    b_cnv.add_node("U", make_complex_seq(80, seed=98))
    b_cnv.add_node("R", make_complex_seq(100, seed=99))
    b_cnv.set_ref_path("Ref#1#Chr01", ["L+", "U+", "R+"])
    b_cnv.add_walk("Alt", "1", "ctg1", 0, None, ["L+", "U+", "U+", "R+"])
    b_cnv.add_walk("Alt", "1", "ctg2", 0, None, ["L+", "U+", "R+"])
    in_cnv = b_cnv.write()
    _, out_cnv = run_build(in_cnv)
    ev_cnv = out_cnv.sv_rows[0]
    assert ev_cnv["type"] == "CNV"
    assert ev_cnv["n_carrier"] == 0
    assert ",n=0," in ev_cnv["alleles"]
    _assert_verified(in_cnv, out_cnv)

    # 4. LARGE_JUMP + DUP_TRA conflicts
    b_lj = SyntheticInputBuilder(tmp_path / "lj_dt")
    for i, nm in enumerate(("A", "B", "C", "D", "E", "X")):
        b_lj.add_node(nm, make_complex_seq(80, seed=110 + i))
    b_lj.set_ref_path("Ref#1#Chr01", ["A+", "B+", "C+", "D+", "E+"])
    # Jump from A to D skips B+C (160 bp > max_jump=50) -> LARGE_JUMP
    b_lj.add_walk("Alt", "1", "ctg1", 0, None, ["A+", "X+", "D+", "E+"])
    # Ref walk overrides ctg1 so Alt#1 resolves to '.'
    b_lj.add_walk("Alt", "1", "ctg2", 0, None, ["A+", "B+", "C+", "D+", "E+"])
    in_lj = b_lj.write()
    _, out_lj = run_build(in_lj, extra_args=["--max-jump", "50"])
    lj_rows = [e for e in out_lj.sv_rows if e["type"] == "LARGE_JUMP"]
    assert len(lj_rows) == 1
    assert lj_rows[0]["n_carrier"] == 0
    assert ",n=0" in lj_rows[0]["alleles"]
    _assert_verified(in_lj, out_lj)

    b_dt = SyntheticInputBuilder(tmp_path / "dt")
    for nm, length, seed in (
        ("A", 100, 120),
        ("B", 80, 121),
        ("C", 100, 122),
        ("D", 200, 123),
        ("E", 80, 124),
    ):
        b_dt.add_node(nm, make_complex_seq(length, seed=seed))
    b_dt.set_ref_path("Ref#1#Chr01", ["A+", "B+", "C+", "D+", "E+"])
    # Anchor transition A->C crosses 80 bp <= max_jump=150, while ectopic E+ in A..C is 380 bp away -> DUP_TRA
    b_dt.add_walk("Alt", "1", "ctg1", 0, None, ["A+", "E+", "C+", "D+", "E+"])
    b_dt.add_walk("Alt", "1", "ctg2", 0, None, ["A+", "B+", "C+", "D+", "E+"])
    in_dt = b_dt.write()
    _, out_dt = run_build(in_dt, extra_args=["--max-jump", "150"])
    dt_rows = [e for e in out_dt.sv_rows if e["type"] == "DUP_TRA"]
    assert len(dt_rows) == 1
    assert dt_rows[0]["n_carrier"] == 0
    assert ",n=0" in dt_rows[0]["alleles"]
    _assert_verified(in_dt, out_dt)


# ---------------------------------------------------------------------------
# Item 6: Centromere virtual-anchor ref coords respect W-line walk offsets
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bed_s", "bed_e", "w_start", "exp_rs", "exp_re", "exp_ss", "exp_se"),
    [
        (0, 80, 1000, 0, 100, 1000, 1100),
        (200, 280, 2000, 180, 280, 2180, 2280),
    ],
)
def test_item6_centromere_virtual_anchor_w_offset_and_verify(
    tmp_path: Path,
    bed_s: int,
    bed_e: int,
    w_start: int,
    exp_rs: int,
    exp_re: int,
    exp_ss: int,
    exp_se: int,
) -> None:
    b = SyntheticInputBuilder(tmp_path)
    b.add_node("A", make_complex_seq(100, seed=131))
    b.add_node("B", make_complex_seq(80, seed=132))
    b.add_node("C", make_complex_seq(100, seed=133))
    b.set_ref_path("Ref#1#Chr01", ["A+", "B+", "C+"], as_w_line=True, w_start=w_start)
    b.add_path("Alt#1#Chr01", ["A+", "B+", "C+"])
    b.add_bed_region(bed_s, bed_e, "cen1")
    inputs = b.write()

    _, out = run_build(inputs, extra_args=["--centromere-mode", "bypass"])
    ref_row = next(r for r in out.centromere_rows if r["hap"] == "Ref#1")
    assert (int(ref_row["ref_start"]), int(ref_row["ref_end"])) == (exp_rs, exp_re)
    assert (int(ref_row["src_start"]), int(ref_row["src_end"])) == (exp_ss, exp_se)
    _assert_verified(inputs, out)

    # Tampering src_start/src_end outside W-walk bounds must fail verify_build_outputs
    bad_text = out.centromere_path.read_text().replace(
        f"\t{exp_ss}\t{exp_se}\t", "\t0\t100\t"
    )
    out.centromere_path.write_text(bad_text)
    rep_bad = verify_build_outputs(
        out.prefix,
        inputs.gfa_path,
        inputs.ref_fa_path,
        centromere_bed_path=inputs.bed_path,
        backbone_prefix=inputs.backbone_prefix,
        raise_on_error=False,
    )
    assert not rep_bad.passed
    assert not rep_bad.centromere_passed


# ---------------------------------------------------------------------------
# Item 7: GFF3 intronic_insertion restricted to genuine internal exon/CDS/UTR gaps
# ---------------------------------------------------------------------------


def test_item7_gff_intronic_insertion_precision() -> None:
    # Step offsets covering 0..300 on Chr01 with insertion slot at ref=100 (and 50)
    offsets = [
        StepOffsetRow("Chr01", 0, "n1", 0, 100, 0, 100, 0),
        StepOffsetRow("Chr01", 1, "n2", 100, 300, 180, 380, 80),
    ]
    ins_events = [
        _make_sv_event(
            event_id="Chr01_INS_1",
            event_type="INS",
            ref_start=100,
            ref_end=100,
            pan_start=100,
            pan_end=180,
        )
    ]

    gff_lines = [
        # 1. Standalone promoter without exons spanning ref=100 -> NO intronic_insertion
        "Chr01\toracle\tpromoter\t81\t120\t.\t+\t.\tID=prom_only",
        # 2. Multi-exon mRNA where ref=100 is strictly inside intron [50, 150) -> YES intronic_insertion
        "Chr01\toracle\tgene\t11\t200\t.\t+\t.\tID=g_multi",
        "Chr01\toracle\tmRNA\t11\t200\t.\t+\t.\tID=t_multi;Parent=g_multi",
        "Chr01\toracle\texon\t11\t50\t.\t+\t.\tID=e1;Parent=t_multi",
        "Chr01\toracle\texon\t151\t200\t.\t+\t.\tID=e2;Parent=t_multi",
        # 3. Single-exon mRNA where ref=100 falls in mRNA span [50, 200) outside exon [150, 200) -> NO intronic_insertion
        "Chr01\toracle\tmRNA\t51\t200\t.\t+\t.\tID=t_single",
        "Chr01\toracle\texon\t151\t200\t.\t+\t.\tID=e_single;Parent=t_single",
        # 4. Parent gene with sibling child containers separated by ref=100 -> NO intronic_insertion
        "Chr01\toracle\tgene\t21\t250\t.\t+\t.\tID=g_sibs",
        "Chr01\toracle\tpromoter\t21\t50\t.\t+\t.\tID=p_sib;Parent=g_sibs",
        "Chr01\toracle\tmRNA\t141\t250\t.\t+\t.\tID=t_sib;Parent=g_sibs",
        "Chr01\toracle\texon\t141\t250\t.\t+\t.\tID=e_sib;Parent=t_sib",
    ]
    out_lines = liftover_gff3_lines(
        gff_lines, ref_chrom="Chr01", step_offsets=offsets, insertion_events=ins_events
    )
    by_id = {}
    for ln in out_lines:
        if ln.startswith("#"):
            continue
        attrs = ln.split("\t")[8]
        fid = attrs.split("ID=")[1].split(";")[0]
        by_id[fid] = attrs

    assert "sv_status=" not in by_id["prom_only"]
    assert "sv_status=intronic_insertion" in by_id["t_multi"]
    assert "sv_status=intronic_insertion" in by_id["g_multi"]
    assert "sv_status=intronic_insertion" not in by_id["t_single"]
    assert "sv_status=intronic_insertion" not in by_id["g_sibs"]


# ---------------------------------------------------------------------------
# Item 8: In-memory GFAGraph reuse without mutation (serial & parallel)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("flip_alt", [False, True])
def test_item8_inmemory_gfagraph_reusable_without_mutation(
    tmp_path: Path, threads: int, flip_alt: bool
) -> None:
    b = SyntheticInputBuilder(tmp_path)
    for i, nm in enumerate(("1", "2", "3", "4")):
        b.add_node(nm, make_complex_seq(90, seed=140 + i))
    b.set_ref_path("Ref#1#Chr01", ["1+", "2+", "4+"])
    if flip_alt:
        b.add_path("Alt#1#Chr01", ["4-", "3-", "2-", "1-"])
    else:
        b.add_path("Alt#1#Chr01", ["1+", "3+", "4+"])
    inputs = b.write()

    cfg = BuildConfig(
        gfa=str(inputs.gfa_path),
        ref_fa=str(inputs.ref_fa_path),
        backbone_prefix=inputs.backbone_prefix,
        out_prefix=str(tmp_path / "reuse_out"),
        threads=threads,
    )
    graph = load_and_validate_inputs(cfg)
    orig_n_alt = len(graph.alt_fragments)
    orig_n_links = len(graph.links)
    orig_step_lens = [len(f.steps) for f in graph.alt_fragments]
    orig_first_steps = [tuple(f.steps) for f in graph.alt_fragments]

    res1 = run_chromosome_pipeline(graph, cfg)
    res2 = run_chromosome_pipeline(graph, cfg)

    assert len(graph.alt_fragments) == orig_n_alt
    assert len(graph.links) == orig_n_links
    assert [len(f.steps) for f in graph.alt_fragments] == orig_step_lens
    assert [tuple(f.steps) for f in graph.alt_fragments] == orig_first_steps
    assert res1.pan_seq == res2.pan_seq
    assert res1.sv_events == res2.sv_events


# ---------------------------------------------------------------------------
# Follow-up 5 edge-case regressions (2 P1 + 3 P2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_ints", [False, True])
def test_followup_p1_shared_node_del_not_canceled(
    tmp_path: Path, use_ints: bool
) -> None:
    l_id, a_id, b_id, r_id, x_id = (
        ("1", "2", "3", "4", "5") if use_ints else ("L", "A", "B", "R", "X")
    )
    seq_ab = make_complex_seq(80, seed=501)

    # 1. Ref L A B B R vs Alt L B B R -> A (80 bp) genuinely deleted, must NOT be canceled by shared B B
    b1 = SyntheticInputBuilder(tmp_path / "prefix_a")
    b1.add_node(l_id, make_complex_seq(120, seed=502))
    b1.add_node(a_id, seq_ab)
    b1.add_node(b_id, seq_ab)
    b1.add_node(r_id, make_complex_seq(120, seed=503))
    b1.set_ref_path("Ref#1#Chr01", [f"{l_id}+", f"{a_id}+", f"{b_id}+", f"{b_id}+", f"{r_id}+"])
    b1.add_path("Alt#1#Chr01", [f"{l_id}+", f"{b_id}+", f"{b_id}+", f"{r_id}+"])
    in1 = b1.write()
    _, out1 = run_build(in1)
    dels1 = [e for e in out1.sv_rows if e["type"] == "DEL"]
    assert len(dels1) == 1
    assert (dels1[0]["ref_start"], dels1[0]["ref_end"]) == (120, 200)
    assert out1.genotypes[dels1[0]["event_id"]] == {"Ref#1": "0", "Alt#1": "1"}
    _assert_verified(in1, out1)

    # 2. Symmetric case: Ref L B B A R vs Alt L B B R -> emits 80 bp DEL on A at [280, 360)
    b2 = SyntheticInputBuilder(tmp_path / "suffix_a")
    b2.add_node(l_id, make_complex_seq(120, seed=502))
    b2.add_node(b_id, seq_ab)
    b2.add_node(a_id, seq_ab)
    b2.add_node(r_id, make_complex_seq(120, seed=503))
    b2.set_ref_path("Ref#1#Chr01", [f"{l_id}+", f"{b_id}+", f"{b_id}+", f"{a_id}+", f"{r_id}+"])
    b2.add_path("Alt#1#Chr01", [f"{l_id}+", f"{b_id}+", f"{b_id}+", f"{r_id}+"])
    in2 = b2.write()
    _, out2 = run_build(in2)
    dels2 = [e for e in out2.sv_rows if e["type"] == "DEL"]
    assert len(dels2) == 1
    assert (dels2[0]["ref_start"], dels2[0]["ref_end"]) == (280, 360)
    _assert_verified(in2, out2)

    # 3a. Genuine unclaimed surplus copy (non-CNV): Ref L A B B R vs Alt L X B B R (seq(X)==seq(A)==seq(B))
    # -> B, B matches 1-to-1, X remains unreserved and covers A -> 0 DEL
    x_id = "9" if use_ints else "X"
    b3a = SyntheticInputBuilder(tmp_path / "surplus_non_cnv")
    b3a.add_node(l_id, make_complex_seq(120, seed=502))
    b3a.add_node(a_id, seq_ab)
    b3a.add_node(b_id, seq_ab)
    b3a.add_node(x_id, seq_ab)
    b3a.add_node(r_id, make_complex_seq(120, seed=503))
    b3a.set_ref_path("Ref#1#Chr01", [f"{l_id}+", f"{a_id}+", f"{b_id}+", f"{b_id}+", f"{r_id}+"])
    b3a.add_path("Alt#1#Chr01", [f"{l_id}+", f"{x_id}+", f"{b_id}+", f"{b_id}+", f"{r_id}+"])
    in3a = b3a.write()
    _, out3a = run_build(in3a)
    assert [e for e in out3a.sv_rows if e["type"] == "DEL"] == []
    _assert_verified(in3a, out3a)

    # 3b. CNV-claimed expansion copy: Ref L A B B R vs Alt L B B B R -> partial CNV (B: 2->3)
    # consumes all 3 B copies in Alt so the 3rd B is not double-counted to cancel DEL A.
    b3 = SyntheticInputBuilder(tmp_path / "surplus_b")
    b3.add_node(l_id, make_complex_seq(120, seed=502))
    b3.add_node(a_id, seq_ab)
    b3.add_node(b_id, seq_ab)
    b3.add_node(r_id, make_complex_seq(120, seed=503))
    b3.set_ref_path("Ref#1#Chr01", [f"{l_id}+", f"{a_id}+", f"{b_id}+", f"{b_id}+", f"{r_id}+"])
    b3.add_path("Alt#1#Chr01", [f"{l_id}+", f"{b_id}+", f"{b_id}+", f"{b_id}+", f"{r_id}+"])
    in3 = b3.write()
    _, out3 = run_build(in3)
    assert sorted(e["type"] for e in out3.sv_rows) == ["CNV", "DEL"]
    _assert_verified(in3, out3)

    # Direct base-conservation checks on covered_ref_intervals_from_branch
    assert (
        covered_ref_intervals_from_branch(
            branch_seq_up=seq_ab + seq_ab,
            backbone_seq_up=seq_ab + seq_ab + seq_ab,
            min_sv_len=50,
            r_used_init=[(80, 240)],
            q_used_init=[(0, 160)],
        )
        == []
    )
    assert (
        covered_ref_intervals_from_branch(
            branch_seq_up=seq_ab + seq_ab + seq_ab,
            backbone_seq_up=seq_ab + seq_ab + seq_ab,
            min_sv_len=50,
            r_used_init=[(80, 240)],
            q_used_init=[(80, 240)],
        )
        == [(0, 80)]
    )

    # Many-fragment (>64 pairs) base-conservation branch check
    rng_m = random.Random(509)
    sep_m = "".join(rng_m.choice("ACGT") for _ in range(25))
    blk_m = make_complex_seq(80, seed=510)
    full_m = "".join(blk_m + sep_m for _ in range(9))
    sep_ivs_m = [(i * 105 + 80, i * 105 + 105) for i in range(9)]
    # All free blocks are covered 1-to-1 when branch and backbone match; adding a distinct final block leaves it uncovered
    extra_lost = make_complex_seq(80, seed=511)
    assert covered_ref_intervals_from_branch(
        branch_seq_up=full_m,
        backbone_seq_up=full_m + extra_lost,
        min_sv_len=50,
        r_used_init=sep_ivs_m,
        q_used_init=sep_ivs_m,
    ) == [(i * 105, i * 105 + 80) for i in range(9)]

    # 4. Equal-sequence non-shared node: Ref L A B R vs Alt L X B R -> 0 DEL
    b4 = SyntheticInputBuilder(tmp_path / "equal_xb")
    b4.add_node(l_id, make_complex_seq(120, seed=502))
    b4.add_node(a_id, seq_ab)
    b4.add_node(b_id, seq_ab)
    b4.add_node(x_id, seq_ab)
    b4.add_node(r_id, make_complex_seq(120, seed=503))
    b4.set_ref_path("Ref#1#Chr01", [f"{l_id}+", f"{a_id}+", f"{b_id}+", f"{r_id}+"])
    b4.add_path("Alt#1#Chr01", [f"{l_id}+", f"{x_id}+", f"{b_id}+", f"{r_id}+"])
    in4 = b4.write()
    _, out4 = run_build(in4)
    assert [e for e in out4.sv_rows if e["type"] == "DEL"] == []
    _assert_verified(in4, out4)


def test_followup_p1_composite_unit_1to2_cnv(tmp_path: Path) -> None:
    for label, ref_u, alt_u, exp_kref, exp_kalt in [
        ("aab_1to2", ["A+", "A+", "B+"], ["A+", "A+", "B+"] * 2, 1, 2),
        ("aba_1to2", ["A+", "B+", "A+"], ["A+", "B+", "A+"] * 2, 1, 2),
        ("baa_1to2", ["B+", "A+", "A+"], ["B+", "A+", "A+"] * 2, 1, 2),
        ("aab_2to1", ["A+", "A+", "B+"] * 2, ["A+", "A+", "B+"], 2, 1),
    ]:
        b = SyntheticInputBuilder(tmp_path / label)
        b.add_node("L", make_complex_seq(120, seed=521))
        b.add_node("A", make_complex_seq(80, seed=522))
        b.add_node("B", make_complex_seq(80, seed=523))
        b.add_node("R", make_complex_seq(120, seed=524))
        b.set_ref_path("Ref#1#Chr01", ["L+"] + ref_u + ["R+"])
        b.add_path("Alt#1#Chr01", ["L+"] + alt_u + ["R+"])
        in_c = b.write()
        _, out_c = run_build(in_c)
        cnvs = [e for e in out_c.sv_rows if e["type"] == "CNV"]
        assert len(cnvs) == 1, f"{label}: {out_c.sv_rows}"
        assert f"unit=A+,A+,B+,k_ref={exp_kref},k_alt={exp_kalt}" in cnvs[0]["alleles"]
        assert out_c.genotypes[cnvs[0]["event_id"]] == {
            "Ref#1": str(exp_kref),
            "Alt#1": str(exp_kalt),
        }
        _assert_verified(in_c, out_c)

    # Negative controls: mismatched composite units / incomplete remainder / mixed tail -> None
    b_neg = SyntheticInputBuilder(tmp_path / "aab_vs_aaab")
    b_neg.add_node("L", make_complex_seq(120, seed=521))
    b_neg.add_node("A", make_complex_seq(80, seed=522))
    b_neg.add_node("B", make_complex_seq(80, seed=523))
    b_neg.add_node("R", make_complex_seq(120, seed=524))
    b_neg.set_ref_path("Ref#1#Chr01", ["L+", "A+", "A+", "B+", "R+"])
    b_neg.add_path("Alt#1#Chr01", ["L+", "A+", "A+", "A+", "B+", "R+"])
    in_neg = b_neg.write()
    _, out_neg = run_build(in_neg)
    assert not any(
        "unit=A+,A+,B+" in e["alleles"]
        for e in out_neg.sv_rows
        if e["type"] == "CNV"
    )
    _assert_verified(in_neg, out_neg)

    nodes_u = {"A": "A" * 40, "B": "C" * 40, "T": "G" * 40, "N": "T" * 40}
    aab2 = [Step(n, "+") for n in ("A", "A", "B", "A", "A", "B")]
    aaba = [Step(n, "+") for n in ("A", "A", "B", "A", "A", "B", "A")]
    assert detect_canonical_cnv(aab2, aaba, nodes_u, min_sv_len=50) is None
    assert (
        detect_canonical_cnv(
            [Step("T", "+"), Step("T", "+")],
            [Step("T", "+"), Step("T", "+"), Step("N", "+")],
            nodes_u,
            min_sv_len=50,
        )
        is None
    )


def test_followup_p2_near_second_copy_parity_across_1000bp(tmp_path: Path) -> None:
    rng = random.Random(601)
    q = "".join(rng.choice("ACGT") for _ in range(200))
    fl1 = "".join(rng.choice("ACGT") for _ in range(200))
    fl2 = "".join(rng.choice("ACGT") for _ in range(200))
    fl3 = "".join(rng.choice("ACGT") for _ in range(200))

    def _mutate(seq: str, n_snps: int) -> str:
        chars = list(seq)
        step = max(1, len(seq) // (n_snps + 1))
        for i in range(1, n_snps + 1):
            pos = min(len(seq) - 1, i * step)
            chars[pos] = "C" if chars[pos] != "C" else "G"
        return "".join(chars)

    q_1snp = _mutate(q, 1)
    q_15snp = _mutate(q, 15)
    q_1snp_rc = q_1snp.translate(str.maketrans("ACGT", "TGCA"))[::-1]

    for kind, copy2 in [("fwd_199_200", q_1snp), ("rc_199_200", q_1snp_rc), ("fwd_185_200", q_15snp)]:
        r1000 = fl1 + q + fl2 + copy2 + fl3
        r1001 = r1000 + "A"
        assert len(r1000) == 1000 and len(r1001) == 1001
        assert not check_similarity_merge(q, r1000, min_sv_len=50), f"{kind} len=1000"
        assert not check_similarity_merge(q, r1001, min_sv_len=50), f"{kind} len=1001"

    # Full end-to-end build parity at 1000 vs 1001 bp with 199/200 second copy
    r1000 = fl1 + q + fl2 + q_1snp + fl3
    for length, r_seq in [(1000, r1000), (1001, r1000 + "A")]:
        b = SyntheticInputBuilder(tmp_path / f"len_{length}")
        b.add_node("A", make_complex_seq(180, seed=611))
        b.add_node("B", make_complex_seq(180, seed=612))
        b.add_node("long", r_seq)
        b.add_node("short", q)
        b.set_ref_path("Ref#1#Chr01", ["A+", "B+"])
        b.add_path("Long#1#Chr01", ["A+", "long+", "B+"])
        b.add_path("Short#1#Chr01", ["A+", "short+", "B+"])
        in_n = b.write()
        _, out_n = run_build(in_n, ["--dedup-mode", "off"])
        assert len(out_n.sv_rows) == 1
        assert ";" in out_n.sv_rows[0]["alleles"], f"length={length}: {out_n.sv_rows[0]}"
        _assert_verified(in_n, out_n)


def test_followup_p2_verify_semicolon_in_sample_name(tmp_path: Path) -> None:
    # Single-allelic INS with ';' in sample name (exact Alt;sp#1#Chr01 repro)
    b0 = SyntheticInputBuilder(tmp_path / "semi_single")
    b0.add_node("A", make_complex_seq(120, seed=700))
    b0.add_node("B", make_complex_seq(120, seed=701))
    b0.add_node("X", make_complex_seq(90, seed=702))
    b0.set_ref_path("Ref#1#Chr01", ["A+", "B+"])
    b0.add_path("Alt;sp#1#Chr01", ["A+", "X+", "B+"])
    in0 = b0.write()
    cp0, out0 = run_build(in0)
    assert cp0.returncode == 0
    assert out0.sv_rows[0]["alleles"] == "1:len=90,src=Alt;sp#1,n=1"
    _assert_verified(in0, out0)

    # Multi-allelic INS with ';' in sample names
    b1 = SyntheticInputBuilder(tmp_path / "semi_ins")
    b1.add_node("A", make_complex_seq(120, seed=701))
    b1.add_node("B", make_complex_seq(80, seed=702))
    b1.add_node("C", make_complex_seq(120, seed=703))
    b1.add_node("X1", make_complex_seq(90, seed=704))
    b1.add_node("X2", make_complex_seq(140, seed=705))
    b1.set_ref_path("Ref#1#Chr01", ["A+", "B+", "C+"])
    b1.add_path("Alt;sp#1#Chr01", ["A+", "X1+", "B+", "C+"])
    b1.add_path("Alt;sp2#1#Chr01", ["A+", "X2+", "B+", "C+"])
    in1 = b1.write()
    cp1, out1 = run_build(in1)
    assert cp1.returncode == 0
    assert ";" in out1.sv_rows[0]["alleles"]
    assert "Alt;sp#1" in out1.sv_rows[0]["alleles"]
    _assert_verified(in1, out1)

    # CNV with ';' in sample name (unit contains ',', src contains ';')
    b2 = SyntheticInputBuilder(tmp_path / "semi_cnv")
    b2.add_node("L", make_complex_seq(120, seed=711))
    b2.add_node("U1", make_complex_seq(45, seed=712))
    b2.add_node("U2", make_complex_seq(45, seed=713))
    b2.add_node("R", make_complex_seq(120, seed=714))
    b2.set_ref_path("Ref#1#Chr01", ["L+", "U1+", "U2+", "R+"])
    b2.add_path("Alt;cnv#1#Chr01", ["L+", "U1+", "U2+", "U1+", "U2+", "R+"])
    in2 = b2.write()
    cp2, out2 = run_build(in2)
    assert cp2.returncode == 0
    cnvs2 = [e for e in out2.sv_rows if e["type"] == "CNV"]
    assert len(cnvs2) == 1
    assert "src=Alt;cnv#1,n=1,unit=U1+,U2+" in cnvs2[0]["alleles"]
    _assert_verified(in2, out2)


def test_followup_p2_buildconfig_positional_compatibility() -> None:
    cfg = BuildConfig(
        "g.gfa",
        "r.fa",
        "Ref#1",
        "out",
        None,
        50,
        500000,
        0.95,
        0.70,
        "longest",
    )
    assert cfg.sec_backbone == "longest"
    assert cfg.cluster_cov is None
    validate_build_config(cfg)


# ---------------------------------------------------------------------------
# Round-2 Re-audit Regressions (R1-R4 + O(n) canonical_rotation)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_ints", [False, True])
def test_round2_p1_shared_node_copy_loss_emits_del(
    tmp_path: Path, use_ints: bool
) -> None:
    """
    R1 (P1): Ordered 1-to-1 step-instance matching must detect DEL when a shared
    node appears multiple times in reference and loses a copy in a branch, on
    both string and integer node-ID paths.
    """
    if use_ints:
        cmap = {"A": "1", "B": "2", "C": "3", "D": "4", "L": "5", "R": "6"}
    else:
        cmap = {k: k for k in ("A", "B", "C", "D", "L", "R")}

    nodes = {
        cmap[ch]: make_complex_seq(80, seed=50 + idx)
        for idx, ch in enumerate("ABCDLR")
    }

    def _run_case(
        label: str,
        ref_str: str,
        alt_str: str,
        extra_args: tuple[str, ...] = (),
    ) -> tuple[Any, Any]:
        b = SyntheticInputBuilder(tmp_path / f"{label}_{use_ints}")
        for nid, s in nodes.items():
            b.add_node(nid, s)
        b.set_ref_path("Ref#1#Chr01", [f"{cmap[ch]}+" for ch in ref_str])
        b.add_path("Alt#1#Chr01", [f"{cmap[ch]}+" for ch in alt_str])
        in_p = b.write()
        _, out_b = run_build(in_p, extra_args)
        _assert_verified(in_p, out_b)
        return in_p, out_b

    # Case 1: L A B C A C B R -> L B C A C B R (loses first A at [80, 160))
    _, out1 = _run_case("r1_main", "LABCACBR", "LBCACBR")
    assert [(r["type"], r["ref_start"], r["ref_end"], r["alleles"]) for r in out1.sv_rows] == [
        ("DEL", 80, 160, "1:len=80,src=Alt#1,n=1")
    ]

    # Serial vs parallel determinism on the same case
    _, out1_par = _run_case("r1_main_par", "LABCACBR", "LBCACBR", ("--threads", "2"))
    assert out1_par.sv_rows == out1.sv_rows
    assert out1_par.genotypes == out1.genotypes

    # Case 2: L A B A B R -> L B A B R (loses first A while Alt has A B suffix)
    _, out2 = _run_case("r1_abab", "LABABR", "LBABR")
    assert [(r["type"], r["ref_start"], r["ref_end"], r["alleles"]) for r in out2.sv_rows] == [
        ("DEL", 80, 160, "1:len=80,src=Alt#1,n=1")
    ]

    # Case 3: L A A B B R -> L A B B R (side-by-side tandem arrays: A+: 2->1 CNV at [80, 240), 0 DEL, 0 INS)
    _, out3 = _run_case("r1_aabb", "LAABBR", "LABBR")
    cnvs3 = [r for r in out3.sv_rows if r["type"] == "CNV"]
    assert len(cnvs3) == 1
    assert (cnvs3[0]["ref_start"], cnvs3[0]["ref_end"]) == (80, 240)
    assert f"unit={cmap['A']}+,k_ref=2,k_alt=1" in str(cnvs3[0]["alleles"])
    assert out3.genotypes[cnvs3[0]["event_id"]] == {"Ref#1": "2", "Alt#1": "1"}
    assert [r for r in out3.sv_rows if r["type"] in ("DEL", "INS")] == []

    # Negative control 1: full canonical CNV contraction L A B A B R -> L A B R -> CNV only, 0 DEL
    _, out_cnv = _run_case("r1_full_cnv", "LABABR", "LABR")
    assert [r["type"] for r in out_cnv.sv_rows] == ["CNV"]

    # Partial CNV contraction + flanking DEL: L D U U R -> L U R
    _, out_pcnv = _run_case("r1_partial_cnv_del", "LDAAR", "LAR")
    assert sorted(r["type"] for r in out_pcnv.sv_rows) == ["CNV", "DEL"]

    # Direct Stage-6c unit checks for reordered & inverted steps on both int (LazyStepTuple) and str paths
    def _mk_seq_steps(toks: list[tuple[str, str]]) -> Any:
        if use_ints:
            codes = np.array(
                [int(cmap[nid]) if ori == "+" else -int(cmap[nid]) for nid, ori in toks],
                dtype=np.int32,
            )
            return LazyStepTuple(codes)
        return tuple(Step(cmap[nid], ori) for nid, ori in toks)  # type: ignore[arg-type]

    nlens = np.full(10, 80, dtype=np.int64) if use_ints else None

    # 1) Transposed [A+, B+] vs [B+, A+]: remaining unmatched copy is covered 1-to-1 -> 0 false DEL
    b_reord = _mk_seq_steps([("A", "+"), ("B", "+")])
    br_reord = _mk_seq_steps([("B", "+"), ("A", "+")])
    runs_reord, r_used, q_used = _align_shared_step_instances(
        b_reord, br_reord, nodes, node_lens=nlens
    )
    assert len(runs_reord) == 1
    b_seq_reord = nodes[cmap["A"]] + nodes[cmap["B"]]
    br_seq_reord = nodes[cmap["B"]] + nodes[cmap["A"]]
    cov_reord = covered_ref_intervals_from_branch(
        branch_seq_up=br_seq_reord.upper(),
        backbone_seq_up=b_seq_reord.upper(),
        min_sv_len=50,
        r_used_init=r_used,
        q_used_init=q_used,
    )
    u_s, u_e = runs_reord[0]
    assert subtract_intervals([(u_s * 80, u_e * 80)], cov_reord) == []

    # 2) Unnormalized inversion [A+, B+, C+] vs [C-, B-, A-]: Pass 2 pairs all steps -> 0 DEL
    runs_inv, r_inv, q_inv = _align_shared_step_instances(
        _mk_seq_steps([("A", "+"), ("B", "+"), ("C", "+")]),
        _mk_seq_steps([("C", "-"), ("B", "-"), ("A", "-")]),
        nodes,
        node_lens=nlens,
    )
    assert runs_inv == []
    assert r_inv == [(0, 240)] and q_inv == [(0, 240)]

    # 3) Inverted copy loss [A+, A+, B+] vs [B-, A-]: one A+ remains unmatched and all br bases reserved
    runs_inv_loss, r_inv_loss, q_inv_loss = _align_shared_step_instances(
        _mk_seq_steps([("A", "+"), ("A", "+"), ("B", "+")]),
        _mk_seq_steps([("B", "-"), ("A", "-")]),
        nodes,
        node_lens=nlens,
    )
    assert len(runs_inv_loss) == 1
    assert (runs_inv_loss[0][1] - runs_inv_loss[0][0]) * 80 == 80
    assert sum(qe - qs for qs, qe in q_inv_loss) >= 160
    assert len(r_inv_loss) >= 1


def test_round2_p2_short_query_39_40_parity_across_1000bp(tmp_path: Path) -> None:
    """
    R2 (P2): With --min-sv-len 20, a 40 bp query with a single 39/40 match
    must merge identically across the 1000/1001 bp target length boundary,
    while a second competing 39/40 copy must still split at both lengths.
    """
    q = make_complex_seq(40, seed=110)

    def _mut(seq_s: str, pos: int) -> str:
        chars = list(seq_s)
        chars[pos] = "C" if chars[pos] == "A" else "A"
        return "".join(chars)

    copy1 = _mut(q, 20)
    copy2 = _mut(q, 10)
    target_single = make_complex_seq(100, seed=44) + copy1 + make_complex_seq(1200, seed=46)
    target_dup = (
        make_complex_seq(100, seed=44)
        + copy1
        + make_complex_seq(300, seed=45)
        + copy2
        + make_complex_seq(900, seed=46)
    )

    for length in (999, 1000, 1001, 1200):
        b = SyntheticInputBuilder(tmp_path / f"single_{length}")
        b.add_node("A", make_complex_seq(180, seed=611))
        b.add_node("B", make_complex_seq(180, seed=612))
        b.add_node("X", target_single[:length])
        b.add_node("Q", q)
        b.set_ref_path("Ref#1#Chr01", ["A+", "B+"])
        b.add_path("Long#1#Chr01", ["A+", "X+", "B+"])
        b.add_path("Short#1#Chr01", ["A+", "Q+", "B+"])
        in_p = b.write()
        _, out = run_build(in_p, ("--min-sv-len", "20", "--dedup-mode", "off"))
        assert len(out.sv_rows) == 1
        assert ";" not in out.sv_rows[0]["alleles"], f"len={length}: {out.sv_rows[0]}"
        ev_id = out.sv_rows[0]["event_id"]
        assert out.genotypes[ev_id] == {"Ref#1": "0", "Long#1": "1", "Short#1": "1"}
        _assert_verified(in_p, out)

    for length in (1000, 1001):
        assert not check_similarity_merge(q, target_dup[:length], min_sv_len=20)
        b = SyntheticInputBuilder(tmp_path / f"dup_{length}")
        b.add_node("A", make_complex_seq(180, seed=611))
        b.add_node("B", make_complex_seq(180, seed=612))
        b.add_node("X", target_dup[:length])
        b.add_node("Q", q)
        b.set_ref_path("Ref#1#Chr01", ["A+", "B+"])
        b.add_path("Long#1#Chr01", ["A+", "X+", "B+"])
        b.add_path("Short#1#Chr01", ["A+", "Q+", "B+"])
        in_p = b.write()
        _, out = run_build(in_p, ("--min-sv-len", "20", "--dedup-mode", "off"))
        assert len(out.sv_rows) == 1
        assert ";" in out.sv_rows[0]["alleles"], f"dup len={length}: {out.sv_rows[0]}"
        ev_id = out.sv_rows[0]["event_id"]
        assert out.genotypes[ev_id]["Long#1"] != out.genotypes[ev_id]["Short#1"]
        _assert_verified(in_p, out)


def test_round2_p2_competing_47_50_copy_beyond_65536bp(tmp_path: Path) -> None:
    """
    R3 (P2): Criterion 1 uniqueness must remain active beyond 65,536 bp,
    including chunk-boundary and far reverse-complement competing copies,
    without over-rejecting genuinely unique single-copy targets.
    """
    q = make_complex_seq(50, seed=110)

    def _mut_many(seq_s: str, positions: list[int]) -> str:
        chars = list(seq_s)
        for pos in positions:
            chars[pos] = "C" if chars[pos] == "A" else "A"
        return "".join(chars)

    second = _mut_many(q, [12, 25, 37])
    target = (
        make_complex_seq(100, seed=44)
        + q
        + make_complex_seq(270, seed=45)
        + second
        + make_complex_seq(66000, seed=46)
    )

    for length in (65_535, 65_536, 65_537):
        b = SyntheticInputBuilder(tmp_path / f"far_{length}")
        b.add_node("A", make_complex_seq(180, seed=611))
        b.add_node("B", make_complex_seq(180, seed=612))
        b.add_node("X", target[:length])
        b.add_node("Q", q)
        b.set_ref_path("Ref#1#Chr01", ["A+", "B+"])
        b.add_path("Long#1#Chr01", ["A+", "X+", "B+"])
        b.add_path("Short#1#Chr01", ["A+", "Q+", "B+"])
        in_p = b.write()
        _, out = run_build(in_p, ["--dedup-mode", "off"])
        assert len(out.sv_rows) == 1
        assert ";2:len=" in out.sv_rows[0]["alleles"], f"len={length}: {out.sv_rows[0]}"
        ev_id = out.sv_rows[0]["event_id"]
        assert out.genotypes[ev_id] == {"Ref#1": "0", "Long#1": "1", "Short#1": "2"}
        _assert_verified(in_p, out)

    # Chunk-boundary straddling competing 47/50 copy around offset 65,515..65,565
    straddle_target = (
        make_complex_seq(100, seed=801)
        + q
        + make_complex_seq(65_515 - 150, seed=802)
        + second
        + make_complex_seq(4500, seed=803)
    )
    assert not check_similarity_merge(q, straddle_target, min_sv_len=50)

    # Far reverse-complement competing 47/50 copy around offset 85,000
    rc_target = (
        make_complex_seq(100, seed=811)
        + q
        + make_complex_seq(85_000 - 150, seed=812)
        + revcomp(second)
        + make_complex_seq(15_000, seed=813)
    )
    assert not check_similarity_merge(q, rc_target, min_sv_len=50)

    # Positive control: unique single copy in 100 kb target still merges
    uniq_target = (
        make_complex_seq(100, seed=821) + q + make_complex_seq(100_000, seed=822)
    )
    assert check_similarity_merge(q, uniq_target, min_sv_len=50)


def test_round2_p2_verify_rejects_duplicate_or_undeclared_alleles(
    tmp_path: Path,
) -> None:
    """
    R4 (P2): `verify_build_outputs` must reject duplicate allele indices,
    duplicate CNV `k_alt` values, reference index '0' in non-CNV alleles,
    and undeclared non-ref/non-missing genotype values, while still allowing
    legitimate `n=0` declared alleles from conflict resolution.
    """
    # Build a valid 2-allele INS
    b = SyntheticInputBuilder(tmp_path / "ins_2all")
    b.add_node("A", make_complex_seq(180, seed=901))
    b.add_node("B", make_complex_seq(180, seed=902))
    b.add_node("X1", make_complex_seq(120, seed=903))
    b.add_node("X2", make_complex_seq(90, seed=904))
    b.set_ref_path("Ref#1#Chr01", ["A+", "B+"])
    b.add_path("H1#1#Chr01", ["A+", "X1+", "B+"])
    b.add_path("H2#1#Chr01", ["A+", "X2+", "B+"])
    in_p = b.write()
    _, out = run_build(in_p)
    _assert_verified(in_p, out)

    orig_sv = out.sv_path.read_text(encoding="utf-8")
    assert ";2:len=" in orig_sv

    # 1) Exact R4 tamper: change ';2:len=' to ';1:len='
    out.sv_path.write_text(orig_sv.replace(";2:len=", ";1:len="), encoding="utf-8")
    res_dup = verify_build_outputs(
        out.prefix,
        in_p.gfa_path,
        in_p.ref_fa_path,
        backbone_prefix=in_p.backbone_prefix,
        raise_on_error=False,
    )
    assert not res_dup.passed
    assert any("duplicate allele index" in err for err in res_dup.errors)
    assert any("undeclared allele index" in err for err in res_dup.errors)

    # 2) Drop second allele while keeping carrier count aligned to '1' only -> undeclared genotype '2'
    lines = orig_sv.splitlines()
    for i, line in enumerate(lines):
        if line and not line.startswith("#") and ";2:len=" in line:
            cols = line.split("\t")
            cols[8] = cols[8].split(";")[0]
            lines[i] = "\t".join(cols)
    out.sv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    res_missing = verify_build_outputs(
        out.prefix,
        in_p.gfa_path,
        in_p.ref_fa_path,
        backbone_prefix=in_p.backbone_prefix,
        raise_on_error=False,
    )
    assert not res_missing.passed
    assert any("undeclared allele index" in err for err in res_missing.errors)

    # 3) Non-CNV declaring index '0'
    out.sv_path.write_text(orig_sv.replace("1:len=", "0:len="), encoding="utf-8")
    res_zero = verify_build_outputs(
        out.prefix,
        in_p.gfa_path,
        in_p.ref_fa_path,
        backbone_prefix=in_p.backbone_prefix,
        raise_on_error=False,
    )
    assert not res_zero.passed
    assert any("reference index '0'" in err for err in res_zero.errors)

    # 4) Legitimate n=0 declared allele when heterozygous/conflict collapses haplotype call to '.'
    b_conf = SyntheticInputBuilder(tmp_path / "ins_n0_conflict")
    b_conf.add_node("A", make_complex_seq(180, seed=911))
    b_conf.add_node("B", make_complex_seq(180, seed=912))
    b_conf.add_node("X1", make_complex_seq(120, seed=913))
    b_conf.set_ref_path("Ref#1#Chr01", ["A+", "B+"])
    b_conf.add_path("H1#1#Chr01", ["A+", "X1+", "B+"])
    b_conf.add_path("H1#1#Chr01_c2", ["A+", "B+"])
    in_c = b_conf.write()
    _, out_c = run_build(in_c)
    assert len(out_c.sv_rows) == 1
    assert ",n=0" in out_c.sv_rows[0]["alleles"]
    _assert_verified(in_c, out_c)

    # 5) CNV duplicate k_alt check
    b_cnv = SyntheticInputBuilder(tmp_path / "cnv_dup_kalt")
    b_cnv.add_node("L", make_complex_seq(120, seed=921))
    b_cnv.add_node("U", make_complex_seq(80, seed=922))
    b_cnv.add_node("R", make_complex_seq(120, seed=923))
    b_cnv.set_ref_path("Ref#1#Chr01", ["L+", "U+", "U+", "R+"])
    b_cnv.add_path("H3#1#Chr01", ["L+", "U+", "U+", "U+", "R+"])
    b_cnv.add_path("H4#1#Chr01", ["L+", "U+", "U+", "U+", "U+", "R+"])
    in_cnv = b_cnv.write()
    _, out_cnv = run_build(in_cnv)
    _assert_verified(in_cnv, out_cnv)
    orig_cnv_sv = out_cnv.sv_path.read_text(encoding="utf-8")
    assert "k_alt=3" in orig_cnv_sv and "k_alt=4" in orig_cnv_sv
    out_cnv.sv_path.write_text(
        orig_cnv_sv.replace("k_alt=4", "k_alt=3"), encoding="utf-8"
    )
    res_cnv = verify_build_outputs(
        out_cnv.prefix,
        in_cnv.gfa_path,
        in_cnv.ref_fa_path,
        backbone_prefix=in_cnv.backbone_prefix,
        raise_on_error=False,
    )
    assert not res_cnv.passed
    assert any("duplicate CNV k_alt=3" in err for err in res_cnv.errors)
    assert any("undeclared CNV allele" in err for err in res_cnv.errors)


def test_round2_canonical_rotation_exact_and_linear_time() -> None:
    """
    Verify O(n) two-pointer `canonical_rotation` matches exhaustive brute-force
    minimum across small binary/ternary alphabets and handles A^(n-1) B cleanly.
    """
    assert canonical_rotation(()) == ()

    for length in range(1, 9):
        for bits in itertools.product((("A", "+"), ("B", "+")), repeat=length):
            expected = min(bits[r:] + bits[:r] for r in range(length))
            assert canonical_rotation(bits) == expected

    for length in range(1, 6):
        for toks in itertools.product((("A", "-"), ("A", "+"), ("B", "+")), repeat=length):
            expected = min(toks[r:] + toks[:r] for r in range(length))
            assert canonical_rotation(toks) == expected

    adv = [("A", "+")] * 3999 + [("B", "+")]
    rotated = adv[1234:] + adv[:1234]
    assert canonical_rotation(rotated) == tuple(adv)


# ---------------------------------------------------------------------------
# Round-3 Re-audit Regressions (T1-T4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_ints", [False, True])
def test_round3_p1_multisample_cnv_merges_full_partial_and_boundary_carriers(
    tmp_path: Path, use_ints: bool
) -> None:
    """
    T1 (P1): Aggregating CNV evidence across full, partial, and boundary
    detections must preserve all carriers when a full-CNV sample (F) joins
    partial-CNV samples (P, Q) at the same locus, and across distinct partial
    anchor pairs, on both integer and string node IDs.
    """
    if use_ints:
        cmap = {"A": "1", "D": "2", "E": "3", "L": "4", "R": "5"}
    else:
        cmap = {k: k for k in ("A", "D", "E", "L", "R")}
    nodes = {
        cmap[ch]: make_complex_seq(80, seed=50 + i) for i, ch in enumerate("ADELR")
    }

    def _build_graph(
        sub: str,
        ref_str: str,
        sample_paths: dict[str, list[str]],
        extra_args: tuple[str, ...] = (),
    ) -> tuple[Any, Any]:
        b = SyntheticInputBuilder(tmp_path / f"{sub}_{use_ints}")
        for nid, s in nodes.items():
            b.add_node(nid, s)
        b.set_ref_path("Ref#1#Chr01", [f"{cmap[ch]}+" for ch in ref_str])
        for path_name, steps_list in sample_paths.items():
            b.add_path(path_name, [f"{cmap[ch]}+" for ch in steps_list])
        in_p = b.write()
        _, out_b = run_build(in_p, extra_args)
        _assert_verified(in_p, out_b)
        return in_p, out_b

    # 1. T1 baseline (P, Q only) vs T1 with F and reference-like H added
    _, out_pq = _build_graph(
        "t1_pq",
        "LDAAR",
        {"P#1#Chr01": list("LAAAR"), "Q#1#Chr01": list("LAAAAR")},
    )
    cnv_pq = [r for r in out_pq.sv_rows if r["type"] == "CNV"]
    assert len(cnv_pq) == 1
    assert out_pq.genotypes[cnv_pq[0]["event_id"]] == {
        "Ref#1": "2",
        "P#1": "3",
        "Q#1": "4",
    }

    _, out_fpq = _build_graph(
        "t1_fpq",
        "LDAAR",
        {
            "F#1#Chr01": list("LDAAAR"),
            "H#1#Chr01": list("LDAAR"),
            "P#1#Chr01": list("LAAAR"),
            "Q#1#Chr01": list("LAAAAR"),
        },
    )
    cnv_fpq = [r for r in out_fpq.sv_rows if r["type"] == "CNV"]
    del_fpq = [r for r in out_fpq.sv_rows if r["type"] == "DEL"]
    assert len(cnv_fpq) == 1
    assert len(del_fpq) == 1
    ev_cnv = cnv_fpq[0]
    assert (ev_cnv["ref_start"], ev_cnv["ref_end"]) == (160, 320)
    assert ev_cnv["n_carrier"] == 3
    assert ev_cnv["n_called"] == 5
    assert out_fpq.genotypes[ev_cnv["event_id"]] == {
        "Ref#1": "2",
        "F#1": "3",
        "H#1": "2",
        "P#1": "3",
        "Q#1": "4",
    }
    u_tok = f"{cmap['A']}+"
    assert ev_cnv["alleles"] == (
        f"1:len=240,src=F#1,n=2,unit={u_tok},k_ref=2,k_alt=3;"
        f"2:len=320,src=Q#1,n=1,unit={u_tok},k_ref=2,k_alt=4"
    )
    assert out_fpq.genotypes[del_fpq[0]["event_id"]] == {
        "Ref#1": "0",
        "F#1": "0",
        "H#1": "0",
        "P#1": "1",
        "Q#1": "1",
    }

    # Serial vs parallel determinism
    _, out_fpq_par = _build_graph(
        "t1_fpq_par",
        "LDAAR",
        {
            "F#1#Chr01": list("LDAAAR"),
            "H#1#Chr01": list("LDAAR"),
            "P#1#Chr01": list("LAAAR"),
            "Q#1#Chr01": list("LAAAAR"),
        },
        extra_args=("--threads", "2"),
    )
    assert out_fpq_par.sv_rows == out_fpq.sv_rows
    assert out_fpq_par.genotypes == out_fpq.genotypes

    # 2. Two distinct anchor pairs (0,4) and (1,5) both emitting partial CNV for (2,4,A+)
    _, out_two_partial = _build_graph(
        "t1_two_partial",
        "LDAAER",
        {"P#1#Chr01": list("LAAAER"), "Q#1#Chr01": list("LDAAAAR")},
    )
    cnv_2p = [r for r in out_two_partial.sv_rows if r["type"] == "CNV"]
    assert len(cnv_2p) == 1
    assert (cnv_2p[0]["ref_start"], cnv_2p[0]["ref_end"]) == (160, 320)
    assert out_two_partial.genotypes[cnv_2p[0]["event_id"]] == {
        "Ref#1": "2",
        "P#1": "3",
        "Q#1": "4",
    }
    assert cnv_2p[0]["n_carrier"] == 2
    assert cnv_2p[0]["n_called"] == 3

    # 3. Same haplotype with conflicting full (k=3) + partial (k=4) contigs -> '.',
    #    and same haplotype with consistent full (k=3) + partial (k=3) contigs -> '3' (counted once)
    _, out_multi_ctg = _build_graph(
        "t1_multi_ctg",
        "LDAAR",
        {
            "Conf#1#Chr01_c1": list("LDAAAR"),
            "Conf#1#Chr01_c2": list("LAAAAR"),
            "Same#1#Chr01_c1": list("LDAAAR"),
            "Same#1#Chr01_c2": list("LAAAR"),
        },
    )
    cnv_mc = [r for r in out_multi_ctg.sv_rows if r["type"] == "CNV"]
    assert len(cnv_mc) == 1
    assert out_multi_ctg.genotypes[cnv_mc[0]["event_id"]] == {
        "Ref#1": "2",
        "Conf#1": ".",
        "Same#1": "3",
    }
    assert cnv_mc[0]["n_carrier"] == 1
    assert cnv_mc[0]["n_called"] == 2


@pytest.mark.parametrize("use_ints", [False, True])
def test_round3_p1_large_repeat_shared_step_alignment_preserves_order(
    tmp_path: Path, use_ints: bool
) -> None:
    """
    T2 (P1): When candidate shared-step pairs exceed 200,000, ordered alignment
    must preserve global cross-node order rather than pairing per-node
    independently, keeping exact DEL coordinates and faithful sequence replay.
    """
    if use_ints:
        cmap = {"A": "1", "B": "2", "C": "3", "D": "4", "L": "5", "R": "6", "Z": "7"}
    else:
        cmap = {k: k for k in ("A", "B", "C", "D", "L", "R", "Z")}

    nodes = {
        cmap[ch]: make_complex_seq(80, seed=50 + idx)
        for idx, ch in enumerate("ABCDLRZ")
    }
    nodes[cmap["C"]] = make_complex_seq(1, seed=20)
    nodes[cmap["D"]] = make_complex_seq(1, seed=21)

    def _run_and_replay(label: str, ref_str: str, alt_str: str) -> Any:
        b = SyntheticInputBuilder(tmp_path / f"{label}_{use_ints}")
        for nid, s in nodes.items():
            b.add_node(nid, s)
        b.set_ref_path("Ref#1#Chr01", [f"{cmap[ch]}+" for ch in ref_str])
        b.add_path("Alt#1#Chr01", [f"{cmap[ch]}+" for ch in alt_str])
        in_p = b.write()
        _, out_b = run_build(in_p)
        _assert_verified(in_p, out_b)
        return out_b

    # 1. Exact T2 repro: n=447 vs n=448 (crosses 200,000 C-pairs threshold)
    for n_c in (447, 448):
        mid = "ABA" + ("C" * n_c) + "BAB"
        ref_str = "L" + mid + "R"
        alt_str = "L" + mid[1:] + "ZR"
        out_b = _run_and_replay(f"t2_n{n_c}", ref_str, alt_str)
        dels = [r for r in out_b.sv_rows if r["type"] == "DEL"]
        inss = [r for r in out_b.sv_rows if r["type"] == "INS"]
        assert len(dels) == 1
        assert len(inss) == 1
        assert (dels[0]["ref_start"], dels[0]["ref_end"]) == (80, 160)
        exp_ins_pos = 80 + 3 * 80 + n_c + 3 * 80  # 560 + n_c
        assert (inss[0]["ref_start"], inss[0]["ref_end"]) == (exp_ins_pos, exp_ins_pos)

        # Replay emitted DEL + INS edits on the reference sequence -> must equal Alt
        ref_seq = "".join(nodes[cmap[ch]] for ch in ref_str)
        alt_seq = "".join(nodes[cmap[ch]] for ch in alt_str)
        ins_seq = out_b.pan_seq[inss[0]["pan_start"] : inss[0]["pan_end"]]
        replayed = (
            ref_seq[: dels[0]["ref_start"]]
            + ref_seq[dels[0]["ref_end"] : inss[0]["ref_start"]]
            + ins_seq
            + ref_seq[inss[0]["ref_end"] :]
        )
        assert replayed == alt_seq

    # 2. Harder T2 without unique Z (extra B on right prevents prefix/suffix trim after 1 step; RLE-WLCS)
    mid_rle = "ABA" + ("C" * 448) + "BAB"
    out_rle = _run_and_replay("t2_rle_no_z", "L" + mid_rle + "R", "L" + mid_rle[1:] + "BR")
    dels_rle = [r for r in out_rle.sv_rows if r["type"] == "DEL"]
    assert len(dels_rle) == 1
    assert (dels_rle[0]["ref_start"], dels_rle[0]["ref_end"]) == (80, 160)

    # 3. Alternating 2-node repeat (CD)^448 without Z (non-RLE large-pair path)
    mid_alt2 = "ABA" + ("CD" * 448) + "BAB"
    out_alt2 = _run_and_replay("t2_cd448", "L" + mid_alt2 + "R", "L" + mid_alt2[1:] + "BR")
    dels_alt2 = [r for r in out_alt2.sv_rows if r["type"] == "DEL"]
    assert len(dels_alt2) == 1
    assert (dels_alt2[0]["ref_start"], dels_alt2[0]["ref_end"]) == (80, 160)

    # 4. Direct unit checks on _align_shared_step_instances: RLE, alternating, & transposed rare key
    def _mk_steps(seq_chars: str) -> Any:
        if use_ints:
            codes = np.array([int(cmap[ch]) for ch in seq_chars], dtype=np.int32)
            return LazyStepTuple(codes)
        return tuple(Step(cmap[ch], "+") for ch in seq_chars)

    nlens_unit: np.ndarray | None = None
    if use_ints:
        nlens_unit = np.zeros(10, dtype=np.int64)
        for ch, nid in cmap.items():
            nlens_unit[int(nid)] = len(nodes[nid])

    # RLE path (zero prefix/suffix trim possible): unmatched Ref step must be index 0 (first A)
    runs_rle_u, _, _ = _align_shared_step_instances(
        _mk_steps("ABA" + "C" * 448 + "BAB"),
        _mk_steps("BA" + "C" * 448 + "BABA"),
        nodes,
        node_lens=nlens_unit,
    )
    assert runs_rle_u == [(0, 1)]

    # Non-RLE alternating path: unmatched Ref step must be index 0 (first A)
    runs_cd_u, _, _ = _align_shared_step_instances(
        _mk_steps("ABA" + "CD" * 448 + "BAB"),
        _mk_steps("BA" + "CD" * 448 + "BABA"),
        nodes,
        node_lens=nlens_unit,
    )
    assert runs_cd_u == [(0, 1)]

    # Transposed rare key A across (CD)^450: matching all 900 CD steps (900 bp) beats matching A (80 bp)
    b_tr = _mk_steps("A" + "CD" * 450)
    br_tr = _mk_steps("CD" * 450 + "A")
    runs_tr, _, _ = _align_shared_step_instances(b_tr, br_tr, nodes, node_lens=nlens_unit)
    assert runs_tr == [(0, 1)]


def test_round3_p2_far_second_copy_internal_indel_beyond_65536bp(
    tmp_path: Path,
) -> None:
    """
    T3 (P2): Criterion 1 uniqueness beyond 65,536 bp must also detect far
    competing copies carrying < min_sv_len internal indels (both forward and
    reverse-complement, including chunk boundaries), while still merging
    genuinely unique single-copy targets.
    """
    q = make_complex_seq(60, seed=110)
    second = q[:30] + make_complex_seq(35, seed=305) + q[30:]
    flank = "".join(random.Random(45).choices("ACGT", k=66_500))

    # 1. Exact T3 CLI parity across 65,536 / 65,537 and near vs far copy position
    for pos, length in [(10_000, 65_536), (10_000, 65_537), (420, 65_537)]:
        t = flank[:100] + q + flank[160:pos] + second + flank[pos + len(second) :]
        b = SyntheticInputBuilder(tmp_path / f"t3_{pos}_{length}")
        b.add_node("A", make_complex_seq(180, seed=611))
        b.add_node("B", make_complex_seq(180, seed=612))
        b.add_node("X", t[:length])
        b.add_node("Q", q)
        b.set_ref_path("Ref#1#Chr01", ["A+", "B+"])
        b.add_path("Long#1#Chr01", ["A+", "X+", "B+"])
        b.add_path("Short#1#Chr01", ["A+", "Q+", "B+"])
        in_p = b.write()
        _, out = run_build(in_p, ["--dedup-mode", "off"])
        assert len(out.sv_rows) == 1
        assert ";2:len=" in out.sv_rows[0]["alleles"], f"pos={pos}, len={length}: {out.sv_rows[0]}"
        ev_id = out.sv_rows[0]["event_id"]
        assert out.genotypes[ev_id] == {"Ref#1": "0", "Long#1": "1", "Short#1": "2"}
        _assert_verified(in_p, out)

    # 2. Positive merge control: single unique copy of Q at 65,537 bp still merges
    t_uniq = (flank[:100] + q + flank[160:])[:65_537]
    b_u = SyntheticInputBuilder(tmp_path / "t3_uniq_65537")
    b_u.add_node("A", make_complex_seq(180, seed=611))
    b_u.add_node("B", make_complex_seq(180, seed=612))
    b_u.add_node("X", t_uniq)
    b_u.add_node("Q", q)
    b_u.set_ref_path("Ref#1#Chr01", ["A+", "B+"])
    b_u.add_path("Long#1#Chr01", ["A+", "X+", "B+"])
    b_u.add_path("Short#1#Chr01", ["A+", "Q+", "B+"])
    in_u = b_u.write()
    _, out_u = run_build(in_u, ["--dedup-mode", "off"])
    assert len(out_u.sv_rows) == 1
    assert ";" not in out_u.sv_rows[0]["alleles"]
    assert out_u.genotypes[out_u.sv_rows[0]["event_id"]] == {
        "Ref#1": "0",
        "Long#1": "1",
        "Short#1": "1",
    }
    _assert_verified(in_u, out_u)

    # 3. Far reverse-complement copy with 35 bp internal insertion (beyond 65,536 bp)
    t_rc = (
        flank[:100]
        + q
        + flank[160:10_000]
        + revcomp(second)
        + flank[10_000 + len(second) :]
    )[:65_537]
    assert not check_similarity_merge(q, t_rc, min_sv_len=50)

    # 4. Chunk-boundary straddling copy around ~69,000 bp and far-left copy at offset 500
    long_flank = "".join(random.Random(47).choices("ACGT", k=100_000))
    t_straddle = (
        long_flank[:100]
        + q
        + long_flank[160:69_000]
        + second
        + long_flank[69_000 + len(second) :]
    )
    assert not check_similarity_merge(q, t_straddle, min_sv_len=50)

    t_far_left = (
        long_flank[:500]
        + second
        + long_flank[500 + len(second) : 80_000]
        + q
        + long_flank[80_060:]
    )
    assert not check_similarity_merge(q, t_far_left, min_sv_len=50)

    # 5. Stage 6D far divergent-indel Copy 2 (> 65,536 bp) & unique positive control
    c1_split = q[:30] + make_complex_seq(30, seed=301) + q[30:]
    c2_split = q[:30] + make_complex_seq(30, seed=302) + q[30:]
    t_6d_far = (
        long_flank[:100]
        + c1_split
        + long_flank[190:70_000]
        + c2_split
        + long_flank[70_090:80_000]
    )
    t_6d_uniq = (long_flank[:100] + c1_split + long_flank[190:80_000])
    assert not check_similarity_merge(q, t_6d_far, min_sv_len=50)
    assert check_similarity_merge(q, t_6d_uniq, min_sv_len=50)

    # 6. Cross-chunk overlap candidate dedup: rejected decoy in overlap is not re-screened
    import edlib as _edlib
    from panflat.edlib_similarity import _has_distinct_edlib_indel_copy2

    decoy = q[:19] + make_complex_seq(55, seed=404) + q[-19:]
    t_ov = (
        flank[:100]
        + q
        + flank[160:4100]
        + decoy
        + flank[4100 + len(decoy) :]
    )[:65_537]
    seen_cands: set[tuple[str, int, int]] = set()
    assert not _has_distinct_edlib_indel_copy2(
        q_core=q,
        rc_q_core=revcomp(q),
        target=t_ov[:4256],
        t_start=100,
        t_end=160,
        min_sv_len=50,
        min_aligned_core=19,
        global_offset=0,
        seen_candidates=seen_cands,
    )
    assert (q, 4100, 4100 + len(decoy)) in seen_cands
    orig_align = _edlib.align
    nw_calls: list[int] = []

    def _spy_align(query_s: str, target_s: str, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("mode") == "NW":
            nw_calls.append(len(target_s))
        return orig_align(query_s, target_s, *args, **kwargs)

    _edlib.align = _spy_align  # type: ignore[assignment]
    try:
        assert not _has_distinct_edlib_indel_copy2(
            q_core=q,
            rc_q_core=revcomp(q),
            target=t_ov[3800:],
            t_start=0,
            t_end=0,
            min_sv_len=50,
            min_aligned_core=19,
            disjoint_target=True,
            global_offset=3800,
            seen_candidates=seen_cands,
        )
    finally:
        _edlib.align = orig_align
    assert nw_calls == []


def test_round3_p3_verify_rejects_noncanonical_integer_allele_duplicates(
    tmp_path: Path,
) -> None:
    """
    T4 (P3): `verify_build_outputs` must treat non-canonical integer spellings
    (`01` vs `1`, `03` vs `3`, `00` vs `0`, etc.) as invalid/duplicate rather
    than independent declarations, while accepting valid distinct canonical
    integers and legitimate `n=0` conflict alleles.
    """
    nodes = {c: make_complex_seq(80, seed=50 + i) for i, c in enumerate("ALR")}

    # 1. INS: append zero-carrier duplicate index '01' alongside '1'
    b_ins = SyntheticInputBuilder(tmp_path / "t4_ins")
    for nid, s in nodes.items():
        b_ins.add_node(nid, s)
    b_ins.set_ref_path("Ref#1#Chr01", ["L+", "R+"])
    b_ins.add_path("F#1#Chr01", ["L+", "A+", "R+"])
    in_ins = b_ins.write()
    _, out_ins = run_build(in_ins)
    _assert_verified(in_ins, out_ins)

    orig_ins = out_ins.sv_rows[0]["alleles"]
    orig_ins_text = out_ins.sv_path.read_text(encoding="utf-8")
    dup_ins = orig_ins.replace(",n=1", ",n=0").replace("1:len=", "01:len=")
    out_ins.sv_path.write_text(
        orig_ins_text.replace(orig_ins, orig_ins + ";" + dup_ins), encoding="utf-8"
    )
    rep_ins = verify_build_outputs(
        out_ins.prefix,
        in_ins.gfa_path,
        in_ins.ref_fa_path,
        backbone_prefix=in_ins.backbone_prefix,
        raise_on_error=False,
    )
    assert not rep_ins.passed
    assert any("01" in err for err in rep_ins.errors)

    # Also reject non-canonical reference index '00' on INS
    dup_ins_zero = orig_ins.replace(",n=1", ",n=0").replace("1:len=", "00:len=")
    out_ins.sv_path.write_text(
        orig_ins_text.replace(orig_ins, orig_ins + ";" + dup_ins_zero),
        encoding="utf-8",
    )
    rep_ins_zero = verify_build_outputs(
        out_ins.prefix,
        in_ins.gfa_path,
        in_ins.ref_fa_path,
        backbone_prefix=in_ins.backbone_prefix,
        raise_on_error=False,
    )
    assert not rep_ins_zero.passed

    # Restore valid INS sv.tsv, tamper genotypes.tsv '1' -> '01'
    out_ins.sv_path.write_text(orig_ins_text, encoding="utf-8")
    orig_gt_text = out_ins.genotypes_path.read_text(encoding="utf-8")
    out_ins.genotypes_path.write_text(
        orig_gt_text.replace("\t1\n", "\t01\n"), encoding="utf-8"
    )
    rep_gt_noncanon = verify_build_outputs(
        out_ins.prefix,
        in_ins.gfa_path,
        in_ins.ref_fa_path,
        backbone_prefix=in_ins.backbone_prefix,
        raise_on_error=False,
    )
    assert not rep_gt_noncanon.passed

    # 2. CNV: append zero-carrier duplicate copy number 'k_alt=03' alongside 'k_alt=3'
    b_cnv = SyntheticInputBuilder(tmp_path / "t4_cnv")
    for nid, s in nodes.items():
        b_cnv.add_node(nid, s)
    b_cnv.set_ref_path("Ref#1#Chr01", ["L+", "A+", "A+", "R+"])
    b_cnv.add_path("F#1#Chr01", ["L+", "A+", "A+", "A+", "R+"])
    in_cnv = b_cnv.write()
    _, out_cnv = run_build(in_cnv)
    _assert_verified(in_cnv, out_cnv)

    orig_cnv = out_cnv.sv_rows[0]["alleles"]
    orig_cnv_text = out_cnv.sv_path.read_text(encoding="utf-8")
    dup_cnv = (
        orig_cnv.replace(",n=1", ",n=0")
        .replace("1:len=", "2:len=")
        .replace("k_alt=3", "k_alt=03")
    )
    out_cnv.sv_path.write_text(
        orig_cnv_text.replace(orig_cnv, orig_cnv + ";" + dup_cnv), encoding="utf-8"
    )
    rep_cnv = verify_build_outputs(
        out_cnv.prefix,
        in_cnv.gfa_path,
        in_cnv.ref_fa_path,
        backbone_prefix=in_cnv.backbone_prefix,
        raise_on_error=False,
    )
    assert not rep_cnv.passed
    assert any("03" in err or "k_alt=3" in err for err in rep_cnv.errors)

    # Also reject CNV k_alt=02 matching k_ref=2
    dup_cnv_ref = (
        orig_cnv.replace(",n=1", ",n=0")
        .replace("1:len=", "2:len=")
        .replace("k_alt=3", "k_alt=02")
    )
    out_cnv.sv_path.write_text(
        orig_cnv_text.replace(orig_cnv, orig_cnv + ";" + dup_cnv_ref),
        encoding="utf-8",
    )
    rep_cnv_ref = verify_build_outputs(
        out_cnv.prefix,
        in_cnv.gfa_path,
        in_cnv.ref_fa_path,
        backbone_prefix=in_cnv.backbone_prefix,
        raise_on_error=False,
    )
    assert not rep_cnv_ref.passed

    # 3. Valid distinct canonical integers (e.g. CNV k_alt=3 and k_alt=4) still pass
    b_cnv_ok = SyntheticInputBuilder(tmp_path / "t4_cnv_ok")
    for nid, s in nodes.items():
        b_cnv_ok.add_node(nid, s)
    b_cnv_ok.set_ref_path("Ref#1#Chr01", ["L+", "A+", "A+", "R+"])
    b_cnv_ok.add_path("F#1#Chr01", ["L+", "A+", "A+", "A+", "R+"])
    b_cnv_ok.add_path("G#1#Chr01", ["L+", "A+", "A+", "A+", "A+", "R+"])
    in_cnv_ok = b_cnv_ok.write()
    _, out_cnv_ok = run_build(in_cnv_ok)
    _assert_verified(in_cnv_ok, out_cnv_ok)


# ---------------------------------------------------------------------------
# Round-4 Re-audit Regressions (U1-U3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_ints", [False, True])
def test_round4_p1_large_alternating_repeat_with_trimmed_branch_only_node(
    tmp_path: Path, use_ints: bool
) -> None:
    """
    U1 (P1): When common-prefix/suffix trimming exhausts a shared key (A) on
    one side while leaving it on the other across >200,000 alternating repeat
    pairs, ordered alignment and CLI build must succeed without KeyError and
    preserve strict global order and unique-step differences.
    """
    from panflat.linearizer import _ordered_wlcs_pairs

    if use_ints:
        cmap = {"A": "1", "C": "2", "D": "3", "L": "4", "R": "5", "X": "6", "Y": "7"}
    else:
        cmap = {k: k for k in ("A", "C", "D", "L", "R", "X", "Y")}

    nodes = {
        cmap[ch]: make_complex_seq(80, seed=50 + idx)
        for idx, ch in enumerate("ACDLRXY")
    }
    nodes[cmap["C"]] = "C"
    nodes[cmap["D"]] = "G"

    def _run_case(label: str, ref_str: str, alt_str: str) -> Any:
        b = SyntheticInputBuilder(tmp_path / f"{label}_{use_ints}")
        for nid, s in nodes.items():
            b.add_node(nid, s)
        b.set_ref_path("Ref#1#Chr01", [f"{cmap[ch]}+" for ch in ref_str])
        b.add_path("Alt#1#Chr01", [f"{cmap[ch]}+" for ch in alt_str])
        in_p = b.write()
        proc, out_b = run_build(in_p)
        assert proc.returncode == 0
        _assert_verified(in_p, out_b)
        return out_b

    def _mk_steps(seq_chars: str) -> Any:
        if use_ints:
            codes = np.array([int(cmap[ch]) for ch in seq_chars], dtype=np.int32)
            return LazyStepTuple(codes)
        return tuple(Step(cmap[ch], "+") for ch in seq_chars)

    nlens_unit: np.ndarray | None = None
    if use_ints:
        nlens_unit = np.zeros(10, dtype=np.int64)
        for ch, nid in cmap.items():
            nlens_unit[int(nid)] = len(nodes[nid])

    # 1. Exact U1 repro (trailing branch-only A after prefix AA trim) at n=316 & n=317
    outs_fwd = {}
    for n_cd in (316, 317):
        ref_mid = "XAA" + ("CD" * n_cd)
        alt_mid = "YAA" + ("DC" * n_cd) + "A"
        outs_fwd[n_cd] = _run_case(f"u1_fwd_{n_cd}", "L" + ref_mid + "R", "L" + alt_mid + "R")

        # Verify DEL on X at [80, 160) is preserved
        dels = [r for r in outs_fwd[n_cd].sv_rows if r["type"] == "DEL"]
        assert len(dels) == 1
        assert (dels[0]["ref_start"], dels[0]["ref_end"]) == (80, 160)

        # Verify exact ordered matching & original index mapping
        b_keys = [int(cmap[ch]) if use_ints else (cmap[ch], "+") for ch in ref_mid]
        br_keys = [int(cmap[ch]) if use_ints else (cmap[ch], "+") for ch in alt_mid]
        b_lens = [len(nodes[cmap[ch]]) for ch in ref_mid]
        pairs = _ordered_wlcs_pairs(
            list(range(len(ref_mid))),
            list(range(len(alt_mid))),
            b_keys,
            br_keys,
            b_lens,
        )
        assert pairs[:2] == [(1, 1), (2, 2)]  # prefix AA
        assert len(pairs) == 2 + (2 * n_cd - 1)
        for p_k, (i_m, j_m) in enumerate(pairs):
            assert b_keys[i_m] == br_keys[j_m]
            if p_k > 0:
                assert pairs[p_k - 1][0] < i_m and pairs[p_k - 1][1] < j_m
        # Unique X (idx 0 in ref) and Y (idx 0 in alt) + trailing A (last idx in alt) remain unmatched
        matched_i = {i_m for i_m, _ in pairs}
        matched_j = {j_m for _, j_m in pairs}
        assert 0 not in matched_i
        assert 0 not in matched_j
        assert (len(alt_mid) - 1) not in matched_j

    # 2. Mirror U1 input: leading branch-only A after suffix AA trim at n=316 & n=317
    for n_cd in (316, 317):
        ref_mid_m = ("CD" * n_cd) + "AAX"
        alt_mid_m = "A" + ("DC" * n_cd) + "AAY"
        out_m = _run_case(f"u1_mir_{n_cd}", "L" + ref_mid_m + "R", "L" + alt_mid_m + "R")
        dels_m = [r for r in out_m.sv_rows if r["type"] == "DEL"]
        assert len(dels_m) == 1
        exp_x_start = 80 + 2 * n_cd + 160
        assert (dels_m[0]["ref_start"], dels_m[0]["ref_end"]) == (
            exp_x_start,
            exp_x_start + 80,
        )
        unmatched_runs_m, _, _ = _align_shared_step_instances(
            _mk_steps(ref_mid_m),
            _mk_steps(alt_mid_m),
            nodes,
            node_lens=nlens_unit,
        )
        # X at last index of ref_mid_m must be in unmatched_b_runs
        assert any(u_s <= len(ref_mid_m) - 1 < u_e for u_s, u_e in unmatched_runs_m)

    # 3. Ref-only trailing A remaining after prefix AA trim -> both X and trailing A emit DELs
    out_ref_a = _run_case(
        "u1_ref_only_a_317",
        "LXAA" + ("CD" * 317) + "AR",
        "LYAA" + ("DC" * 317) + "R",
    )
    dels_ra = [r for r in out_ref_a.sv_rows if r["type"] == "DEL"]
    assert len(dels_ra) == 2
    assert (dels_ra[0]["ref_start"], dels_ra[0]["ref_end"]) == (80, 160)
    # Matching the rotated interior leaves the final 1 bp D and 80 bp A contiguous.
    assert (dels_ra[1]["ref_start"], dels_ra[1]["ref_end"]) == (953, 1034)
    assert not any(row["type"] == "CNV" for row in out_ref_a.sv_rows)


@pytest.mark.parametrize("use_ints", [False, True])
def test_round4_p1_cnv_equal_copy_observation_and_conflict_resolution(
    tmp_path: Path, use_ints: bool
) -> None:
    """
    U2 (P1): Equal-copy (`k = k_ref`) intact tandem array observations on
    contigs with adjacent deletions/insertions must be retained for active CNV
    loci so single-contig samples call `k_ref`, conflicting multi-contig
    haplotypes resolve to `.`, consistent multi-contig carriers count once, and
    `k = k_ref` alone never triggers a spurious CNV event.
    """
    if use_ints:
        cmap = {"A": "1", "D": "2", "L": "3", "R": "4", "U": "5", "X": "6"}
    else:
        cmap = {k: k for k in ("A", "D", "L", "R", "U", "X")}

    nodes = {
        cmap[ch]: make_complex_seq(80, seed=50 + idx)
        for idx, ch in enumerate("ADLRUX")
    }

    def _build_panel(sub: str, ref_str: str, paths: dict[str, str]) -> tuple[Any, Any]:
        b = SyntheticInputBuilder(tmp_path / f"{sub}_{use_ints}")
        for nid, s in nodes.items():
            b.add_node(nid, s)
        b.set_ref_path("Ref#1#Chr01", [f"{cmap[ch]}+" for ch in ref_str])
        for p_name, p_steps in paths.items():
            b.add_path(p_name, [f"{cmap[ch]}+" for ch in p_steps])
        in_p = b.write()
        _, out_b = run_build(in_p)
        _assert_verified(in_p, out_b)
        return in_p, out_b

    # 1. Exact U2 repro: F (3), H ({3, 2} conflict -> '.'), P (2, adjacent D deleted)
    _, out_u2 = _build_panel(
        "u2_exact",
        "LDAAR",
        {
            "F#1#Chr01": "LDAAAR",
            "H#1#Chr01_c1": "LDAAAR",
            "H#1#Chr01_c2": "LAAR",
            "P#1#Chr01": "LAAR",
        },
    )
    cnvs_u2 = [r for r in out_u2.sv_rows if r["type"] == "CNV"]
    assert len(cnvs_u2) == 1
    ev_u2 = cnvs_u2[0]
    assert out_u2.genotypes[ev_u2["event_id"]] == {
        "Ref#1": "2",
        "F#1": "3",
        "H#1": ".",
        "P#1": "2",
    }
    assert ev_u2["n_called"] == 3
    assert ev_u2["n_carrier"] == 1
    assert f"1:len=240,src=F#1,n=1,unit={cmap['A']}+,k_ref=2,k_alt=3" == ev_u2["alleles"]

    # 2. Consistent two-contig 3-copy carrier + adjacent-insertion k=k_ref + split-array '.'
    _, out_ext = _build_panel(
        "u2_extended",
        "LDAAR",
        {
            "Same#1#Chr01_c1": "LDAAAR",
            "Same#1#Chr01_c2": "LAAAR",
            "Padj#1#Chr01": "LDXAAR",
            "Hadj#1#Chr01_c1": "LDAAAR",
            "Hadj#1#Chr01_c2": "LDXAAR",
            "Psplit#1#Chr01": "LDAXAR",
        },
    )
    cnv_ext = next(r for r in out_ext.sv_rows if r["type"] == "CNV")
    assert out_ext.genotypes[cnv_ext["event_id"]] == {
        "Ref#1": "2",
        "Same#1": "3",
        "Padj#1": "2",
        "Hadj#1": ".",
        "Psplit#1": ".",
    }
    assert cnv_ext["n_carrier"] == 1
    assert cnv_ext["n_called"] == 3

    # 3. Negative control: k=k_ref partial observation alone must NOT emit any CNV event
    _, out_no_cnv = _build_panel(
        "u2_no_cnv",
        "LDAAR",
        {"P#1#Chr01": "LAAR", "Padj#1#Chr01": "LDXAAR"},
    )
    assert [r for r in out_no_cnv.sv_rows if r["type"] == "CNV"] == []

    # 4. Boundary-absorbed k_ref=1 analog: Ref = L D U R, F = L D U U R, P = L U R, H = {L D U U R, L U R}
    _, out_bnd = _build_panel(
        "u2_boundary_kref1",
        "LDUR",
        {
            "F#1#Chr01": "LDUUR",
            "H#1#Chr01_c1": "LDUUR",
            "H#1#Chr01_c2": "LUR",
            "P#1#Chr01": "LUR",
        },
    )
    cnv_bnd = next(r for r in out_bnd.sv_rows if r["type"] == "CNV")
    assert out_bnd.genotypes[cnv_bnd["event_id"]] == {
        "Ref#1": "1",
        "F#1": "2",
        "H#1": ".",
        "P#1": "1",
    }
    assert cnv_bnd["n_carrier"] == 1
    assert cnv_bnd["n_called"] == 3

    # 5. Sub-min_sv_len reference VNTR array (D=5 bp, A=20 bp -> span 45 bp < 50 bp)
    b_sub = SyntheticInputBuilder(tmp_path / f"u2_sub50_{use_ints}")
    b_sub.add_node(cmap["L"], make_complex_seq(80, seed=71))
    b_sub.add_node(cmap["D"], make_complex_seq(5, seed=72))
    b_sub.add_node(cmap["A"], make_complex_seq(20, seed=73))
    b_sub.add_node(cmap["R"], make_complex_seq(80, seed=74))
    b_sub.set_ref_path("Ref#1#Chr01", [f"{cmap[c]}+" for c in "LDAAR"])
    b_sub.add_path("F#1#Chr01", [f"{cmap[c]}+" for c in "LDAAAAAR"])
    b_sub.add_path("H#1#Chr01_c1", [f"{cmap[c]}+" for c in "LDAAAAAR"])
    b_sub.add_path("H#1#Chr01_c2", [f"{cmap[c]}+" for c in "LAAR"])
    b_sub.add_path("P#1#Chr01", [f"{cmap[c]}+" for c in "LAAR"])
    in_sub = b_sub.write()
    _, out_sub = run_build(in_sub)
    _assert_verified(in_sub, out_sub)
    cnv_sub = next(r for r in out_sub.sv_rows if r["type"] == "CNV")
    assert out_sub.genotypes[cnv_sub["event_id"]] == {
        "Ref#1": "2",
        "F#1": "5",
        "H#1": ".",
        "P#1": "2",
    }
    assert cnv_sub["n_carrier"] == 1
    assert cnv_sub["n_called"] == 3


def test_round4_p2_verify_rejects_swapped_reference_and_alt_genotypes(
    tmp_path: Path,
) -> None:
    """
    U3 (P2): `verify_build_outputs` must verify that the reference haplotype's
    genotype column equals `'0'` for binary/INS/CEN_ISLAND events and `k_ref`
    for CNV events across single-chromosome and multi-chromosome outputs.
    """
    from panflat.writers import merge_chromosomes

    nodes = {c: make_complex_seq(80, seed=50 + i) for i, c in enumerate("ADLR")}

    # 1. Single-chromosome INS, CNV, and DEL: valid passes; swapped Ref/Alt fails
    for kind, ref_str, alt_str in [
        ("INS", "LR", "LAR"),
        ("CNV", "LAAR", "LAAAR"),
        ("DEL", "LAR", "LR"),
    ]:
        b = SyntheticInputBuilder(tmp_path / f"u3_{kind}")
        for nid, s in nodes.items():
            b.add_node(nid, s)
        b.set_ref_path("Ref#1#Chr01", [f"{ch}+" for ch in ref_str])
        b.add_path("Alt#1#Chr01", [f"{ch}+" for ch in alt_str])
        inputs = b.write()
        _, out = run_build(inputs)
        _assert_verified(inputs, out)
        assert verify_build_outputs(
            out.prefix, inputs.gfa_path, inputs.ref_fa_path, raise_on_error=False
        ).passed

        orig_gt = out.genotypes_path.read_text(encoding="utf-8")
        lines = orig_gt.splitlines()
        fields = lines[-1].split("\t")
        fields[1], fields[2] = fields[2], fields[1]
        lines[-1] = "\t".join(fields)
        out.genotypes_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        for bp_arg in (inputs.backbone_prefix, None):
            rep_bad = verify_build_outputs(
                out.prefix,
                inputs.gfa_path,
                inputs.ref_fa_path,
                backbone_prefix=bp_arg,
                raise_on_error=False,
            )
            assert not rep_bad.passed, f"{kind} bp={bp_arg} unexpectedly passed"
            assert not rep_bad.invariant_2_passed
            assert any("Ref#1" in err for err in rep_bad.errors)

    # 2. Multi-chromosome `panflat merge` bundle (Chr01 INS + Chr02 CNV)
    b1 = SyntheticInputBuilder(tmp_path / "u3_mc_c1", chrom="Chr01", backbone_prefix="Ref#1#")
    for ch in "ALR":
        b1.add_node(f"c1_{ch}", nodes[ch])
    b1.set_ref_path("Ref#1#Chr01", ["c1_L+", "c1_R+"])
    b1.add_path("Alt#1#Chr01", ["c1_L+", "c1_A+", "c1_R+"])
    in1 = b1.write()
    _, out1 = run_build(in1)

    b2 = SyntheticInputBuilder(tmp_path / "u3_mc_c2", chrom="Chr02", backbone_prefix="Ref#1#")
    for ch in "ALR":
        b2.add_node(f"c2_{ch}", nodes[ch])
    b2.set_ref_path("Ref#1#Chr02", ["c2_L+", "c2_A+", "c2_A+", "c2_R+"])
    b2.add_path("Alt#1#Chr02", ["c2_L+", "c2_A+", "c2_A+", "c2_A+", "c2_R+"])
    in2 = b2.write()
    _, out2 = run_build(in2)

    merged_prefix = tmp_path / "u3_merged"
    merge_chromosomes([out1.prefix, out2.prefix], merged_prefix)

    comb_gfa = tmp_path / "u3_comb.gfa"
    gfa1_lines = in1.gfa_path.read_text(encoding="utf-8").splitlines()
    gfa2_lines = [
        ln
        for ln in in2.gfa_path.read_text(encoding="utf-8").splitlines()
        if not ln.startswith("H\t")
    ]
    comb_gfa.write_text("\n".join(gfa1_lines + gfa2_lines) + "\n", encoding="utf-8")

    comb_fa = tmp_path / "u3_comb.fa"
    comb_fa.write_text(
        in1.ref_fa_path.read_text(encoding="utf-8")
        + in2.ref_fa_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    assert verify_build_outputs(
        merged_prefix, comb_gfa, comb_fa, backbone_prefix="Ref#1#", raise_on_error=False
    ).passed
    assert verify_build_outputs(
        merged_prefix, comb_gfa, comb_fa, raise_on_error=False
    ).passed

    merged_gt_path = Path(f"{merged_prefix}.genotypes.tsv")
    orig_merged_gt = merged_gt_path.read_text(encoding="utf-8")
    m_lines = orig_merged_gt.splitlines()
    assert len(m_lines) == 3  # header + Chr01_INS_1 + Chr02_CNV_1

    for row_idx in (1, 2):
        tampered = list(m_lines)
        cols = tampered[row_idx].split("\t")
        cols[1], cols[2] = cols[2], cols[1]
        tampered[row_idx] = "\t".join(cols)
        merged_gt_path.write_text("\n".join(tampered) + "\n", encoding="utf-8")
        for bp_arg in ("Ref#1#", None):
            rep_m_bad = verify_build_outputs(
                merged_prefix,
                comb_gfa,
                comb_fa,
                backbone_prefix=bp_arg,
                raise_on_error=False,
            )
            assert not rep_m_bad.passed
            assert not rep_m_bad.invariant_2_passed


# ---------------------------------------------------------------------------
# Round-5 Re-audit Regressions (V1-V3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_ints", [False, True])
def test_round5_p1_boundary_cnv_with_adjacent_private_insertions(
    tmp_path: Path, use_ints: bool
) -> None:
    """
    V1 (P1): Boundary-absorbed `1 -> k` (`k >= 2`) tandem CNVs must be
    discovered and genotyped when private insertions sit immediately before
    (`X U U`) or after (`U U X`) or on both sides (`X U U Y`) of the contiguous
    directed array between orthologous outer anchors, while still rejecting
    arrays split internally (`U X U`, `U X U U`).
    """
    if use_ints:
        cmap = {
            "A": "1",
            "B": "2",
            "D": "3",
            "L": "4",
            "R": "5",
            "U": "6",
            "X": "7",
            "Y": "8",
        }
    else:
        cmap = {k: k for k in ("A", "B", "D", "L", "R", "U", "X", "Y")}

    nodes = {
        cmap[ch]: make_complex_seq(80, seed=50 + idx)
        for idx, ch in enumerate("ABDLRUXY")
    }

    def _build_case(
        sub: str,
        ref_str: str,
        samples: dict[str, str],
        extra_args: tuple[str, ...] = (),
    ) -> tuple[Any, Any]:
        b = SyntheticInputBuilder(tmp_path / f"{sub}_{use_ints}")
        for nid, s in nodes.items():
            b.add_node(nid, s)
        b.set_ref_path("Ref#1#Chr01", [f"{cmap[ch]}+" for ch in ref_str])
        for h_name, steps_str in samples.items():
            b.add_path(f"{h_name}#1#Chr01", [f"{cmap[ch]}+" for ch in steps_str])
        in_p = b.write()
        _, out_b = run_build(in_p, extra_args)
        _assert_verified(in_p, out_b)
        return in_p, out_b

    # 1. Standalone Left, standalone Right, and pair (Left + Right without F)
    for label, panel, exp_gt in [
        ("v1_left_only", {"Left": "LDXUUR"}, {"Ref#1": "1", "Left#1": "2"}),
        ("v1_right_only", {"Right": "LDUUXR"}, {"Ref#1": "1", "Right#1": "2"}),
        (
            "v1_pair",
            {"Left": "LDXUUR", "Right": "LDUUXR"},
            {"Ref#1": "1", "Left#1": "2", "Right#1": "2"},
        ),
    ]:
        _, out_p = _build_case(label, "LDUR", panel)
        cnvs_p = [e for e in out_p.sv_rows if e["type"] == "CNV"]
        inss_p = [e for e in out_p.sv_rows if e["type"] == "INS"]
        assert len(cnvs_p) == 1, f"{label}: {out_p.sv_rows}"
        assert len(inss_p) >= 1
        assert (cnvs_p[0]["ref_start"], cnvs_p[0]["ref_end"]) == (160, 240)
        assert out_p.genotypes[cnvs_p[0]["event_id"]] == exp_gt
        assert cnvs_p[0]["n_carrier"] == len(panel)

    # 2. Joint panel: F, Left, Right, Both, Same, Split, Split2 (serial & parallel)
    joint_panel = {
        "F": "LDUUR",
        "Left": "LDXUUR",
        "Right": "LDUUXR",
        "Both": "LDXUUYR",
        "Same": "LDUR",
        "Split": "LDUXUR",
        "Split2": "LDUXUUR",
    }
    _, out_j = _build_case("v1_joint", "LDUR", joint_panel)
    cnvs_j = [e for e in out_j.sv_rows if e["type"] == "CNV"]
    assert len(cnvs_j) == 1
    ev_j = cnvs_j[0]
    assert (ev_j["ref_start"], ev_j["ref_end"]) == (160, 240)
    assert out_j.genotypes[ev_j["event_id"]] == {
        "Ref#1": "1",
        "F#1": "2",
        "Left#1": "2",
        "Right#1": "2",
        "Both#1": "2",
        "Same#1": "1",
        "Split#1": ".",
        "Split2#1": ".",
    }
    assert ev_j["n_carrier"] == 4
    assert ev_j["n_called"] == 6

    _, out_j_par = _build_case(
        "v1_joint_par", "LDUR", joint_panel, extra_args=("--threads", "2")
    )
    assert out_j_par.sv_rows == out_j.sv_rows
    assert out_j_par.genotypes == out_j.genotypes

    # 3. Negative control: Split / Split2 alone emit 0 CNVs
    _, out_split = _build_case(
        "v1_split_only", "LDUR", {"Split": "LDUXUR", "Split2": "LDUXUUR"}
    )
    assert [e for e in out_split.sv_rows if e["type"] == "CNV"] == []

    # 4. Composite 1->2 unit (A A B) with flanking insertions (including 1-copy + flanking X)
    _, out_comp = _build_case(
        "v1_comp_aab",
        "LDAABR",
        {
            "Left": "LDXAABAABR",
            "Right": "LDAABAABXR",
            "OneLeft": "LDXAABR",
            "OneRight": "LDAABXR",
            "Split": "LDAABXAABR",
        },
    )
    cnvs_comp = [e for e in out_comp.sv_rows if e["type"] == "CNV"]
    assert len(cnvs_comp) == 1
    assert (cnvs_comp[0]["ref_start"], cnvs_comp[0]["ref_end"]) == (160, 400)
    assert out_comp.genotypes[cnvs_comp[0]["event_id"]] == {
        "Ref#1": "1",
        "Left#1": "2",
        "Right#1": "2",
        "OneLeft#1": "1",
        "OneRight#1": "1",
        "Split#1": ".",
    }


def test_round5_p2_verify_rejects_unknown_event_chrom_and_heterogeneous_ref_merge(
    tmp_path: Path,
) -> None:
    """
    V2 (P2): `verify_build_outputs` must reject events whose `chrom` in `sv.tsv`
    is not a valid build chromosome (or lacks a resolved reference haplotype),
    preventing unknown-chrom edits from bypassing reference-column checks,
    while supporting multi-chromosome merges with distinct reference haplotypes.
    """
    from panflat.writers import merge_chromosomes

    nodes = {c: make_complex_seq(80, seed=50 + i) for i, c in enumerate("DLRUX")}

    # 1. Exact V2 repro on INS, DEL, CNV: tamper chrom -> NoSuchChrom, then also swap genotypes
    for kind, ref_str, alt_str in [
        ("INS", "LR", "LUR"),
        ("DEL", "LUR", "LR"),
        ("CNV", "LUUR", "LUUUR"),
    ]:
        b = SyntheticInputBuilder(tmp_path / f"v2_{kind}")
        for nid, s in nodes.items():
            b.add_node(nid, s)
        b.set_ref_path("Ref#1#Chr01", [f"{c}+" for c in ref_str])
        b.add_path("Alt#1#Chr01", [f"{c}+" for c in alt_str])
        inputs = b.write()
        _, out = run_build(inputs)
        _assert_verified(inputs, out)

        # Step A: change chrom in sv.tsv to NoSuchChrom
        sv_lines = out.sv_path.read_text(encoding="utf-8").splitlines()
        sv_cols = sv_lines[-1].split("\t")
        sv_cols[0] = "NoSuchChrom"
        sv_lines[-1] = "\t".join(sv_cols)
        out.sv_path.write_text("\n".join(sv_lines) + "\n", encoding="utf-8")
        for bp_arg in (inputs.backbone_prefix, None):
            rep1 = verify_build_outputs(
                out.prefix,
                inputs.gfa_path,
                inputs.ref_fa_path,
                backbone_prefix=bp_arg,
                raise_on_error=False,
            )
            assert not rep1.passed, f"{kind} sv-only bp={bp_arg} unexpectedly passed"
            assert not rep1.invariant_2_passed
            assert any("NoSuchChrom" in err for err in rep1.errors)

        # Step B: also swap Ref#1 and Alt#1 in genotypes.tsv
        gt_lines = out.genotypes_path.read_text(encoding="utf-8").splitlines()
        gt_cols = gt_lines[-1].split("\t")
        gt_cols[1], gt_cols[2] = gt_cols[2], gt_cols[1]
        gt_lines[-1] = "\t".join(gt_cols)
        out.genotypes_path.write_text("\n".join(gt_lines) + "\n", encoding="utf-8")
        for bp_arg in (inputs.backbone_prefix, None):
            rep2 = verify_build_outputs(
                out.prefix,
                inputs.gfa_path,
                inputs.ref_fa_path,
                backbone_prefix=bp_arg,
                raise_on_error=False,
            )
            assert not rep2.passed, f"{kind} sv+gt bp={bp_arg} unexpectedly passed"
            assert not rep2.invariant_2_passed

    # 2. Multi-chromosome merge with distinct reference haplotypes R#1 (Chr01) and S#1 (Chr02)
    b1 = SyntheticInputBuilder(tmp_path / "v2_het_c1", chrom="Chr01", backbone_prefix="R#1#")
    for ch in "LRU":
        b1.add_node(f"c1_{ch}", nodes[ch])
    b1.set_ref_path("R#1#Chr01", ["c1_L+", "c1_R+"])
    b1.add_path("S#1#Chr01", ["c1_L+", "c1_U+", "c1_R+"])
    in1 = b1.write()
    _, out1 = run_build(in1)

    b2 = SyntheticInputBuilder(tmp_path / "v2_het_c2", chrom="Chr02", backbone_prefix="S#1#")
    for ch in "LRU":
        b2.add_node(f"c2_{ch}", nodes[ch])
    b2.set_ref_path("S#1#Chr02", ["c2_L+", "c2_U+", "c2_U+", "c2_R+"])
    b2.add_path("R#1#Chr02", ["c2_L+", "c2_U+", "c2_U+", "c2_U+", "c2_R+"])
    in2 = b2.write()
    _, out2 = run_build(in2)

    het_prefix = tmp_path / "v2_het_merged"
    merge_chromosomes([out1.prefix, out2.prefix], het_prefix)
    comb_gfa = tmp_path / "v2_het_comb.gfa"
    gfa1_l = in1.gfa_path.read_text(encoding="utf-8").splitlines()
    gfa2_l = [
        ln
        for ln in in2.gfa_path.read_text(encoding="utf-8").splitlines()
        if not ln.startswith("H\t")
    ]
    comb_gfa.write_text("\n".join(gfa1_l + gfa2_l) + "\n", encoding="utf-8")
    comb_fa = tmp_path / "v2_het_comb.fa"
    comb_fa.write_text(
        in1.ref_fa_path.read_text(encoding="utf-8")
        + in2.ref_fa_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    rep_het_ok = verify_build_outputs(
        het_prefix, comb_gfa, comb_fa, raise_on_error=False
    )
    assert rep_het_ok.passed, f"Valid heterogeneous merge failed: {rep_het_ok.errors}"

    het_sv_path = Path(f"{het_prefix}.sv.tsv")
    orig_het_sv = het_sv_path.read_text(encoding="utf-8")
    bad_het_sv = orig_het_sv.replace("Chr01\t", "NoSuchChrom\t", 1)
    het_sv_path.write_text(bad_het_sv, encoding="utf-8")
    rep_het_bad = verify_build_outputs(
        het_prefix, comb_gfa, comb_fa, raise_on_error=False
    )
    assert not rep_het_bad.passed
    assert any("NoSuchChrom" in err for err in rep_het_bad.errors)


def test_round5_perf_ordered_wlcs_linear_time_on_sparse_cascading_trim() -> None:
    """
    V3 (Performance): `_ordered_wlcs_pairs` must reduce prefix/suffix matches
    and single-sided residual keys in O(n + m) time rather than quadratic
    repeated slicing, matching all 2n reference steps on `2x vs 3x` runs fast.
    """
    from statistics import median
    from time import perf_counter
    from panflat.linearizer import _fenwick_wlcs_pairs, _ordered_wlcs_pairs

    medians_ms: dict[int, float] = {}
    for n in (500, 1000, 2000, 4000):
        a = [i for i in range(n) for _ in range(2)]
        b = [i for i in range(n) for _ in range(3)]
        weights = [1] * len(a)
        samples: list[float] = []
        for _ in range(3):
            t0 = perf_counter()
            pairs = _ordered_wlcs_pairs(
                range(len(a)), range(len(b)), a, b, weights
            )
            samples.append((perf_counter() - t0) * 1000.0)
            assert len(pairs) == len(a)
            assert all(a[i] == b[j] for i, j in pairs)
            for idx_p in range(1, len(pairs)):
                assert (
                    pairs[idx_p - 1][0] < pairs[idx_p][0]
                    and pairs[idx_p - 1][1] < pairs[idx_p][1]
                )
        medians_ms[n] = median(samples)

    # Previously ~494 ms at n=4000 (~16x n=1000); O(n+m) reduction runs in a few ms
    assert medians_ms[4000] < 40.0, f"Too slow at n=4000: {medians_ms}"

    # Randomized parity check against _fenwick_wlcs_pairs with dead keys + cascading trims
    rng = random.Random(20261211)
    for _ in range(200):
        a_seq = [rng.randint(0, 9) for _ in range(rng.randint(1, 35))]
        b_seq = [rng.randint(0, 9) for _ in range(rng.randint(1, 35))]
        w_map = {k: rng.randint(1, 25) for k in range(10)}
        w_seq = [w_map[k] for k in a_seq]
        p_ord = _ordered_wlcs_pairs(
            list(range(len(a_seq))), list(range(len(b_seq))), a_seq, b_seq, w_seq
        )
        p_fen = _fenwick_wlcs_pairs(
            list(range(len(a_seq))), list(range(len(b_seq))), a_seq, b_seq, w_seq
        )
        assert sum(w_seq[i] for i, _ in p_ord) == sum(w_seq[i] for i, _ in p_fen)


# ---------------------------------------------------------------------------
# Round-6 Re-audit Regressions (W1-W3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_ints", [False, True])
def test_round6_p1_boundary_cnv_when_adjacent_ref_anchor_deleted(
    tmp_path: Path, use_ints: bool
) -> None:
    """
    W1 (P1): When the direct flanking reference node (`D`) adjacent to a 1-copy
    unit (`U` or composite `A A B`) is deleted (`L D U R -> L U U R`), both
    event discovery and active-locus genotyping must expand to the nearest
    comparable forward-chain outer anchors (`L, R`), emitting both `DEL` and
    `CNV` (`P=2`) while preserving `.` when multiple `U` loci exist inside the
    expanded span (`L U A U B R -> L U U U B R`).
    """
    if use_ints:
        cmap = {
            "A": "1",
            "B": "2",
            "D": "3",
            "L": "4",
            "R": "5",
            "U": "6",
            "X": "7",
        }
    else:
        cmap = {k: k for k in ("A", "B", "D", "L", "R", "U", "X")}

    nodes = {
        cmap[ch]: make_complex_seq(80, seed=50 + idx)
        for idx, ch in enumerate("ABDLRUX")
    }

    def _build_case(
        sub: str,
        ref_str: str,
        samples: dict[str, str],
        extra_args: tuple[str, ...] = (),
    ) -> tuple[Any, Any]:
        b = SyntheticInputBuilder(tmp_path / f"{sub}_{use_ints}")
        for nid, s in nodes.items():
            b.add_node(nid, s)
        b.set_ref_path("Ref#1#Chr01", [f"{cmap[ch]}+" for ch in ref_str])
        for h_name, steps_str in samples.items():
            b.add_path(f"{h_name}#1#Chr01", [f"{cmap[ch]}+" for ch in steps_str])
        in_p = b.write()
        _, out_b = run_build(in_p, extra_args)
        _assert_verified(in_p, out_b)
        return in_p, out_b

    # 1. Standalone P = L U U R on Ref = L D U R -> emits BOTH DEL [80, 160) and CNV [160, 240)
    _, out_single = _build_case("w1_single", "LDUR", {"P": "LUUR"})
    assert [(e["type"], e["ref_start"], e["ref_end"]) for e in out_single.sv_rows] == [
        ("DEL", 80, 160),
        ("CNV", 160, 240),
    ]
    del_s, cnv_s = out_single.sv_rows
    assert out_single.genotypes[del_s["event_id"]] == {"Ref#1": "0", "P#1": "1"}
    assert out_single.genotypes[cnv_s["event_id"]] == {"Ref#1": "1", "P#1": "2"}

    # 2. Exact W1 joint panel (serial & parallel)
    joint_panel = {
        "F": "LDUUR",
        "P": "LUUR",
        "Control": "LUR",
        "Split": "LUXUR",
    }
    _, out_joint = _build_case("w1_joint", "LDUR", joint_panel)
    cnvs_j = [e for e in out_joint.sv_rows if e["type"] == "CNV"]
    dels_j = [e for e in out_joint.sv_rows if e["type"] == "DEL"]
    assert len(cnvs_j) == 1
    assert len(dels_j) == 1
    assert (dels_j[0]["ref_start"], dels_j[0]["ref_end"]) == (80, 160)
    assert (cnvs_j[0]["ref_start"], cnvs_j[0]["ref_end"]) == (160, 240)
    assert out_joint.genotypes[cnvs_j[0]["event_id"]] == {
        "Ref#1": "1",
        "F#1": "2",
        "P#1": "2",
        "Control#1": "1",
        "Split#1": ".",
    }
    assert cnvs_j[0]["n_carrier"] == 2
    assert cnvs_j[0]["n_called"] == 4

    _, out_joint_par = _build_case(
        "w1_joint_par", "LDUR", joint_panel, extra_args=("--threads", "2")
    )
    assert out_joint_par.sv_rows == out_joint.sv_rows
    assert out_joint_par.genotypes == out_joint.genotypes

    # 3. Symmetric right-anchor deletion: Ref = L U D R, P = L U U R
    _, out_right_s = _build_case("w1_right_single", "LUDR", {"P": "LUUR"})
    assert [(e["type"], e["ref_start"], e["ref_end"]) for e in out_right_s.sv_rows] == [
        ("CNV", 80, 160),
        ("DEL", 160, 240),
    ]
    assert out_right_s.genotypes[out_right_s.sv_rows[0]["event_id"]] == {
        "Ref#1": "1",
        "P#1": "2",
    }

    _, out_right_j = _build_case(
        "w1_right_joint",
        "LUDR",
        {"F": "LUUDR", "P": "LUUR", "Control": "LUR", "Split": "LUXUR"},
    )
    cnvs_rj = [e for e in out_right_j.sv_rows if e["type"] == "CNV"]
    assert len(cnvs_rj) == 1
    assert out_right_j.genotypes[cnvs_rj[0]["event_id"]] == {
        "Ref#1": "1",
        "F#1": "2",
        "P#1": "2",
        "Control#1": "1",
        "Split#1": ".",
    }

    # 4. Composite unit Ref = L D A A B R with P = L A A B A A B R (standalone & joint)
    _, out_comp_s = _build_case("w1_comp_single", "LDAABR", {"P": "LAABAABR"})
    assert [(e["type"], e["ref_start"], e["ref_end"]) for e in out_comp_s.sv_rows] == [
        ("DEL", 80, 160),
        ("CNV", 160, 400),
    ]
    assert out_comp_s.genotypes[out_comp_s.sv_rows[1]["event_id"]] == {
        "Ref#1": "1",
        "P#1": "2",
    }

    _, out_comp_j = _build_case(
        "w1_comp_joint",
        "LDAABR",
        {"F": "LDAABAABR", "P": "LAABAABR", "Control": "LAABR"},
    )
    cnvs_cj = [e for e in out_comp_j.sv_rows if e["type"] == "CNV"]
    assert len(cnvs_cj) == 1
    assert out_comp_j.genotypes[cnvs_cj[0]["event_id"]] == {
        "Ref#1": "1",
        "F#1": "2",
        "P#1": "2",
        "Control#1": "1",
    }
    assert cnvs_cj[0]["n_carrier"] == 2

    # 5. Ambiguity negative control: Ref = L U A U B R, deleting separator A merges two U loci
    _, out_amb = _build_case(
        "w1_amb_two_u",
        "LUAUBR",
        {"F1": "LUUAUBR", "F2": "LUAUUBR", "Amb": "LUUUBR"},
    )
    cnvs_amb = [e for e in out_amb.sv_rows if e["type"] == "CNV"]
    assert len(cnvs_amb) == 2
    for ev_a in cnvs_amb:
        assert out_amb.genotypes[ev_a["event_id"]]["Amb#1"] == "."

    # 6. Base-conservation symmetry when seq(D) == seq(U): extra U claimed by 1->2 CNV
    #    must NOT be double-counted to cancel DEL D on either LDUR or LUDR
    for sym_lbl, sym_ref, exp_evs in [
        ("ldur_hom", "LDUR", [("DEL", 80, 160), ("CNV", 160, 240)]),
        ("ludr_hom", "LUDR", [("CNV", 80, 160), ("DEL", 160, 240)]),
    ]:
        b_sym = SyntheticInputBuilder(tmp_path / f"w1_{sym_lbl}_{use_ints}")
        b_sym.add_node(cmap["L"], nodes[cmap["L"]])
        b_sym.add_node(cmap["D"], nodes[cmap["U"]])
        b_sym.add_node(cmap["U"], nodes[cmap["U"]])
        b_sym.add_node(cmap["R"], nodes[cmap["R"]])
        b_sym.set_ref_path("Ref#1#Chr01", [f"{cmap[ch]}+" for ch in sym_ref])
        b_sym.add_path("P#1#Chr01", [f"{cmap[ch]}+" for ch in "LUUR"])
        in_sym = b_sym.write()
        _, out_sym = run_build(in_sym)
        _assert_verified(in_sym, out_sym)
        assert [
            (e["type"], e["ref_start"], e["ref_end"]) for e in out_sym.sv_rows
        ] == exp_evs


def test_round6_p2_verify_rejects_cross_chrom_event_id_mismatch(
    tmp_path: Path,
) -> None:
    """
    W2 (P2): `verify_build_outputs` must enforce `<chrom>_<type>_<seq>` on
    every `sv.tsv` row so moving a `DEL` or `CNV` row to another valid
    chromosome sharing the same reference haplotype is rejected, including
    when chromosome names and event types contain underscores.
    """
    from panflat.writers import merge_chromosomes

    def _build_chrom(
        sub: str, chrom: str, ref: str, samples: dict[str, str]
    ) -> tuple[Any, Any]:
        g = SyntheticInputBuilder(
            tmp_path / sub, chrom=chrom, backbone_prefix="Ref#1#"
        )
        for i, c in enumerate("DLRUX"):
            g.add_node(f"{chrom}_{c}", make_complex_seq(80, 50 + i))
        g.set_ref_path(f"Ref#1#{chrom}", [f"{chrom}_{c}+" for c in ref])
        for h, p_str in samples.items():
            g.add_path(f"{h}#1#{chrom}", [f"{chrom}_{c}+" for c in p_str])
        in_c = g.write()
        _, out_c = run_build(in_c)
        return in_c, out_c

    a, oa = _build_chrom("w2_c1", "Chr01", "LUR", {"Alt": "LR"})
    b, ob = _build_chrom("w2_c2", "Chr02", "LUUR", {"Alt": "LUUUR"})
    merged_p = tmp_path / "w2_merged"
    merge_chromosomes([oa.prefix, ob.prefix], merged_p)

    comb_gfa = tmp_path / "w2_both.gfa"
    second_lines = [
        s
        for s in b.gfa_path.read_text(encoding="utf-8").splitlines()
        if not s.startswith("H\t")
    ]
    comb_gfa.write_text(
        "\n".join(
            a.gfa_path.read_text(encoding="utf-8").splitlines() + second_lines
        )
        + "\n",
        encoding="utf-8",
    )
    comb_fa = tmp_path / "w2_both.fa"
    comb_fa.write_text(
        a.ref_fa_path.read_text(encoding="utf-8")
        + b.ref_fa_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    for bp in (None, "Ref#1#"):
        rep_ok = verify_build_outputs(
            merged_p, comb_gfa, comb_fa, backbone_prefix=bp, raise_on_error=False
        )
        assert rep_ok.passed, f"Valid merged failed ({bp}): {rep_ok.errors}"

    sv_file = Path(f"{merged_p}.sv.tsv")
    original = sv_file.read_text(encoding="utf-8").splitlines()
    for row_idx in (1, 2):
        lines = original.copy()
        cols = lines[row_idx].split("\t")
        cols[0] = "Chr02" if cols[0] == "Chr01" else "Chr01"
        lines[row_idx] = "\t".join(cols)
        sv_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        for bp in (None, "Ref#1#"):
            rep_bad = verify_build_outputs(
                merged_p,
                comb_gfa,
                comb_fa,
                backbone_prefix=bp,
                raise_on_error=False,
            )
            assert not rep_bad.passed, f"row={row_idx}, bp={bp} unexpectedly passed"
            assert not rep_bad.invariant_2_passed

    # Underscore-containing chromosome name (`Chr_01_A`) + underscore event type (`INV_DISPLACED`)
    g_u = SyntheticInputBuilder(
        tmp_path / "w2_under", chrom="Chr_01_A", backbone_prefix="Ref#1#"
    )
    for i, c in enumerate("LRU"):
        g_u.add_node(c, make_complex_seq(80, 90 + i))
    g_u.set_ref_path("Ref#1#Chr_01_A", ["L+", "U+", "R+"])
    g_u.add_path("Alt#1#Chr_01_A", ["L+", "U+", "U-", "R+"])
    in_u = g_u.write()
    _, out_u = run_build(in_u)
    assert out_u.sv_rows[0]["event_id"] == "Chr_01_A_INV_DISPLACED_1"
    _assert_verified(in_u, out_u)


def test_round6_p2_verify_rejects_orphan_or_mismatched_insert_piece_event_id(
    tmp_path: Path,
) -> None:
    """
    W3 (P2): `verify_build_outputs` must verify that every `inserts.tsv` piece
    references a declared insertion-bearing `event_id` (`INS` or `CEN_ISLAND`)
    in `sv.tsv` with matching chromosome and pan coordinates, while accepting
    valid `INS` and `CEN_ISLAND` outputs.
    """
    nodes = {c: make_complex_seq(80, seed=50 + i) for i, c in enumerate("DLRUXY")}

    # 1. Exact W3 repro: single INS piece event_id changed to undeclared Chr01_INS_999
    b1 = SyntheticInputBuilder(tmp_path / "w3_ins")
    for ch in "LRU":
        b1.add_node(ch, nodes[ch])
    b1.set_ref_path("Ref#1#Chr01", ["L+", "R+"])
    b1.add_path("Alt#1#Chr01", ["L+", "U+", "R+"])
    in1 = b1.write()
    _, out1 = run_build(in1)
    _assert_verified(in1, out1)

    orig_pieces1 = out1.inserts_path.read_text(encoding="utf-8")
    assert "Chr01_INS_1" in orig_pieces1
    out1.inserts_path.write_text(
        orig_pieces1.replace("Chr01_INS_1", "Chr01_INS_999"), encoding="utf-8"
    )
    rep_orphan = verify_build_outputs(
        out1.prefix,
        in1.gfa_path,
        in1.ref_fa_path,
        backbone_prefix=in1.backbone_prefix,
        raise_on_error=False,
    )
    assert not rep_orphan.passed
    assert not rep_orphan.invariant_2_passed
    assert any("Chr01_INS_999" in err for err in rep_orphan.errors)

    # 2. Piece pointing to an existing DEL event on the same chromosome -> rejected
    b2 = SyntheticInputBuilder(tmp_path / "w3_ins_plus_del")
    for ch in "DLRU":
        b2.add_node(ch, nodes[ch])
    b2.set_ref_path("Ref#1#Chr01", ["L+", "D+", "R+"])
    b2.add_path("Alt#1#Chr01", ["L+", "U+", "R+"])
    in2 = b2.write()
    _, out2 = run_build(in2)
    _assert_verified(in2, out2)
    orig_pieces2 = out2.inserts_path.read_text(encoding="utf-8")
    out2.inserts_path.write_text(
        orig_pieces2.replace("Chr01_INS_1", "Chr01_DEL_1"), encoding="utf-8"
    )
    rep_wrong_type = verify_build_outputs(
        out2.prefix,
        in2.gfa_path,
        in2.ref_fa_path,
        backbone_prefix=in2.backbone_prefix,
        raise_on_error=False,
    )
    assert not rep_wrong_type.passed
    assert not rep_wrong_type.invariant_2_passed

    # 3. Two-INS build: reassign Chr01_INS_2 piece to Chr01_INS_1 -> rejected
    b3 = SyntheticInputBuilder(tmp_path / "w3_two_ins")
    for ch in "DLRXY":
        b3.add_node(ch, nodes[ch])
    b3.set_ref_path("Ref#1#Chr01", ["L+", "D+", "R+"])
    b3.add_path("Alt#1#Chr01", ["L+", "X+", "D+", "Y+", "R+"])
    in3 = b3.write()
    _, out3 = run_build(in3)
    _assert_verified(in3, out3)
    orig_pieces3 = out3.inserts_path.read_text(encoding="utf-8")
    assert "Chr01_INS_2" in orig_pieces3
    out3.inserts_path.write_text(
        orig_pieces3.replace("Chr01_INS_2", "Chr01_INS_1"), encoding="utf-8"
    )
    rep_reassigned = verify_build_outputs(
        out3.prefix,
        in3.gfa_path,
        in3.ref_fa_path,
        backbone_prefix=in3.backbone_prefix,
        raise_on_error=False,
    )
    assert not rep_reassigned.passed
    assert not rep_reassigned.invariant_2_passed

    # 4. Positive control: CEN_ISLAND piece passes verify_build_outputs
    b_cen = SyntheticInputBuilder(tmp_path / "w3_cen_ok")
    b_cen.add_node("L", make_complex_seq(200, seed=141))
    b_cen.add_node("C", make_complex_seq(200, seed=142))
    b_cen.add_node("R", make_complex_seq(200, seed=143))
    b_cen.add_node("I", make_complex_seq(600, seed=144))
    b_cen.set_ref_path("Ref#1#Chr01", ["L+", "C+", "R+"])
    b_cen.add_path("Alt#1#Chr01", ["L+", "C+", "I+", "R+"])
    b_cen.add_bed_region(210, 390, "cen1")
    in_cen = b_cen.write()
    _, out_cen = run_build(
        in_cen, extra_args=("--centromere-mode", "extract-islands")
    )
    assert any(r["type"] == "CEN_ISLAND" for r in out_cen.sv_rows)
    _assert_verified(in_cen, out_cen)
