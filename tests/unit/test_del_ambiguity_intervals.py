import pickle
from pathlib import Path

import pytest

from panflat.gfa_io import load_and_validate_inputs
from panflat.linearizer import (
    _solve_window_fallback_on_slices,
    run_chromosome_pipeline,
)
from panflat.local_sv_solver import run_shadow_comparison_on_graph
from panflat.models import BuildConfig
from tests.e2e.helpers import SyntheticInputBuilder, make_complex_seq


def test_del_ambiguity_is_scoped_to_non_preserved_bases(tmp_path):
    b = SyntheticInputBuilder(tmp_path)
    shared = make_complex_seq(80, 987)
    for i, node in enumerate("LABXUR"):
        b.add_node(node, shared if node in "ABX" else make_complex_seq(80, 100 + i))

    def path(s):
        return [x + "+" for x in s]

    b.set_ref_path("Ref#1#Chr01", path("LABUUR"))
    b.add_path("Alt#1#Chr01", path("LXUUR"))
    b.add_path("Del#1#Chr01", path("LABR"))
    b.add_path("Overlap#1#Chr01", path("LUUR"))
    inputs = b.write()
    cfg = BuildConfig(
        gfa=str(inputs.gfa_path),
        ref_fa=str(inputs.ref_fa_path),
        backbone_prefix=inputs.backbone_prefix,
        out_prefix=str(inputs.out_prefix),
    )
    graph = load_and_validate_inputs(cfg)
    prod = run_chromosome_pipeline(graph, cfg)
    shadow = run_shadow_comparison_on_graph(graph, cfg, prod_result=prod)
    for events in (prod.sv_events, shadow.shadow_del_events):
        dels = {
            (e.ref_start, e.ref_end): e
            for e in events
            if getattr(e, "event_type", "DEL") == "DEL"
        }
        assert dels[(240, 400)].genotypes["Ref#1"] == "0"
        assert dels[(240, 400)].genotypes["Alt#1"] == "0"
        assert dels[(240, 400)].genotypes["Del#1"] == "1"
        assert dels[(80, 240)].genotypes["Alt#1"] == "."
        assert dels[(80, 240)].genotypes["Overlap#1"] == "1"


def _build_budget_trigger_scenario(trigger: str):
    if trigger == "phase_index_limit":
        p_block = [f"P{i}" for i in range(513)]
        ref_win = ["D", "C", "C"] + p_block * 3
        carrier_win = ["C", "C", "C"] + p_block * 3
        unk_win = p_block * 2 + ["P0", "C", "C"]
        exp_target_unit = (("C", "+"),)
        exp_ref_k = "2"
        exp_car_k = "3"
        exp_stop = "phase_index_limit"
        exp_partial = False
    elif trigger == "unit_pair_limit":
        ref_win = (
            ["D"]
            + [x for i in range(32) for x in ("A", "A", f"rs{i}")]
            + ["C", "C"]
            + [x for i in range(32, 65) for x in ("A", "A", f"rs{i}")]
        )
        carrier_win = (
            [x for i in range(32) for x in ("A", "A", f"rs{i}")]
            + ["C", "C", "C"]
            + [x for i in range(32, 65) for x in ("A", "A", f"rs{i}")]
        )
        unk_win = ["C", "C"] + [
            x for i in range(65) for x in ("A", "A", "A", f"as{i}")
        ]
        exp_target_unit = (("C", "+"),)
        exp_ref_k = "2"
        exp_car_k = "3"
        exp_stop = "unit_pair_limit"
        exp_partial = False
    elif trigger == "macro_edge_limit":
        ref_win = ["D"]
        carrier_win = []
        unk_win = []
        for cyc in range(5):
            if cyc == 2:
                ref_win.extend(["C", "C"])
                carrier_win.extend(["C", "C", "C"])
            for c in range(5):
                ref_win.extend([f"U{c}", f"U{c}", f"rs_{cyc}_{c}"])
                carrier_win.extend([f"U{c}", f"U{c}", f"rs_{cyc}_{c}"])
                alt_c = 4 - c
                unk_win.extend([f"U{alt_c}", f"U{alt_c}", f"as_{cyc}_{c}"])
        unk_win.extend(["C", "C"])
        exp_target_unit = (("C", "+"),)
        exp_ref_k = "2"
        exp_car_k = "3"
        exp_stop = "macro_edge_limit"
        exp_partial = False
    elif trigger == "macro_path_limit":
        ref_win = ["D"] + [
            x for i in range(8) for x in (f"F{i}", f"F{i}", f"G{i}", f"G{i}", f"rs{i}")
        ]
        carrier_win = [
            "F0",
            "F0",
            "G0",
            "G0",
            "rs0",
            "F1",
            "F1",
            "F1",
            "G1",
            "G1",
            "rs1",
        ] + [
            x for i in range(2, 8) for x in (f"F{i}", f"F{i}", f"G{i}", f"G{i}", f"rs{i}")
        ]
        unk_win = [
            x
            for i in range(8)
            for x in (f"G{i}", f"G{i}", f"G{i}", f"F{i}", f"F{i}", f"F{i}", f"as{i}")
        ]
        exp_target_unit = (("F1", "+"),)
        exp_ref_k = "2"
        exp_car_k = "3"
        exp_stop = "macro_path_limit"
        exp_partial = True
    elif trigger == "step_edge_limit":
        ref_win = ["D"]
        carrier_win = []
        unk_win = []
        for i in range(18):
            if i == 9:
                ref_win.extend(["B", f"Zr{i}", "C", "C", f"K{i}", f"K{i}"])
                carrier_win.extend(["B", f"Zr{i}", "C", "C", "C", f"K{i}", f"K{i}"])
                unk_win.extend([f"Zq{i}", "C", "C", f"K{i}", f"K{i}", f"K{i}", "B", f"Zq{i}b"])
            else:
                ref_win.extend(["B", f"Zr{i}", f"K{i}", f"K{i}"])
                carrier_win.extend(["B", f"Zr{i}", f"K{i}", f"K{i}"])
                unk_win.extend(["B", f"Zq{i}", f"K{i}", f"K{i}", f"K{i}"])
        exp_target_unit = (("C", "+"),)
        exp_ref_k = "2"
        exp_car_k = "3"
        exp_stop = "step_edge_limit"
        exp_partial = True
    else:
        raise ValueError(f"Unknown trigger: {trigger}")

    ref_full = ["L", *ref_win, "M", "E", "E", "R"]
    carrier_full = ["L", *carrier_win, "M", "E", "E", "R"]
    reflike_full = list(ref_full)
    unk_full = ["L", *unk_win, "M", "E", "E", "E", "R"]
    all_nodes = sorted(set(ref_full + carrier_full + reflike_full + unk_full))
    return (
        ref_full,
        carrier_full,
        reflike_full,
        unk_full,
        all_nodes,
        ref_win,
        unk_win,
        exp_target_unit,
        exp_ref_k,
        exp_car_k,
        exp_stop,
        exp_partial,
    )


@pytest.mark.parametrize(
    "trigger",
    [
        "phase_index_limit",
        "unit_pair_limit",
        "macro_edge_limit",
        "macro_path_limit",
        "step_edge_limit",
    ],
)
def test_unknown_overlap_is_not_reference(tmp_path: Path, trigger: str) -> None:
    (
        ref_full,
        carrier_full,
        reflike_full,
        unk_full,
        all_nodes,
        ref_win,
        unk_win,
        exp_target_unit,
        exp_ref_k,
        exp_car_k,
        exp_stop,
        exp_partial,
    ) = _build_budget_trigger_scenario(trigger)

    b = SyntheticInputBuilder(tmp_path / trigger)
    for idx, nid in enumerate(all_nodes):
        b.add_node(nid, make_complex_seq(80, 6100 + idx))
    b.set_ref_path("Ref#1#Chr01", [f"{n}+" for n in ref_full])
    b.add_path("Carrier#1#Chr01", [f"{n}+" for n in carrier_full])
    b.add_path("RefLike#1#Chr01", [f"{n}+" for n in reflike_full])
    b.add_path("Unknown#1#Chr01", [f"{n}+" for n in unk_full])
    inputs = b.write(f"unk_{trigger}")
    cfg = BuildConfig(
        gfa=str(inputs.gfa_path),
        ref_fa=str(inputs.ref_fa_path),
        backbone_prefix=inputs.backbone_prefix,
        out_prefix=str(inputs.out_prefix),
    )
    graph = load_and_validate_inputs(cfg)

    m_pos = ref_full.index("M")
    unk_m_pos = unk_full.index("M")
    sw_direct = _solve_window_fallback_on_slices(
        r_slice=graph.ref_fragment.steps[1:m_pos],
        b_slice=next(
            f for f in graph.alt_fragments if f.hap_id == "Unknown#1"
        ).steps[1:unk_m_pos],
        anc_l_w=0,
        anc_r_w=m_pos,
        kept_tup=(0,),
        is_single_full=True,
        mh_w=False,
        fb_reason="test_trigger",
        graph=graph,
        config=cfg,
    )
    assert sw_direct.fallback_reason == "test_trigger"
    assert sw_direct.solve_status == ("partial" if exp_partial else "unresolved")
    assert exp_stop in sw_direct.fallback_stop_reasons
    assert sw_direct.unknown_ref_rank_spans
    assert sw_direct.unknown_query_rank_spans
    assert sw_direct.unknown_ref_bp_ivs
    assert sw_direct.del_consensus_suspended is True
    assert sw_direct.optimal_score is None
    assert sw_direct.n_optimal_paths == 0
    assert pickle.loads(pickle.dumps(sw_direct)) == sw_direct

    prod = run_chromosome_pipeline(graph, cfg)
    d_start, d_end = graph.ref_step_ranges[1]
    dels = [
        e
        for e in prod.sv_events
        if e.event_type == "DEL" and e.ref_start == d_start and e.ref_end == d_end
    ]
    assert len(dels) == 1
    assert dels[0].genotypes == {
        "Ref#1": "0",
        "Carrier#1": "1",
        "RefLike#1": "0",
        "Unknown#1": ".",
    }
    assert dels[0].n_called == 3
    assert dels[0].n_carrier == 1

    target_unit_str = ",".join(f"{n}{o}" for n, o in exp_target_unit)
    target_cnvs = [
        e
        for e in prod.sv_events
        if e.event_type == "CNV" and f"unit={target_unit_str}," in e.alleles_str
    ]
    assert len(target_cnvs) == 1
    assert target_cnvs[0].genotypes["Ref#1"] == exp_ref_k
    assert target_cnvs[0].genotypes["Carrier#1"] == exp_car_k
    assert target_cnvs[0].genotypes["RefLike#1"] == exp_ref_k
    assert target_cnvs[0].genotypes["Unknown#1"] == "."
    assert target_cnvs[0].n_called == 3

    e_cnvs = [
        e
        for e in prod.sv_events
        if e.event_type == "CNV" and "unit=E+," in e.alleles_str
    ]
    assert len(e_cnvs) == 1
    assert e_cnvs[0].genotypes == {
        "Ref#1": "2",
        "Carrier#1": "2",
        "RefLike#1": "2",
        "Unknown#1": "3",
    }
    assert e_cnvs[0].n_called == 4
    assert e_cnvs[0].n_carrier == 1
    for ur in prod.unresolved_records:
        assert exp_stop not in ur.reason
        assert "solve_status" not in ur.reason


def test_multicontig_haplotype_unknown_and_conflict(tmp_path: Path) -> None:
    (
        ref_full,
        carrier_full,
        reflike_full,
        unk_full,
        all_nodes,
        _,
        _,
        exp_target_unit,
        exp_ref_k,
        exp_car_k,
        _,
        _,
    ) = _build_budget_trigger_scenario("unit_pair_limit")

    b = SyntheticInputBuilder(tmp_path / "multicontig")
    for idx, nid in enumerate(all_nodes):
        b.add_node(nid, make_complex_seq(80, 6200 + idx))
    b.set_ref_path("Ref#1#Chr01", [f"{n}+" for n in ref_full])
    b.add_path("Carrier#1#Chr01", [f"{n}+" for n in carrier_full])
    # HapA: one incomplete contig (.) + one clean ref contig -> ref
    b.add_path("HapA#1#ctg1", [f"{n}+" for n in unk_full])
    b.add_path("HapA#1#ctg2", [f"{n}+" for n in reflike_full])
    # HapB: two incomplete contigs (. + .) -> .
    b.add_path("HapB#1#ctg1", [f"{n}+" for n in unk_full])
    b.add_path("HapB#1#ctg2", [f"{n}+" for n in unk_full])
    # HapC: one clean alt contig + one clean ref contig -> conflict -> .
    b.add_path("HapC#1#ctg1", [f"{n}+" for n in carrier_full])
    b.add_path("HapC#1#ctg2", [f"{n}+" for n in reflike_full])

    inputs = b.write("multicontig_unk")
    cfg = BuildConfig(
        gfa=str(inputs.gfa_path),
        ref_fa=str(inputs.ref_fa_path),
        backbone_prefix=inputs.backbone_prefix,
        out_prefix=str(inputs.out_prefix),
    )
    graph = load_and_validate_inputs(cfg)
    prod = run_chromosome_pipeline(graph, cfg)

    d_start, d_end = graph.ref_step_ranges[1]
    dels = [
        e
        for e in prod.sv_events
        if e.event_type == "DEL" and e.ref_start == d_start and e.ref_end == d_end
    ]
    assert len(dels) == 1
    assert dels[0].genotypes == {
        "Ref#1": "0",
        "Carrier#1": "1",
        "HapA#1": "0",
        "HapB#1": ".",
        "HapC#1": ".",
    }
    assert dels[0].n_called == 3
    assert dels[0].n_carrier == 1

    target_unit_str = ",".join(f"{n}{o}" for n, o in exp_target_unit)
    cnvs = [
        e
        for e in prod.sv_events
        if e.event_type == "CNV" and f"unit={target_unit_str}," in e.alleles_str
    ]
    assert len(cnvs) == 1
    assert cnvs[0].genotypes == {
        "Ref#1": exp_ref_k,
        "Carrier#1": exp_car_k,
        "HapA#1": exp_ref_k,
        "HapB#1": ".",
        "HapC#1": ".",
    }
    assert cnvs[0].n_called == 3
    assert cnvs[0].n_carrier == 1


def test_unknown_propagation_multicore_determinism(tmp_path: Path) -> None:
    (
        ref_full,
        carrier_full,
        reflike_full,
        unk_full,
        all_nodes,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
    ) = _build_budget_trigger_scenario("macro_path_limit")

    b = SyntheticInputBuilder(tmp_path / "multicore_det")
    for idx, nid in enumerate(all_nodes):
        b.add_node(nid, make_complex_seq(80, 6300 + idx))
    b.set_ref_path("Ref#1#Chr01", [f"{n}+" for n in ref_full])
    b.add_path("Carrier#1#Chr01", [f"{n}+" for n in carrier_full])
    b.add_path("RefLike#1#Chr01", [f"{n}+" for n in reflike_full])
    b.add_path("Unknown#1#Chr01", [f"{n}+" for n in unk_full])
    inputs = b.write("det_unk")

    cfg1 = BuildConfig(
        gfa=str(inputs.gfa_path),
        ref_fa=str(inputs.ref_fa_path),
        backbone_prefix=inputs.backbone_prefix,
        out_prefix=str(tmp_path / "out1"),
        threads=1,
    )
    cfg2 = BuildConfig(
        gfa=str(inputs.gfa_path),
        ref_fa=str(inputs.ref_fa_path),
        backbone_prefix=inputs.backbone_prefix,
        out_prefix=str(tmp_path / "out2"),
        threads=2,
    )
    g1 = load_and_validate_inputs(cfg1)
    g2 = load_and_validate_inputs(cfg2)
    res1 = run_chromosome_pipeline(g1, cfg1)
    res2 = run_chromosome_pipeline(g2, cfg2)

    assert [
        (e.event_type, e.ref_start, e.ref_end, e.alleles_str, e.genotypes, e.n_carrier, e.n_called)
        for e in res1.sv_events
    ] == [
        (e.event_type, e.ref_start, e.ref_end, e.alleles_str, e.genotypes, e.n_carrier, e.n_called)
        for e in res2.sv_events
    ]
