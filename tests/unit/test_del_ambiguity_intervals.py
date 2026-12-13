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


def _node_len_for_budget_trigger(nid: str) -> int:
    if nid in ("Pr", "Pq"):
        return 45_000
    if nid == "U_lg":
        return 60_000
    return 80


def _build_budget_trigger_scenario(trigger: str):
    if trigger == "phase_index_limit":
        p_block = [f"P{i}" for i in range(513)]
        ref_win = ["D", "C", "C"] + p_block * 3
        carrier_win = ["C", "C", "C"] + p_block * 3
        unk_win = p_block * 2 + ["P0", "C", "C"]
        exp_target_unit = (("C", "+"),)
        exp_ref_k, exp_car_k, exp_stop, exp_partial = "2", "3", "phase_index_limit", False
    elif trigger in ("edge_limit_unresolved", "edge_limit_partial"):
        with_bridge = trigger == "edge_limit_partial"
        ref_win = ["D"]
        carrier_win = []
        unk_win = ["C", "C"]
        for i in range(120):
            if i == 60:
                ref_win.extend(["C", "C"])
                carrier_win.extend(["C", "C", "C"])
            ref_win.extend(["U", "U", f"rs{i}"])
            carrier_win.extend(["U", "U", f"rs{i}"])
            unk_win.extend(["U", "U", "U", f"as{i}"])
        if with_bridge:
            ref_win.append("Bridge")
            carrier_win.append("Bridge")
            unk_win.append("Bridge")
        exp_target_unit = (("C", "+"),)
        exp_ref_k, exp_car_k, exp_stop, exp_partial = "2", "3", "edge_limit", with_bridge
    elif trigger in ("homolog_index_mem_limit_unresolved", "homolog_index_mem_limit_partial"):
        with_bridge = trigger == "homolog_index_mem_limit_partial"
        tail = ["Bridge"] if with_bridge else []
        ref_win = ["D", "C", "C", "U_lg", "Pr", *tail]
        carrier_win = ["C", "C", "C", "U_lg", "Pr", *tail]
        unk_win = ["U_lg", "Pq", "C", "C", *tail]
        exp_target_unit = (("C", "+"),)
        exp_ref_k, exp_car_k, exp_stop, exp_partial = "2", "3", "homolog_index_mem_limit", with_bridge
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
        "edge_limit_unresolved",
        "edge_limit_partial",
        "homolog_index_mem_limit_unresolved",
        "homolog_index_mem_limit_partial",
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
        b.add_node(nid, make_complex_seq(_node_len_for_budget_trigger(nid), 6100 + idx))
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
    assert any(r.startswith(exp_stop) for r in sw_direct.fallback_stop_reasons)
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
    ) = _build_budget_trigger_scenario("edge_limit_unresolved")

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
    ) = _build_budget_trigger_scenario("edge_limit_partial")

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
