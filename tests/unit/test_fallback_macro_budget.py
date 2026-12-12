from pathlib import Path

import pytest

from panflat.gfa_io import load_and_validate_inputs
from panflat.linearizer import _solve_window_fallback_on_slices
from panflat.models import BuildConfig
from tests.e2e.helpers import SyntheticInputBuilder, make_complex_seq


def _array_blocks(unit: str, loci: int, copies: int) -> list[str]:
    return [
        node
        for locus in range(loci)
        for node in [unit] * copies + [f"{unit}_spacer_{locus}"]
    ]


def _solve(tmp_path: Path, ref: list[str], alt: list[str]):
    builder = SyntheticInputBuilder(tmp_path)
    seq_by_node = {}
    for seed, node in enumerate(sorted(set(ref + alt + ["L", "R"]))):
        seq_by_node[node] = make_complex_seq(80, seed=4200 + seed)
    if "H" in alt:
        seq_by_node["H"] = seq_by_node["D"]
    for node, seq in seq_by_node.items():
        builder.add_node(node, seq)
    builder.set_ref_path("Ref#1#Chr01", [f"{n}+" for n in ["L", *ref, "R"]])
    builder.add_path("Alt#1#Chr01", [f"{n}+" for n in ["L", *alt, "R"]])
    inputs = builder.write("macro_budget")
    config = BuildConfig(
        gfa=str(inputs.gfa_path),
        ref_fa=str(inputs.ref_fa_path),
        backbone_prefix=inputs.backbone_prefix,
        out_prefix=str(inputs.out_prefix),
    )
    graph = load_and_validate_inputs(config)
    return _solve_window_fallback_on_slices(
        r_slice=graph.ref_fragment.steps[1:-1],
        b_slice=graph.alt_fragments[0].steps[1:-1],
        anc_l_w=0,
        anc_r_w=len(ref) + 1,
        kept_tup=(0,),
        is_single_full=True,
        mh_w=False,
        fb_reason="test_macro_budget",
        graph=graph,
        config=config,
    )


def test_unsolved_macro_block_keeps_independent_cnv(tmp_path: Path) -> None:
    ref = ["D"] + _array_blocks("A", 20, 3) + ["E", "E"]
    alt = _array_blocks("A", 20, 2) + ["E", "E", "E"]

    result = _solve(tmp_path, ref, alt)

    assert result.has_del_ambiguity
    assert result.unambiguous_dels == ()
    assert {obs.unit_tokens for obs in result.unambiguous_cnvs} == {(("E", "+"),)}
    assert result.ambiguous_cnv_loci


@pytest.mark.parametrize("transposed", [False, True])
def test_macro_blocks_keep_global_del_consensus_on_crossing_ties(
    tmp_path: Path, transposed: bool
) -> None:
    ref = sum((_array_blocks(u, 8, 2) for u in "ABC"), [])
    alt = sum((_array_blocks(u, 8, 3) for u in "ABC"), [])
    del_start = (len(ref) + 1) * 80
    ref += ["D", "Bridge", "F", "F", "G", "G", "Tail"]
    alt += ["Bridge"]
    alt += ["G", "G", "G", "F", "F", "F", "Tail"]
    if transposed:
        # Tail fixes the crossing block's gap costs when H is appended.
        # Query H can rescue reference D across the mandatory STEP edges.
        alt += ["H"]

    result = _solve(tmp_path, ref, alt)

    assert result.unambiguous_dels == (() if transposed else ((del_start, del_start + 80),))
    assert {obs.unit_tokens for obs in result.unambiguous_cnvs} == {
        ((unit, "+"),) for unit in "ABC"
    }
    assert {locus[2] for locus in result.ambiguous_cnv_loci} == {
        ((unit, "+"),) for unit in "FG"
    }


@pytest.mark.parametrize("split_window", [False, True])
@pytest.mark.parametrize(("ref_copies", "alt_copies"), [(2, 3), (3, 2)])
def test_macro_path_limit_keeps_cnv_with_tied_query_placements(
    tmp_path: Path, split_window: bool, ref_copies: int, alt_copies: int
) -> None:
    prefix_units = "AB" if split_window else ""
    ref = sum((_array_blocks(unit, 8, 2) for unit in prefix_units), [])
    alt = sum((_array_blocks(unit, 8, 3) for unit in prefix_units), [])
    # Six independent pairs of crossing expansions give 64 optimal chains.
    for idx in range(6):
        f, g, spacer = f"F{idx}", f"G{idx}", f"Spacer{idx}"
        ref += [f, f, g, g, spacer]
        alt += [g, g, g, f, f, f, spacer]
    # The middle reference U array can match either of the middle query arrays.
    # Both placements support the same CNV, but double the global path count.
    middle_rank = len(ref) + 4
    ref += ["U", "U", "x", *(["U"] * ref_copies), "y", "U", "U"]
    query_array = ["U"] * alt_copies
    alt += ["U", "U", "a", *query_array, "b", *query_array, "c", "U", "U"]

    result = _solve(tmp_path, ref, alt)

    assert [
        (obs.r_lo, obs.r_hi, obs.k_ref, obs.k_alt)
        for obs in result.unambiguous_cnvs
        if obs.unit_tokens == (("U", "+"),)
    ] == [(middle_rank, middle_rank + ref_copies, ref_copies, alt_copies)]
