"""Run explicitly with python -m pytest -q tests/acceptance/sv_fallback_contract.py.

These are release criteria for the next solver change. Four cases fail on the
2026-12-12 baseline. Move the file to test_sv_fallback_contract.py once green.
"""

from pathlib import Path
from unittest.mock import patch

import pytest

import panflat.linearizer as lin
from panflat.gfa_io import load_and_validate_inputs
from panflat.models import BuildConfig
from tests.e2e.helpers import (
    SyntheticInputBuilder,
    assert_all_global_invariants,
    make_complex_seq,
    run_build,
)


def deletion(start, end):
    return ("DEL", start, end, {"Ref#1": "0", "Alt#1": "1"})


def expansion(start, end, before, after):
    return ("CNV", start, end, {"Ref#1": str(before), "Alt#1": str(after)})


TWO_DELS = [deletion(240, 320), deletion(480, 560)]
MIDDLE_GAIN = [TWO_DELS[0], expansion(320, 480, 2, 4), TWO_DELS[1]]
TAIL = "Z" * 58
# Hand-off specification, section 3. These refer to full, uncompressed windows.
INNER_SCORES = {
    "composite-limit": (16480, 8160, 0, 0, 14880, -2),
    "regression": (16480, 8160, 0, 0, 15520, -2),
    "tie": (1156, 538, 0, 0, 400, -4),
    "copy": (1236, 538, 0, 0, 480, -5),
}
CASES = [
    pytest.param(
        "AB" * 5 + "D" + "AB" * 45,
        "AB" * 51,
        [deletion(880, 960), expansion(960, 8160, 45, 46)],
        id="composite-control",
    ),
    pytest.param(
        "AB" * 5 + "D" + "AB" * 46,
        "AB" * 52,
        [deletion(880, 960), expansion(960, 8320, 46, 47)],
        id="composite-limit",
    ),
    pytest.param(
        "AB" * 3 + "D" + "AB" * 48,
        "AB" * 52,
        [deletion(560, 640), expansion(640, 8320, 48, 49)],
        id="regression",
    ),
    pytest.param("AADAAEAA", "AAAAAAXA", TWO_DELS, id="tie-control"),
    pytest.param("AADAAEAA" + TAIL, "AAAAAAXA" + TAIL, TWO_DELS, id="tie"),
    pytest.param("AADAAEAA", "AXAAAAAAXA", MIDDLE_GAIN, id="copy-control"),
    pytest.param("AADAAEAA" + TAIL, "AXAAAAAAXA" + TAIL, MIDDLE_GAIN, id="copy"),
]


@pytest.mark.parametrize("ref,alt,expected", CASES)
def test_sv_contract(tmp_path: Path, request, ref, alt, expected):
    builder = SyntheticInputBuilder(tmp_path)
    special = {"X": "G", "Z": "C"}
    for i, node in enumerate(sorted(set("LR" + ref + alt))):
        builder.add_node(node, special.get(node, make_complex_seq(80, 700 + i)))

    def path(seq):
        return [node + "+" for node in "L" + seq + "R"]

    builder.set_ref_path("Ref#1#Chr01", path(ref))
    builder.add_path("Alt#1#Chr01", path(alt))
    inputs = builder.write("case")
    _, out = run_build(inputs)
    assert out is not None
    assert_all_global_invariants(out, inputs.gfa_path, inputs.ref_fa_path)
    cli = [
        (
            r["type"],
            int(r["ref_start"]),
            int(r["ref_end"]),
            out.genotypes[r["event_id"]],
        )
        for r in out.sv_rows
    ]
    cfg = BuildConfig(
        gfa=str(inputs.gfa_path),
        ref_fa=str(inputs.ref_fa_path),
        backbone_prefix=inputs.backbone_prefix,
        out_prefix=str(inputs.out_prefix),
    )
    graph = load_and_validate_inputs(cfg)
    factory = lin.ShadowSolverConfig
    solve_dag = lin.solve_window_dag
    dag_results = []

    def observe_dag(problem, config):
        result = solve_dag(problem, config)
        assert result.fallback_reason is None
        assert result.replay_verified and result.single_consumption_verified
        dag_results.append(result)
        return result

    def relaxed(**kwargs):
        kwargs.update(
            dag_max_state_cells=25_000,
            dag_max_edges=150_000,
            max_enumerated_optimal_paths=10_000,
            dag_max_steps_per_side=200,
            max_homolog_align_calls=10_000,
            max_homolog_pair_checks=5_000_000,
        )
        return factory(**kwargs)

    def run():
        return [
            (e.event_type, e.ref_start, e.ref_end, e.genotypes)
            for e in lin.run_chromosome_pipeline(graph, cfg).sv_events
        ]

    with patch.object(
        lin,
        "_solve_window_fallback_on_slices",
        wraps=lin._solve_window_fallback_on_slices,
    ) as fallback:
        assert run() == cli
        reasons = [call.kwargs["fb_reason"] for call in fallback.call_args_list]
    with (
        patch.object(lin, "ShadowSolverConfig", relaxed),
        patch.object(lin, "solve_window_dag", observe_dag),
        patch.object(
            lin,
            "_solve_window_fallback_on_slices",
            side_effect=AssertionError("relaxed DAG fell back"),
        ),
    ):
        assert run() == expected
        assert dag_results, "no DAG comparison took place"
    name = request.node.callspec.id
    if name in INNER_SCORES:
        (result,) = dag_results
        assert result.optimal_score == INNER_SCORES[name]
        assert result.n_optimal_paths == (2 if name == "tie" else 1)
        assert result.non_preserved_ref_bp_ivs == tuple(
            (start, end) for kind, start, end, _ in expected if kind == "DEL"
        )
        unit = (("A", "+"),)
        assert result.ambiguous_cnv_loci == (
            ((1, 3, unit), (4, 6, unit)) if name == "tie" else ()
        )
        if name in ("tie", "copy"):
            assert result.internal_ins_ranks == ((8,) if name == "tie" else (2, 8))
            assert result.unmatched_ins_node_ids == ("X",)
    assert cli == expected, f"default fallback reasons: {reasons}"
