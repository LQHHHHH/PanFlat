from pathlib import Path

import pytest

from tests.unit.test_fallback_macro_budget import _array_blocks, _solve


@pytest.mark.parametrize("loci", [20, 40, 80, 120, 160])
def test_large_product_keeps_outside_cnv_and_marks_unknown(
    tmp_path: Path, loci: int
) -> None:
    ref = ["D"] + _array_blocks("A", loci, 2) + ["E", "E"]
    alt = _array_blocks("A", loci, 3) + ["E", "E", "E"]
    result = _solve(tmp_path / "nat", ref, alt)
    if result.solve_status == "complete":
        assert result.del_consensus_suspended is False
        assert result.unambiguous_dels == ((80, 160),)
        assert {obs.unit_tokens for obs in result.unambiguous_cnvs} == {
            (("A", "+"),),
            (("E", "+"),),
        }
    else:
        assert result.solve_status == "partial"
        assert result.del_consensus_suspended is True
        assert result.has_del_ambiguity is True
        assert result.unambiguous_dels == ()
        assert result.unknown_ref_rank_spans == ((1, 1 + 3 * loci),)
        assert any(r.startswith("edge_limit") for r in result.fallback_stop_reasons)
        assert {obs.unit_tokens for obs in result.unambiguous_cnvs} == {(("E", "+"),)}

    budget_res = _solve(tmp_path / "budget", ref, alt, max_edges=200)
    assert budget_res.solve_status == "partial"
    assert budget_res.del_consensus_suspended is True
    assert budget_res.has_del_ambiguity is True
    assert budget_res.unambiguous_dels == ()
    assert budget_res.unknown_ref_rank_spans == ((1, 1 + 3 * loci),)
    assert budget_res.fallback_stop_reasons == ("edge_limit(>200)",)
    assert {obs.unit_tokens for obs in budget_res.unambiguous_cnvs} == {(("E", "+"),)}


def test_private_spacers_do_not_materialize_quadratic_candidates(
    tmp_path: Path,
) -> None:
    import tracemalloc

    ref = [node for i in range(120) for node in ("U", "U", f"ref{i}")]
    alt = [node for i in range(120) for node in ("U", "U", "U", f"alt{i}")]
    tracemalloc.start()
    try:
        result = _solve(tmp_path, ref, alt)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # Includes the synthetic graph and input files. The unbounded product
    # alone previously reached 25 MiB on this case.
    assert peak < 12 * 1024**2
    assert result.has_del_ambiguity
    assert not result.unambiguous_cnvs
    assert not result.unambiguous_dels
    assert result.non_preserved_ref_bp_ivs == ((80, (len(ref) + 1) * 80),)
