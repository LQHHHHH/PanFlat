from itertools import pairwise, product

from panflat.tandem_runs import primitive_runs


def test_primitive_runs_match_exhaustive_binary_oracle():
    for n in range(2, 9):
        for tokens in product(range(2), repeat=n):
            expected = set()
            for start in range(n):
                for end in range(start + 2, n + 1):
                    for period in range(1, (end - start) // 2 + 1):
                        if all(
                            tokens[i] == tokens[i + period]
                            for i in range(start, end - period)
                        ):
                            if (
                                start == 0
                                or tokens[start - 1] != tokens[start - 1 + period]
                            ) and (end == n or tokens[end] != tokens[end - period]):
                                expected.add((start, end, period))
                            break
            assert set(primitive_runs(tokens)) == expected


def test_long_period_with_flanks_and_partial_step():
    unit = tuple((str(i), "+") for i in range(31))
    tokens = [("flank", "+")] + list(unit * 14) + [None, ("flank", "+")]
    assert (1, 1 + 31 * 14, 31) in set(primitive_runs(tokens))


def test_fallback_aligned_arrays_with_private_flanks():
    from types import SimpleNamespace

    from panflat.linearizer import _solve_window_fallback_on_slices
    from panflat.local_sv_solver import ShadowSolverConfig
    from panflat.models import Step

    for period, length, copies in (
        (6, 420, 10),
        (7, 420, 10),
        (16, 272, 25),
        (17, 272, 25),
    ):
        for snp in (False, True):
            unit = [f"u{i}" for i in range(period)]
            nodes = {x: "A" * (length // period) for x in unit}
            nodes[unit[-1]] += "A" * (length % period)
            nodes.update({"L": "A" * 80, "R": "A" * 80, "X": "A", "Y": "C"})
            ref = unit * copies + (["X"] if snp else [])
            alt = unit * (copies + 1) + (["Y"] if snp else [])
            positions = [0]
            for node in ["L"] + ref + ["R"]:
                positions.append(positions[-1] + len(nodes[node]))
            graph = SimpleNamespace(
                nodes=nodes,
                _node_lens=None,
                ref_step_ranges=list(pairwise(positions)),
            )
            result = _solve_window_fallback_on_slices(
                tuple(Step(x, "+") for x in ref),
                tuple(Step(x, "+") for x in alt),
                0,
                len(ref) + 1,
                (0,),
                True,
                False,
                "test",
                graph,
                ShadowSolverConfig(),
            )
            assert [
                (positions[x.r_lo], positions[x.r_hi], x.k_ref, x.k_alt)
                for x in result.unambiguous_cnvs
            ] == [(80, 80 + length * copies, copies, copies + 1)]


def test_long_multiple_runs():
    unit_a = tuple(("a" + str(i), "+") for i in range(19))
    unit_b = tuple(("b" + str(i), "+") for i in range(23))
    tokens = unit_a * 11 + (("gap", "+"),) + unit_b * 10
    assert set(primitive_runs(tokens)) >= {(0, 209, 19), (210, 440, 23)}
