"""Minimal exact local SV window solver: O(L) pure tandem array + compressed-sparse OptGraph."""

from __future__ import annotations

import bisect
import collections
from dataclasses import dataclass, fields
import time
from typing import Any, Literal, Sequence

import numpy as np

from panflat.gfa_io import revcomp
from panflat.local_sv_solver import (
    CNVLocusKey,
    ScoreTuple,
    ShadowSolverConfig,
    WindowCNVObservation,
    WindowProblem,
    WindowSolveResult,
    _NEG_INF_SCORE,
    _TransitionEdge,
    _ZERO_SCORE,
    _add_score,
    _cum_bp_for_steps,
    _estimate_homolog_index_peak_bytes,
    _find_rotation_shift,
    _guaranteed_exact_seed_len,
    _is_full_step,
    _rolling_kmer_hashes_u64,
    _sequences_share_kmer_chunked,
    _step_seq,
    _unit_bp_len,
)
from panflat.models import Step
from panflat.normalizer import canonical_rotation
from panflat.repeat_guard import (
    complement_intervals,
    covered_ref_intervals_from_branch,
    merge_intervals,
    subtract_intervals,
)
from panflat.tandem_runs import primitive_runs

_DEFAULT_SHADOW_CFG = ShadowSolverConfig()
_DEFAULT_CORE_MAX_STATES = 32_768
_DEFAULT_CORE_MAX_EDGES = 26_000
_BEAM_WIDTH = 16
_SOLVE_FIELDS = tuple(f.name for f in fields(WindowSolveResult))
_NEG_INF_3: tuple[int, int, int] = (-10**18, -10**18, -10**18)


@dataclass(frozen=True, slots=True)
class WindowCoreResult:
    """Result of the clean-room minimal exact window solver."""

    optimal_score: ScoreTuple
    n_optimal_paths: int
    unambiguous_cnvs: tuple[WindowCNVObservation, ...]
    ambiguous_cnv_loci: tuple[CNVLocusKey, ...]
    unambiguous_dels: tuple[tuple[int, int], ...]
    has_del_ambiguity: bool
    ambiguous_del_alternatives: tuple[tuple[tuple[int, int], ...], ...]
    equal_copy_spans: tuple[tuple[int, int, tuple[tuple[str, str], ...], int], ...]
    replay_verified: bool
    single_consumption_verified: bool
    n_candidate_edges: int
    homolog_align_ms: float
    solve_ms: float
    fallback_reason: str | None = None
    subthreshold_cnvs: tuple[WindowCNVObservation, ...] = ()
    non_preserved_ref_bp_ivs: tuple[tuple[int, int], ...] = ()
    matched_1to1_ranks: tuple[int, ...] = ()
    internal_ins_ranks: tuple[int, ...] = ()
    unmatched_ins_node_ids: tuple[str, ...] = ()
    solve_status: Literal["complete", "partial", "unresolved"] = "complete"
    unknown_ref_rank_spans: tuple[tuple[int, int], ...] = ()
    unknown_query_rank_spans: tuple[tuple[int, int], ...] = ()
    unknown_ref_bp_ivs: tuple[tuple[int, int], ...] = ()
    used_fast_path: bool = False

    def to_window_solve_result(self) -> WindowSolveResult:
        """Convert to `WindowSolveResult` for compatibility with legacy callers."""
        return WindowSolveResult(**{name: getattr(self, name) for name in _SOLVE_FIELDS})


@dataclass(frozen=True, slots=True)
class _SuffixBounds:
    """Admissible O(1) upper-bound tables for pruning suboptimal DP states."""

    rem_b_m: list[int]
    rem_q_m: list[int]
    rem_b: list[int]
    rem_q: list[int]
    max_cnv_j: list[int]
    max_inv_j: list[int]
    max_hom_j: list[int]
    suf_q_ex: list[int]
    suf_b_ex: list[int]
    suf_hom: list[int]
    b_dead_by_q: tuple[tuple[int, list[int]], ...] = ()
    q_dead_by_b: tuple[tuple[int, list[int]], ...] = ()

    def upper_bound(self, i: int, j: int) -> ScoreTuple:
        """Return component-wise admissible upper bound from `(i, j)` to `(m, n)`."""
        rbm, rqm, rb, rq = self.rem_b_m[i], self.rem_q_m[j], self.rem_b[i], self.rem_q[j]
        for lq, s_bp in self.b_dead_by_q:
            if j > lq:
                rbm -= s_bp[i]
        for lb, s_bp in self.q_dead_by_b:
            if i > lb:
                rqm -= s_bp[j]
        if j <= self.max_cnv_j[i]:
            u0 = min(rbm + rqm, 2 * rbm + self.suf_q_ex[i], 2 * rqm + self.suf_b_ex[j])
            u4 = rbm + rqm
        else:
            u0, u4 = 2 * min(rbm, rqm), 0
        return (
            u0, min(rbm, rqm),
            2 * min(rb, rq) if j <= self.max_inv_j[i] else 0,
            2 * min(self.suf_hom[i], rb) if j <= self.max_hom_j[i] else 0,
            u4, 0,
        )


@dataclass(frozen=True, slots=True)
class _DPContext:
    """Immutable subproblem DP inputs and indexed transition tables."""

    prob: WindowProblem
    m: int
    n: int
    ref_lens: Sequence[int]
    ref_cum: Sequence[int]
    q_cum: Sequence[int]
    cnv_by_start: dict[tuple[int, int], list[_TransitionEdge]]
    hom_by_start: dict[tuple[int, int], list[_TransitionEdge]]
    bounds: _SuffixBounds


@dataclass(frozen=True, slots=True)
class _OptGraph:
    """Optimal sub-DAG with collapsed maximal DEL edges and exact path counts."""

    m: int
    n: int
    opt_score: ScoreTuple
    nodes_topo: tuple[int, ...]
    opt_adj: dict[int, list[tuple[int, _TransitionEdge]]]
    sinks: tuple[int, ...]
    ways_in: dict[int, int]
    ways_out: dict[int, int]
    total_ways: int
    n_edges: int


@dataclass(frozen=True, slots=True)
class _SubMeta:
    """Subproblem result plus boundary continuity metadata for mandatory stitching."""

    result: WindowCoreResult
    step_runs: tuple[tuple[int, int], ...]
    starts_sm: bool
    ends_sm: bool
    del_rel_ivs: tuple[tuple[int, int], ...]
    ins_q_ivs: tuple[tuple[int, int], ...]


def _fail_closed(
    prob: WindowProblem, ref_cum: Sequence[int], reason: str,
    *, n_edges: int = 0, hom_ms: float = 0.0, t_start: float = 0.0,
) -> WindowCoreResult:
    """Return a clean fail-closed unresolved result with zero heuristic guessing."""
    m, n = len(prob.ref_steps), len(prob.branch_steps)
    bp0, r0, tot_bp = prob.ref_bp_offset, prob.ref_rank_offset, (ref_cum[m] if ref_cum else 0)
    unk_bp = ((bp0, bp0 + tot_bp),) if tot_bp > 0 else ()
    return WindowCoreResult(
        _ZERO_SCORE, 0, (), (), (), bool(tot_bp > 0), (), (), False, False, n_edges, hom_ms,
        (time.perf_counter() - t_start) * 1000.0 if t_start else 0.0, reason, (), unk_bp, (), (), (),
        "unresolved", ((r0, r0 + m),) if m > 0 else (), ((0, n),) if n > 0 else (), unk_bp,
    )


def _extract_least_period(steps: Sequence[Step]) -> tuple[tuple[tuple[str, str], ...], int] | None:
    """Return `(raw_unit_tokens, copy_count)` in O(L) via KMP if all steps are full."""
    length = len(steps)
    if length == 0 or any(not _is_full_step(st) for st in steps):
        return None
    toks = tuple(st.token for st in steps)
    pi = [0] * length
    k = 0
    for idx in range(1, length):
        while k > 0 and toks[idx] != toks[k]:
            k = pi[k - 1]
        if toks[idx] == toks[k]:
            k += 1
        pi[idx] = k
    p = length - pi[length - 1]
    return (toks[:p], length // p) if length % p == 0 else (toks, 1)


def _solve_empty_side_fast_path(
    prob: WindowProblem, cfg: ShadowSolverConfig, ref_cum: Sequence[int], q_cum: Sequence[int], t_start: float,
) -> _SubMeta | None:
    """O(L) exact fast path when `m == 0` or `n == 0`."""
    m, n = len(prob.ref_steps), len(prob.branch_steps)
    if m > 0 and n > 0:
        return None
    ms = (time.perf_counter() - t_start) * 1000.0
    if m == 0 and n == 0:
        res0 = WindowCoreResult(_ZERO_SCORE, 1, (), (), (), False, (), (), True, True, 0, 0.0, ms, used_fast_path=True)
        return _SubMeta(res0, (), False, False, (), ())
    if n == 0:
        tot_bp, bp0 = ref_cum[m], prob.ref_bp_offset
        dels = ((bp0, bp0 + tot_bp),) if tot_bp >= cfg.min_sv_len else ()
        res_d = WindowCoreResult(
            (0, 0, 0, 0, 0, -1), 1, (), (), dels, False, (), (), True, True, 1, 0.0, ms,
            non_preserved_ref_bp_ivs=dels, used_fast_path=True,
        )
        return _SubMeta(res_d, (), False, False, ((0, tot_bp),) if tot_bp > 0 else (), ())
    unm = tuple(sorted({st.node_id for st in prob.branch_steps}))
    tot_q = q_cum[n]
    res_i = WindowCoreResult(
        (0, 0, 0, 0, 0, -1), 1, (), (), (), False, (), (), True, True, 1, 0.0, ms,
        internal_ins_ranks=(prob.ref_rank_offset,), unmatched_ins_node_ids=unm, used_fast_path=True,
    )
    return _SubMeta(res_i, (), False, False, (), ((0, tot_q),) if tot_q > 0 else ())


def _solve_pure_tandem_array(
    prob: WindowProblem, cfg: ShadowSolverConfig, ref_lens: Sequence[int], q_lens: Sequence[int], t_start: float,
) -> WindowCoreResult | None:
    """O(L) direct solver for closed pure single-unit tandem arrays in original phase."""
    m, n = len(prob.ref_steps), len(prob.branch_steps)
    if m == 0 or n == 0 or any(ln <= 0 for ln in ref_lens) or any(ln <= 0 for ln in q_lens):
        return None
    pb, pq = _extract_least_period(prob.ref_steps), _extract_least_period(prob.branch_steps)
    if pb is None or pq is None or pb[0] != pq[0] or pb[1] == pq[1] or max(pb[1], pq[1]) < 2:
        return None
    raw_u, k_ref, k_alt = pb[0], pb[1], pq[1]
    can_u = canonical_rotation(raw_u)
    u_bp = _unit_bp_len(can_u, prob.nodes)
    if u_bp <= 0:
        return None
    tot_bp, m_bp = (k_ref + k_alt) * u_bp, min(k_ref, k_alt) * u_bp
    is_sv = abs(k_alt - k_ref) * u_bp >= cfg.min_sv_len
    obs = WindowCNVObservation(prob.ref_rank_offset, prob.ref_rank_offset + m, can_u, u_bp, k_ref, k_alt, is_sv)
    bp0 = prob.ref_bp_offset
    loss = ((bp0, bp0 + k_ref * u_bp),) if (is_sv and k_alt < k_ref) else ()
    return WindowCoreResult(
        (tot_bp, m_bp, 0, 0, tot_bp, -1), 1, (obs,) if is_sv else (), (), (), False, (), (),
        True, True, 1, 0.0, (time.perf_counter() - t_start) * 1000.0, None, () if is_sv else (obs,), loss,
        used_fast_path=True,
    )


def _has_cross_node_homology_in_period(
    prob: WindowProblem, p: int, ref_lens: Sequence[int], q_lens: Sequence[int],
    cfg: ShadowSolverConfig, min_hom_bp: int,
) -> bool:
    """Return True iff any cross-node homologous block can exist in a rotated equal-copy array."""
    if sum(ref_lens[:p]) - min(ref_lens[:p]) < min_hom_bp:
        return False
    mini = WindowProblem(prob.ref_steps[: 2 * p], prob.branch_steps[: 2 * p], prob.nodes, 0, 0)
    rl2, rc2 = ref_lens[: 2 * p], [0] * (2 * p + 1)
    ql2, qc2 = q_lens[: 2 * p], [0] * (2 * p + 1)
    for idx in range(2 * p):
        rc2[idx + 1], qc2[idx + 1] = rc2[idx] + rl2[idx], qc2[idx] + ql2[idx]
    hom_e, _, hom_fb = _compute_homolog_blocks_exact(
        mini, rl2, rc2, ql2, qc2, {}, cfg, _DEFAULT_CORE_MAX_STATES, _DEFAULT_CORE_MAX_EDGES, min_hom_bp,
        use_reach3=False,
    )
    return bool(hom_e) or hom_fb is not None


def _solve_rotated_equal_copy_array(
    prob: WindowProblem, cfg: ShadowSolverConfig, ref_lens: Sequence[int], q_lens: Sequence[int],
    min_hom_bp: int, t_start: float,
) -> WindowCoreResult | None:
    """O(L) exact solver for pure rotated equal-copy arrays with distinct period tokens."""
    m, n = len(prob.ref_steps), len(prob.branch_steps)
    if m == 0 or m != n or any(ln <= 0 for ln in ref_lens) or any(ln <= 0 for ln in q_lens):
        return None
    pb, pq = _extract_least_period(prob.ref_steps), _extract_least_period(prob.branch_steps)
    if pb is None or pq is None or len(pb[0]) < 2 or pb[1] != pq[1] or pb[1] < 2 or len(pq[0]) != len(pb[0]):
        return None
    raw_b, raw_q, p = pb[0], pq[0], len(pb[0])
    s = _find_rotation_shift(raw_b, raw_q)
    if s <= 0 or len({nid for nid, _ in raw_b}) != p:
        return None
    if _has_cross_node_homology_in_period(prob, p, ref_lens, q_lens, cfg, min_hom_bp):
        return None
    prefix_bp, suffix_bp = sum(ref_lens[:s]), sum(ref_lens[s:p])
    u_bp, k, r0 = prefix_bp + suffix_bp, pb[1], prob.ref_rank_offset
    if prefix_bp < suffix_bp:
        m_bp, matched = k * u_bp - prefix_bp, tuple(range(r0 + s, r0 + m))
        ins_ranks, unm = (r0 + m,), tuple(sorted({nid for nid, _ in raw_b[:s]}))
        eq_spans = _collect_equal_copy_spans(prob.ref_steps, r0, ((s, m - s),), set(unm))
        n_opt = 1
    elif suffix_bp < prefix_bp:
        m_bp, matched = k * u_bp - suffix_bp, tuple(range(r0, r0 + m - (p - s)))
        ins_ranks, unm = (r0,), tuple(sorted({nid for nid, _ in raw_b[s:p]}))
        eq_spans = _collect_equal_copy_spans(prob.ref_steps, r0, ((0, m - (p - s)),), set(unm))
        n_opt = 1
    else:
        m_bp, matched = k * u_bp - prefix_bp, tuple(range(r0 + s, r0 + m - (p - s)))
        ins_ranks, unm, eq_spans, n_opt = (r0, r0 + m), tuple(sorted({nid for nid, _ in raw_b})), (), 2
    return WindowCoreResult(
        (2 * m_bp, m_bp, 0, 0, 0, -2), n_opt, (), (), (), False, (), eq_spans, True, True, 1, 0.0,
        (time.perf_counter() - t_start) * 1000.0, matched_1to1_ranks=matched,
        internal_ins_ranks=ins_ranks, unmatched_ins_node_ids=unm, used_fast_path=True,
    )


def _find_mandatory_segments(
    ref_steps: Sequence[Step], branch_steps: Sequence[Step], ref_lens: Sequence[int],
) -> list[tuple[int, int, int, int]]:
    """Find maximal contiguous 2D-disjoint mandatory STEP_MATCH segments in O(m + n)."""
    m, n = len(ref_steps), len(branch_steps)
    if m == 0 or n == 0:
        return []
    b_toks = [s.token if _is_full_step(s) else None for s in ref_steps]
    q_toks = [s.token if _is_full_step(s) else None for s in branch_steps]
    b_nids, q_nids = [s.node_id for s in ref_steps], [s.node_id for s in branch_steps]
    b_min, b_max, q_min, q_max = {}, {}, {}, {}
    for i, nid in enumerate(b_nids):
        b_min.setdefault(nid, i)
        b_max[nid] = i
    for j, nid in enumerate(q_nids):
        q_min.setdefault(nid, j)
        q_max[nid] = j
    pref_bq, suff_bq = [-1] * (m + 1), [n + 1] * (m + 1)
    pref_qb, suff_qb = [-1] * (n + 1), [m + 1] * (n + 1)
    for i, nid in enumerate(b_nids):
        pref_bq[i + 1] = max(pref_bq[i], q_max.get(nid, -1))
    for i in range(m - 1, -1, -1):
        suff_bq[i] = min(suff_bq[i + 1], q_min.get(b_nids[i], n + 1))
    for j, nid in enumerate(q_nids):
        pref_qb[j + 1] = max(pref_qb[j], b_max.get(nid, -1))
    for j in range(n - 1, -1, -1):
        suff_qb[j] = min(suff_qb[j + 1], b_min.get(q_nids[j], m + 1))

    segs: list[tuple[int, int, int, int]] = []
    i = 0
    while i < m:
        tk, nid0 = b_toks[i], b_nids[i]
        if tk is None or ref_lens[i] <= 0 or b_min[nid0] != i or nid0 not in q_min:
            i += 1
            continue
        j = q_min[nid0]
        if tk != q_toks[j] or pref_bq[i] >= j or pref_qb[j] >= i:
            i += 1
            continue
        max_bi = max_qj = -1
        k = found = 0
        while i + k < m and j + k < n and b_toks[i + k] is not None and b_toks[i + k] == q_toks[j + k] and ref_lens[i + k] > 0:
            max_bi, max_qj = max(max_bi, b_max[b_nids[i + k]]), max(max_qj, q_max[b_nids[i + k]])
            k += 1
            if max_bi == i + k - 1 and max_qj == j + k - 1 and suff_bq[i + k] >= j + k and suff_qb[j + k] >= i + k:
                found = k
                break
        if found > 0:
            if segs and segs[-1][1] == i and segs[-1][3] == j:
                segs[-1] = (segs[-1][0], i + found, segs[-1][2], j + found)
            else:
                segs.append((i, i + found, j, j + found))
            i += found
        else:
            i += 1
    return segs


def _node_id_span_bounds(steps: Sequence[Step]) -> tuple[dict[str, int], dict[str, int]]:
    """Return `(first_idx, last_idx)` dicts per `node_id` in `O(len(steps))`."""
    first_idx: dict[str, int] = {}
    last_idx: dict[str, int] = {}
    for idx, st in enumerate(steps):
        first_idx.setdefault(st.node_id, idx)
        last_idx[st.node_id] = idx
    return first_idx, last_idx


def _collect_b_maximal_occs(
    b_toks: Sequence[tuple[str, str] | None], b_runs: Sequence[tuple[int, int, int]],
    full_b_toks: Sequence[tuple[str, str] | None], sb_off: int,
) -> tuple[dict[tuple[tuple[str, str], ...], list[tuple[int, int, int, tuple[tuple[str, str], ...]]]], set[tuple[tuple[str, str], ...]]]:
    """Collect globally maximal `k >= 2` reference tandem runs grouped by canonical unit."""
    by_can: dict[tuple[tuple[str, str], ...], list[tuple[int, int, int, tuple[tuple[str, str], ...]]]] = collections.defaultdict(list)
    raw_k2: set[tuple[tuple[str, str], ...]] = set()
    m_full = len(full_b_toks)
    for rs, re, p in b_runs:
        if re - rs < 2 * p:
            continue
        can_u = canonical_rotation(b_toks[rs : rs + p])  # type: ignore[arg-type]
        for s in range(rs, min(rs + p, re - 2 * p + 1)):
            k = (re - s) // p
            e = s + k * p
            raw_u = tuple(b_toks[s : s + p])  # type: ignore[arg-type]
            g1, g2 = sb_off + s, sb_off + e
            if (g1 >= p and tuple(full_b_toks[g1 - p : g1]) == raw_u) or (g2 + p <= m_full and tuple(full_b_toks[g2 : g2 + p]) == raw_u):
                continue
            by_can[can_u].append((s, e, k, raw_u))
            raw_k2.add(raw_u)
    return by_can, raw_k2


def _collect_q_run_occs(
    q_toks: Sequence[tuple[str, str] | None], q_runs: Sequence[tuple[int, int, int]],
    b_mid_by_can: dict[tuple[tuple[str, str], ...], bool],
) -> dict[tuple[tuple[str, str], ...], list[tuple[int, int, int, tuple[tuple[str, str], ...]]]]:
    """Collect query periodic sub-runs, using O(K_q) boundary anchors when `K_q > 64 and not b_has_mid`."""
    q_by_can: dict[tuple[tuple[str, str], ...], list[tuple[int, int, int, tuple[tuple[str, str], ...]]]] = collections.defaultdict(list)
    for rs, re, p in q_runs:
        if re - rs < 2 * p:
            continue
        can_u = canonical_rotation(q_toks[rs : rs + p])  # type: ignore[arg-type]
        if can_u not in b_mid_by_can:
            continue
        k_run = (re - rs) // p
        if k_run > 64 and not b_mid_by_can[can_u]:
            for s in range(rs, min(rs + p, re - 2 * p + 1)):
                raw_pref = tuple(q_toks[s : s + p])  # type: ignore[arg-type]
                for k in range(2, (re - s) // p + 1):
                    q_by_can[can_u].append((s, s + k * p, k, raw_pref))
            for e in range(max(rs + 2 * p, re - p + 1), re + 1):
                raw_suff = tuple(q_toks[e - p : e])  # type: ignore[arg-type]
                for k in range(2, (e - rs) // p + 1):
                    q_by_can[can_u].append((e - k * p, e, k, raw_suff))
            continue
        for s in range(rs, re - 2 * p + 1):
            raw_u = tuple(q_toks[s : s + p])  # type: ignore[arg-type]
            for k in range(2, (re - s) // p + 1):
                q_by_can[can_u].append((s, s + k * p, k, raw_u))
    return q_by_can


def _build_q_run_enclosure(
    q_occ: Sequence[tuple[int, int, int, tuple[tuple[str, str], ...]]],
    q_runs_u: Sequence[tuple[int, int]],
) -> list[tuple[int, int, int, tuple[tuple[str, str], ...], int, int]]:
    """Annotate each `q_occ` entry with its enclosing `q_run` `(rs_q, re_q)` bounds."""
    starts = [rs for rs, _ in q_runs_u]
    out: list[tuple[int, int, int, tuple[tuple[str, str], ...], int, int]] = []
    for j1, j2, k_alt, raw_q in q_occ:
        pos = bisect.bisect_right(starts, j1) - 1
        if pos >= 0 and q_runs_u[pos][0] <= j1 and j2 <= q_runs_u[pos][1]:
            rs_q, re_q = q_runs_u[pos]
        else:
            rs_q, re_q = j1, j2
        out.append((j1, j2, k_alt, raw_q, rs_q, re_q))
    return out


def _append_cnv_edges_for_unit(
    can_u: tuple[tuple[str, str], ...],
    b_toks: Sequence[tuple[str, str] | None],
    ref_lens: Sequence[int],
    b_occ_u: Sequence[tuple[int, int, int, tuple[tuple[str, str], ...]]],
    q_occ_u: Sequence[tuple[int, int, int, tuple[tuple[str, str], ...]]],
    q_runs_u: Sequence[tuple[int, int]],
    span_bounds: tuple[int, int, int, int],
    sb_off: int,
    sq_off: int,
    u_bp: int,
    min_hom_bp: int,
    cfg: ShadowSolverConfig,
    max_edges: int,
    cnv_by_start: dict[tuple[int, int], list[_TransitionEdge]],
    total_cnv: int,
) -> tuple[int, str | None]:
    """Append valid non-dominated `TANDEM_CNV` edges for one canonical unit `can_u`."""
    m_sub, p = len(b_toks), len(can_u)
    unit_nids = {nid for nid, _ in can_u}
    pref_u, pref_non_bp = [0] * (m_sub + 1), [0] * (m_sub + 1)
    for idx, tk in enumerate(b_toks):
        in_u = tk is not None and tk[0] in unit_nids
        pref_u[idx + 1] = pref_u[idx] + (1 if in_u else 0)
        pref_non_bp[idx + 1] = pref_non_bp[idx] + (0 if in_u else ref_lens[idx])

    fb, lb, fq, lq = span_bounds
    q_enc = _build_q_run_enclosure(sorted(set(q_occ_u)), q_runs_u)
    for i1, i2, k_ref, raw_b in sorted(set(b_occ_u)):
        b_has_l, b_has_r = fb < sb_off + i1, lb >= sb_off + i2
        b_u_l, b_non_l = pref_u[i1], pref_non_bp[i1]
        b_u_r, b_non_r = pref_u[m_sub] - pref_u[i2], pref_non_bp[m_sub] - pref_non_bp[i2]
        j1_cap = (b_u_l + 2 * p) if (b_u_l < p and b_non_l < min_hom_bp) else None
        j2_cap = (b_u_r + 2 * p) if (b_u_r < p and b_non_r < min_hom_bp) else None
        for j1, j2, k_alt, raw_q, rs_q, re_q in q_enc:
            if k_ref == k_alt or max(k_ref, k_alt) < 2 or (min(k_ref, k_alt) == 1 and raw_b != raw_q):
                continue
            if (not b_has_l and fq < sq_off + j1) or (not b_has_r and lq >= sq_off + j2):
                continue
            if (j1_cap is not None and j1 - rs_q >= j1_cap) or (j2_cap is not None and re_q - j2 >= j2_cap):
                continue
            r_sh = 0 if raw_b == raw_q else _find_rotation_shift(raw_b, raw_q)
            if r_sh < 0:
                continue
            tot_u_bp = (k_ref + k_alt) * u_bp
            cnv_by_start[(i1, j1)].append(_TransitionEdge(
                "TANDEM_CNV", i1, i2, j1, j2, (tot_u_bp, min(k_ref, k_alt) * u_bp, 0, 0, tot_u_bp, -1),
                can_u, u_bp, k_ref, k_alt, r_sh, abs(k_alt - k_ref) * u_bp >= cfg.min_sv_len,
            ))
            total_cnv += 1
            if total_cnv > max_edges:
                return total_cnv, f"edge_limit(>{max_edges})"
    return total_cnv, None


def _flanks_may_hom_align_unit(
    can_u: tuple[tuple[str, str], ...],
    sub_r: Sequence[Step],
    nodes: Mapping[str, str],
    ref_lens: Sequence[int],
    run_rs: int,
    run_re: int,
    min_hom_bp: int,
    cfg: ShadowSolverConfig,
) -> bool:
    """Return True if non-unit reference flanks around `[run_rs, run_re)` could match `can_u`."""
    flank_l = sum(ref_lens[k] for k in range(0, run_rs))
    flank_r = sum(ref_lens[k] for k in range(run_re, len(sub_r)))
    if flank_l < min_hom_bp and flank_r < min_hom_bp:
        return False
    if min_hom_bp < 6 or cfg.cluster_id <= 0.5:
        return True
    kp = _guaranteed_exact_seed_len(min_hom_bp, cfg.cluster_id)
    if kp < 6:
        return True
    u_seq = "".join(_step_seq(Step(nid, orient), nodes).upper() for nid, orient in can_u)
    if not u_seq:
        return False
    u_rep = u_seq * ((kp // len(u_seq)) + 2)
    u_hashes = _rolling_kmer_hashes_u64(u_rep, kp)
    if u_hashes.size == 0:
        return False
    for f_len, sl_r in ((flank_l, sub_r[:run_rs]), (flank_r, sub_r[run_re:])):
        if f_len >= min_hom_bp:
            f_seq = "".join(_step_seq(st, nodes).upper() for st in sl_r)
            if len(f_seq) >= kp and np.isin(_rolling_kmer_hashes_u64(f_seq, kp), u_hashes).any():
                return True
    return False


def _enumerate_tandem_cnv_edges(
    full_prob: WindowProblem, sub_r: Sequence[Step], sub_q: Sequence[Step],
    sb_off: int, sq_off: int, cfg: ShadowSolverConfig, max_edges: int,
    ref_lens: Sequence[int] | None = None, min_hom_bp: int = 19,
) -> tuple[dict[tuple[int, int], list[_TransitionEdge]], int, str | None]:
    """Enumerate valid in-phase TANDEM_CNV transitions checking global maximality & unorphaning."""
    b_toks = [st.token if _is_full_step(st) else None for st in sub_r]
    q_toks = [st.token if _is_full_step(st) else None for st in sub_q]
    b_runs, q_runs = list(primitive_runs(b_toks)), list(primitive_runs(q_toks))
    phase_work = sum(p * min(p, re - rs - 2 * p + 1) for rs, re, p in b_runs + q_runs if re - rs >= 2 * p)
    if phase_work > max(262_144, 8 * (len(sub_r) + len(sub_q))):
        return {}, 0, "phase_index_limit"

    full_b_toks = [st.token if _is_full_step(st) else None for st in full_prob.ref_steps]
    b_by_can, b_raw_k2 = _collect_b_maximal_occs(b_toks, b_runs, full_b_toks, sb_off)
    q_raw_k2 = {
        tuple(q_toks[s : s + p])  # type: ignore[arg-type]
        for rs, re, p in q_runs if re - rs >= 2 * p
        for s in range(rs, min(rs + p, re - 2 * p + 1))
    }
    b_pos: dict[tuple[str, str], list[int]] = collections.defaultdict(list)
    for idx, tk in enumerate(b_toks):
        if tk is not None:
            b_pos[tk].append(idx)
    b_loci_by_can: dict[tuple[tuple[str, str], ...], list[tuple[int, int]]] = collections.defaultdict(list)
    for rs, re, p in b_runs:
        if re - rs >= 2 * p:
            b_loci_by_can[canonical_rotation(b_toks[rs : rs + p])].append((rs, re))  # type: ignore[arg-type]
    m_full = len(full_b_toks)
    for raw_u in sorted(q_raw_k2):
        p, can_u = len(raw_u), canonical_rotation(raw_u)  # type: ignore[arg-type]
        for s in b_pos.get(raw_u[0], ()):  # type: ignore[index]
            g1, g2 = sb_off + s, sb_off + s + p
            if s + p <= len(b_toks) and tuple(b_toks[s : s + p]) == raw_u:
                if not (g1 >= p and tuple(full_b_toks[g1 - p : g1]) == raw_u) and not (g2 + p <= m_full and tuple(full_b_toks[g2 : g2 + p]) == raw_u):
                    b_by_can[can_u].append((s, s + p, 1, raw_u))  # type: ignore[arg-type]
                    b_loci_by_can[can_u].append((s, s + p))

    eff_rl = ref_lens if ref_lens is not None else _cum_bp_for_steps(sub_r, full_prob.nodes)[0]
    b_first, b_last = _node_id_span_bounds(full_prob.ref_steps)
    q_first, q_last = _node_id_span_bounds(full_prob.branch_steps)
    max_qk_by_can: dict[tuple[tuple[str, str], ...], int] = collections.defaultdict(int)
    for rs, re, p in q_runs:
        if re - rs >= 2 * p:
            cu = canonical_rotation(q_toks[rs : rs + p])  # type: ignore[arg-type]
            max_qk_by_can[cu] = max(max_qk_by_can[cu], (re - rs) // p)
    b_mid_by_can: dict[tuple[tuple[str, str], ...], bool] = {}
    span_by_can: dict[tuple[tuple[str, str], ...], tuple[int, int, int, int]] = {}
    for can_u in b_by_can:
        nids = {nid for nid, _ in can_u}
        fb, lb = min(b_first[nid] for nid in nids), max(b_last[nid] for nid in nids)
        fq = min((q_first[nid] for nid in nids if nid in q_first), default=len(full_prob.branch_steps))
        lq = max((q_last[nid] for nid in nids if nid in q_last), default=-1)
        span_by_can[can_u] = (fb, lb, fq, lq)
        loci = b_loci_by_can[can_u]
        has_mid = any(fb < sb_off + rs and lb >= sb_off + re for rs, re in loci)
        if not has_mid and max_qk_by_can.get(can_u, 0) > 64 and len(loci) == 1:
            has_mid = _flanks_may_hom_align_unit(can_u, sub_r, full_prob.nodes, eff_rl, loci[0][0], loci[0][1], min_hom_bp, cfg)
        b_mid_by_can[can_u] = has_mid

    q_by_can = _collect_q_run_occs(q_toks, q_runs, b_mid_by_can)
    q_pos: dict[tuple[str, str], list[int]] = collections.defaultdict(list)
    for idx, tk in enumerate(q_toks):
        if tk is not None:
            q_pos[tk].append(idx)
    for raw_u in sorted(b_raw_k2):
        p, can_u = len(raw_u), canonical_rotation(raw_u)
        _, _, fq, lq = span_by_can[can_u]
        if not b_mid_by_can[can_u]:
            for j1 in {max(0, fq - sq_off), max(0, lq - sq_off - p + 1)}:
                if j1 + p <= len(q_toks) and tuple(q_toks[j1 : j1 + p]) == raw_u:
                    q_by_can[can_u].append((j1, j1 + p, 1, raw_u))
        else:
            for j1 in q_pos.get(raw_u[0], ()):
                if j1 + p <= len(q_toks) and tuple(q_toks[j1 : j1 + p]) == raw_u:
                    q_by_can[can_u].append((j1, j1 + p, 1, raw_u))

    q_runs_by_can: dict[tuple[tuple[str, str], ...], list[tuple[int, int]]] = collections.defaultdict(list)
    for rs, re, p in q_runs:
        if re - rs >= 2 * p:
            q_runs_by_can[canonical_rotation(q_toks[rs : rs + p])].append((rs, re))  # type: ignore[arg-type]
    cnv_by_start: dict[tuple[int, int], list[_TransitionEdge]] = collections.defaultdict(list)
    total_cnv = 0
    for can_u in sorted(set(b_by_can) & set(q_by_can)):
        u_bp = _unit_bp_len(can_u, full_prob.nodes)
        total_cnv, cnv_fb = _append_cnv_edges_for_unit(
            can_u, b_toks, eff_rl, b_by_can[can_u], q_by_can[can_u], q_runs_by_can.get(can_u, ()),
            span_by_can[can_u], sb_off, sq_off, u_bp, min_hom_bp, cfg, max_edges, cnv_by_start, total_cnv,
        )
        if cnv_fb is not None:
            return cnv_by_start, total_cnv, cnv_fb
    return cnv_by_start, total_cnv, None


def _build_dead_token_bounds(
    steps: Sequence[Step], lens: Sequence[int], opp_last: dict[tuple[str, str], int],
    opp_len: int, max_toks: int = 16,
) -> tuple[tuple[int, list[int]], ...]:
    """Build suffix bp tables for tokens absent from the suffix of the opposing sequence."""
    bp_by_tok: dict[tuple[str, str], int] = collections.defaultdict(int)
    for k, st in enumerate(steps):
        if _is_full_step(st) and st.token in opp_last and opp_last[st.token] < opp_len - 1:
            bp_by_tok[st.token] += lens[k]
    if not bp_by_tok:
        return ()
    sel = sorted(bp_by_tok, key=lambda tk: (-bp_by_tok[tk], tk))[:max_toks]
    s_len = len(steps)
    arrs: dict[tuple[str, str], list[int]] = {tk: [0] * (s_len + 1) for tk in sel}
    sel_set = set(sel)
    for k in range(s_len - 1, -1, -1):
        st = steps[k]
        for tk in sel:
            arrs[tk][k] = arrs[tk][k + 1]
        if _is_full_step(st) and st.token in sel_set:
            arrs[st.token][k] += lens[k]
    return tuple((opp_last[tk], arrs[tk]) for tk in sel)


def _build_suffix_bounds(
    sub_r: Sequence[Step], sub_q: Sequence[Step], ref_lens: Sequence[int], q_lens: Sequence[int],
    cnv_by_start: dict[tuple[int, int], list[_TransitionEdge]], hom_by_start: dict[tuple[int, int], list[_TransitionEdge]],
) -> _SuffixBounds:
    """Precompute O(m + n) admissible suffix upper-bound arrays."""
    m, n = len(sub_r), len(sub_q)
    b_toks = {s.token for s in sub_r if _is_full_step(s)}
    q_toks = {s.token for s in sub_q if _is_full_step(s)}
    b_last_tok = {sb.token: i for i, sb in enumerate(sub_r) if _is_full_step(sb)}
    q_last_tok = {sq.token: j for j, sq in enumerate(sub_q) if _is_full_step(sq)}
    q_last_nid = {sq.node_id: j for j, sq in enumerate(sub_q) if _is_full_step(sq)}
    rem_b, rem_b_m, max_inv_j = [0] * (m + 1), [0] * (m + 1), [-1] * (m + 1)
    for i in range(m - 1, -1, -1):
        sb = sub_r[i]
        rem_b[i] = rem_b[i + 1] + ref_lens[i]
        rem_b_m[i] = rem_b_m[i + 1] + (ref_lens[i] if (_is_full_step(sb) and sb.token in q_toks) else 0)
        max_inv_j[i] = max(max_inv_j[i + 1], q_last_nid.get(sb.node_id, -1) if _is_full_step(sb) else -1)
    rem_q, rem_q_m = [0] * (n + 1), [0] * (n + 1)
    for j in range(n - 1, -1, -1):
        sq = sub_q[j]
        rem_q[j] = rem_q[j + 1] + q_lens[j]
        rem_q_m[j] = rem_q_m[j + 1] + (q_lens[j] if (_is_full_step(sq) and sq.token in b_toks) else 0)
    b_dead = _build_dead_token_bounds(sub_r, ref_lens, q_last_tok, n)
    q_dead = _build_dead_token_bounds(sub_q, q_lens, b_last_tok, m)
    max_cnv_j, max_hom_j = [-1] * (m + 1), [-1] * (m + 1)
    q_ex, b_ex, hom_cov = [0] * (m + 1), [0] * (n + 1), [0] * (m + 1)
    for (i1, j1), elist in cnv_by_start.items():
        max_cnv_j[i1] = max(max_cnv_j[i1], j1)
        for e in elist:
            if e.k_alt > e.k_ref:
                q_ex[i1] = max(q_ex[i1], (e.k_alt - e.k_ref) * e.unit_bp)
            else:
                b_ex[j1] = max(b_ex[j1], (e.k_ref - e.k_alt) * e.unit_bp)
    for (i1, j1), elist in hom_by_start.items():
        max_hom_j[i1] = max(max_hom_j[i1], j1)
        for e in elist:
            hom_cov[i1] = max(hom_cov[i1], e.hom_cov_bp)
    suf_q_ex, suf_hom, suf_b_ex = [0] * (m + 1), [0] * (m + 1), [0] * (n + 1)
    for i in range(m - 1, -1, -1):
        max_cnv_j[i] = max(max_cnv_j[i], max_cnv_j[i + 1])
        max_hom_j[i] = max(max_hom_j[i], max_hom_j[i + 1])
        suf_q_ex[i], suf_hom[i] = suf_q_ex[i + 1] + q_ex[i], suf_hom[i + 1] + hom_cov[i]
    for j in range(n - 1, -1, -1):
        suf_b_ex[j] = suf_b_ex[j + 1] + b_ex[j]
    return _SuffixBounds(rem_b_m, rem_q_m, rem_b, rem_q, max_cnv_j, max_inv_j, max_hom_j, suf_q_ex, suf_b_ex, suf_hom, b_dead, q_dead)


def _iter_s123_transitions(
    prob: WindowProblem, ref_lens: Sequence[int], cnv_by_start: dict[tuple[int, int], list[_TransitionEdge]],
    m: int, n: int, i: int, j: int,
) -> list[tuple[int, int, tuple[int, int, int]]]:
    """Return 1-mode `(i2, j2, score3)` transitions without HOMOLOG_BLOCK edges."""
    out: list[tuple[int, int, tuple[int, int, int]]] = []
    if i < m:
        out.append((i + 1, j, (0, 0, 0)))
    if j < n:
        out.append((i, j + 1, (0, 0, 0)))
    if i < m and j < n:
        sb, sq = prob.ref_steps[i], prob.branch_steps[j]
        if _is_full_step(sb) and _is_full_step(sq) and sb.node_id == sq.node_id:
            lb = ref_lens[i]
            out.append((i + 1, j + 1, (2 * lb, lb, 0) if sb.orient == sq.orient else (0, 0, 2 * lb)))
        for e in cnv_by_start.get((i, j), ()):
            out.append((e.i2, e.j2, e.base_score[:3]))
    return out


def _compute_s123_reachability(
    prob: WindowProblem, ref_lens: Sequence[int], q_lens: Sequence[int],
    cnv_by_start: dict[tuple[int, int], list[_TransitionEdge]], max_states: int, max_edges: int,
) -> tuple[tuple[int, int, int], dict[int, tuple[int, int, int]], dict[int, tuple[int, int, int]]] | None:
    """Compute exact 1-mode `(S1, S2, S3)` fwd/bwd tables for lossless HOMOLOG_BLOCK pruning."""
    m, n = len(prob.ref_steps), len(prob.branch_steps)
    n_cols = n + 1
    bounds = _build_suffix_bounds(prob.ref_steps, prob.branch_steps, ref_lens, q_lens, cnv_by_start, {})
    if bounds.upper_bound(0, 0)[:3] == (0, 0, 0):
        return None
    layers: list[dict[int, tuple[int, int, int]]] = [{} for _ in range(m + n + 1)]
    layers[0][0] = (0, 0, 0)
    lb3: tuple[int, int, int] = (0, 0, 0)
    for diag in range(m + n + 1):
        layer = layers[diag]
        if not layer:
            continue
        if diag == m + n:
            lb3 = max([lb3, *layer.values()])
            break
        ranked = sorted(
            layer.items(),
            key=lambda kv: (
                kv[1][0] + bounds.upper_bound(kv[0] // n_cols, kv[0] % n_cols)[0],
                kv[1][1] + bounds.upper_bound(kv[0] // n_cols, kv[0] % n_cols)[1],
                kv[1][2] + bounds.upper_bound(kv[0] // n_cols, kv[0] % n_cols)[2],
            ),
            reverse=True,
        )[:_BEAM_WIDTH]
        for cell, u3 in ranked:
            i, j = divmod(cell, n_cols)
            for i2, j2, s3 in _iter_s123_transitions(prob, ref_lens, cnv_by_start, m, n, i, j):
                cand = (u3[0] + s3[0], u3[1] + s3[1], u3[2] + s3[2])
                vc = i2 * n_cols + j2
                if vc not in layers[i2 + j2] or cand > layers[i2 + j2][vc]:
                    layers[i2 + j2][vc] = cand

    fwd3: dict[int, tuple[int, int, int]] = {0: (0, 0, 0)}
    buckets: list[list[int]] = [[] for _ in range(m + n + 1)]
    buckets[0].append(0)
    edge_ops = 0
    for diag in range(m + n):
        for cell in buckets[diag]:
            u3, (i, j) = fwd3[cell], divmod(cell, n_cols)
            ub = bounds.upper_bound(i, j)
            if (u3[0] + ub[0], u3[1] + ub[1], u3[2] + ub[2]) < lb3:
                continue
            for i2, j2, s3 in _iter_s123_transitions(prob, ref_lens, cnv_by_start, m, n, i, j):
                c3 = (u3[0] + s3[0], u3[1] + s3[1], u3[2] + s3[2])
                ub2 = bounds.upper_bound(i2, j2)
                if (c3[0] + ub2[0], c3[1] + ub2[1], c3[2] + ub2[2]) < lb3:
                    continue
                edge_ops += 1
                if edge_ops > max_edges:
                    return None
                vc = i2 * n_cols + j2
                if vc not in fwd3:
                    if len(fwd3) >= max_states:
                        return None
                    fwd3[vc] = c3
                    buckets[i2 + j2].append(vc)
                elif c3 > fwd3[vc]:
                    fwd3[vc] = c3

    best3 = fwd3.get(m * n_cols + n)
    if best3 is None:
        return None
    bwd3: dict[int, tuple[int, int, int]] = {m * n_cols + n: (0, 0, 0)}
    for diag in range(m + n - 1, -1, -1):
        for cell in buckets[diag]:
            u3, (i, j) = fwd3[cell], divmod(cell, n_cols)
            ub = bounds.upper_bound(i, j)
            if (u3[0] + ub[0], u3[1] + ub[1], u3[2] + ub[2]) < best3:
                continue
            best_b = _NEG_INF_3
            for i2, j2, s3 in _iter_s123_transitions(prob, ref_lens, cnv_by_start, m, n, i, j):
                vb = bwd3.get(i2 * n_cols + j2)
                if vb is not None:
                    best_b = max(best_b, (s3[0] + vb[0], s3[1] + vb[1], s3[2] + vb[2]))
            if best_b != _NEG_INF_3:
                bwd3[cell] = best_b
    return best3, fwd3, bwd3


def _build_step_bitmasks(
    ref_steps: Sequence[Step], branch_steps: Sequence[Step],
) -> tuple[list[int], list[int]]:
    """Assign each shared node_id a unique bit and private nodes 0."""
    shared = {s.node_id for s in ref_steps} & {s.node_id for s in branch_steps}
    nid_to_bit = {nid: 1 << idx for idx, nid in enumerate(sorted(shared))}
    b_bits = [nid_to_bit.get(st.node_id, 0) for st in ref_steps]
    q_bits = [nid_to_bit.get(st.node_id, 0) for st in branch_steps]
    return b_bits, q_bits


def _span_bitmask(bits: Sequence[int], lo: int, hi: int) -> int:
    """Compute bitmask union over `bits[lo:hi]`."""
    mask = 0
    for idx in range(lo, hi):
        mask |= bits[idx]
    return mask


def _collect_kmer_side_spans(
    hits: np.ndarray, h_arr: np.ndarray, cum_arr: np.ndarray,
    step_bits: Sequence[int], k_pigeon: int,
) -> tuple[dict[int, set[tuple[int, int]]], dict[int, int], dict[tuple[int, int], int]]:
    """Map k-mer hashes on one axis to step intervals, span bitmasks, and required-bit intersections."""
    los = (np.searchsorted(cum_arr, hits, side="right") - 1).tolist()
    his = np.searchsorted(cum_arr, hits + k_pigeon, side="left").tolist()
    by_h: dict[int, set[tuple[int, int]]] = collections.defaultdict(set)
    req_and: dict[int, int] = {}
    masks: dict[tuple[int, int], int] = {}
    for h_val, lo, hi in zip(h_arr[hits].tolist(), los, his):
        sp = (lo, hi)
        by_h[h_val].add(sp)
        m_val = masks.get(sp)
        if m_val is None:
            m_val = _span_bitmask(step_bits, lo, hi)
            masks[sp] = m_val
        req_and[h_val] = m_val if h_val not in req_and else (req_and[h_val] & m_val)
    return by_h, req_and, masks


def _collect_filtered_side_pair(
    s_hits: np.ndarray, s_arr: np.ndarray, s_cum: np.ndarray, s_bits: Sequence[int],
    l_hits: np.ndarray, l_arr: np.ndarray, l_cum: np.ndarray, l_bits: Sequence[int],
    k_pigeon: int,
) -> tuple[set[int], dict[int, set[tuple[int, int]]], dict[tuple[int, int], int], dict[int, set[tuple[int, int]]], dict[tuple[int, int], int]]:
    """Index the smaller k-mer hit array first and filter the larger array by bit-disjointness."""
    s_by_h, s_req, s_masks = _collect_kmer_side_spans(s_hits, s_arr, s_cum, s_bits, k_pigeon)
    has_priv_l = any(b == 0 for b in l_bits)
    if has_priv_l:
        good_h = set(s_by_h)
    else:
        l_all = _span_bitmask(l_bits, 0, len(l_bits))
        good_h = {h for h, req in s_req.items() if (l_all & ~req) != 0}
    if not good_h:
        return set(), {}, {}, {}, {}
    if len(good_h) < len(s_by_h):
        l_hits = l_hits[np.isin(l_arr[l_hits], np.fromiter(good_h, dtype=np.uint64, count=len(good_h)))]
    l_by_h, _, l_masks = _collect_kmer_side_spans(l_hits, l_arr, l_cum, l_bits, k_pigeon)
    return good_h, s_by_h, s_masks, l_by_h, l_masks


def _find_disjoint_kmer_rects(
    b_full: str, q_full: str, ref_cum: Sequence[int], q_cum: Sequence[int],
    b_bits: Sequence[int], q_bits: Sequence[int], k_pigeon: int,
) -> set[tuple[int, int, int, int]]:
    """Build exact 64-bit k-mer inverted index and return disjoint hit rects `(bl, bh, ql, qh)`."""
    bh_arr = _rolling_kmer_hashes_u64(b_full, k_pigeon)
    qh_arr = _rolling_kmer_hashes_u64(q_full, k_pigeon)
    if bh_arr.size == 0 or qh_arr.size == 0:
        return set()
    common_h = np.intersect1d(bh_arr, qh_arr)
    if common_h.size == 0:
        return set()

    b_hits = np.flatnonzero(np.isin(bh_arr, common_h))
    q_hits = np.flatnonzero(np.isin(qh_arr, common_h))
    rc_arr, qc_arr = np.asarray(ref_cum, dtype=np.int64), np.asarray(q_cum, dtype=np.int64)
    if b_hits.size <= q_hits.size:
        good_h, b_by_h, b_masks, q_by_h, q_masks = _collect_filtered_side_pair(
            b_hits, bh_arr, rc_arr, b_bits, q_hits, qh_arr, qc_arr, q_bits, k_pigeon,
        )
    else:
        good_h, q_by_h, q_masks, b_by_h, b_masks = _collect_filtered_side_pair(
            q_hits, qh_arr, qc_arr, q_bits, b_hits, bh_arr, rc_arr, b_bits, k_pigeon,
        )
    if not good_h:
        return set()

    rects: set[tuple[int, int, int, int]] = set()
    for h_val in good_h:
        b_spans, q_spans = b_by_h.get(h_val), q_by_h.get(h_val)
        if not b_spans or not q_spans:
            continue
        for bl, bh in b_spans:
            bm = b_masks[(bl, bh)]
            for ql, qh in q_spans:
                if (bm & q_masks[(ql, qh)]) == 0:
                    rects.add((bl, bh, ql, qh))
    return rects


def _pareto_from_pairs(vl_min_vh: dict[int, int]) -> list[tuple[int, int]]:
    """Return strictly increasing `(vl, vh)` Pareto frontier pairs from `{vl: min_vh}`."""
    desc = sorted((-vl, vh) for vl, vh in vl_min_vh.items())
    rev_out: list[tuple[int, int]] = []
    best_vh = 1 << 60
    for neg_vl, vh in desc:
        if vh < best_vh:
            best_vh = vh
            rev_out.append((-neg_vl, vh))
    rev_out.reverse()
    return rev_out


def _attach_pareto_masks(
    pairs: Sequence[tuple[int, int]], v_bits: Sequence[int], vm_cache: dict[tuple[int, int], int],
) -> list[tuple[int, int, int]]:
    """Attach cached bitmask `_span_bitmask(v_bits, vl, vh)` to Pareto pairs."""
    out: list[tuple[int, int, int]] = []
    for vl, vh in pairs:
        vm = vm_cache.get((vl, vh))
        if vm is None:
            vm = _span_bitmask(v_bits, vl, vh)
            vm_cache[(vl, vh)] = vm
        out.append((vl, vh, vm))
    return out


def _merge_pareto(
    a: list[tuple[int, int, int]], b: list[tuple[int, int, int]], u_nm: int = 0,
) -> list[tuple[int, int, int]]:
    """O(|a|+|b|) Pareto merge keeping entries with `(vm & u_nm) == 0`."""
    if not u_nm:
        if not a:
            return b
        if not b:
            return a
    rev_out: list[tuple[int, int, int]] = []
    ia, ib, best_vh = len(a) - 1, len(b) - 1, 1 << 60
    while ia >= 0 or ib >= 0:
        if u_nm:
            while ia >= 0 and (a[ia][2] & u_nm) != 0:
                ia -= 1
            while ib >= 0 and (b[ib][2] & u_nm) != 0:
                ib -= 1
            if ia < 0 and ib < 0:
                break
        if ib < 0 or (ia >= 0 and (a[ia][0] > b[ib][0] or (a[ia][0] == b[ib][0] and a[ia][1] <= b[ib][1]))):
            vl, vh, vm = a[ia]
            ia -= 1
        else:
            vl, vh, vm = b[ib]
            ib -= 1
        if vh < best_vh:
            best_vh = vh
            rev_out.append((vl, vh, vm))
    rev_out.reverse()
    return rev_out


def _precompute_v_min_bp(v_cum: Sequence[int], min_hom_bp: int) -> list[int]:
    """Return smallest `v2 > v1` with `v_cum[v2] - v_cum[v1] >= min_hom_bp`, else `b_len + 1`."""
    b_len = len(v_cum) - 1
    out = [b_len + 1] * b_len
    v2 = 1
    for v1 in range(b_len):
        if v2 <= v1:
            v2 = v1 + 1
        target = v_cum[v1] + min_hom_bp
        while v2 <= b_len and v_cum[v2] < target:
            v2 += 1
        out[v1] = v2
    return out


def _nz_sparse(bits: Sequence[int]) -> tuple[list[int], list[int]]:
    """Extract sparse `(positions, masks)` for non-zero entries in `bits`."""
    pos: list[int] = []
    vals: list[int] = []
    for idx, bm in enumerate(bits):
        if bm:
            pos.append(idx)
            vals.append(bm)
    return pos, vals


def _build_u_snaps(
    u1_vals: Sequence[int], u2_vals: Sequence[int], a_len: int,
) -> tuple[list[int], list[int]]:
    """Build `u1_snap[ul]` (largest idx with `U1[idx] <= ul`) and `u2_snap[uh]` (smallest idx with `U2[idx] >= uh`)."""
    u1_snap = [-1] * (a_len + 1)
    idx, n1 = -1, len(u1_vals)
    for ul in range(a_len + 1):
        while idx + 1 < n1 and u1_vals[idx + 1] <= ul:
            idx += 1
        u1_snap[ul] = idx
    u2_snap = [len(u2_vals)] * (a_len + 1)
    idx, n2 = 0, len(u2_vals)
    for uh in range(a_len + 1):
        while idx < n2 and u2_vals[idx] < uh:
            idx += 1
        u2_snap[uh] = idx
    return u1_snap, u2_snap


def _build_pareto_by_u1(
    rects: set[tuple[int, int, int, int]], swap: bool,
    u1_snap: Sequence[int], u2_snap: Sequence[int], n_u2: int, v_bits: Sequence[int],
) -> tuple[dict[int, dict[int, list[tuple[int, int, int]]]], bool]:
    """Snap rects onto `(r_u1, r_u2)` and build deduplicated Pareto lists with cached `v_bits` masks."""
    cell_min: dict[int, dict[int, dict[int, int]]] = {}
    has_degen = False
    for bl, bh, ql, qh in rects:
        ul, uh, vl, vh = (ql, qh, bl, bh) if swap else (bl, bh, ql, qh)
        r_u1, r_u2 = u1_snap[ul], u2_snap[uh]
        if r_u1 < 0 or r_u2 >= n_u2:
            continue
        if uh <= ul:
            has_degen = True
        by_u2 = cell_min.get(r_u1)
        if by_u2 is None:
            cell_min[r_u1] = {r_u2: {vl: vh}}
            continue
        vl_map = by_u2.get(r_u2)
        if vl_map is None:
            by_u2[r_u2] = {vl: vh}
        elif vl not in vl_map or vh < vl_map[vl]:
            vl_map[vl] = vh
    vm_cache: dict[tuple[int, int], int] = {}
    out: dict[int, dict[int, list[tuple[int, int, int]]]] = {}
    for r_u1, by_u2 in cell_min.items():
        out_u2: dict[int, list[tuple[int, int, int]]] = {}
        for r_u2, vl_map in by_u2.items():
            out_u2[r_u2] = _attach_pareto_masks(_pareto_from_pairs(vl_map), v_bits, vm_cache)
        out[r_u1] = out_u2
    return out, has_degen


def _filter_reach3_tables(
    reach3: tuple[tuple[int, int, int], dict[int, tuple[int, int, int]], dict[int, tuple[int, int, int]]],
    m: int, n: int, ref_cum: Sequence[int], q_cum: Sequence[int], min_hom_bp: int,
) -> tuple[
    bool, list[int], list[int],
    list[dict[tuple[int, int, int], list[int]]],
    list[dict[tuple[int, int, int], list[int]]],
] | None:
    """Apply Theorem 1 slack guard and axis-ordered `fwd3`/`bwd3` score-bucket grouping."""
    best3, fwd3, bwd3 = reach3
    if (
        best3[1] > ref_cum[m] - min_hom_bp
        or best3[1] > q_cum[n] - min_hom_bp
        or best3[0] + best3[2] > ref_cum[m] + q_cum[n] - 2 * min_hom_bp
    ):
        return None
    n_cols = n + 1
    f_raw: list[tuple[int, int, tuple[int, int, int]]] = []
    f_scores: set[tuple[int, int, int]] = set()
    for cell, f3 in fwd3.items():
        i1, j1 = divmod(cell, n_cols)
        if i1 < m and j1 < n and ref_cum[m] - ref_cum[i1] >= min_hom_bp and q_cum[n] - q_cum[j1] >= min_hom_bp:
            f_raw.append((i1, j1, f3))
            f_scores.add(f3)
    if not f_raw:
        return None
    b_pts: list[tuple[int, int, tuple[int, int, int]]] = []
    b_scores: set[tuple[int, int, int]] = set()
    b_rows: set[int] = set()
    b_cols: set[int] = set()
    for cell, b3 in bwd3.items():
        i2, j2 = divmod(cell, n_cols)
        if i2 > 0 and j2 > 0 and ref_cum[i2] >= min_hom_bp and q_cum[j2] >= min_hom_bp:
            if (best3[0] - b3[0], best3[1] - b3[1], best3[2] - b3[2]) in f_scores:
                b_pts.append((i2, j2, b3))
                b_scores.add(b3)
                b_rows.add(i2)
                b_cols.add(j2)
    if not b_pts:
        return None
    f_pts: list[tuple[int, int, tuple[int, int, int]]] = []
    f_rows: set[int] = set()
    f_cols: set[int] = set()
    for i1, j1, f3 in f_raw:
        if (best3[0] - f3[0], best3[1] - f3[1], best3[2] - f3[2]) in b_scores:
            f_pts.append((i1, j1, f3))
            f_rows.add(i1)
            f_cols.add(j1)
    if not f_pts:
        return None
    swap = (len(f_cols) * len(b_cols)) < (len(f_rows) * len(b_rows))
    u1_vals = sorted(f_cols if swap else f_rows)
    u2_vals = sorted(b_cols if swap else b_rows)
    u1_idx_map = {u: idx for idx, u in enumerate(u1_vals)}
    u2_idx_map = {u: idx for idx, u in enumerate(u2_vals)}
    fwd_by_u: list[dict[tuple[int, int, int], list[int]]] = [collections.defaultdict(list) for _ in u1_vals]
    bwd_by_u: list[dict[tuple[int, int, int], list[int]]] = [collections.defaultdict(list) for _ in u2_vals]
    for i1, j1, f3 in f_pts:
        u1, v1 = (j1, i1) if swap else (i1, j1)
        fwd_by_u[u1_idx_map[u1]][f3].append(v1)
    for bucket in fwd_by_u:
        for v_lst in bucket.values():
            v_lst.sort()
    for i2, j2, b3 in b_pts:
        u2, v2 = (j2, i2) if swap else (i2, j2)
        bwd_by_u[u2_idx_map[u2]][b3].append(v2)
    for bucket in bwd_by_u:
        for v_lst in bucket.values():
            v_lst.sort()
    return swap, u1_vals, u2_vals, fwd_by_u, bwd_by_u


def _scan_reach3_v_spans(
    u1: int, u2: int, v1_list: list[int], v2_list: list[int], cur_p: list[tuple[int, int, int]],
    u_nm: int, v_nz_pos: list[int], v_nz_bits: list[int], v_min_bp: list[int],
    b_len: int, max_pair_checks: int, total: int,
    spans: list[tuple[int, int, int, list[int], int, int]],
) -> tuple[int, bool]:
    """Two-pointer Pareto + conflict-jump scan for one `(u1, u2)` score-bucket pair."""
    n_p, n_v2, n_vnz, n_v1 = len(cur_p), len(v2_list), len(v_nz_pos), len(v1_list)
    p_idx, vi = 0, 0
    c_idx = bisect.bisect_left(v_nz_pos, v1_list[0]) if (u_nm and n_vnz) else n_vnz
    while vi < n_v1:
        v1 = v1_list[vi]
        min_bp = v_min_bp[v1]
        if min_bp > b_len:
            break
        while p_idx < n_p and cur_p[p_idx][0] < v1:
            p_idx += 1
        if p_idx >= n_p:
            break
        lo_v2 = cur_p[p_idx][1]
        if min_bp > lo_v2:
            lo_v2 = min_bp
        if u_nm and c_idx < n_vnz:
            while c_idx < n_vnz and (v_nz_pos[c_idx] < v1 or (v_nz_bits[c_idx] & u_nm) == 0):
                c_idx += 1
            hi_v2 = v_nz_pos[c_idx] if c_idx < n_vnz else b_len
        else:
            hi_v2 = b_len
        if lo_v2 > hi_v2:
            if hi_v2 >= b_len:
                break
            vi = bisect.bisect_left(v1_list, hi_v2 + 1, vi + 1)
            continue
        l_idx = bisect.bisect_left(v2_list, lo_v2)
        if l_idx >= n_v2:
            break
        r_idx = bisect.bisect_right(v2_list, hi_v2, l_idx)
        if r_idx > l_idx:
            cnt = r_idx - l_idx
            if total + cnt > max_pair_checks:
                return total + cnt, True
            total += cnt
            spans.append((u1, u2, v1, v2_list, l_idx, r_idx))
        vi += 1
    return total, False


def _expand_homolog_via_reach3(
    rects: set[tuple[int, int, int, int]], m: int, n: int,
    ref_cum: Sequence[int], q_cum: Sequence[int], b_bits: Sequence[int], q_bits: Sequence[int],
    min_hom_bp: int, reach3: tuple[tuple[int, int, int], dict[int, tuple[int, int, int]], dict[int, tuple[int, int, int]]],
    max_pair_checks: int,
) -> tuple[set[tuple[int, int, int, int]], int, str | None]:
    """Expand `rects` pruned by exact 1-mode `(S1, S2, S3)` reachability via Pareto sweep."""
    if not rects:
        return set(), 0, None
    best3 = reach3[0]
    filtered = _filter_reach3_tables(reach3, m, n, ref_cum, q_cum, min_hom_bp)
    if filtered is None:
        return set(), 0, None
    swap, u1_vals, u2_vals, fwd_by_u, bwd_by_u = filtered
    a_len, b_len = (n, m) if swap else (m, n)
    u_cum, v_cum = (q_cum, ref_cum) if swap else (ref_cum, q_cum)
    u_bits, v_bits = (q_bits, b_bits) if swap else (b_bits, q_bits)
    u1_snap, u2_snap = _build_u_snaps(u1_vals, u2_vals, a_len)
    by_u1, has_degen = _build_pareto_by_u1(rects, swap, u1_snap, u2_snap, len(u2_vals), v_bits)
    if not by_u1:
        return set(), 0, None

    v_min_bp = _precompute_v_min_bp(v_cum, min_hom_bp)
    u_nz_pos, u_nz_bits = _nz_sparse(u_bits)
    v_nz_pos, v_nz_bits = _nz_sparse(v_bits)
    row_p: list[list[tuple[int, int, int]]] = [[] for _ in u2_vals]
    spans: list[tuple[int, int, int, list[int], int, int]] = []
    total, n_u2, n_u_nz = 0, len(u2_vals), len(u_nz_pos)

    for u1_idx in range(len(u1_vals) - 1, -1, -1):
        u1 = u1_vals[u1_idx]
        for r_u2, cell_p in by_u1.get(u1_idx, {}).items():
            row_p[r_u2] = _merge_pareto(row_p[r_u2], cell_p)
        start_u2 = bisect.bisect_right(u2_vals, u1)
        cur_p: list[tuple[int, int, int]] = []
        if has_degen and start_u2 > 0:
            for k in range(start_u2):
                if row_p[k]:
                    cur_p = _merge_pareto(cur_p, row_p[k])
        u_nm, un_idx = 0, bisect.bisect_left(u_nz_pos, u1)
        fwd_u = fwd_by_u[u1_idx]
        for u2_idx in range(start_u2, n_u2):
            u2 = u2_vals[u2_idx]
            prev_nm = u_nm
            while un_idx < n_u_nz and u_nz_pos[un_idx] < u2:
                u_nm |= u_nz_bits[un_idx]
                un_idx += 1
            if u_nm != prev_nm and cur_p:
                cur_p = [it for it in cur_p if (it[2] & u_nm) == 0]
            if row_p[u2_idx]:
                cur_p = _merge_pareto(cur_p, row_p[u2_idx], u_nm)
            if not cur_p or u_cum[u2] - u_cum[u1] < min_hom_bp:
                continue
            bwd_u = bwd_by_u[u2_idx]
            if len(fwd_u) <= len(bwd_u):
                for f3, v1_list in fwd_u.items():
                    v2_list = bwd_u.get((best3[0] - f3[0], best3[1] - f3[1], best3[2] - f3[2]))
                    if v2_list is not None:
                        total, over = _scan_reach3_v_spans(
                            u1, u2, v1_list, v2_list, cur_p, u_nm, v_nz_pos, v_nz_bits,
                            v_min_bp, b_len, max_pair_checks, total, spans,
                        )
                        if over:
                            return set(), max_pair_checks + 1, f"homolog_pair_limit({max_pair_checks + 1}>{max_pair_checks})"
            else:
                for b3, v2_list in bwd_u.items():
                    v1_list = fwd_u.get((best3[0] - b3[0], best3[1] - b3[1], best3[2] - b3[2]))
                    if v1_list is not None:
                        total, over = _scan_reach3_v_spans(
                            u1, u2, v1_list, v2_list, cur_p, u_nm, v_nz_pos, v_nz_bits,
                            v_min_bp, b_len, max_pair_checks, total, spans,
                        )
                        if over:
                            return set(), max_pair_checks + 1, f"homolog_pair_limit({max_pair_checks + 1}>{max_pair_checks})"

    cands: set[tuple[int, int, int, int]] = set()
    if swap:
        for u1, u2, v1, v2_list, l_idx, r_idx in spans:
            for k in range(l_idx, r_idx):
                cands.add((v1, v2_list[k], u1, u2))
    else:
        for u1, u2, v1, v2_list, l_idx, r_idx in spans:
            for k in range(l_idx, r_idx):
                cands.add((u1, u2, v1, v2_list[k]))
    return cands, len(cands), None


def _scan_noreach3_v_spans(
    u1: int, u2: int, cur_p: list[tuple[int, int, int]], u_nm: int,
    v_nz_pos: list[int], v_nz_bits: list[int], v_min_bp: list[int],
    b_len: int, max_pair_checks: int, total: int,
    spans: list[tuple[int, int, int, int, int]],
) -> tuple[int, bool]:
    """Two-pointer Pareto + conflict-jump scan for one `(u1, u2)` with `reach3=None`."""
    n_p, n_vnz = len(cur_p), len(v_nz_pos)
    p_idx, c_idx, v1 = 0, 0, 0
    max_v1 = cur_p[-1][0]
    if max_v1 >= b_len:
        max_v1 = b_len - 1
    while v1 <= max_v1:
        min_bp = v_min_bp[v1]
        if min_bp > b_len:
            break
        while p_idx < n_p and cur_p[p_idx][0] < v1:
            p_idx += 1
        if p_idx >= n_p:
            break
        lo_v2 = cur_p[p_idx][1]
        if min_bp > lo_v2:
            lo_v2 = min_bp
        if u_nm and c_idx < n_vnz:
            while c_idx < n_vnz and (v_nz_pos[c_idx] < v1 or (v_nz_bits[c_idx] & u_nm) == 0):
                c_idx += 1
            hi_v2 = v_nz_pos[c_idx] if c_idx < n_vnz else b_len
        else:
            hi_v2 = b_len
        if lo_v2 > hi_v2:
            if hi_v2 >= b_len:
                break
            v1 = hi_v2 + 1
            continue
        cnt = hi_v2 - lo_v2 + 1
        if total + cnt > max_pair_checks:
            return total + cnt, True
        total += cnt
        spans.append((u1, u2, v1, lo_v2, hi_v2))
        v1 += 1
    return total, False


def _expand_homolog_rects_no_reach3(
    rects: set[tuple[int, int, int, int]], m: int, n: int,
    ref_cum: Sequence[int], q_cum: Sequence[int], b_bits: Sequence[int], q_bits: Sequence[int],
    min_hom_bp: int, max_pair_checks: int,
) -> tuple[set[tuple[int, int, int, int]], int, str | None]:
    """Expand `rects` without reach3 using axis-ordered Pareto frontier sweep."""
    swap = n < m
    a_len, b_len = (n, m) if swap else (m, n)
    u_cum, v_cum = (q_cum, ref_cum) if swap else (ref_cum, q_cum)
    u_bits, v_bits = (q_bits, b_bits) if swap else (b_bits, q_bits)
    if not rects or u_cum[a_len] < min_hom_bp or v_cum[b_len] < min_hom_bp:
        return set(), 0, None
    cell_min: dict[int, dict[int, dict[int, int]]] = {}
    for bl, bh, ql, qh in rects:
        ul, uh, vl, vh = (ql, qh, bl, bh) if swap else (bl, bh, ql, qh)
        by_u2 = cell_min.get(ul)
        if by_u2 is None:
            cell_min[ul] = {uh: {vl: vh}}
            continue
        vl_map = by_u2.get(uh)
        if vl_map is None:
            by_u2[uh] = {vl: vh}
        elif vl not in vl_map or vh < vl_map[vl]:
            vl_map[vl] = vh
    vm_cache: dict[tuple[int, int], int] = {}
    by_u1: dict[int, dict[int, list[tuple[int, int, int]]]] = {}
    for ul, by_u2 in cell_min.items():
        by_u1[ul] = {uh: _attach_pareto_masks(_pareto_from_pairs(vl_map), v_bits, vm_cache) for uh, vl_map in by_u2.items()}

    v_min_bp = _precompute_v_min_bp(v_cum, min_hom_bp)
    v_nz_pos, v_nz_bits = _nz_sparse(v_bits)
    row_p: list[list[tuple[int, int, int]]] = [[] for _ in range(a_len + 1)]
    spans: list[tuple[int, int, int, int, int]] = []
    total = 0
    for u1 in range(a_len - 1, -1, -1):
        for uh, cell_p in by_u1.get(u1, {}).items():
            row_p[uh] = _merge_pareto(row_p[uh], cell_p)
        if u_cum[a_len] - u_cum[u1] < min_hom_bp:
            continue
        cur_p: list[tuple[int, int, int]] = row_p[u1] if row_p[u1] else []
        u_nm = 0
        for u2 in range(u1 + 1, a_len + 1):
            step_b = u_bits[u2 - 1]
            if step_b:
                new_nm = u_nm | step_b
                if new_nm != u_nm:
                    u_nm = new_nm
                    if cur_p:
                        cur_p = [it for it in cur_p if (it[2] & u_nm) == 0]
            if row_p[u2]:
                cur_p = _merge_pareto(cur_p, row_p[u2], u_nm)
            if not cur_p or u_cum[u2] - u_cum[u1] < min_hom_bp:
                continue
            total, over = _scan_noreach3_v_spans(
                u1, u2, cur_p, u_nm, v_nz_pos, v_nz_bits, v_min_bp, b_len, max_pair_checks, total, spans,
            )
            if over:
                return set(), max_pair_checks + 1, f"homolog_pair_limit({max_pair_checks + 1}>{max_pair_checks})"

    cands: set[tuple[int, int, int, int]] = set()
    if swap:
        for u1, u2, v1, lo_v2, hi_v2 in spans:
            for v2 in range(lo_v2, hi_v2 + 1):
                cands.add((v1, v2, u1, u2))
    else:
        for u1, u2, v1, lo_v2, hi_v2 in spans:
            for v2 in range(lo_v2, hi_v2 + 1):
                cands.add((u1, u2, v1, v2))
    return cands, len(cands), None


def _expand_homolog_candidates(
    rects: set[tuple[int, int, int, int]] | None, m: int, n: int,
    ref_cum: Sequence[int], q_cum: Sequence[int], b_bits: Sequence[int], q_bits: Sequence[int],
    min_hom_bp: int, reach3: tuple[tuple[int, int, int], dict[int, tuple[int, int, int]], dict[int, tuple[int, int, int]]] | None,
    max_pair_checks: int,
) -> tuple[set[tuple[int, int, int, int]], int, str | None]:
    """Expand hit rectangles (or all disjoint spans when fallback) into candidate `(i1, i2, j1, j2)` tuples."""
    if rects is None:
        cands: set[tuple[int, int, int, int]] = set()
        pair_checks = 0
        for i1 in range(m):
            b_nm = 0
            for i2 in range(i1 + 1, m + 1):
                b_nm |= b_bits[i2 - 1]
                if ref_cum[i2] - ref_cum[i1] < min_hom_bp:
                    continue
                for j1 in range(n):
                    if (b_nm & q_bits[j1]) != 0:
                        continue
                    for j2 in range(j1 + 1, n + 1):
                        if (b_nm & q_bits[j2 - 1]) != 0:
                            break
                        if q_cum[j2] - q_cum[j1] < min_hom_bp:
                            continue
                        pair_checks += 1
                        if pair_checks > max_pair_checks:
                            return cands, pair_checks, f"homolog_pair_limit({pair_checks}>{max_pair_checks})"
                        cands.add((i1, i2, j1, j2))
        return cands, pair_checks, None
    if reach3 is not None:
        return _expand_homolog_via_reach3(rects, m, n, ref_cum, q_cum, b_bits, q_bits, min_hom_bp, reach3, max_pair_checks)
    return _expand_homolog_rects_no_reach3(rects, m, n, ref_cum, q_cum, b_bits, q_bits, min_hom_bp, max_pair_checks)


def _exceeds_homolog_align_budget(
    cands: set[tuple[int, int, int, int]],
    b_full: str, q_full: str, ref_cum: Sequence[int], q_cum: Sequence[int], max_align_calls: int,
) -> int | None:
    """Return exceeded alignment count (>max_align_calls) before initializing aligners."""
    seen: set[tuple[str, str]] = set()
    for i1, i2, j1, j2 in cands:
        bs0, be0, qs0, qe0 = ref_cum[i1], ref_cum[i2], q_cum[j1], q_cum[j2]
        if be0 <= bs0 or qe0 <= qs0:
            continue
        b_seq, q_seq = b_full[bs0:be0], q_full[qs0:qe0]
        if be0 - bs0 == qe0 - qs0 and b_seq == q_seq:
            continue
        seen.add((b_seq, q_seq))
        if len(seen) > max_align_calls:
            return len(seen)
    return None


def _eval_homolog_cov(
    i1: int, i2: int, j1: int, j2: int, b_full: str, q_full: str,
    ref_cum: Sequence[int], q_cum: Sequence[int], cfg: ShadowSolverConfig, min_hom_bp: int,
    cov_cache: dict[tuple[int, int, int, int], tuple[list[tuple[int, int]], int]],
    seq_cov_cache: dict[tuple[str, str], tuple[list[tuple[int, int]], int]],
    aligner_cache_by_b: dict[str, list[Any]], state: list[int],
    kmer_pairs: set[tuple[int, int, int, int]] | None,
) -> tuple[list[tuple[int, int]], int, bool]:
    """Evaluate exact homologous coverage for `(i1..i2, j1..j2)` with caching and budget guard."""
    ck = (i1, i2, j1, j2)
    cached = cov_cache.get(ck)
    if cached is not None:
        return cached[0], cached[1], False
    bs0, be0, qs0, qe0 = ref_cum[i1], ref_cum[i2], q_cum[j1], q_cum[j2]
    b_len, q_len = be0 - bs0, qe0 - qs0
    if b_len <= 0 or q_len <= 0:
        cov_cache[ck] = ([], 0)
        return [], 0, False
    if b_len == q_len and b_full[bs0:be0] == q_full[qs0:qe0]:
        res = ([(0, b_len)], b_len)
        cov_cache[ck] = res
        return res[0], res[1], False
    if kmer_pairs is not None and (q_len < min_hom_bp or ck not in kmer_pairs):
        cov_cache[ck] = ([], 0)
        return [], 0, False
    b_seq, q_seq = b_full[bs0:be0], q_full[qs0:qe0]
    seq_cached = seq_cov_cache.get((b_seq, q_seq))
    if seq_cached is not None:
        cov_cache[ck] = seq_cached
        return seq_cached[0], seq_cached[1], False
    state[0] += 1
    if state[0] > cfg.max_homolog_align_calls:
        return [], 0, True
    ac = aligner_cache_by_b.setdefault(b_seq, [None, None])
    ivs = covered_ref_intervals_from_branch(
        branch_seq_up=q_seq, backbone_seq_up=b_seq, min_sv_len=cfg.min_sv_len,
        cluster_id=cfg.cluster_id, cluster_win_id=cfg.cluster_win_id, aligner_cache=ac,
    )
    res = (ivs, sum(e - s for s, e in ivs))
    seq_cov_cache[(b_seq, q_seq)] = res
    cov_cache[ck] = res
    return res[0], res[1], False


def _compute_homolog_blocks_exact(
    prob: WindowProblem, ref_lens: Sequence[int], ref_cum: Sequence[int],
    q_lens: Sequence[int], q_cum: Sequence[int],
    cnv_by_start: dict[tuple[int, int], list[_TransitionEdge]],
    cfg: ShadowSolverConfig, max_states: int, max_edges: int, min_hom_bp: int,
    *, use_reach3: bool = True,
) -> tuple[list[_TransitionEdge], float, str | None]:
    """Enumerate boundary-tight cross-node HOMOLOG_BLOCKs using an exact 64-bit k-mer index."""
    t0 = time.perf_counter()
    m, n = len(prob.ref_steps), len(prob.branch_steps)
    if m == 0 or n == 0 or min_hom_bp <= 0 or ref_cum[m] < min_hom_bp or q_cum[n] < min_hom_bp:
        return [], 0.0, None
    b_full = "".join(_step_seq(st, prob.nodes).upper() for st in prob.ref_steps)
    q_full = "".join(_step_seq(st, prob.nodes).upper() for st in prob.branch_steps)
    if not b_full or not q_full:
        return [], 0.0, None

    b_bits, q_bits = _build_step_bitmasks(prob.ref_steps, prob.branch_steps)
    k_pigeon = _guaranteed_exact_seed_len(min_hom_bp, cfg.cluster_id) if (min_hom_bp >= 6 and cfg.cluster_id > 0.5) else 0
    rects: set[tuple[int, int, int, int]] | None = None
    reach3 = None
    use_kmer = cfg.max_homolog_align_calls > 0 and k_pigeon >= 6 and len(b_full) >= k_pigeon and len(q_full) >= k_pigeon
    if use_kmer:
        est_bytes = 24 * (len(b_full) + len(q_full)) + 65_536
        if est_bytes > cfg.max_homolog_index_bytes:
            return [], (time.perf_counter() - t0) * 1000.0, f"homolog_index_mem_limit({est_bytes}>{cfg.max_homolog_index_bytes})"
        rects = _find_disjoint_kmer_rects(b_full, q_full, ref_cum, q_cum, b_bits, q_bits, k_pigeon)
        if not rects:
            return [], (time.perf_counter() - t0) * 1000.0, None
        if use_reach3:
            est_pairs = 0
            for bl, bh, ql, qh in rects:
                est_pairs += (bl + 1) * (m - bh + 1) * (ql + 1) * (n - qh + 1)
                if est_pairs > 32:
                    break
            if est_pairs > 32:
                reach3 = _compute_s123_reachability(prob, ref_lens, q_lens, cnv_by_start, max_states, max_edges)

    cands, _, pair_fb = _expand_homolog_candidates(
        rects, m, n, ref_cum, q_cum, b_bits, q_bits, min_hom_bp, reach3, cfg.max_homolog_pair_checks,
    )
    if pair_fb is not None:
        return [], (time.perf_counter() - t0) * 1000.0, pair_fb
    over_n = _exceeds_homolog_align_budget(cands, b_full, q_full, ref_cum, q_cum, cfg.max_homolog_align_calls)
    if over_n is not None:
        return [], (time.perf_counter() - t0) * 1000.0, f"homolog_align_limit({over_n}>{cfg.max_homolog_align_calls})"

    cov_cache: dict[tuple[int, int, int, int], tuple[list[tuple[int, int]], int]] = {}
    seq_cov_cache: dict[tuple[str, str], tuple[list[tuple[int, int]], int]] = {}
    aligner_cache_by_b: dict[str, list[Any]] = {}
    align_state, bp0 = [0], prob.ref_bp_offset
    kmer_ok_set = cands if (use_kmer and reach3 is None) else None
    edges: list[_TransitionEdge] = []
    for i1, i2, j1, j2 in sorted(cands):
        ivs, cbp, over = _eval_homolog_cov(
            i1, i2, j1, j2, b_full, q_full, ref_cum, q_cum, cfg, min_hom_bp,
            cov_cache, seq_cov_cache, aligner_cache_by_b, align_state, kmer_ok_set,
        )
        if over:
            return [], (time.perf_counter() - t0) * 1000.0, f"homolog_align_limit({align_state[0]}>{cfg.max_homolog_align_calls})"
        b_total = ref_cum[i2] - ref_cum[i1]
        if cbp < min_hom_bp or not any(min(e, ref_lens[i1]) > s for s, e in ivs) or not any(e > max(s, b_total - ref_lens[i2 - 1]) for s, e in ivs):
            continue
        if j2 - j1 > 1:
            _, cbp_nf, over_nf = _eval_homolog_cov(
                i1, i2, j1 + 1, j2, b_full, q_full, ref_cum, q_cum, cfg, min_hom_bp,
                cov_cache, seq_cov_cache, aligner_cache_by_b, align_state, kmer_ok_set,
            )
            if over_nf:
                return [], (time.perf_counter() - t0) * 1000.0, f"homolog_align_limit({align_state[0]}>{cfg.max_homolog_align_calls})"
            if cbp_nf >= cbp:
                continue
            _, cbp_nl, over_nl = _eval_homolog_cov(
                i1, i2, j1, j2 - 1, b_full, q_full, ref_cum, q_cum, cfg, min_hom_bp,
                cov_cache, seq_cov_cache, aligner_cache_by_b, align_state, kmer_ok_set,
            )
            if over_nl:
                return [], (time.perf_counter() - t0) * 1000.0, f"homolog_align_limit({align_state[0]}>{cfg.max_homolog_align_calls})"
            if cbp_nl >= cbp:
                continue
        rem_abs = tuple((bp0 + ref_cum[i1] + rs, bp0 + ref_cum[i1] + re) for rs, re in subtract_intervals([(0, b_total)], ivs) if re > rs)
        edges.append(_TransitionEdge(
            "HOMOLOG_BLOCK", i1, i2, j1, j2, (0, 0, 0, 2 * cbp, 0, -(1 + len(rem_abs))),
            hom_residual_dels_abs=rem_abs, hom_cov_bp=cbp,
        ))
    return edges, (time.perf_counter() - t0) * 1000.0, None


def _iter_transitions(
    ctx: _DPContext, i: int, j: int, mode: int, *, include_del: bool = True, with_edge: bool = False,
) -> list[tuple[int, int, int, ScoreTuple, _TransitionEdge | None]]:
    """Return legal outgoing transitions from `(i, j, mode)`."""
    out: list[tuple[int, int, int, ScoreTuple, _TransitionEdge | None]] = []
    if include_del and i < ctx.m and mode != 2:
        out.append((i + 1, j, 1, (0, 0, 0, 0, 0, -1) if mode == 0 else _ZERO_SCORE, None))
    if j < ctx.n:
        sc = (0, 0, 0, 0, 0, -1) if mode != 2 else _ZERO_SCORE
        out.append((i, j + 1, 2, sc, _TransitionEdge("INS", i, i, j, j + 1, sc) if with_edge else None))
    if i < ctx.m and j < ctx.n:
        sb, sq = ctx.prob.ref_steps[i], ctx.prob.branch_steps[j]
        if _is_full_step(sb) and _is_full_step(sq) and sb.node_id == sq.node_id:
            lb = ctx.ref_lens[i]
            kind: Literal["STEP_MATCH", "INV_STEP_MATCH"] = "STEP_MATCH" if sb.orient == sq.orient else "INV_STEP_MATCH"
            sc = (2 * lb, lb, 0, 0, 0, 0) if kind == "STEP_MATCH" else (0, 0, 2 * lb, 0, 0, 0)
            out.append((i + 1, j + 1, 0, sc, _TransitionEdge(kind, i, i + 1, j, j + 1, sc) if with_edge else None))
        if ctx.cnv_by_start:
            for e in ctx.cnv_by_start.get((i, j), ()):
                out.append((e.i2, e.j2, 0, e.base_score, e if with_edge else None))
        if ctx.hom_by_start:
            for e in ctx.hom_by_start.get((i, j), ()):
                out.append((e.i2, e.j2, 0, e.base_score, e if with_edge else None))
    return out


def _compute_beam_lower_bound(ctx: _DPContext) -> ScoreTuple:
    """Run a fast fixed-width beam search to obtain a tight feasible score lower bound."""
    m, n, n_cols = ctx.m, ctx.n, ctx.n + 1
    best_lb: ScoreTuple = (0, 0, 0, 0, 0, (-1 if m > 0 else 0) + (-1 if n > 0 else 0))
    layers: list[dict[int, ScoreTuple]] = [{} for _ in range(m + n + 1)]
    layers[0][0] = _ZERO_SCORE
    for diag in range(m + n + 1):
        layer = layers[diag]
        if not layer:
            continue
        if diag == m + n:
            return max([best_lb, *layer.values()])
        if len(layer) <= _BEAM_WIDTH:
            ranked = list(layer.items())
        else:
            ranked = sorted(
                layer.items(),
                key=lambda kv: _add_score(kv[1], ctx.bounds.upper_bound((kv[0] // 3) // n_cols, (kv[0] // 3) % n_cols)),
                reverse=True,
            )[:_BEAM_WIDTH]
        for sid, u_sc in ranked:
            cell, mode = divmod(sid, 3)
            i, j = divmod(cell, n_cols)
            for i2, j2, nm, step_sc, _ in _iter_transitions(ctx, i, j, mode):
                cand, v_sid = _add_score(u_sc, step_sc), (i2 * n_cols + j2) * 3 + nm
                if v_sid not in layers[i2 + j2] or cand > layers[i2 + j2][v_sid]:
                    layers[i2 + j2][v_sid] = cand
    return best_lb


def _run_sparse_fwd_bwd(
    ctx: _DPContext, lb_score: ScoreTuple, max_states: int, max_edges: int,
) -> tuple[ScoreTuple, dict[int, ScoreTuple], dict[int, ScoreTuple], dict[tuple[int, int], ScoreTuple], str | None]:
    """Run pruned topological forward DP and backward DP, returning optimal scores and DEL exits."""
    if max_states < 1:
        return _ZERO_SCORE, {}, {}, {}, f"state_limit(>{max_states})"
    m, n, n_cols = ctx.m, ctx.n, ctx.n + 1
    fwd: dict[int, ScoreTuple] = {0: _ZERO_SCORE}
    buckets: list[list[int]] = [[] for _ in range(m + n + 1)]
    buckets[0].append(0)
    edge_ops = 0
    for diag in range(m + n):
        for u_sid in buckets[diag]:
            u_sc = fwd[u_sid]
            cell, mode = divmod(u_sid, 3)
            i, j = divmod(cell, n_cols)
            if _add_score(u_sc, ctx.bounds.upper_bound(i, j)) < lb_score:
                continue
            for i2, j2, nm, step_sc, _ in _iter_transitions(ctx, i, j, mode):
                cand = _add_score(u_sc, step_sc)
                if _add_score(cand, ctx.bounds.upper_bound(i2, j2)) < lb_score:
                    continue
                edge_ops += 1
                if edge_ops > max_edges:
                    return _ZERO_SCORE, fwd, {}, {}, f"edge_limit(>{max_edges})"
                v_sid = (i2 * n_cols + j2) * 3 + nm
                if v_sid not in fwd:
                    if len(fwd) >= max_states:
                        return _ZERO_SCORE, fwd, {}, {}, f"state_limit(>{max_states})"
                    fwd[v_sid] = cand
                    buckets[i2 + j2].append(v_sid)
                elif cand > fwd[v_sid]:
                    fwd[v_sid] = cand

    end_base = (m * n_cols + n) * 3
    opt_score = max(fwd.get(end_base + em, _NEG_INF_SCORE) for em in (0, 1, 2))
    bwd: dict[int, ScoreTuple] = {}
    bwd_del_exit: dict[tuple[int, int], ScoreTuple] = {}
    for em in (0, 1, 2):
        if fwd.get(end_base + em) == opt_score:
            bwd[end_base + em] = _ZERO_SCORE
            if em == 1:
                bwd_del_exit[(m, n)] = _ZERO_SCORE
    for diag in range(m + n - 1, -1, -1):
        for u_sid in buckets[diag]:
            cell, mode = divmod(u_sid, 3)
            i, j = divmod(cell, n_cols)
            if _add_score(fwd[u_sid], ctx.bounds.upper_bound(i, j)) < opt_score:
                continue
            best_b, best_ex = _NEG_INF_SCORE, bwd_del_exit.get((i, j), _NEG_INF_SCORE)
            for i2, j2, nm, step_sc, _ in _iter_transitions(ctx, i, j, mode):
                v_b = bwd.get((i2 * n_cols + j2) * 3 + nm)
                if v_b is None:
                    continue
                cand = _add_score(step_sc, v_b)
                best_b = max(best_b, cand)
                if mode == 1 and not (nm == 1 and i2 == i + 1 and j2 == j):
                    best_ex = max(best_ex, cand)
            if best_b != _NEG_INF_SCORE:
                bwd[u_sid] = best_b
            if mode == 1 and best_ex != _NEG_INF_SCORE:
                bwd_del_exit[(i, j)] = best_ex
    return opt_score, fwd, bwd, bwd_del_exit, None


def _build_opt_graph(
    ctx: _DPContext, opt_score: ScoreTuple, fwd: dict[int, ScoreTuple],
    bwd: dict[int, ScoreTuple], bwd_del_exit: dict[tuple[int, int], ScoreTuple], max_edges: int,
) -> tuple[_OptGraph | None, str | None]:
    """Construct collapsed OptGraph with maximal DEL edges and exact path counts."""
    m, n, n_cols = ctx.m, ctx.n, ctx.n + 1
    opt_adj: dict[int, list[tuple[int, _TransitionEdge]]] = collections.defaultdict(list)
    del_starts: dict[int, list[int]] = collections.defaultdict(list)
    del_exits: dict[int, dict[ScoreTuple, list[int]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    n_edges = 0
    for u_sid, u_b in bwd.items():
        u_sc = fwd[u_sid]
        if _add_score(u_sc, u_b) != opt_score:
            continue
        cell, mode = divmod(u_sid, 3)
        i, j = divmod(cell, n_cols)
        if mode == 0:
            del_starts[j].append(i)
        ex_sc = bwd_del_exit.get((i, j)) if mode == 1 else opt_score
        if ex_sc is None:
            continue
        if mode == 1:
            del_exits[j][ex_sc].append(i)
        for i2, j2, nm, sc, edge in _iter_transitions(ctx, i, j, mode, include_del=False, with_edge=True):
            v_b = bwd.get((i2 * n_cols + j2) * 3 + nm)
            if v_b is not None and edge is not None:
                ok = (_add_score(sc, v_b) == ex_sc) if mode == 1 else (_add_score(_add_score(u_sc, sc), v_b) == opt_score)
                if ok:
                    opt_adj[u_sid].append(((i2 * n_cols + j2) * 3 + nm, edge))
                    n_edges += 1
        if n_edges > max_edges:
            return None, f"edge_limit(>{max_edges})"

    for j, by_sc in del_exits.items():
        for lst in by_sc.values():
            lst.sort()
        for i1 in del_starts.get(j, ()):
            u_sc = fwd[(i1 * n_cols + j) * 3]
            req: ScoreTuple = tuple(opt_score[k] - u_sc[k] + (1 if k == 5 else 0) for k in range(6))  # type: ignore[assignment]
            targets = by_sc.get(req)
            if targets:
                for i2 in targets[bisect.bisect_right(targets, i1) :]:
                    opt_adj[(i1 * n_cols + j) * 3].append(((i2 * n_cols + j) * 3 + 1, _TransitionEdge("DEL", i1, i2, j, j, (0, 0, 0, 0, 0, -1))))
                    n_edges += 1
                    if n_edges > max_edges:
                        return None, f"edge_limit(>{max_edges})"

    end_base = (m * n_cols + n) * 3
    sinks = tuple(end_base + em for em in (0, 1, 2) if fwd.get(end_base + em) == opt_score and (end_base + em) in bwd)
    seen, stack = {0}, [0]
    while stack:
        u = stack.pop()
        for v, _ in opt_adj.get(u, ()):
            if v not in seen:
                seen.add(v)
                stack.append(v)
    nodes_topo = tuple(sorted(seen, key=lambda s: (((s // 3) // n_cols) + ((s // 3) % n_cols), s)))
    ways_in, kept_edges = {0: 1}, 0
    for u in nodes_topo:
        wu = ways_in.get(u, 0)
        for v, _ in opt_adj.get(u, ()):
            ways_in[v] = ways_in.get(v, 0) + wu
            kept_edges += 1
    ways_out: dict[int, int] = {s: 1 for s in sinks}
    for u in reversed(nodes_topo):
        if u not in ways_out:
            tot = sum(ways_out.get(v, 0) for v, _ in opt_adj.get(u, ()))
            if tot:
                ways_out[u] = tot
    return _OptGraph(
        m, n, opt_score, nodes_topo, {u: opt_adj[u] for u in nodes_topo if u in opt_adj},
        sinks, ways_in, ways_out, sum(ways_in.get(s, 0) for s in sinks), kept_edges,
    ), None


def _pattern_run_lengths(seqs: Sequence[str], pat: tuple[str, ...], phase: int) -> list[int]:
    """Precompute `runs[idx]`: max contiguous steps from `idx` matching `pat[(k - phase) % len(pat)]`."""
    n_seq, p_len = len(seqs), len(pat)
    runs = [0] * (n_seq + 1)
    for idx in range(n_seq - 1, -1, -1):
        if seqs[idx] == pat[(idx - phase) % p_len]:
            runs[idx] = 1 + runs[idx + 1]
    return runs


def _verify_opt_graph_replay(prob: WindowProblem, graph: _OptGraph) -> tuple[bool, bool]:
    """Verify partition & replay across ALL paths in `OptGraph` in O(|E|) time."""
    if not graph.sinks or graph.total_ways < 1:
        return False, False
    n_cols = graph.n + 1
    q_seqs = [_step_seq(st, prob.nodes).upper() for st in prob.branch_steps]
    b_seqs = [_step_seq(st, prob.nodes).upper() for st in prob.ref_steps]
    b_run_cache: dict[tuple[tuple[str, ...], int], list[int]] = {}
    q_run_cache: dict[tuple[tuple[str, ...], int], list[int]] = {}
    for u in graph.nodes_topo:
        ui, uj = divmod(u // 3, n_cols)
        for v, e in graph.opt_adj.get(u, ()):
            vi, vj = divmod(v // 3, n_cols)
            if (e.i1, e.j1, e.i2, e.j2) != (ui, uj, vi, vj) or (e.i1 == e.i2 and e.j1 == e.j2):
                return False, False
            if e.kind == "STEP_MATCH":
                if e.i2 - e.i1 != e.j2 - e.j1 or e.i2 <= e.i1 or any(
                    (not _is_full_step(prob.ref_steps[e.i1 + off])) or (not _is_full_step(prob.branch_steps[e.j1 + off])) or prob.ref_steps[e.i1 + off].token != prob.branch_steps[e.j1 + off].token
                    for off in range(e.i2 - e.i1)
                ):
                    return True, False
            elif e.kind == "INV_STEP_MATCH":
                sb, sq = prob.ref_steps[e.i1], prob.branch_steps[e.j1]
                if sb.node_id != sq.node_id or sb.orient == sq.orient or revcomp(b_seqs[e.i1]) != q_seqs[e.j1]:
                    return True, False
            elif e.kind == "TANDEM_CNV":
                p_len = len(e.unit_tokens)
                if p_len == 0 or (e.i2 - e.i1) != e.k_ref * p_len or (e.j2 - e.j1) != e.k_alt * p_len:
                    return True, False
                b_pat = tuple(b_seqs[e.i1 : e.i1 + p_len])
                sh = e.rot_shift % p_len
                q_pat = tuple(b_pat[sh:] + b_pat[:sh])
                bk = (b_pat, e.i1 % p_len)
                br = b_run_cache.get(bk)
                if br is None:
                    br = _pattern_run_lengths(b_seqs, b_pat, e.i1 % p_len)
                    b_run_cache[bk] = br
                qk = (q_pat, e.j1 % p_len)
                qr = q_run_cache.get(qk)
                if qr is None:
                    qr = _pattern_run_lengths(q_seqs, q_pat, e.j1 % p_len)
                    q_run_cache[qk] = qr
                if br[e.i1] < e.i2 - e.i1 or qr[e.j1] < e.j2 - e.j1:
                    if "".join(q_pat) * e.k_alt != "".join(q_seqs[e.j1 : e.j2]):
                        return True, False
    return True, True


def _edge_del_rel_ivs(e: _TransitionEdge, ref_cum: Sequence[int], bp0: int) -> tuple[tuple[int, int], ...]:
    """Return sorted relative-bp DEL intervals emitted by edge `e`."""
    if e.kind == "DEL":
        return ((ref_cum[e.i1], ref_cum[e.i2]),) if ref_cum[e.i2] > ref_cum[e.i1] else ()
    if e.kind == "HOMOLOG_BLOCK":
        return tuple((s - bp0, end - bp0) for s, end in e.hom_residual_dels_abs if end > s)
    return ()


def _collect_del_ways_exact(graph: _OptGraph, ref_cum: Sequence[int], bp0: int) -> dict[tuple[int, int], int]:
    """Compute exact optimal-path counts for every maximal merged DEL interval across `INS` bridges."""
    n_cols = graph.n + 1
    in_ends_bp: set[int] = set()
    out_starts_bp: set[int] = set()
    for u in graph.nodes_topo:
        u_bp = ref_cum[(u // 3) // n_cols]
        for v, e in graph.opt_adj.get(u, ()):
            ivs = _edge_del_rel_ivs(e, ref_cum, bp0)
            if ivs:
                if ivs[0][0] == u_bp:
                    out_starts_bp.add(u)
                if ivs[-1][1] == ref_cum[(v // 3) // n_cols]:
                    in_ends_bp.add(v)
    can_extend: set[int] = set()
    for u in reversed(graph.nodes_topo):
        if u in out_starts_bp:
            can_extend.add(u)
            continue
        u_bp = ref_cum[(u // 3) // n_cols]
        for v, e in graph.opt_adj.get(u, ()):
            if v in can_extend and ref_cum[(v // 3) // n_cols] == u_bp and not _edge_del_rel_ivs(e, ref_cum, bp0):
                can_extend.add(u)
                break

    del_ways: dict[tuple[int, int], int] = collections.defaultdict(int)
    if not any(u in in_ends_bp and u in can_extend for u in graph.nodes_topo):
        for u in graph.nodes_topo:
            wu = graph.ways_in.get(u, 0)
            for v, e in graph.opt_adj.get(u, ()):
                ew = wu * graph.ways_out.get(v, 0)
                for iv in _edge_del_rel_ivs(e, ref_cum, bp0):
                    del_ways[iv] += ew
        return del_ways

    split_by_node: dict[int, dict[int | None, int]] = collections.defaultdict(lambda: collections.defaultdict(int))
    split_by_node[0][None] = 1
    for u in graph.nodes_topo:
        u_bp = ref_cum[(u // 3) // n_cols]
        for open_s, cnt in split_by_node.get(u, {}).items():
            for v, e in graph.opt_adj.get(u, ()):
                w_out, v_bp = graph.ways_out.get(v, 0), ref_cum[(v // 3) // n_cols]
                ivs, cur_open = _edge_del_rel_ivs(e, ref_cum, bp0), open_s
                if not ivs:
                    if cur_open is not None and v_bp == u_bp and v in can_extend:
                        split_by_node[v][cur_open] += cnt
                    else:
                        if cur_open is not None:
                            del_ways[(cur_open, u_bp)] += cnt * w_out
                        split_by_node[v][None] += cnt
                    continue
                for idx, (rs, re) in enumerate(ivs):
                    if not (cur_open is not None and idx == 0 and rs == u_bp):
                        if cur_open is not None:
                            del_ways[(cur_open, u_bp)] += cnt * w_out
                        cur_open = rs
                    if idx + 1 < len(ivs):
                        del_ways[(cur_open, re)] += cnt * w_out
                        cur_open = None
                if cur_open is not None and ivs[-1][1] == v_bp and v in can_extend:
                    split_by_node[v][cur_open] += cnt
                else:
                    if cur_open is not None:
                        del_ways[(cur_open, ivs[-1][1])] += cnt * w_out
                    split_by_node[v][None] += cnt
    return del_ways


def _collect_equal_copy_spans(
    ref_steps: Sequence[Step], r0: int, step_runs: Sequence[tuple[int, int]], unmatched_q_nids: set[str],
) -> tuple[tuple[int, int, tuple[tuple[str, str], ...], int], ...]:
    """Emit `equal_copy_spans` matching `local_sv_solver` (`<=32` all subspans; `>32` primitive_runs)."""
    eq_spans: set[tuple[int, int, tuple[tuple[str, str], ...], int]] = set()
    for i_s, run_len in step_runs:
        if run_len <= 32:
            for oa in range(run_len):
                for ob in range(oa, run_len):
                    sl = ob - oa + 1
                    toks = tuple(ref_steps[ii].token for ii in range(i_s + oa, i_s + oa + sl))
                    for p in range(1, sl + 1):
                        if sl % p == 0 and toks == toks[:p] * (sl // p):
                            u_can = canonical_rotation(toks[:p])
                            if not any(nid in unmatched_q_nids for nid, _ in u_can):
                                eq_spans.add((r0 + i_s + oa, r0 + i_s + oa + sl, u_can, sl // p))
                            break
        else:
            rtoks = tuple(ref_steps[ii].token for ii in range(i_s, i_s + run_len))
            for sr, er, pr in primitive_runs(rtoks):
                if (er - sr) % pr == 0:
                    u_can = canonical_rotation(rtoks[sr : sr + pr])
                    if not any(nid in unmatched_q_nids for nid, _ in u_can):
                        eq_spans.add((r0 + i_s + sr, r0 + i_s + er, u_can, (er - sr) // pr))
            per = _extract_least_period(ref_steps[i_s : i_s + run_len])
            if per is not None:
                u_can = canonical_rotation(per[0])
                if not any(nid in unmatched_q_nids for nid, _ in u_can):
                    eq_spans.add((r0 + i_s, r0 + i_s + run_len, u_can, per[1]))
    return tuple(sorted(eq_spans))


def _can_transpose_intervals(
    prob: WindowProblem, m_del: list[tuple[int, int]], m_ins: list[tuple[int, int]],
    total_b: int, cfg: ShadowSolverConfig,
) -> tuple[bool, str, str]:
    """Return `(possible, b_full, q_full)` via cheap length and pigeonhole k-mer prechecks."""
    floor_req = min(19, total_b)
    if (
        not m_del or not m_ins or not any(e - s >= cfg.min_sv_len for s, e in m_del)
        or sum(e - s for s, e in m_del) < floor_req or sum(e - s for s, e in m_ins) < floor_req
    ):
        return False, "", ""
    b_full = "".join(_step_seq(st, prob.nodes).upper() for st in prob.ref_steps)
    q_full = "".join(_step_seq(st, prob.nodes).upper() for st in prob.branch_steps)
    min_fl = min(19, cfg.min_sv_len, total_b)
    if min_fl >= 6 and cfg.cluster_id > 0.5:
        kp = _guaranteed_exact_seed_len(min_fl, cfg.cluster_id)
        fb_s, fq_s = "".join(b_full[s:e] for s, e in m_del), "".join(q_full[s:e] for s, e in m_ins)
        if kp >= 6 and _estimate_homolog_index_peak_bytes(len(fb_s), len(fq_s), 1, 1) <= cfg.max_homolog_index_bytes:
            if not _sequences_share_kmer_chunked(fb_s, fq_s, kp):
                return False, b_full, q_full
    return True, b_full, q_full


def _apply_tr_guard(
    b_full: str, q_full: str, total_b: int, total_q: int,
    del_rel: list[tuple[int, int]], ins_rel: list[tuple[int, int]], cfg: ShadowSolverConfig,
) -> list[tuple[int, int]]:
    """Subtract 1-to-1 unconsumed-residual transposition hits from `del_rel`."""
    if not del_rel or not ins_rel or not any(e - s >= cfg.min_sv_len for s, e in del_rel):
        return del_rel
    tr = covered_ref_intervals_from_branch(
        branch_seq_up=q_full, backbone_seq_up=b_full, min_sv_len=cfg.min_sv_len,
        cluster_id=cfg.cluster_id, cluster_win_id=cfg.cluster_win_id,
        r_used_init=complement_intervals(total_b, del_rel),
        q_used_init=complement_intervals(total_q, ins_rel),
    )
    return subtract_intervals(del_rel, tr) if tr else del_rel


def _enumerate_small_paths(graph: _OptGraph, limit: int) -> list[tuple[_TransitionEdge, ...]]:
    """Enumerate optimal paths when `graph.total_ways <= limit`."""
    if graph.total_ways > limit:
        return []
    paths, stack, sinks = [], [(0, ())], set(graph.sinks)
    while stack:
        u, cur = stack.pop()
        if u in sinks:
            paths.append(cur)
        else:
            for v, e in reversed(graph.opt_adj.get(u, ())):
                stack.append((v, cur + (e,)))
    return paths


def _resolve_del_with_transposition(
    prob: WindowProblem, graph: _OptGraph, ref_cum: Sequence[int], q_cum: Sequence[int],
    cfg: ShadowSolverConfig, del_ways: dict[tuple[int, int], int],
) -> tuple[tuple[tuple[int, int], ...], bool, tuple[tuple[tuple[int, int], ...], ...], list[tuple[int, int]]]:
    """Compute `(unambiguous_dels, has_del_amb, alt_dels, sv_del_losses_abs)`."""
    bp0, min_sv = prob.ref_bp_offset, cfg.min_sv_len
    has_matched = any(e.kind not in ("DEL", "INS") for u in graph.nodes_topo for _, e in graph.opt_adj.get(u, ()))
    has_partial = any(not _is_full_step(s) for s in prob.ref_steps) or any(not _is_full_step(s) for s in prob.branch_steps)
    ins_ivs = [(q_cum[e.j1], q_cum[e.j2]) for u in graph.nodes_topo for _, e in graph.opt_adj.get(u, ()) if e.kind == "INS" and q_cum[e.j2] > q_cum[e.j1]]
    m_del, m_ins = merge_intervals(list(del_ways.keys())), merge_intervals(ins_ivs)
    can_tr, b_full, q_full = (
        _can_transpose_intervals(prob, m_del, m_ins, ref_cum[graph.m], cfg)
        if (has_matched or has_partial) else (False, "", "")
    )

    if not can_tr or graph.total_ways > max(64, cfg.max_enumerated_optimal_paths):
        unam_rel = sorted((s, e) for (s, e), w in del_ways.items() if e - s >= min_sv and w == graph.total_ways)
        any_rel = sorted((s, e) for (s, e), w in del_ways.items() if e - s >= min_sv and w > 0)
        if can_tr and unam_rel:
            unam_rel = [iv for iv in _apply_tr_guard(b_full, q_full, ref_cum[graph.m], q_cum[graph.n], unam_rel, m_ins, cfg) if iv[1] - iv[0] >= min_sv]
        common = [(bp0 + s, bp0 + e) for s, e in unam_rel]
        any_abs = [(bp0 + s, bp0 + e) for s, e in any_rel]
        has_amb = len(common) != len(any_abs)
        alt_dels: tuple[tuple[tuple[int, int], ...], ...] = ()
        if has_amb and not can_tr and graph.total_ways <= cfg.max_enumerated_optimal_paths:
            alt_dels = tuple(sorted({
                tuple((bp0 + s, bp0 + e) for s, e in merge_intervals([iv for ed in p for iv in _edge_del_rel_ivs(ed, ref_cum, bp0)]) if e - s >= min_sv)
                for p in _enumerate_small_paths(graph, cfg.max_enumerated_optimal_paths)
            }))
        return tuple(common), has_amb, alt_dels, any_abs

    per_path = [
        tuple((bp0 + s, bp0 + e) for s, e in _apply_tr_guard(
            b_full, q_full, ref_cum[graph.m], q_cum[graph.n],
            merge_intervals([iv for ed in p for iv in _edge_del_rel_ivs(ed, ref_cum, bp0)]),
            merge_intervals([(q_cum[ed.j1], q_cum[ed.j2]) for ed in p if ed.kind == "INS" and q_cum[ed.j2] > q_cum[ed.j1]]),
            cfg,
        ) if e - s >= min_sv)
        for p in _enumerate_small_paths(graph, max(64, cfg.max_enumerated_optimal_paths))
    ]
    del_sets = [set(d) for d in per_path]
    common = sorted(set.intersection(*del_sets))
    union = sorted(set.union(*del_sets))
    has_amb = len(common) != len(union)
    return tuple(common), has_amb, tuple(sorted(set(per_path))) if has_amb else (), union


def _extract_opt_graph_observables(
    prob: WindowProblem, graph: _OptGraph, ref_lens: Sequence[int], ref_cum: Sequence[int],
    q_cum: Sequence[int], cfg: ShadowSolverConfig, n_cand: int, hom_ms: float, t_start: float,
) -> _SubMeta:
    """Extract all WindowCoreResult observables in O(|E|) using OptGraph path counts."""
    single_ok, replay_ok = _verify_opt_graph_replay(prob, graph)
    m, n, r0, bp0, total_ways = graph.m, graph.n, prob.ref_rank_offset, prob.ref_bp_offset, graph.total_ways
    n_cols = n + 1
    cnv_ways: dict[CNVLocusKey, dict[int, tuple[int, WindowCNVObservation]]] = collections.defaultdict(dict)
    matched_diff, contig_ways = [0] * (m + 1), [0] * (m + 1)
    step_in_ways: dict[tuple[int, int], int] = collections.defaultdict(int)
    ins_ranks, unm_nids, ins_q_ivs, non_pres = set(), set(), [], []
    starts_sm_ways = 0

    for u in graph.nodes_topo:
        wu = graph.ways_in.get(u, 0)
        ucell, umode = divmod(u, 3)
        ui, uj = divmod(ucell, n_cols)
        sm_in = step_in_ways.get((ui, uj), 0) if umode == 0 else 0
        for v, e in graph.opt_adj.get(u, ()):
            wo = graph.ways_out.get(v, 0)
            ew = wu * wo
            if e.kind == "TANDEM_CNV":
                key: CNVLocusKey = (r0 + e.i1, r0 + e.i2, e.unit_tokens)
                prev_w = cnv_ways[key].get(e.k_alt)
                obs = WindowCNVObservation(r0 + e.i1, r0 + e.i2, e.unit_tokens, e.unit_bp, e.k_ref, e.k_alt, e.is_sv_cnv)
                cnv_ways[key][e.k_alt] = ((prev_w[0] if prev_w else 0) + ew, obs)
                if e.is_sv_cnv and e.k_alt < e.k_ref:
                    non_pres.append((bp0 + ref_cum[e.i1], bp0 + ref_cum[e.i2]))
            elif e.kind == "INV_STEP_MATCH" and ref_lens[e.i1] >= cfg.min_sv_len:
                non_pres.append((bp0 + ref_cum[e.i1], bp0 + ref_cum[e.i2]))
            elif e.kind == "STEP_MATCH":
                matched_diff[e.i1] += ew
                matched_diff[e.i2] -= ew
                step_in_ways[(e.i2, e.j2)] += wu
                if e.i1 == 0 and e.j1 == 0:
                    starts_sm_ways += ew
                if umode == 0 and sm_in > 0:
                    contig_ways[e.i1] += sm_in * wo
            elif e.kind == "INS":
                ins_ranks.add(r0 + e.i1)
                if q_cum[e.j2] > q_cum[e.j1]:
                    ins_q_ivs.append((q_cum[e.j1], q_cum[e.j2]))
                unm_nids.update(prob.branch_steps[jj].node_id for jj in range(e.j1, e.j2))

    unamb_cnvs, sub_cnvs, ambig_loci = [], [], []
    for key in sorted(cnv_ways):
        winners = [obs for w, obs in cnv_ways[key].values() if w == total_ways]
        if len(winners) == 1:
            (unamb_cnvs if winners[0].is_sv_cnv else sub_cnvs).append(winners[0])
        else:
            ambig_loci.append(key)

    del_ways = _collect_del_ways_exact(graph, ref_cum, bp0)
    unamb_dels, has_del_amb, alt_dels, del_losses = _resolve_del_with_transposition(prob, graph, ref_cum, q_cum, cfg, del_ways)
    non_pres.extend(del_losses)
    matched_ranks: list[int] = []
    step_runs: list[tuple[int, int]] = []
    acc = 0
    for i in range(m):
        acc += matched_diff[i]
        if acc == total_ways:
            matched_ranks.append(r0 + i)
            if step_runs and step_runs[-1][0] + step_runs[-1][1] == i and contig_ways[i] == total_ways:
                step_runs[-1] = (step_runs[-1][0], step_runs[-1][1] + 1)
            else:
                step_runs.append((i, 1))

    res = WindowCoreResult(
        graph.opt_score, total_ways, tuple(unamb_cnvs), tuple(ambig_loci), unamb_dels, has_del_amb, alt_dels,
        _collect_equal_copy_spans(prob.ref_steps, r0, step_runs, unm_nids), replay_ok, single_ok, n_cand, hom_ms,
        (time.perf_counter() - t_start) * 1000.0, None, tuple(sub_cnvs),
        tuple(merge_intervals(non_pres)) if non_pres else (), tuple(matched_ranks),
        tuple(sorted(ins_ranks)), tuple(sorted(unm_nids)),
    )
    return _SubMeta(
        res, tuple(step_runs), starts_sm_ways == total_ways, step_in_ways.get((m, n), 0) == total_ways,
        tuple(merge_intervals(del_ways.keys())), tuple(merge_intervals(ins_q_ivs)),
    )


def _solve_optgraph_subproblem(
    full_prob: WindowProblem, sb_off: int, sq_off: int, sub_prob: WindowProblem,
    cfg: ShadowSolverConfig, max_states: int, max_edges: int, min_hom_bp: int,
) -> _SubMeta:
    """Solve one subproblem using O(L) empty-side fast path or sparse OptGraph."""
    t_start = time.perf_counter()
    ref_lens, ref_cum = _cum_bp_for_steps(sub_prob.ref_steps, sub_prob.nodes)
    q_lens, q_cum = _cum_bp_for_steps(sub_prob.branch_steps, sub_prob.nodes)
    empty_meta = _solve_empty_side_fast_path(sub_prob, cfg, ref_cum, q_cum, t_start)
    if empty_meta is not None:
        return empty_meta

    cnv_by_start, n_cnv, cnv_fb = _enumerate_tandem_cnv_edges(
        full_prob, sub_prob.ref_steps, sub_prob.branch_steps, sb_off, sq_off, cfg, max_edges, ref_lens, min_hom_bp,
    )
    if cnv_fb is not None:
        return _SubMeta(_fail_closed(sub_prob, ref_cum, cnv_fb, n_edges=n_cnv, t_start=t_start), (), False, False, (), ())
    hom_edges, hom_ms, hom_fb = _compute_homolog_blocks_exact(
        sub_prob, ref_lens, ref_cum, q_lens, q_cum, cnv_by_start, cfg, max_states, max_edges, min_hom_bp,
    )
    if hom_fb is not None:
        return _SubMeta(_fail_closed(sub_prob, ref_cum, hom_fb, n_edges=n_cnv, hom_ms=hom_ms, t_start=t_start), (), False, False, (), ())
    hom_by_start: dict[tuple[int, int], list[_TransitionEdge]] = collections.defaultdict(list)
    for he in hom_edges:
        hom_by_start[(he.i1, he.j1)].append(he)
    n_cand = n_cnv + len(hom_edges)
    if n_cand > max_edges:
        return _SubMeta(_fail_closed(sub_prob, ref_cum, f"edge_limit({n_cand}>{max_edges})", n_edges=n_cand, hom_ms=hom_ms, t_start=t_start), (), False, False, (), ())

    bounds = _build_suffix_bounds(sub_prob.ref_steps, sub_prob.branch_steps, ref_lens, q_lens, cnv_by_start, hom_by_start)
    ctx = _DPContext(sub_prob, len(sub_prob.ref_steps), len(sub_prob.branch_steps), ref_lens, ref_cum, q_cum, cnv_by_start, hom_by_start, bounds)
    opt_score, fwd, bwd, bwd_del_exit, dp_fb = _run_sparse_fwd_bwd(ctx, _compute_beam_lower_bound(ctx), max_states, max_edges)
    if dp_fb is not None:
        return _SubMeta(_fail_closed(sub_prob, ref_cum, dp_fb, n_edges=n_cand, hom_ms=hom_ms, t_start=t_start), (), False, False, (), ())
    graph, og_fb = _build_opt_graph(ctx, opt_score, fwd, bwd, bwd_del_exit, max_edges)
    if og_fb is not None or graph is None:
        return _SubMeta(_fail_closed(sub_prob, ref_cum, og_fb or "edge_limit", n_edges=n_cand, hom_ms=hom_ms, t_start=t_start), (), False, False, (), ())
    return _extract_opt_graph_observables(sub_prob, graph, ref_lens, ref_cum, q_cum, cfg, n_cand + graph.n_edges, hom_ms, t_start)


def _merge_global_step_runs(
    pieces: Sequence[tuple[Literal["SUB", "SEG"], int, int, int, int]], sub_by_idx: dict[int, _SubMeta],
) -> list[tuple[int, int]]:
    """Merge contiguous STEP_MATCH runs across adjacent subproblems and mandatory segments."""
    runs: list[tuple[int, int]] = []
    prev_end_sm = False
    for p_idx, (kind, b0, b1, _, _) in enumerate(pieces):
        if kind == "SEG":
            if runs and prev_end_sm and runs[-1][0] + runs[-1][1] == b0:
                runs[-1] = (runs[-1][0], runs[-1][1] + (b1 - b0))
            else:
                runs.append((b0, b1 - b0))
            prev_end_sm = True
            continue
        mt = sub_by_idx[p_idx]
        if mt.result.solve_status != "complete":
            prev_end_sm = False
            continue
        for r_idx, (rs, rl) in enumerate(mt.step_runs):
            gs = b0 + rs
            if r_idx == 0 and mt.starts_sm and prev_end_sm and runs and runs[-1][0] + runs[-1][1] == gs:
                runs[-1] = (runs[-1][0], runs[-1][1] + rl)
            else:
                runs.append((gs, rl))
        prev_end_sm = mt.ends_sm
    return runs


def _stitch_mandatory_segments(
    prob: WindowProblem, m_segs: Sequence[tuple[int, int, int, int]], ref_cum: Sequence[int],
    q_cum: Sequence[int], cfg: ShadowSolverConfig, max_states: int, max_edges: int, min_hom_bp: int, t_start: float,
) -> WindowCoreResult:
    """Solve subproblems separated by mandatory 2D-disjoint segments and stitch cleanly."""
    m, n, r0, bp0 = len(prob.ref_steps), len(prob.branch_steps), prob.ref_rank_offset, prob.ref_bp_offset
    pieces: list[tuple[Literal["SUB", "SEG"], int, int, int, int]] = []
    cur_b = cur_q = 0
    for s_bs, s_be, s_qs, s_qe in m_segs:
        if cur_b < s_bs or cur_q < s_qs:
            pieces.append(("SUB", cur_b, s_bs, cur_q, s_qs))
        pieces.append(("SEG", s_bs, s_be, s_qs, s_qe))
        cur_b, cur_q = s_be, s_qe
    if cur_b < m or cur_q < n:
        pieces.append(("SUB", cur_b, m, cur_q, n))

    sub_by_idx: dict[int, _SubMeta] = {}
    all_ok, first_fb, unk_r, unk_q, unk_bp = True, None, [], [], []
    tot_score, tot_paths, n_cand, hom_ms, all_rep, all_single = _ZERO_SCORE, 1, 0, 0.0, True, True
    for p_idx, (kind, b0, b1, q0, q1) in enumerate(pieces):
        if kind == "SEG":
            s_bp = ref_cum[b1] - ref_cum[b0]
            tot_score = _add_score(tot_score, (2 * s_bp, s_bp, 0, 0, 0, 0))
            continue
        mt = _solve_optgraph_subproblem(prob, b0, q0, WindowProblem(prob.ref_steps[b0:b1], prob.branch_steps[q0:q1], prob.nodes, r0 + b0, bp0 + ref_cum[b0]), cfg, max_states, max_edges, min_hom_bp)
        sub_by_idx[p_idx] = mt
        n_cand, hom_ms = n_cand + mt.result.n_candidate_edges, hom_ms + mt.result.homolog_align_ms
        if mt.result.solve_status != "complete":
            all_ok, first_fb = False, first_fb or mt.result.fallback_reason
            if b1 > b0:
                unk_r.append((r0 + b0, r0 + b1))
                unk_bp.append((bp0 + ref_cum[b0], bp0 + ref_cum[b1]))
            if q1 > q0:
                unk_q.append((q0, q1))
        else:
            tot_score = _add_score(tot_score, mt.result.optimal_score)
            tot_paths *= mt.result.n_optimal_paths
            all_rep, all_single = all_rep and mt.result.replay_verified, all_single and mt.result.single_consumption_verified

    comp = [mt for mt in sub_by_idx.values() if mt.result.solve_status == "complete"]
    unamb_cnvs = tuple(sorted((c for mt in comp for c in mt.result.unambiguous_cnvs), key=lambda o: (o.r_lo, o.r_hi, o.unit_tokens)))
    sub_cnvs = tuple(sorted((c for mt in comp for c in mt.result.subthreshold_cnvs), key=lambda o: (o.r_lo, o.r_hi, o.unit_tokens)))
    amb_loci = tuple(sorted({k for mt in comp for k in mt.result.ambiguous_cnv_loci}))
    ins_ranks = tuple(sorted({rk for mt in comp for rk in mt.result.internal_ins_ranks}))
    unm_nids = {nid for mt in comp for nid in mt.result.unmatched_ins_node_ids}
    matched = {rk for mt in comp for rk in mt.result.matched_1to1_ranks} | {rk for knd, b0, b1, _, _ in pieces if knd == "SEG" for rk in range(r0 + b0, r0 + b1)}
    eq_spans = _collect_equal_copy_spans(prob.ref_steps, r0, _merge_global_step_runs(pieces, sub_by_idx), unm_nids)

    if not all_ok:
        has_proven = bool(unamb_cnvs or sub_cnvs or matched or eq_spans)
        return WindowCoreResult(
            _ZERO_SCORE, 0, unamb_cnvs, amb_loci, (), True, (), eq_spans, False, False, n_cand, hom_ms,
            (time.perf_counter() - t_start) * 1000.0, first_fb, sub_cnvs, ((bp0, bp0 + ref_cum[m]),) if ref_cum[m] > 0 else (),
            tuple(sorted(matched)), ins_ranks, tuple(sorted(unm_nids)), "partial" if has_proven else "unresolved",
            tuple(merge_intervals(unk_r)), tuple(merge_intervals(unk_q)), tuple(merge_intervals(unk_bp)),
        )

    common_dels = sorted({d for mt in comp for d in mt.result.unambiguous_dels})
    has_del_amb = any(mt.result.has_del_ambiguity for mt in comp)
    non_pres = [iv for mt in comp for iv in mt.result.non_preserved_ref_bp_ivs]
    all_del_rel = merge_intervals([(ref_cum[b0] + ds, ref_cum[b0] + de) for p_idx, (_, b0, _, _, _) in enumerate(pieces) if p_idx in sub_by_idx for ds, de in sub_by_idx[p_idx].del_rel_ivs])
    all_ins_q = merge_intervals([(q_cum[q0] + qs, q_cum[q0] + qe) for p_idx, (_, _, _, q0, _) in enumerate(pieces) if p_idx in sub_by_idx for qs, qe in sub_by_idx[p_idx].ins_q_ivs])
    if len(sub_by_idx) > 1:
        can_tr, b_full, q_full = _can_transpose_intervals(prob, all_del_rel, all_ins_q, ref_cum[m], cfg)
        if can_tr:
            if has_del_amb:
                return _solve_optgraph_subproblem(prob, 0, 0, prob, cfg, max_states, max_edges, min_hom_bp).result
            kept_rel = _apply_tr_guard(b_full, q_full, ref_cum[m], q_cum[n], all_del_rel, all_ins_q, cfg)
            if kept_rel != all_del_rel:
                rm = subtract_intervals(all_del_rel, kept_rel)
                common_dels = [(bp0 + s, bp0 + e) for s, e in subtract_intervals([(s - bp0, e - bp0) for s, e in common_dels], rm) if e - s >= cfg.min_sv_len]
                non_pres = [(bp0 + s, bp0 + e) for s, e in subtract_intervals([(s - bp0, e - bp0) for s, e in non_pres], rm) if e - s >= cfg.min_sv_len]

    alt_dels: tuple[tuple[tuple[int, int], ...], ...] = ()
    if has_del_amb and tot_paths <= cfg.max_enumerated_optimal_paths:
        combos: set[tuple[tuple[int, int], ...]] = {()}
        for mt in comp:
            opts = list(mt.result.ambiguous_del_alternatives) if mt.result.has_del_ambiguity else [mt.result.unambiguous_dels]
            combos = {cur + tuple(nxt) for cur in combos for nxt in opts}
        alt_dels = tuple(sorted(combos))

    return WindowCoreResult(
        tot_score, tot_paths, unamb_cnvs, amb_loci, tuple(common_dels), has_del_amb, alt_dels, eq_spans,
        all_rep, all_single, n_cand, hom_ms, (time.perf_counter() - t_start) * 1000.0, None, sub_cnvs,
        tuple(merge_intervals(non_pres)) if non_pres else (), tuple(sorted(matched)), ins_ranks, tuple(sorted(unm_nids)),
    )


def solve_window_core(
    prob: WindowProblem, cfg: ShadowSolverConfig | None = None, *,
    max_states: int | None = None, max_edges: int | None = None,
    min_hom_bp_override: int | None = None, allow_mandatory_split: bool = True,
) -> WindowCoreResult:
    """Solve a local SV window via O(L) pure-array fast path or compressed-sparse OptGraph."""
    eff_cfg = cfg or _DEFAULT_SHADOW_CFG
    eff_s = max_states if max_states is not None else (eff_cfg.dag_max_state_cells * 3 if eff_cfg.dag_max_state_cells != _DEFAULT_SHADOW_CFG.dag_max_state_cells else _DEFAULT_CORE_MAX_STATES)
    eff_e = max_edges if max_edges is not None else (eff_cfg.dag_max_edges if eff_cfg.dag_max_edges != _DEFAULT_SHADOW_CFG.dag_max_edges else _DEFAULT_CORE_MAX_EDGES)
    t_start = time.perf_counter()
    ref_lens, ref_cum = _cum_bp_for_steps(prob.ref_steps, prob.nodes)
    q_lens, q_cum = _cum_bp_for_steps(prob.branch_steps, prob.nodes)

    empty_meta = _solve_empty_side_fast_path(prob, eff_cfg, ref_cum, q_cum, t_start)
    if empty_meta is not None:
        return empty_meta.result
    fast = _solve_pure_tandem_array(prob, eff_cfg, ref_lens, q_lens, t_start)
    if fast is not None:
        return fast
    eff_min_hom = min_hom_bp_override if min_hom_bp_override is not None else min(19, ref_cum[len(prob.ref_steps)])
    rot_fast = _solve_rotated_equal_copy_array(prob, eff_cfg, ref_lens, q_lens, eff_min_hom, t_start)
    if rot_fast is not None:
        return rot_fast
    m_segs = _find_mandatory_segments(prob.ref_steps, prob.branch_steps, ref_lens) if allow_mandatory_split else []
    if m_segs:
        return _stitch_mandatory_segments(prob, m_segs, ref_cum, q_cum, eff_cfg, eff_s, eff_e, eff_min_hom, t_start)
    return _solve_optgraph_subproblem(prob, 0, 0, prob, eff_cfg, eff_s, eff_e, eff_min_hom).result
