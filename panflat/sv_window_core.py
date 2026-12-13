"""Minimal exact local SV window solver: O(L) pure tandem array + compressed-sparse OptGraph."""

from __future__ import annotations

import bisect
import collections
from dataclasses import dataclass, fields
import time
from typing import Literal, Sequence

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
    _compute_homolog_blocks,
    _cum_bp_for_steps,
    _estimate_homolog_index_peak_bytes,
    _find_rotation_shift,
    _guaranteed_exact_seed_len,
    _is_full_step,
    _is_maximal_and_unorphaned_tandem_pair,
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

_DEFAULT_CORE_MAX_STATES = 65_536
_DEFAULT_CORE_MAX_EDGES = 250_000
_BEAM_WIDTH = 16
_SOLVE_FIELDS = tuple(f.name for f in fields(WindowSolveResult))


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

    def upper_bound(self, i: int, j: int) -> ScoreTuple:
        """Return component-wise admissible upper bound from `(i, j)` to `(m, n)`."""
        rbm, rqm, rb, rq = self.rem_b_m[i], self.rem_q_m[j], self.rem_b[i], self.rem_q[j]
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


def _collect_unit_occ(
    steps: Sequence[Step], *, maximal_only: bool,
) -> tuple[dict[tuple[tuple[str, str], ...], list[tuple[int, int, int, tuple[tuple[str, str], ...]]]], set[tuple[tuple[str, str], ...]], list[tuple[str, str] | None]]:
    """Index `k >= 2` periodic runs via `primitive_runs` and return raw `k >= 2` units."""
    toks: list[tuple[str, str] | None] = [st.token if _is_full_step(st) else None for st in steps]
    n = len(toks)
    by_can: dict[tuple[tuple[str, str], ...], list[tuple[int, int, int, tuple[tuple[str, str], ...]]]] = collections.defaultdict(list)
    can_cache: dict[tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]] = {}
    raw_k2: set[tuple[tuple[str, str], ...]] = set()
    for rs, re, p in primitive_runs(toks):
        if re - rs < 2 * p:
            continue
        s_end = min(rs + p, re - 2 * p + 1) if maximal_only else (re - 2 * p + 1)
        for s in range(rs, s_end):
            raw_u = tuple(toks[s : s + p])  # type: ignore[arg-type]
            can_u = can_cache.setdefault(raw_u, canonical_rotation(raw_u))
            if maximal_only:
                k = (re - s) // p
                e = s + k * p
                if k >= 2 and not (s >= p and tuple(toks[s - p : s]) == raw_u) and not (e + p <= n and tuple(toks[e : e + p]) == raw_u):
                    by_can[can_u].append((s, e, k, raw_u))
                    raw_k2.add(raw_u)
            else:
                raw_k2.add(raw_u)
                for k in range(2, (re - s) // p + 1):
                    by_can[can_u].append((s, s + k * p, k, raw_u))
    return by_can, raw_k2, toks


def _enumerate_tandem_cnv_edges(
    full_prob: WindowProblem, sub_r: Sequence[Step], sub_q: Sequence[Step],
    sb_off: int, sq_off: int, cfg: ShadowSolverConfig, max_edges: int,
) -> tuple[dict[tuple[int, int], list[_TransitionEdge]], int, str | None]:
    """Enumerate valid in-phase TANDEM_CNV transitions checking global maximality & unorphaning."""
    b_by_can, b_raw_k2, b_toks = _collect_unit_occ(sub_r, maximal_only=True)
    q_by_can, q_raw_k2, q_toks = _collect_unit_occ(sub_q, maximal_only=False)
    b_pos: dict[tuple[str, str] | None, list[int]] = collections.defaultdict(list)
    q_pos: dict[tuple[str, str] | None, list[int]] = collections.defaultdict(list)
    for idx, tk in enumerate(b_toks):
        if tk is not None:
            b_pos[tk].append(idx)
    for idx, tk in enumerate(q_toks):
        if tk is not None:
            q_pos[tk].append(idx)
    for raw_u in sorted(q_raw_k2):
        p, can_u = len(raw_u), canonical_rotation(raw_u)
        for s in b_pos.get(raw_u[0], ()):
            if s + p <= len(b_toks) and tuple(b_toks[s : s + p]) == raw_u:
                if not (s >= p and tuple(b_toks[s - p : s]) == raw_u) and not (s + 2 * p <= len(b_toks) and tuple(b_toks[s + p : s + 2 * p]) == raw_u):
                    b_by_can[can_u].append((s, s + p, 1, raw_u))
    for raw_u in sorted(b_raw_k2):
        p, can_u = len(raw_u), canonical_rotation(raw_u)
        for j1 in q_pos.get(raw_u[0], ()):
            if j1 + p <= len(q_toks) and tuple(q_toks[j1 : j1 + p]) == raw_u:
                q_by_can[can_u].append((j1, j1 + p, 1, raw_u))

    cnv_by_start: dict[tuple[int, int], list[_TransitionEdge]] = collections.defaultdict(list)
    total_cnv = 0
    for can_u in sorted(set(b_by_can) & set(q_by_can)):
        u_bp = _unit_bp_len(can_u, full_prob.nodes)
        q_occ = sorted(set(q_by_can[can_u]))
        for i1, i2, k_ref, raw_b in sorted(set(b_by_can[can_u])):
            for j1, j2, k_alt, raw_q in q_occ:
                if k_ref == k_alt or max(k_ref, k_alt) < 2 or (min(k_ref, k_alt) == 1 and raw_b != raw_q):
                    continue
                if not _is_maximal_and_unorphaned_tandem_pair(
                    full_prob.ref_steps, full_prob.branch_steps, sb_off + i1, sb_off + i2, raw_b, sq_off + j1, sq_off + j2, raw_q
                ):
                    continue
                r_sh = _find_rotation_shift(raw_b, raw_q)
                if r_sh < 0:
                    continue
                tot_u_bp = (k_ref + k_alt) * u_bp
                cnv_by_start[(i1, j1)].append(_TransitionEdge(
                    "TANDEM_CNV", i1, i2, j1, j2, (tot_u_bp, min(k_ref, k_alt) * u_bp, 0, 0, tot_u_bp, -1),
                    can_u, u_bp, k_ref, k_alt, r_sh, abs(k_alt - k_ref) * u_bp >= cfg.min_sv_len,
                ))
                total_cnv += 1
                if total_cnv > max_edges:
                    return cnv_by_start, total_cnv, f"edge_limit(>{max_edges})"
    return cnv_by_start, total_cnv, None


def _build_suffix_bounds(
    sub_r: Sequence[Step], sub_q: Sequence[Step], ref_lens: Sequence[int], q_lens: Sequence[int],
    cnv_by_start: dict[tuple[int, int], list[_TransitionEdge]], hom_by_start: dict[tuple[int, int], list[_TransitionEdge]],
) -> _SuffixBounds:
    """Precompute O(m + n) admissible suffix upper-bound arrays."""
    m, n = len(sub_r), len(sub_q)
    b_toks = {s.token for s in sub_r if _is_full_step(s)}
    q_toks = {s.token for s in sub_q if _is_full_step(s)}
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
    return _SuffixBounds(rem_b_m, rem_q_m, rem_b, rem_q, max_cnv_j, max_inv_j, max_hom_j, suf_q_ex, suf_b_ex, suf_hom)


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
        for e in ctx.cnv_by_start.get((i, j), ()):
            out.append((e.i2, e.j2, 0, e.base_score, e if with_edge else None))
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


def _verify_opt_graph_replay(prob: WindowProblem, graph: _OptGraph) -> tuple[bool, bool]:
    """Verify partition & replay across ALL paths in `OptGraph` in O(|E|) time."""
    if not graph.sinks or graph.total_ways < 1:
        return False, False
    n_cols = graph.n + 1
    q_seqs = [_step_seq(st, prob.nodes).upper() for st in prob.branch_steps]
    b_seqs = [_step_seq(st, prob.nodes).upper() for st in prob.ref_steps]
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
                sh = e.rot_shift % p_len
                if "".join(b_seqs[e.i1 + sh : e.i1 + p_len] + b_seqs[e.i1 : e.i1 + sh]) * e.k_alt != "".join(q_seqs[e.j1 : e.j2]):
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
    """Compute exact optimal-path counts for every maximal merged DEL interval in O(|E|)."""
    n_cols = graph.n + 1
    in_ends: dict[int, set[int]] = collections.defaultdict(set)
    out_starts: dict[int, set[int]] = collections.defaultdict(set)
    for u in graph.nodes_topo:
        for v, e in graph.opt_adj.get(u, ()):
            ivs = _edge_del_rel_ivs(e, ref_cum, bp0)
            if ivs:
                out_starts[u].add(ivs[0][0])
                in_ends[v].add(ivs[-1][1])
    touch_nodes = {u for u in graph.nodes_topo if (u in in_ends) and (u in out_starts) and (in_ends[u] & out_starts[u])}
    del_ways: dict[tuple[int, int], int] = collections.defaultdict(int)
    if not touch_nodes:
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
                w_out, ivs, cur_open = graph.ways_out.get(v, 0), _edge_del_rel_ivs(e, ref_cum, bp0), open_s
                for idx, (rs, re) in enumerate(ivs):
                    if not (cur_open is not None and idx == 0 and rs == u_bp):
                        if cur_open is not None:
                            del_ways[(cur_open, u_bp)] += cnt * w_out
                        cur_open = rs
                    if idx + 1 < len(ivs):
                        del_ways[(cur_open, re)] += cnt * w_out
                        cur_open = None
                if not ivs and cur_open is not None:
                    del_ways[(cur_open, u_bp)] += cnt * w_out
                    cur_open = None
                if cur_open is not None:
                    v_bp = ref_cum[(v // 3) // n_cols]
                    if v in touch_nodes and v_bp in out_starts[v] and ivs[-1][1] == v_bp:
                        split_by_node[v][cur_open] += cnt
                    else:
                        del_ways[(cur_open, ivs[-1][1])] += cnt * w_out
                        split_by_node[v][None] += cnt
                else:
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
    """Solve one subproblem using sparse OptGraph + O(|E|) path-count consensus."""
    t_start = time.perf_counter()
    m, n = len(sub_prob.ref_steps), len(sub_prob.branch_steps)
    ref_lens, ref_cum = _cum_bp_for_steps(sub_prob.ref_steps, sub_prob.nodes)
    q_lens, q_cum = _cum_bp_for_steps(sub_prob.branch_steps, sub_prob.nodes)
    if m == 0 and n == 0:
        r0 = WindowCoreResult(_ZERO_SCORE, 1, (), (), (), False, (), (), True, True, 0, 0.0, (time.perf_counter() - t_start) * 1000.0)
        return _SubMeta(r0, (), False, False, (), ())

    cnv_by_start, n_cnv, cnv_fb = _enumerate_tandem_cnv_edges(full_prob, sub_prob.ref_steps, sub_prob.branch_steps, sb_off, sq_off, cfg, max_edges)
    if cnv_fb is not None:
        return _SubMeta(_fail_closed(sub_prob, ref_cum, cnv_fb, n_edges=n_cnv, t_start=t_start), (), False, False, (), ())
    hom_edges, hom_ms, hom_fb = _compute_homolog_blocks(sub_prob, ref_lens, ref_cum, cfg, min_hom_bp_override=min_hom_bp)
    if hom_fb is not None:
        return _SubMeta(_fail_closed(sub_prob, ref_cum, hom_fb, n_edges=n_cnv, hom_ms=hom_ms, t_start=t_start), (), False, False, (), ())
    hom_by_start: dict[tuple[int, int], list[_TransitionEdge]] = collections.defaultdict(list)
    for he in hom_edges:
        hom_by_start[(he.i1, he.j1)].append(he)
    n_cand = n_cnv + len(hom_edges)
    if n_cand > max_edges:
        return _SubMeta(_fail_closed(sub_prob, ref_cum, f"edge_limit({n_cand}>{max_edges})", n_edges=n_cand, hom_ms=hom_ms, t_start=t_start), (), False, False, (), ())

    bounds = _build_suffix_bounds(sub_prob.ref_steps, sub_prob.branch_steps, ref_lens, q_lens, cnv_by_start, hom_by_start)
    ctx = _DPContext(sub_prob, m, n, ref_lens, ref_cum, q_cum, cnv_by_start, hom_by_start, bounds)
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
    max_states: int | None = None, max_edges: int | None = None, min_hom_bp_override: int | None = None,
) -> WindowCoreResult:
    """Solve a local SV window via O(L) pure-array fast path or compressed-sparse OptGraph."""
    eff_cfg = cfg or ShadowSolverConfig()
    eff_s = max_states if max_states is not None else (eff_cfg.dag_max_state_cells * 3 if eff_cfg.dag_max_state_cells != ShadowSolverConfig.dag_max_state_cells else _DEFAULT_CORE_MAX_STATES)
    eff_e = max_edges if max_edges is not None else (eff_cfg.dag_max_edges if eff_cfg.dag_max_edges != ShadowSolverConfig.dag_max_edges else _DEFAULT_CORE_MAX_EDGES)
    t_start = time.perf_counter()
    ref_lens, ref_cum = _cum_bp_for_steps(prob.ref_steps, prob.nodes)
    q_lens, q_cum = _cum_bp_for_steps(prob.branch_steps, prob.nodes)

    fast = _solve_pure_tandem_array(prob, eff_cfg, ref_lens, q_lens, t_start)
    if fast is not None:
        return fast
    m_segs = _find_mandatory_segments(prob.ref_steps, prob.branch_steps, ref_lens)
    eff_min_hom = min_hom_bp_override if min_hom_bp_override is not None else min(19, ref_cum[len(prob.ref_steps)])
    if m_segs:
        return _stitch_mandatory_segments(prob, m_segs, ref_cum, q_cum, eff_cfg, eff_s, eff_e, eff_min_hom, t_start)
    return _solve_optgraph_subproblem(prob, 0, 0, prob, eff_cfg, eff_s, eff_e, eff_min_hom).result
