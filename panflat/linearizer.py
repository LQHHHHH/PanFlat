"""Recursive path-relative linearization, component recursion, similarity clustering, and SV genotyping.

Implements PanFlat v1 specification:
- §3.5 Subproblem state `S = (B_id, [lo, hi), M)`, progress metric `(|M|, hi - lo)`,
       local re-anchoring (Rule a), termination & candidate block extraction (`F14`, `F15`, `T4`, `T9`, `T11`, `T16`, `T18`, `T19`)
- §3.6.1–§3.6.5 Parallel branch groups `G(a,b)`, exact step deduplication, Union-Find component
       partitioning, secondary backbone selection (`support` / `longest`), component recursion (Rule b),
       4-criterion similarity clustering (`edlib` <=1 kb / `mappy` >1 kb), and unified right-anchor
       output layout (`F16`, `F17`, `F18`, `T1`–`T5`, `T12`, `T18`, `T20`, `C14`)
- §3.6.6 Universal repeat-guard integration prior to cycle folding and component recursion (`F19`, `C1`, `C16`–`C20`)
- §3.7 & §5.1–§5.5 Top-level SV event calling (`INS`, `DEL`, `CNV`, `INV`, `INV_DISPLACED`,
       `INV_EDGE`, `INV_CONFLICT`, `DUP_TRA`, `LARGE_JUMP`, `CEN_ISLAND`), nested allele signature
       genotyping, piece coordinate assembly, and single-chromosome pipeline orchestration (`F20`, `T6`–`T13`, `T22`, `T24`)
"""

from __future__ import annotations

import bisect
import collections
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import contextlib
from dataclasses import dataclass, field, replace
import gc
import itertools
import multiprocessing
import os
import sys
import threading
import time
from typing import AbstractSet, Any, Iterable, Iterator, Literal, Mapping, Sequence

import mappy
import numpy as np

from panflat.progress import log_progress

from panflat.centromere import (
    delimit_centromere_regions,
    partition_fragments_by_centromere,
    process_centromere_regions,
)
from panflat.gfa_io import (
    revcomp,
    spell_steps,
    validate_build_config,
)
from panflat.local_sv_solver import (
    CNVLocusKey,
    ScoreTuple,
    ShadowSolverConfig,
    WindowCNVObservation,
    WindowProblem,
    _NEG_INF_SCORE,
    _ZERO_SCORE,
    _TransitionEdge,
    _add_score,
    _aggregate_compressed_path_projections,
    _compute_homolog_blocks,
    _cum_bp_for_steps,
    _find_rotation_shift,
    _guaranteed_exact_seed_len,
    _is_maximal_and_unorphaned_tandem_pair,
    _sequences_share_kmer_chunked,
    _solve_window_dag_raw,
    _step_seq,
    solve_window_dag,
)
_SHADOW_SOLVER_CONFIG_CLS = ShadowSolverConfig
from panflat.models import (
    BuildConfig,
    CentromereRegion,
    CentromereRow,
    ChromosomeBuildResult,
    CNVCall,
    CompactLinkSet,
    CompactNodeStore,
    CompactRankSet,
    CompactRefNodeSet,
    CompactVisitCounts,
    DeviationSegment,
    GFAGraph,
    InsertionSlotBlock,
    LazyProjectedAnchorSequence,
    LazyProvenanceTuple,
    LazyStepOffsetSequence,
    LazyStepTuple,
    PathFragment,
    Piece,
    ReverseChainRecord,
    Step,
    StepOffsetRow,
    StepProvenance,
    SVEvent,
    UnresolvedRecord,
    is_compact_nid_str,
)
from panflat.normalizer import (
    _extract_primitive_period,
    _get_lazy_backbone_anchor_arrays,
    _step_boundary_contiguous,
    build_backbone_anchor_map,
    compute_raw_visit_counts,
    compute_weighted_lis,
    detect_canonical_cnv,
    extract_deviations,
    fold_tandem_cycles,
    normalize_inversions_top_level,
    orient_contig_top_level,
    project_steps_onto_backbone,
)
from panflat.tandem_runs import primitive_runs
from panflat.repeat_guard import (
    EDLIB_MAX_LEN,
    REF_SUB_BLOCK_SIZE,
    REF_SUB_MIN_ALIGNED_RATIO,
    REF_SUB_MIN_IDENTITY,
    REPEAT_KMER_SIZE,
    REPEAT_MIN_SEQ_LEN,
    REPEAT_SINGLETON_THRESHOLD,
    REPEAT_VALID_POS_RATIO,
    REPEAT_WINDOW_SIZE,
    REPEAT_WINDOW_STEP,
    _check_similarity_merge_with_span,
    _covered_ref_and_query_intervals_1to1,
    _make_short_mappy_aligner,
    _repeat_mask_intervals_cached,
    check_similarity_merge,
    complement_intervals,
    covered_ref_intervals_from_branch,
    merge_contiguous_provenance,
    merge_intervals,
    repeat_mask_intervals,
    slice_candidate_by_intervals,
    subtract_intervals,
    subtract_reference_intervals_mappy,
)


# ============================================================================
# §3.5 Subproblem State & Progress Metric
# ============================================================================

ProvenanceIntervalKey = tuple[str, int, int, Literal["+", "-"]]
BackboneId = tuple[ProvenanceIntervalKey, ...]
MemberId = tuple[ProvenanceIntervalKey, ...]
StepSliceKey = tuple[tuple[str, Literal["+", "-"], int, int | None, bool], ...]


def _is_full_step(step: Step) -> bool:
    """Return True iff `step` is a full, unsliced GFA node traversal."""
    return (not step.is_partial) and step.slice_start == 0 and step.slice_end is None


def _step_bp_len(step: Step, nodes: Mapping[str, str]) -> int:
    """Return effective base length of `step` (full or partial slice)."""
    full_len = (
        nodes.node_len(step.node_id)
        if isinstance(nodes, CompactNodeStore)
        else len(nodes[step.node_id])
    )
    end = step.slice_end if step.slice_end is not None else full_len
    return end - step.slice_start


def make_provenance_key(
    provenance: Sequence[StepProvenance],
) -> tuple[ProvenanceIntervalKey, ...]:
    """Build a canonical immutable provenance key from a sequence of `StepProvenance`."""
    if not provenance:
        return ()
    merged = merge_contiguous_provenance(provenance)
    return tuple(
        (prov.src_path, prov.src_start, prov.src_end, prov.src_strand)
        for prov, _ in merged
    )


def make_step_slice_key(steps: Sequence[Step]) -> StepSliceKey:
    """Build a directed step+slice key for exact deduplication (§3.6.2 Step 1)."""
    return tuple(
        (st.node_id, st.orient, st.slice_start, st.slice_end, st.is_partial)
        for st in steps
    )


def make_token_str(steps: Sequence[Step]) -> str:
    """Deterministic string representation of directed steps (including partial slice bounds)."""
    parts: list[str] = []
    for st in steps:
        if _is_full_step(st):
            parts.append(f"{st.node_id}{st.orient}")
        else:
            s_end = "" if st.slice_end is None else str(st.slice_end)
            parts.append(f"{st.node_id}{st.orient}[{st.slice_start}:{s_end}]")
    return ",".join(parts)


def _nested_key_sort_key(k: Any) -> Any:
    """Total-order sort key for nested signature keys (`int`, `str`, or nested `tuple`)."""
    if isinstance(k, int):
        return (0, k)
    if isinstance(k, str):
        return (1, k)
    if isinstance(k, tuple):
        return (2, tuple(_nested_key_sort_key(x) for x in k))
    return (3, repr(k))


@dataclass(frozen=True)
class SubproblemStateKey:
    """
    §3.5 Subproblem state `S = (B_id, [lo, hi), M)`.
    """

    b_id: BackboneId
    lo: int
    hi: int
    has_logical_start: bool
    has_logical_end: bool
    m_key: tuple[MemberId, ...]

    @property
    def metric(self) -> tuple[int, int]:
        return (len(self.m_key), self.hi - self.lo)


def can_transition(
    parent_key: SubproblemStateKey,
    child_key: SubproblemStateKey,
    ancestor_keys: AbstractSet[SubproblemStateKey],
) -> bool:
    """Return True iff `child_key` is not in `ancestor_keys` and its metric strictly decreases."""
    if child_key in ancestor_keys or child_key == parent_key:
        return False
    return child_key.metric < parent_key.metric


# ============================================================================
# §3.5 Local Re-anchoring & Candidate Block Extraction Data Models
# ============================================================================


@dataclass(frozen=True)
class CandidateBlock:
    """A raw contiguous non-reference candidate block extracted from a terminal deviation (§3.1, §3.5)."""

    candidate_id: str
    hap_id: str
    src_path: str
    left_anchor_rank: int | Literal["START"]
    right_anchor_rank: int | Literal["END"]
    source_order: int
    steps: tuple[Step, ...]
    provenance: tuple[StepProvenance, ...]
    seq: str
    piece_boundaries: tuple[int, ...] = ()
    repeat_screened: bool = False
    partial_content: bool = False
    repeat_residual: bool = False
    multi_hit: bool = False
    left_anchor_contiguous: bool = True


@dataclass(frozen=True)
class ExtractedCandidate:
    """A repeat-screened, cycle-folded candidate ready for §3.6 group solving."""

    candidate_id: str
    parent_id: str | None
    hap_id: str
    src_path: str
    left_anchor_rank: int | Literal["START"]
    right_anchor_rank: int | Literal["END"]
    source_order: int
    steps: tuple[Step, ...]
    provenance: tuple[StepProvenance, ...]
    seq: str
    piece_boundaries: tuple[int, ...] = ()
    repeat_screened: bool = True
    partial_content: bool = False
    repeat_residual: bool = False
    multi_hit: bool = False
    left_anchor_contiguous: bool = True
    contig_idx: int = -1


@dataclass
class GroupRepeatGuardResult:
    """Output of §3.6.6 repeat-guard and §3.4.3 cycle folding for a parallel branch group."""

    kept_candidates: list[ExtractedCandidate] = field(default_factory=list)
    unresolved_records: list[UnresolvedRecord] = field(default_factory=list)
    json_log_entries: list[dict[str, Any]] = field(default_factory=list)
    hap_had_masked_repeat: dict[str, bool] = field(default_factory=dict)
    hap_had_kept_candidate: dict[str, bool] = field(default_factory=dict)
    contig_had_masked_repeat: set[int] = field(default_factory=set)
    contig_had_kept_candidate: set[int] = field(default_factory=set)
    contig_had_subtracted_homolog: set[int] = field(default_factory=set)
    ref_masked_bp: int = 0
    short_residual_bp: int = 0
    has_partial_content: bool = False
    cand_dev_loc: dict[str, tuple[int, int]] = field(default_factory=dict)
    rep0_backbone_matched_contigs: set[int] = field(default_factory=set)


@dataclass(slots=True)
class _CandidateDedupStats:
    """Per-candidate Module A reference subtraction accounting."""

    had_subtracted_homolog: bool = False
    ref_masked_bp: int = 0
    short_residual_bp: int = 0


def _make_temp_fragment(
    hap_id: str,
    src_path: str,
    steps: Sequence[Step],
    provenance: Sequence[StepProvenance],
    nodes: Mapping[str, str],
) -> PathFragment:
    """Build a lightweight `PathFragment` wrapper for `extract_deviations`."""
    sample, hap = hap_id.split("#", 1) if "#" in hap_id else (hap_id, "1")
    base_offset = provenance[0].src_start if provenance else 0
    if isinstance(steps, LazyStepTuple) and isinstance(
        provenance, LazyProvenanceTuple
    ):
        total_len = provenance.total_bp()
        out_steps: Any = steps
        out_prov: Any = provenance
    else:
        total_len = sum(st.step_len(nodes) for st in steps)
        out_steps = tuple(steps)
        out_prov = tuple(provenance)
    return PathFragment(
        sample=sample,
        hap=hap,
        hap_id=hap_id,
        seqid=src_path,
        src_path=src_path,
        base_offset=base_offset,
        steps=out_steps,
        provenance=out_prov,
        is_w_line=":" in src_path,
        total_len=total_len,
    )


def _shares_canonical_tandem_unit(
    ref_steps: Sequence[Step],
    alt_steps: Sequence[Step],
) -> bool:
    """Return True iff `ref_steps` and `alt_steps` share the same canonical period U with max(k) >= 2."""
    if not ref_steps or not alt_steps:
        return False
    if isinstance(ref_steps, LazyStepTuple) and isinstance(alt_steps, LazyStepTuple):
        r_codes = ref_steps._codes
        a_codes = alt_steps._codes
        if int(r_codes.shape[0]) < 2 and int(a_codes.shape[0]) < 2:
            return False
        if (
            int(r_codes.min()) != int(a_codes.min())
            or int(r_codes.max()) != int(a_codes.max())
        ):
            return False
        r_u, r_cnt = np.unique(r_codes, return_counts=True)
        a_u, a_cnt = np.unique(a_codes, return_counts=True)
        if not bool(np.array_equal(r_u, a_u)):
            return False
        if int(r_cnt.max()) < 2 and int(a_cnt.max()) < 2:
            return False
    p_ref = _extract_primitive_period(ref_steps)
    if p_ref is None:
        return False
    p_alt = _extract_primitive_period(alt_steps)
    if p_alt is None:
        return False
    u_ref, k_ref = p_ref
    u_alt, k_alt = p_alt
    return u_ref == u_alt and (k_ref >= 2 or k_alt >= 2)


_WLCS_PAIR_BUDGET = 200_000
_WLCS_RLE_CELL_BUDGET = 200_000
_WLCS_RLE_WALK_BUDGET = 400_000


def _fenwick_wlcs_pairs(
    sub_b: Sequence[int],
    sub_br: Sequence[int],
    b_keys: Sequence[Any],
    br_keys: Sequence[Any],
    b_lens: Sequence[int],
) -> list[tuple[int, int]]:
    """Exact maximum-weight ordered LCS via sparse Fenwick tree. Returns strictly increasing `(i, j)` pairs."""
    n_rem_br = len(sub_br)
    if not sub_b or n_rem_br == 0:
        return []
    br_pos_by_key: dict[Any, list[int]] = collections.defaultdict(list)
    for pos_j, j in enumerate(sub_br):
        br_pos_by_key[br_keys[j]].append(pos_j)

    bit_w = [0] * (n_rem_br + 1)
    bit_id = [-1] * (n_rem_br + 1)
    node_i: list[int] = []
    node_j: list[int] = []
    node_prev: list[int] = []
    global_best_w = 0
    global_best_id = -1

    for i in sub_b:
        j_positions = br_pos_by_key.get(b_keys[i])
        if not j_positions:
            continue
        w_i = b_lens[i]
        for pos_j in reversed(j_positions):
            best_w = 0
            best_prev = -1
            q_idx = pos_j
            while q_idx > 0:
                bw = bit_w[q_idx]
                bid = bit_id[q_idx]
                if bw > best_w or (
                    bw == best_w
                    and bw > 0
                    and bid != -1
                    and (
                        best_prev == -1
                        or (node_i[bid], node_j[bid])
                        < (node_i[best_prev], node_j[best_prev])
                    )
                ):
                    best_w = bw
                    best_prev = bid
                q_idx -= q_idx & -q_idx
            cand_w = best_w + w_i
            cur_j = sub_br[pos_j]
            nid = len(node_i)
            node_i.append(i)
            node_j.append(cur_j)
            node_prev.append(best_prev)
            if cand_w > global_best_w or (
                cand_w == global_best_w
                and global_best_id != -1
                and (i, cur_j)
                < (node_i[global_best_id], node_j[global_best_id])
            ):
                global_best_w = cand_w
                global_best_id = nid
            u_idx = pos_j + 1
            while u_idx <= n_rem_br:
                uw = bit_w[u_idx]
                uid = bit_id[u_idx]
                if cand_w > uw or (
                    cand_w == uw
                    and (
                        uid == -1
                        or (i, cur_j) < (node_i[uid], node_j[uid])
                    )
                ):
                    bit_w[u_idx] = cand_w
                    bit_id[u_idx] = nid
                u_idx += u_idx & -u_idx

    pairs_rev: list[tuple[int, int]] = []
    cur_id = global_best_id
    while cur_id != -1:
        pairs_rev.append((node_i[cur_id], node_j[cur_id]))
        cur_id = node_prev[cur_id]
    pairs_rev.reverse()
    return pairs_rev


def _rle_wlcs_pairs(
    sub_b: Sequence[int],
    sub_br: Sequence[int],
    b_keys: Sequence[Any],
    br_keys: Sequence[Any],
    b_lens: Sequence[int],
) -> list[tuple[int, int]] | None:
    """
    Exact run-length-encoded maximum-weight ordered LCS.
    Compresses consecutive identical step keys into runs so homopolymers /
    tandem repeats of arbitrary length solve in O(#runs^2) while still allowing
    a single run on one side to match across multiple split runs on the other.
    Returns `None` if run-level work exceeds budget.
    """
    runs_b: list[tuple[Any, list[int], int]] = []
    for i in sub_b:
        kb = b_keys[i]
        if runs_b and runs_b[-1][0] == kb:
            runs_b[-1][1].append(i)
        else:
            runs_b.append((kb, [i], b_lens[i]))

    runs_br: list[tuple[Any, list[int]]] = []
    for j in sub_br:
        kbr = br_keys[j]
        if runs_br and runs_br[-1][0] == kbr:
            runs_br[-1][1].append(j)
        else:
            runs_br.append((kbr, [j]))

    p = len(runs_b)
    q = len(runs_br)
    if p * q > _WLCS_RLE_CELL_BUDGET:
        return None

    run_cnt_b: dict[Any, int] = collections.defaultdict(int)
    prev_b = [-1] * p
    last_b: dict[Any, int] = {}
    for idx_r, (rk, _, _) in enumerate(runs_b):
        run_cnt_b[rk] += 1
        prev_b[idx_r] = last_b.get(rk, -1)
        last_b[rk] = idx_r

    run_cnt_br: dict[Any, int] = collections.defaultdict(int)
    prev_br = [-1] * q
    last_br: dict[Any, int] = {}
    for idx_r, (rk, _) in enumerate(runs_br):
        run_cnt_br[rk] += 1
        prev_br[idx_r] = last_br.get(rk, -1)
        last_br[rk] = idx_r

    walk_work = 0
    for rk, cb in run_cnt_b.items():
        cbr = run_cnt_br.get(rk, 0)
        if cbr > 0:
            walk_work += cb * cbr * (cb + cbr)
            if walk_work > _WLCS_RLE_WALK_BUDGET:
                return None

    dp: list[list[int]] = [[0] * (q + 1) for _ in range(p + 1)]
    bt: list[list[Any]] = [[0] * (q + 1) for _ in range(p + 1)]

    for i in range(1, p + 1):
        key_a, idxs_a, w_a = runs_b[i - 1]
        cnt_a0 = len(idxs_a)
        dp_i = dp[i]
        dp_prev = dp[i - 1]
        bt_i = bt[i]
        for j in range(1, q + 1):
            best = dp_prev[j]
            choice: Any = 0
            left_v = dp_i[j - 1]
            if left_v > best:
                best = left_v
                choice = 1
            key_b, idxs_b = runs_br[j - 1]
            if key_b == key_a:
                u = i - 1
                v = j - 1
                rem_a = cnt_a0
                rem_b = len(idxs_b)
                acc = 0
                while u >= 0 and v >= 0:
                    if rem_a < rem_b:
                        acc += rem_a
                        cand = dp[u][v] + acc * w_a
                        if cand > best:
                            best = cand
                            choice = (u, v, acc)
                        rem_b -= rem_a
                        u = prev_b[u]
                        if u >= 0:
                            rem_a = len(runs_b[u][1])
                    elif rem_b < rem_a:
                        acc += rem_b
                        cand = dp[u][v] + acc * w_a
                        if cand > best:
                            best = cand
                            choice = (u, v, acc)
                        rem_a -= rem_b
                        v = prev_br[v]
                        if v >= 0:
                            rem_b = len(runs_br[v][1])
                    else:
                        acc += rem_a
                        cand = dp[u][v] + acc * w_a
                        if cand > best:
                            best = cand
                            choice = (u, v, acc)
                        u = prev_b[u]
                        v = prev_br[v]
                        if u >= 0:
                            rem_a = len(runs_b[u][1])
                        if v >= 0:
                            rem_b = len(runs_br[v][1])
            dp_i[j] = best
            bt_i[j] = choice

    pairs_rev: list[tuple[int, int]] = []
    i = p
    j = q
    while i > 0 and j > 0:
        ch = bt[i][j]
        if ch == 0:
            i -= 1
        elif ch == 1:
            j -= 1
        else:
            u, v, acc = ch
            need_a = acc
            matched_a_rev: list[int] = []
            u_cur = i - 1
            while u_cur >= u and need_a > 0:
                idxs_u = runs_b[u_cur][1]
                take = min(need_a, len(idxs_u))
                for t_idx in range(len(idxs_u) - 1, len(idxs_u) - 1 - take, -1):
                    matched_a_rev.append(idxs_u[t_idx])
                need_a -= take
                u_cur = prev_b[u_cur]

            need_b = acc
            matched_b_rev: list[int] = []
            v_cur = j - 1
            while v_cur >= v and need_b > 0:
                idxs_v = runs_br[v_cur][1]
                take = min(need_b, len(idxs_v))
                for t_idx in range(len(idxs_v) - 1, len(idxs_v) - 1 - take, -1):
                    matched_b_rev.append(idxs_v[t_idx])
                need_b -= take
                v_cur = prev_br[v_cur]

            pairs_rev.extend(zip(matched_a_rev, matched_b_rev))
            i = u
            j = v

    pairs_rev.reverse()
    return pairs_rev


def _greedy_monotonic_wlcs_single_pass(
    sub_b: Sequence[int],
    sub_br: Sequence[int],
    b_keys: Sequence[Any],
    br_keys: Sequence[Any],
    b_lens: Sequence[int],
    w_by_key: Mapping[Any, int],
) -> list[tuple[int, int]]:
    """Single-direction strictly monotonic lookahead alignment in O((n+m) log(n+m))."""
    n = len(sub_b)
    m = len(sub_br)
    if n == 0 or m == 0:
        return []

    b_pos_by_key: dict[Any, list[int]] = collections.defaultdict(list)
    pref_b = [0] * (n + 1)
    for pi, i in enumerate(sub_b):
        kb = b_keys[i]
        b_pos_by_key[kb].append(pi)
        pref_b[pi + 1] = pref_b[pi] + b_lens[i]

    br_pos_by_key: dict[Any, list[int]] = collections.defaultdict(list)
    pref_br = [0] * (m + 1)
    for pj, j in enumerate(sub_br):
        kbr = br_keys[j]
        br_pos_by_key[kbr].append(pj)
        pref_br[pj + 1] = pref_br[pj] + w_by_key.get(kbr, 0)

    matched: list[tuple[int, int]] = []
    pi = 0
    pj = 0
    while pi < n and pj < m:
        i = sub_b[pi]
        j = sub_br[pj]
        kb = b_keys[i]
        kbr = br_keys[j]
        if kb == kbr:
            matched.append((i, j))
            pi += 1
            pj += 1
            continue

        b_list = b_pos_by_key.get(kbr)
        pi2 = -1
        if b_list:
            b_idx = bisect.bisect_right(b_list, pi)
            if b_idx < len(b_list):
                pi2 = b_list[b_idx]

        br_list = br_pos_by_key.get(kb)
        pj2 = -1
        if br_list:
            br_idx = bisect.bisect_right(br_list, pj)
            if br_idx < len(br_list):
                pj2 = br_list[br_idx]

        if pi2 == -1 and pj2 == -1:
            pi += 1
            pj += 1
        elif pj2 == -1:
            pi = pi2
        elif pi2 == -1:
            pj = pj2
        else:
            skip_b = pref_b[pi2] - pref_b[pi]
            skip_br = pref_br[pj2] - pref_br[pj]
            gain_b = 0
            step_l = 0
            while (
                step_l < 64
                and pi2 + step_l < n
                and pj + step_l < m
                and b_keys[sub_b[pi2 + step_l]] == br_keys[sub_br[pj + step_l]]
            ):
                gain_b += b_lens[sub_b[pi2 + step_l]]
                step_l += 1

            gain_br = 0
            step_l = 0
            while (
                step_l < 64
                and pi + step_l < n
                and pj2 + step_l < m
                and b_keys[sub_b[pi + step_l]] == br_keys[sub_br[pj2 + step_l]]
            ):
                gain_br += b_lens[sub_b[pi + step_l]]
                step_l += 1

            if (gain_b - skip_b, -skip_b) >= (gain_br - skip_br, -skip_br):
                pi = pi2
            else:
                pj = pj2

    return matched


def _greedy_monotonic_wlcs_pairs(
    sub_b: Sequence[int],
    sub_br: Sequence[int],
    b_keys: Sequence[Any],
    br_keys: Sequence[Any],
    b_lens: Sequence[int],
) -> list[tuple[int, int]]:
    """Bidirectional strictly monotonic lookahead alignment, keeping higher matched weight."""
    if not sub_b or not sub_br:
        return []
    b_key_set = {b_keys[i] for i in sub_b}
    br_key_set = {br_keys[j] for j in sub_br}
    common_keys = b_key_set & br_key_set
    if not common_keys:
        return []
    if len(common_keys) < len(b_key_set):
        sub_b = [i for i in sub_b if b_keys[i] in common_keys]
    if len(common_keys) < len(br_key_set):
        sub_br = [j for j in sub_br if br_keys[j] in common_keys]

    w_by_key: dict[Any, int] = {}
    for i in sub_b:
        kb = b_keys[i]
        if kb not in w_by_key:
            w_by_key[kb] = b_lens[i]

    fwd = _greedy_monotonic_wlcs_single_pass(
        sub_b, sub_br, b_keys, br_keys, b_lens, w_by_key
    )
    fwd_w = sum(b_lens[i] for i, _ in fwd)

    rev_raw = _greedy_monotonic_wlcs_single_pass(
        list(reversed(sub_b)),
        list(reversed(sub_br)),
        b_keys,
        br_keys,
        b_lens,
        w_by_key,
    )
    rev_w = sum(b_lens[i] for i, _ in rev_raw)
    if rev_w > fwd_w:
        rev_raw.reverse()
        return rev_raw
    return fwd


def _ordered_wlcs_pairs(
    sub_b: Sequence[int],
    sub_br: Sequence[int],
    b_keys: Sequence[Any],
    br_keys: Sequence[Any],
    b_lens: Sequence[int],
    *,
    max_split_depth: int = 4,
    disable_greedy_trim: bool = False,
) -> list[tuple[int, int]]:
    """
    Compute a strictly order-preserving 1-to-1 matching (`i_0 < i_1 < ...` and
    `j_0 < j_1 < ...`) between `sub_b` and `sub_br`:
      1. O(n + m) two-pointer + reference-count prefix/suffix trimming and
         single-sided key elimination to exact fixed point.
      2. Exact Fenwick-tree WLCS when candidate pairs <= `_WLCS_PAIR_BUDGET`.
      3. Exact RLE-WLCS when run-compressed work is within budget.
      4. High-repeat fallback comparing rare-key anchor divide-and-conquer
         against bidirectional strictly-monotonic lookahead by total weight.
    """
    n_b = len(sub_b)
    n_br = len(sub_br)
    if n_b == 0 or n_br == 0:
        return []

    cnt_b: dict[Any, int] = collections.defaultdict(int)
    for i in sub_b:
        cnt_b[b_keys[i]] += 1
    cnt_br: dict[Any, int] = collections.defaultdict(int)
    for j in sub_br:
        cnt_br[br_keys[j]] += 1

    pref_pairs: list[tuple[int, int]] = []
    suff_pairs_rev: list[tuple[int, int]] = []
    lo_b = 0
    hi_b = n_b
    lo_br = 0
    hi_br = n_br

    allow_trim = not (
        disable_greedy_trim and n_b * n_br <= _WLCS_PAIR_BUDGET
    )
    while allow_trim and lo_b < hi_b and lo_br < hi_br:
        progressed = False
        while lo_b < hi_b and cnt_br.get(b_keys[sub_b[lo_b]], 0) == 0:
            cnt_b[b_keys[sub_b[lo_b]]] -= 1
            lo_b += 1
            progressed = True
        while lo_br < hi_br and cnt_b.get(br_keys[sub_br[lo_br]], 0) == 0:
            cnt_br[br_keys[sub_br[lo_br]]] -= 1
            lo_br += 1
            progressed = True
        while (
            lo_b < hi_b
            and lo_br < hi_br
            and b_keys[sub_b[lo_b]] == br_keys[sub_br[lo_br]]
        ):
            k_m = b_keys[sub_b[lo_b]]
            pref_pairs.append((sub_b[lo_b], sub_br[lo_br]))
            cnt_b[k_m] -= 1
            cnt_br[k_m] -= 1
            lo_b += 1
            lo_br += 1
            progressed = True

        while lo_b < hi_b and cnt_br.get(b_keys[sub_b[hi_b - 1]], 0) == 0:
            cnt_b[b_keys[sub_b[hi_b - 1]]] -= 1
            hi_b -= 1
            progressed = True
        while lo_br < hi_br and cnt_b.get(br_keys[sub_br[hi_br - 1]], 0) == 0:
            cnt_br[br_keys[sub_br[hi_br - 1]]] -= 1
            hi_br -= 1
            progressed = True
        while (
            lo_b < hi_b
            and lo_br < hi_br
            and b_keys[sub_b[hi_b - 1]] == br_keys[sub_br[hi_br - 1]]
        ):
            k_m = b_keys[sub_b[hi_b - 1]]
            suff_pairs_rev.append((sub_b[hi_b - 1], sub_br[hi_br - 1]))
            cnt_b[k_m] -= 1
            cnt_br[k_m] -= 1
            hi_b -= 1
            hi_br -= 1
            progressed = True

        if not progressed:
            break

    suff_pairs_rev.reverse()
    if lo_b >= hi_b or lo_br >= hi_br:
        return pref_pairs + suff_pairs_rev

    mid_b = [
        sub_b[p]
        for p in range(lo_b, hi_b)
        if cnt_br.get(b_keys[sub_b[p]], 0) > 0
    ]
    mid_br = [
        sub_br[q]
        for q in range(lo_br, hi_br)
        if cnt_b.get(br_keys[sub_br[q]], 0) > 0
    ]
    if not mid_b or not mid_br:
        return pref_pairs + suff_pairs_rev

    total_pairs = sum(
        cb * cnt_br.get(k, 0) for k, cb in cnt_b.items() if cb > 0
    )
    if total_pairs == 0:
        return pref_pairs + suff_pairs_rev

    if total_pairs <= _WLCS_PAIR_BUDGET:
        mid_pairs = _fenwick_wlcs_pairs(mid_b, mid_br, b_keys, br_keys, b_lens)
        return pref_pairs + mid_pairs + suff_pairs_rev

    rle_pairs = _rle_wlcs_pairs(mid_b, mid_br, b_keys, br_keys, b_lens)
    if rle_pairs is not None:
        return pref_pairs + rle_pairs + suff_pairs_rev

    best_mid = _greedy_monotonic_wlcs_pairs(mid_b, mid_br, b_keys, br_keys, b_lens)
    best_w = sum(b_lens[i] for i, _ in best_mid)

    if max_split_depth > 0:
        key_pair_costs = sorted(
            ((cb * cnt_br[k], k) for k, cb in cnt_b.items() if cnt_br.get(k, 0) > 0),
            key=lambda item: item[0],
        )
        rare_keys: set[Any] = set()
        acc_cost = 0
        for p_cost, rk in key_pair_costs:
            if acc_cost + p_cost > _WLCS_PAIR_BUDGET:
                break
            rare_keys.add(rk)
            acc_cost += p_cost

        if rare_keys and len(rare_keys) < len(key_pair_costs):
            rare_b = [i for i in mid_b if b_keys[i] in rare_keys]
            rare_br = [j for j in mid_br if br_keys[j] in rare_keys]
            anchors = _fenwick_wlcs_pairs(rare_b, rare_br, b_keys, br_keys, b_lens)
            if anchors:
                cand_a: list[tuple[int, int]] = []
                prev_pb = 0
                prev_pbr = 0
                for ai, aj in anchors:
                    pb = bisect.bisect_left(mid_b, ai, prev_pb)
                    pbr = bisect.bisect_left(mid_br, aj, prev_pbr)
                    if pb > prev_pb and pbr > prev_pbr:
                        cand_a.extend(
                            _ordered_wlcs_pairs(
                                mid_b[prev_pb:pb],
                                mid_br[prev_pbr:pbr],
                                b_keys,
                                br_keys,
                                b_lens,
                                max_split_depth=max_split_depth - 1,
                            )
                        )
                    cand_a.append((ai, aj))
                    prev_pb = pb + 1
                    prev_pbr = pbr + 1
                if prev_pb < len(mid_b) and prev_pbr < len(mid_br):
                    cand_a.extend(
                        _ordered_wlcs_pairs(
                            mid_b[prev_pb:],
                            mid_br[prev_pbr:],
                            b_keys,
                            br_keys,
                            b_lens,
                            max_split_depth=max_split_depth - 1,
                        )
                    )
                cand_a_w = sum(b_lens[i] for i, _ in cand_a)
                if cand_a_w > best_w:
                    best_mid = cand_a

    return pref_pairs + best_mid + suff_pairs_rev


def _align_shared_step_instances(
    b_slice_steps: Sequence[Step],
    branch_steps: Sequence[Step],
    nodes: Mapping[str, str],
    node_lens: np.ndarray | None = None,
    *,
    out_same_matched_b: list[int] | None = None,
    out_opp_matched_b: list[int] | None = None,
    out_same_pairs: list[tuple[int, int]] | None = None,
    out_opp_pairs: list[tuple[int, int]] | None = None,
    out_unmatched_br: list[int] | None = None,
    out_ins_rel_ranks: set[int] | None = None,
    disable_greedy_trim: bool = False,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], list[tuple[int, int]]]:
    """
    Establish an ordered 1-to-1 correspondence between step instances in
    `b_slice_steps` and `branch_steps` so every retained copy is matched at most
    once, any unmatched reference step runs remain genuine DEL candidates, and
    only matched intervals are reserved in `(r_used_init, q_used_init)` prior to
    sequence-level homologous subtraction.

    Returns `(unmatched_b_runs, r_used_init, q_used_init)`.
    """
    m = len(b_slice_steps)
    k = len(branch_steps)
    if m == 0:
        if out_unmatched_br is not None:
            out_unmatched_br.extend(range(k))
        if out_ins_rel_ranks is not None and k > 0:
            out_ins_rel_ranks.add(0)
        return [], [], []
    if k == 0:
        return [(0, m)], [], []

    both_lazy = (
        isinstance(b_slice_steps, LazyStepTuple)
        and isinstance(branch_steps, LazyStepTuple)
        and node_lens is not None
    )

    b_keys: list[Any] = []
    b_opp_keys: list[Any] = []
    b_lens: list[int] = []
    b_spans: list[tuple[int, int]] = []
    br_keys: list[Any] = []
    br_spans: list[tuple[int, int]] = []

    if both_lazy:
        assert isinstance(b_slice_steps, LazyStepTuple)
        assert isinstance(branch_steps, LazyStepTuple)
        assert node_lens is not None
        b_codes = b_slice_steps._codes.tolist()
        br_codes = branch_steps._codes.tolist()
        cur = 0
        for code in b_codes:
            slen = int(node_lens[abs(code)])
            b_keys.append(code)
            b_opp_keys.append(-code)
            b_lens.append(slen if slen > 0 else 1)
            b_spans.append((cur, cur + slen))
            cur += slen
        cur = 0
        for code in br_codes:
            slen = int(node_lens[abs(code)])
            br_keys.append(code)
            br_spans.append((cur, cur + slen))
            cur += slen
    else:
        cur = 0
        for st in b_slice_steps:
            slen = _step_bp_len(st, nodes)
            if _is_full_step(st):
                nid_s = st.node_id
                ori_s = st.orient
                b_keys.append((nid_s, ori_s))
                b_opp_keys.append((nid_s, "-" if ori_s == "+" else "+"))
            else:
                b_keys.append(None)
                b_opp_keys.append(None)
            b_lens.append(slen if slen > 0 else 1)
            b_spans.append((cur, cur + slen))
            cur += slen
        cur = 0
        for st in branch_steps:
            slen = _step_bp_len(st, nodes)
            if _is_full_step(st):
                br_keys.append((st.node_id, st.orient))
            else:
                br_keys.append(None)
            br_spans.append((cur, cur + slen))
            cur += slen

    matched_b = [False] * m
    matched_br = [False] * k
    same_pairs: list[tuple[int, int]] = []

    # Pass 1: Exact same-orientation prefix/suffix trimming, then ordered 1-to-1 LCS
    p_lo = 0
    b_hi = m
    br_hi = k
    suff_same: list[tuple[int, int]] = []
    if not (disable_greedy_trim and m * k <= _WLCS_PAIR_BUDGET):
        while (
            p_lo < m
            and p_lo < k
            and b_keys[p_lo] is not None
            and b_keys[p_lo] == br_keys[p_lo]
        ):
            matched_b[p_lo] = True
            matched_br[p_lo] = True
            same_pairs.append((p_lo, p_lo))
            p_lo += 1

        while (
            b_hi > p_lo
            and br_hi > p_lo
            and b_keys[b_hi - 1] is not None
            and b_keys[b_hi - 1] == br_keys[br_hi - 1]
        ):
            b_hi -= 1
            br_hi -= 1
            matched_b[b_hi] = True
            matched_br[br_hi] = True
            suff_same.append((b_hi, br_hi))

    rem_b = [i for i in range(p_lo, b_hi) if b_keys[i] is not None]
    rem_br = [j for j in range(p_lo, br_hi) if br_keys[j] is not None]
    if rem_b and rem_br:
        for i_m, j_m in _ordered_wlcs_pairs(
            rem_b,
            rem_br,
            b_keys,
            br_keys,
            b_lens,
            disable_greedy_trim=disable_greedy_trim,
        ):
            matched_b[i_m] = True
            matched_br[j_m] = True
            same_pairs.append((i_m, j_m))
    if suff_same:
        suff_same.reverse()
        same_pairs.extend(suff_same)

    if out_same_matched_b is not None:
        out_same_matched_b.extend(i_m for i_m, _ in same_pairs)
    if out_same_pairs is not None:
        out_same_pairs.extend(same_pairs)

    # Pass 2: 1-to-1 opposite-orientation pairing on remaining unmatched full steps
    # (prevents spurious DEL calls across unnormalized inversions while catching copy losses)
    opp_pairs: list[tuple[int, int]] = []
    if disable_greedy_trim:
        chain_opp = [(-1, -1)] + same_pairs + [(m, k)]
        for idx_op in range(len(chain_opp) - 1):
            ip0, jp0 = chain_opp[idx_op]
            ip1, jp1 = chain_opp[idx_op + 1]
            sub_rem_b = [
                i for i in range(ip0 + 1, ip1) if b_opp_keys[i] is not None
            ]
            sub_rem_br = [
                j for j in range(jp0 + 1, jp1) if br_keys[j] is not None
            ]
            if sub_rem_b and sub_rem_br:
                for i_o, j_o in _ordered_wlcs_pairs(
                    sub_rem_b,
                    sub_rem_br,
                    b_opp_keys,
                    br_keys,
                    b_lens,
                    disable_greedy_trim=True,
                ):
                    matched_b[i_o] = True
                    matched_br[j_o] = True
                    opp_pairs.append((i_o, j_o))
                    if out_opp_matched_b is not None:
                        out_opp_matched_b.append(i_o)
    else:
        rem_br_by_key: dict[Any, collections.deque[int]] = collections.defaultdict(
            collections.deque
        )
        for j in range(k):
            if not matched_br[j] and br_keys[j] is not None:
                rem_br_by_key[br_keys[j]].append(j)
        if rem_br_by_key:
            for i in range(m):
                if not matched_b[i] and b_opp_keys[i] is not None:
                    dq = rem_br_by_key.get(b_opp_keys[i])
                    if dq:
                        j = dq.popleft()
                        matched_b[i] = True
                        matched_br[j] = True
                        opp_pairs.append((i, j))
                        if out_opp_matched_b is not None:
                            out_opp_matched_b.append(i)
    if out_opp_pairs is not None:
        out_opp_pairs.extend(opp_pairs)

    if out_unmatched_br is not None:
        out_unmatched_br.extend(j for j in range(k) if not matched_br[j])
    if out_ins_rel_ranks is not None:
        anc_for_ins = (
            sorted(same_pairs + opp_pairs) if disable_greedy_trim else same_pairs
        )
        chain_p = [(-1, -1)] + anc_for_ins + [(m, k)]
        for idx_p in range(len(chain_p) - 1):
            ip0, jp0 = chain_p[idx_p]
            ip1, jp1 = chain_p[idx_p + 1]
            if jp1 - jp0 > 1 and any(
                not matched_br[jj] for jj in range(jp0 + 1, jp1)
            ):
                for r_bnd in range(ip0 + 1, ip1 + 1):
                    out_ins_rel_ranks.add(r_bnd)

    unmatched_b_runs: list[tuple[int, int]] = []
    run_start: int | None = None
    for i in range(m):
        if not matched_b[i]:
            if run_start is None:
                run_start = i
        elif run_start is not None:
            unmatched_b_runs.append((run_start, i))
            run_start = None
    if run_start is not None:
        unmatched_b_runs.append((run_start, m))

    r_used_raw = [b_spans[i] for i in range(m) if matched_b[i] and b_spans[i][1] > b_spans[i][0]]
    q_used_raw = [
        br_spans[j] for j in range(k) if matched_br[j] and br_spans[j][1] > br_spans[j][0]
    ]
    return (
        unmatched_b_runs,
        merge_intervals(r_used_raw) if r_used_raw else [],
        merge_intervals(q_used_raw) if q_used_raw else [],
    )


def reanchor_deviation(
    dev: DeviationSegment,
    backbone_steps: Sequence[Step],
    nodes: Mapping[str, str],
    lo: int = 0,
    hi: int | None = None,
    parent_key: SubproblemStateKey | None = None,
    ancestor_keys: frozenset[SubproblemStateKey] = frozenset(),
    covered_ranks_out: Any = None,
) -> list[DeviationSegment]:
    """
    §3.5 Progress condition (a) (`F14`, `T16`): Local re-anchoring on `B(a, b)` via explicit
    LIFO iterative DFS (zero Python recursion depth limit, O(D) ancestor set maintenance).
    """
    n_backbone = len(backbone_steps)
    init_hi = n_backbone if hi is None else hi
    use_lazy_b = isinstance(backbone_steps, LazyStepTuple)
    is_compact_cov = isinstance(covered_ranks_out, CompactRankSet)
    active_ancestors: set[SubproblemStateKey] = set(ancestor_keys)
    refined: list[DeviationSegment] = []
    stack: list[tuple[Any, ...]] = [("WORK", dev, lo, init_hi, parent_key)]

    while stack:
        frame = stack.pop()
        if frame[0] == "POP_ANC":
            active_ancestors.discard(frame[1])
            continue

        _, cur_dev, cur_lo, cur_hi, cur_parent_key = frame
        if cur_dev.is_unanchored_start or cur_dev.is_unanchored_end:
            refined.append(cur_dev)
            continue

        lo_ab = (
            cur_lo
            if cur_dev.left_anchor_rank == "START"
            else int(cur_dev.left_anchor_rank) + 1
        )
        hi_ab = (
            cur_hi
            if cur_dev.right_anchor_rank == "END"
            else int(cur_dev.right_anchor_rank)
        )

        if hi_ab - lo_ab <= 0 or hi_ab - lo_ab >= cur_hi - cur_lo:
            refined.append(cur_dev)
            continue

        if not cur_dev.branch_steps:
            refined.append(cur_dev)
            continue

        # Fast check before allocating state keys: project onto B[lo_ab:hi_ab)
        sub_anchors = project_steps_onto_backbone(
            cur_dev.branch_steps,
            cur_dev.branch_provenance,
            backbone_steps,
            nodes,
            lo=lo_ab,
            hi=hi_ab,
        )
        if isinstance(sub_anchors, LazyProjectedAnchorSequence):
            has_fwd = bool(np.any(sub_anchors.rel_sign > 0))
        else:
            has_fwd = any(anc.rel_orient == "+" for anc in sub_anchors)
        if not has_fwd:
            refined.append(cur_dev)
            continue

        if cur_parent_key is None:
            cur_parent_key = SubproblemStateKey(
                b_id=(("BACKBONE", 0, cur_hi, "+"),),
                lo=cur_lo,
                hi=cur_hi,
                has_logical_start=(cur_lo > 0),
                has_logical_end=(cur_hi < n_backbone),
                m_key=(make_provenance_key(cur_dev.branch_provenance),),
            )

        child_key = SubproblemStateKey(
            b_id=cur_parent_key.b_id,
            lo=lo_ab,
            hi=hi_ab,
            has_logical_start=True,
            has_logical_end=True,
            m_key=cur_parent_key.m_key,
        )
        if not can_transition(cur_parent_key, child_key, active_ancestors):
            refined.append(cur_dev)
            continue

        sub_chain, _ = compute_weighted_lis(sub_anchors)
        if not sub_chain:
            refined.append(cur_dev)
            continue

        if covered_ranks_out is not None:
            if isinstance(sub_chain, LazyProjectedAnchorSequence) and is_compact_cov:
                covered_ranks_out.add_array(sub_chain.rank_in_b)
            else:
                for anc in sub_chain:
                    covered_ranks_out.add(anc.rank_in_b)

            first_anc = sub_chain[0]
            b_pref = (
                backbone_steps[lo_ab : first_anc.rank_in_b]
                if use_lazy_b
                else tuple(backbone_steps[lo_ab : first_anc.rank_in_b])
            )
            if cur_dev.branch_steps[0 : first_anc.branch_step_idx] == b_pref:
                if is_compact_cov:
                    covered_ranks_out.add_range(lo_ab, first_anc.rank_in_b + 1)
                else:
                    for r in range(lo_ab, first_anc.rank_in_b + 1):
                        covered_ranks_out.add(r)

            for k in range(len(sub_chain) - 1):
                a_l = sub_chain[k]
                a_r = sub_chain[k + 1]
                b_mid = (
                    backbone_steps[a_l.rank_in_b + 1 : a_r.rank_in_b]
                    if use_lazy_b
                    else tuple(backbone_steps[a_l.rank_in_b + 1 : a_r.rank_in_b])
                )
                if (
                    cur_dev.branch_steps[a_l.branch_step_idx + 1 : a_r.branch_step_idx]
                    == b_mid
                ):
                    if is_compact_cov:
                        covered_ranks_out.add_range(a_l.rank_in_b, a_r.rank_in_b + 1)
                    else:
                        for r in range(a_l.rank_in_b, a_r.rank_in_b + 1):
                            covered_ranks_out.add(r)

            last_anc = sub_chain[-1]
            b_suff = (
                backbone_steps[last_anc.rank_in_b + 1 : hi_ab]
                if use_lazy_b
                else tuple(backbone_steps[last_anc.rank_in_b + 1 : hi_ab])
            )
            if cur_dev.branch_steps[last_anc.branch_step_idx + 1 :] == b_suff:
                if is_compact_cov:
                    covered_ranks_out.add_range(last_anc.rank_in_b, hi_ab)
                else:
                    for r in range(last_anc.rank_in_b, hi_ab):
                        covered_ranks_out.add(r)

        temp_frag = _make_temp_fragment(
            cur_dev.hap_id,
            cur_dev.src_path,
            cur_dev.branch_steps,
            cur_dev.branch_provenance,
            nodes,
        )
        raw_sub_devs = extract_deviations(
            fragment=temp_frag,
            main_chain=sub_chain,
            backbone_steps=backbone_steps,
            is_top_level=False,
            lo=lo_ab,
            hi=hi_ab,
            all_projected_anchors=sub_anchors,
        )
        if not raw_sub_devs:
            continue

        mapped_devs: list[DeviationSegment] = []
        for sdev in raw_sub_devs:
            mapped_left = (
                cur_dev.left_anchor_rank
                if sdev.left_anchor_rank == "START"
                else sdev.left_anchor_rank
            )
            mapped_right = (
                cur_dev.right_anchor_rank
                if sdev.right_anchor_rank == "END"
                else sdev.right_anchor_rank
            )
            if (
                cur_dev.multi_hit_nodes == sdev.multi_hit_nodes
                or not sdev.multi_hit_nodes
            ):
                merged_mh = cur_dev.multi_hit_nodes
            elif not cur_dev.multi_hit_nodes:
                merged_mh = sdev.multi_hit_nodes
            else:
                merged_mh = tuple(
                    sorted(set(cur_dev.multi_hit_nodes) | set(sdev.multi_hit_nodes))
                )
            mapped_devs.append(
                DeviationSegment(
                    hap_id=cur_dev.hap_id,
                    src_path=cur_dev.src_path,
                    left_anchor_rank=mapped_left,
                    right_anchor_rank=mapped_right,
                    branch_start_idx=cur_dev.branch_start_idx + sdev.branch_start_idx,
                    branch_end_idx=cur_dev.branch_start_idx + sdev.branch_end_idx,
                    branch_steps=sdev.branch_steps,
                    branch_provenance=sdev.branch_provenance,
                    backbone_steps=sdev.backbone_steps,
                    multi_hit_nodes=merged_mh,
                    is_unanchored_start=False,
                    is_unanchored_end=False,
                    left_anchor_contiguous=(
                        cur_dev.left_anchor_contiguous
                        if sdev.left_anchor_rank == "START"
                        else sdev.left_anchor_contiguous
                    ),
                )
            )

        if cur_parent_key not in active_ancestors:
            active_ancestors.add(cur_parent_key)
            stack.append(("POP_ANC", cur_parent_key))
        for mdev in reversed(mapped_devs):
            stack.append(("WORK", mdev, lo_ab, hi_ab, child_key))

    return refined


def extract_candidate_blocks(
    dev: DeviationSegment,
    backbone_steps: Sequence[Step],
    nodes: Mapping[str, str],
    global_ref_nodes: AbstractSet[str],
    min_sv_len: int = 50,
    is_top_level: bool = True,
    lo: int = 0,
    hi: int | None = None,
    already_screened: bool = False,
    cand_id_prefix: str = "cand",
    base_source_order: int = 0,
    claimed_source_intervals: AbstractSet[tuple[str, int, int]] = frozenset(),
    precomputed_b_sets: tuple[AbstractSet[str], set[str], set[str]] | None = None,
    out_run_starts: list[int] | None = None,
) -> list[CandidateBlock]:
    """
    §3.1 & §3.5 (`F15`, `T4`, `T9`, `T11`, `T19`): Extract candidate blocks from a terminal deviation.
    """
    if is_top_level and (dev.is_unanchored_start or dev.is_unanchored_end):
        return []
    if not dev.branch_steps:
        return []

    if isinstance(dev.branch_provenance, LazyProvenanceTuple):
        if dev.branch_provenance.total_bp() < min_sv_len:
            return []

    eff_hi = len(backbone_steps) if hi is None else hi
    lo_ab = lo if dev.left_anchor_rank == "START" else int(dev.left_anchor_rank) + 1
    hi_ab = eff_hi if dev.right_anchor_rank == "END" else int(dev.right_anchor_rank)

    # Fast path when backbone_steps is the top-level reference LazyStepTuple:
    # every node in backbone_steps is already in global_ref_nodes!
    if (
        is_top_level
        and isinstance(backbone_steps, LazyStepTuple)
        and isinstance(global_ref_nodes, CompactRefNodeSet)
        and len(global_ref_nodes._extra) == 0
    ):
        b_interval_nodes: AbstractSet[str] = global_ref_nodes
        multicopy_local_nonref_nodes: set[str] = set()
        singlecopy_local_nonref_nodes: set[str] = set()

        if (
            isinstance(dev.branch_steps, LazyStepTuple)
            and isinstance(dev.branch_provenance, LazyProvenanceTuple)
            and isinstance(nodes, CompactNodeStore)
            and len(nodes._extra) == 0
            and not dev.branch_provenance.has_internal_discontinuity()
        ):
            br_codes = dev.branch_steps._codes
            br_nids = np.abs(br_codes)
            if int(br_nids.max()) <= nodes._max_nid:
                m_len = int(global_ref_nodes._mask.shape[0])
                ref_m = (br_nids < m_len) & global_ref_nodes._mask[
                    np.minimum(br_nids, max(0, m_len - 1))
                ]
                nonref_idx = np.flatnonzero(~ref_m)
                if int(nonref_idx.shape[0]) == 0:
                    return []
                gaps_nr = np.flatnonzero(np.diff(nonref_idx) > 1)
                n_nr_runs = int(gaps_nr.shape[0]) + 1
                nr_starts = np.empty(n_nr_runs, dtype=np.int32)
                nr_ends = np.empty(n_nr_runs, dtype=np.int32)
                nr_starts[0] = nonref_idx[0]
                if int(gaps_nr.shape[0]) > 0:
                    nr_starts[1:] = nonref_idx[gaps_nr + 1]
                    nr_ends[:-1] = nonref_idx[gaps_nr] + 1
                nr_ends[-1] = nonref_idx[-1] + 1

                node_lens_arr = nodes._node_lens
                kept_nr_bounds: list[tuple[int, int]] = []
                for s_i, e_i in zip(nr_starts.tolist(), nr_ends.tolist()):
                    if int(node_lens_arr[br_nids[s_i:e_i]].sum()) >= min_sv_len:
                        kept_nr_bounds.append((s_i, e_i))
                if not kept_nr_bounds:
                    return []

                if hi_ab <= lo_ab:
                    top_undecomposable_repeat = False
                else:
                    b_ab_nids = np.abs(backbone_steps._codes[lo_ab:hi_ab])
                    u_ab, cnt_ab = np.unique(b_ab_nids, return_counts=True)
                    b_ab_has_multicopy = bool(np.any(cnt_ab > 1))
                    if not b_ab_has_multicopy:
                        top_undecomposable_repeat = False
                    else:
                        b_ab_has_no_unique = not bool(np.any(cnt_ab == 1))
                        if b_ab_has_no_unique:
                            top_undecomposable_repeat = True
                        else:
                            top_undecomposable_repeat = bool(
                                np.any(np.isin(br_nids, u_ab[cnt_ab > 1]))
                            )

                candidates_fast: list[CandidateBlock] = []
                order_idx_fast = base_source_order
                for s_i, e_i in kept_nr_bounds:
                    sub_st_lazy = dev.branch_steps[s_i:e_i]
                    sub_pr_lazy = dev.branch_provenance[s_i:e_i]
                    if not already_screened and claimed_source_intervals:
                        merged_p = merge_contiguous_provenance(sub_pr_lazy)
                        if any(
                            (p.src_path, p.src_start, p.src_end)
                            in claimed_source_intervals
                            for p, _ in merged_p
                        ):
                            continue
                    seq = sub_st_lazy.spell(nodes)
                    if len(seq) < min_sv_len:
                        continue
                    cand_id = f"{cand_id_prefix}_{order_idx_fast + 1}"
                    candidates_fast.append(
                        CandidateBlock(
                            candidate_id=cand_id,
                            hap_id=dev.hap_id,
                            src_path=dev.src_path,
                            left_anchor_rank=dev.left_anchor_rank,
                            right_anchor_rank=dev.right_anchor_rank,
                            source_order=order_idx_fast,
                            steps=tuple(sub_st_lazy),
                            provenance=tuple(sub_pr_lazy),
                            seq=seq,
                            piece_boundaries=(),
                            repeat_screened=already_screened,
                            partial_content=False,
                            repeat_residual=top_undecomposable_repeat,
                            multi_hit=bool(dev.multi_hit_nodes),
                            left_anchor_contiguous=(
                                s_i == 0 and dev.left_anchor_contiguous
                            ),
                        )
                    )
                    if out_run_starts is not None:
                        out_run_starts.append(int(s_i))
                    order_idx_fast += 1
                return candidates_fast

        if hi_ab <= lo_ab:
            top_undecomposable_repeat = False
        else:
            b_ab_nids = np.abs(backbone_steps._codes[lo_ab:hi_ab])
            u_ab, cnt_ab = np.unique(b_ab_nids, return_counts=True)
            b_ab_has_multicopy = bool(np.any(cnt_ab > 1))
            if not b_ab_has_multicopy:
                top_undecomposable_repeat = False
            else:
                b_ab_has_no_unique = not bool(np.any(cnt_ab == 1))
                if b_ab_has_no_unique:
                    top_undecomposable_repeat = True
                else:
                    mc_nids_set = {str(x) for x in u_ab[cnt_ab > 1].tolist()}
                    branch_touches_b_ab_multicopy = any(
                        _is_full_step(st) and st.node_id in mc_nids_set
                        for st in dev.branch_steps
                    )
                    top_undecomposable_repeat = branch_touches_b_ab_multicopy
    else:
        if precomputed_b_sets is not None:
            b_interval_nodes, base_mc_nonref, base_sc_nonref = precomputed_b_sets
        else:
            b_interval_counts = collections.Counter(
                st.node_id for st in backbone_steps[lo:eff_hi] if _is_full_step(st)
            )
            b_interval_nodes = set(b_interval_counts.keys())
            base_mc_nonref = {
                nid
                for nid, cnt in b_interval_counts.items()
                if cnt > 1 and nid not in global_ref_nodes
            }
            base_sc_nonref = {
                nid
                for nid in b_interval_nodes
                if nid not in global_ref_nodes and nid not in base_mc_nonref
            }

        if hi_ab <= lo_ab:
            multicopy_local_nonref_nodes = base_mc_nonref
            singlecopy_local_nonref_nodes = base_sc_nonref
            top_undecomposable_repeat = False
        else:
            b_ab_counts = collections.Counter(
                st.node_id for st in backbone_steps[lo_ab:hi_ab] if _is_full_step(st)
            )
            b_ab_has_multicopy = any(cnt > 1 for cnt in b_ab_counts.values())
            if lo <= lo_ab and hi_ab <= eff_hi:
                multicopy_local_nonref_nodes = base_mc_nonref
                singlecopy_local_nonref_nodes = base_sc_nonref
            else:
                multicopy_local_nonref_nodes = base_mc_nonref | {
                    nid
                    for nid, cnt in b_ab_counts.items()
                    if cnt > 1 and nid not in global_ref_nodes
                }
                singlecopy_local_nonref_nodes = {
                    nid
                    for nid in b_interval_nodes
                    if nid not in global_ref_nodes
                    and nid not in multicopy_local_nonref_nodes
                }
            if not b_ab_has_multicopy:
                top_undecomposable_repeat = False
            else:
                b_ab_has_no_unique = not bool(
                    build_backbone_anchor_map(backbone_steps, lo=lo_ab, hi=hi_ab)
                )
                if b_ab_has_no_unique:
                    top_undecomposable_repeat = True
                else:
                    branch_touches_b_ab_multicopy = any(
                        _is_full_step(st) and b_ab_counts.get(st.node_id, 0) > 1
                        for st in dev.branch_steps
                    )
                    top_undecomposable_repeat = branch_touches_b_ab_multicopy

    def _is_separator(st: Step) -> bool:
        if st.node_id in global_ref_nodes:
            return True
        if singlecopy_local_nonref_nodes and _is_full_step(st) and (
            st.node_id in singlecopy_local_nonref_nodes
        ):
            return True
        return False

    runs: list[tuple[int, list[Step], list[StepProvenance]]] = []
    cur_start_idx = -1
    cur_steps: list[Step] = []
    cur_prov: list[StepProvenance] = []

    for step_idx, (st, pv) in enumerate(
        zip(dev.branch_steps, dev.branch_provenance)
    ):
        if _is_separator(st):
            if cur_steps:
                runs.append((cur_start_idx, cur_steps, cur_prov))
                cur_start_idx = -1
                cur_steps = []
                cur_prov = []
            continue

        if not already_screened and cur_prov:
            prev = cur_prov[-1]
            same_source = (
                prev.src_hap == pv.src_hap
                and prev.src_path == pv.src_path
                and prev.src_strand == pv.src_strand
            )
            contiguous = (
                (prev.src_end == pv.src_start)
                if prev.src_strand == "+"
                else (prev.src_start == pv.src_end)
            )
            if not (same_source and contiguous):
                runs.append((cur_start_idx, cur_steps, cur_prov))
                cur_start_idx = -1
                cur_steps = []
                cur_prov = []

        if not cur_steps:
            cur_start_idx = step_idx
        cur_steps.append(st)
        cur_prov.append(pv)

    if cur_steps:
        runs.append((cur_start_idx, cur_steps, cur_prov))

    candidates: list[CandidateBlock] = []
    order_idx = base_source_order
    for r_start_idx, r_steps, r_prov in runs:
        has_new_step = any(
            (not _is_full_step(st)) or (st.node_id not in b_interval_nodes)
            for st in r_steps
        )
        if not has_new_step:
            continue

        if not already_screened and claimed_source_intervals:
            merged_p = merge_contiguous_provenance(r_prov)
            if any(
                (p.src_path, p.src_start, p.src_end) in claimed_source_intervals
                for p, _ in merged_p
            ):
                continue

        seq = spell_steps(r_steps, nodes)
        if len(seq) < min_sv_len:
            continue

        has_embedded_local_multicopy = bool(multicopy_local_nonref_nodes) and any(
            _is_full_step(st) and st.node_id in multicopy_local_nonref_nodes
            for st in r_steps
        )
        is_rep_residual = has_embedded_local_multicopy or top_undecomposable_repeat

        cand_id = f"{cand_id_prefix}_{order_idx + 1}"
        candidates.append(
            CandidateBlock(
                candidate_id=cand_id,
                hap_id=dev.hap_id,
                src_path=dev.src_path,
                left_anchor_rank=dev.left_anchor_rank,
                right_anchor_rank=dev.right_anchor_rank,
                source_order=order_idx,
                steps=tuple(r_steps),
                provenance=tuple(r_prov),
                seq=seq,
                piece_boundaries=(),
                repeat_screened=already_screened,
                partial_content=False,
                repeat_residual=is_rep_residual,
                multi_hit=bool(dev.multi_hit_nodes),
                left_anchor_contiguous=(
                    r_start_idx == 0
                    and dev.left_anchor_contiguous
                    and r_steps[0].slice_start == 0
                ),
            )
        )
        if out_run_starts is not None:
            out_run_starts.append(int(r_start_idx))
        order_idx += 1

    return candidates


def _extract_contiguous_nonref_runs_for_unresolved(
    steps: Sequence[Step],
    provenance: Sequence[StepProvenance],
    nodes: Mapping[str, str],
    global_ref_nodes: AbstractSet[str],
    min_sv_len: int,
    claimed_source_intervals: AbstractSet[tuple[str, int, int]] = frozenset(),
) -> list[tuple[StepProvenance, str]]:
    """Extract maximal contiguous global non-reference source intervals `>= min_sv_len` for `unresolved.tsv`."""
    results: list[tuple[StepProvenance, str]] = []
    if len(steps) == 0:
        return results

    if (
        isinstance(steps, LazyStepTuple)
        and isinstance(global_ref_nodes, CompactRefNodeSet)
        and len(global_ref_nodes._extra) == 0
    ):
        nids = np.abs(steps._codes)
        m_len = int(global_ref_nodes._mask.shape[0])
        ref_mask = (nids < m_len) & global_ref_nodes._mask[
            np.minimum(nids, max(0, m_len - 1))
        ]
        nonref_indices = np.flatnonzero(~ref_mask)
        if int(nonref_indices.shape[0]) == 0:
            return results
        gaps = np.flatnonzero(np.diff(nonref_indices) > 1)
        run_starts = np.empty(int(gaps.shape[0]) + 1, dtype=np.int32)
        run_ends = np.empty(int(gaps.shape[0]) + 1, dtype=np.int32)
        run_starts[0] = nonref_indices[0]
        if int(gaps.shape[0]) > 0:
            run_starts[1:] = nonref_indices[gaps + 1]
            run_ends[:-1] = nonref_indices[gaps] + 1
        run_ends[-1] = nonref_indices[-1] + 1
        for s_i, e_i in zip(run_starts.tolist(), run_ends.tolist()):
            sub_st = steps[s_i:e_i]
            sub_pr = provenance[s_i:e_i]
            if isinstance(sub_pr, LazyProvenanceTuple) and sub_pr.total_bp() < min_sv_len:
                continue
            seq = spell_steps(sub_st, nodes)
            for m_prov, m_seq in merge_contiguous_provenance(sub_pr, seq):
                if m_prov.length >= min_sv_len:
                    if (
                        m_prov.src_path,
                        m_prov.src_start,
                        m_prov.src_end,
                    ) not in claimed_source_intervals:
                        results.append((m_prov, m_seq))
        return results

    cur_steps: list[Step] = []
    cur_prov: list[StepProvenance] = []

    def _flush() -> None:
        if not cur_steps:
            return
        seq = spell_steps(cur_steps, nodes)
        for m_prov, m_seq in merge_contiguous_provenance(cur_prov, seq):
            if m_prov.length >= min_sv_len:
                if (
                    m_prov.src_path,
                    m_prov.src_start,
                    m_prov.src_end,
                ) not in claimed_source_intervals:
                    results.append((m_prov, m_seq))

    for st, pv in zip(steps, provenance):
        if st.node_id not in global_ref_nodes:
            cur_steps.append(st)
            cur_prov.append(pv)
        else:
            _flush()
            cur_steps = []
            cur_prov = []
    _flush()
    return results


# ============================================================================
# §3.6.6 Universal Repeat Guard & §3.4.3 Cycle Folding
# ============================================================================


_DEDUP_MIN_SPLIT_ISLAND_BP: int = 150


def _is_kept_split_residual(
    u_s: int,
    u_e: int,
    min_sv_len: int,
    prot_ivs: Sequence[tuple[int, int]],
) -> bool:
    """
    Return True iff an unmasked residual `[u_s, u_e)` left over after homologous
    subtraction should be mounted:
    - Residuals `< min_sv_len` are always discarded.
    - Residuals `>= 150 bp` (one short-read length) are always kept.
    - Residuals in `[min_sv_len, 150)` bp are kept iff they overlap an explicit
      `protected_ins` (`I >= min_sv_len` within a flanking homologous alignment);
      detached boundary/soft-clip shards `< 150 bp` are counted in `short_residual_bp`.
    """
    r_len = u_e - u_s
    if r_len < min_sv_len:
        return False
    if r_len >= _DEDUP_MIN_SPLIT_ISLAND_BP:
        return True
    return any(max(u_s, ps) < min(u_e, pe) for ps, pe in prot_ivs)


def screen_and_fold_candidate(
    raw_cand: CandidateBlock,
    graph: GFAGraph,
    config: BuildConfig,
    region_id: str,
    next_source_order: int,
    unres_counter_ref: list[int],
    seen_exported_intervals: dict[tuple[str, int, int, str], str],
    node_visit_counts: Mapping[str, int] | None = None,
    ref_dedup_aligner: Any | None = None,
    ref_dedup_short_aligner: Any | None = None,
    ref_dedup_buf: Any | None = None,
    ref_dedup_short_buf: Any | None = None,
    dedup_stats_out: _CandidateDedupStats | None = None,
) -> tuple[
    list[ExtractedCandidate],
    list[UnresolvedRecord],
    list[dict[str, Any]],
    bool,
    int,
]:
    """
    §3.6.6, §3.4.3 & DEDUP_PLAN Module A.2 (`F19`, `F12`, `C1`, `C16`–`C20`, `T17`):
    1. When `config.dedup_mode in ("ref", "pan")`, subtract reference-homologous 50 bp blocks
       (`subtract_reference_intervals_mappy`) without stitching across masked intervals.
    2. Screen surviving `>= 500 bp` residuals with `repeat_mask_intervals` (when
       `config.repeat_guard == "on"`), recording `REPEAT_LIKE` in `unresolved_records`.
    3. Apply `fold_tandem_cycles` to each kept residual `>= config.min_sv_len`.

    Returns `(kept_candidates, unresolved_records, json_logs, had_masked_repeat, updated_next_source_order)`.
    """
    kept_out: list[ExtractedCandidate] = []
    unres_out: list[UnresolvedRecord] = []
    logs_out: list[dict[str, Any]] = []
    had_masked = False

    def _calc_rev_frac(steps: Sequence[Step], seq_len: int) -> float:
        if node_visit_counts is None or seq_len <= 0:
            return 0.0
        if isinstance(node_visit_counts, CompactVisitCounts):
            m_set = node_visit_counts._multi_set
            return (
                sum(
                    st.step_len(graph.nodes)
                    for st in steps
                    if is_compact_nid_str(st.node_id) and int(st.node_id) in m_set
                )
                / seq_len
            )
        return (
            sum(
                st.step_len(graph.nodes)
                for st in steps
                if node_visit_counts.get(st.node_id, 0) > 1
            )
            / seq_len
        )

    raw_len = len(raw_cand.seq)
    raw_contig_prov = merge_contiguous_provenance(raw_cand.provenance, raw_cand.seq)[0][0]
    rev_frac: float = _calc_rev_frac(raw_cand.steps, raw_len)

    def _make_log(
        cand_id: str,
        parent_id: str | None,
        prov: StepProvenance,
        length: int,
        revisited_fraction: float | None,
        masked_ivs: Sequence[tuple[int, int]] | None,
        win_ratios: list[float | None] | None,
        final_reason: str,
        rep_event_id: str | None = None,
    ) -> dict[str, Any]:
        return {
            "region_id": region_id,
            "hap": raw_cand.hap_id,
            "candidate_id": cand_id,
            "parent_id": parent_id,
            "src_path": prov.src_path,
            "src_start": prov.src_start,
            "src_end": prov.src_end,
            "src_strand": prov.src_strand,
            "length": length,
            "revisited_fraction": revisited_fraction,
            "masked_intervals": (
                [[int(s), int(e)] for s, e in masked_ivs]
                if masked_ivs is not None
                else None
            ),
            "window_singleton_ratios": win_ratios,
            "final_reason": final_reason,
            "representative_event_id": rep_event_id,
        }

    # Step 1 (Module A.2): Full-reference 50 bp block homology subtraction
    step1_items: list[
        tuple[
            str,
            str | None,
            tuple[Step, ...],
            tuple[StepProvenance, ...],
            str,
            bool,
            bool,
        ]
    ] = []

    if (
        not raw_cand.repeat_screened
        and config.dedup_mode in ("ref", "pan")
        and raw_len >= config.min_sv_len
        and graph.ref_seq
    ):
        if ref_dedup_aligner is None:
            ref_seq_up = graph.ref_seq.upper()
            ref_dedup_aligner = mappy.Aligner(
                seq=ref_seq_up, preset="asm20", best_n=50
            )
            if ref_dedup_short_aligner is None:
                ref_dedup_short_aligner = mappy.Aligner(
                    seq=ref_seq_up,
                    k=13,
                    w=5,
                    min_cnt=2,
                    min_chain_score=20,
                    best_n=50,
                )

        prot_ins_ivs: list[tuple[int, int]] = []
        ref_masked_ivs, ref_unmasked_ivs, b_ref_bp = subtract_reference_intervals_mappy(
            query_seq=raw_cand.seq,
            ref_region_seq="",
            min_sv_len=config.min_sv_len,
            aligner=ref_dedup_aligner,
            buf=ref_dedup_buf,
            min_identity=config.dedup_id,
            short_aligner=ref_dedup_short_aligner,
            short_buf=ref_dedup_short_buf,
            smooth_homolog_blocks=True,
            protected_ins_out=prot_ins_ivs,
        )

        if ref_masked_ivs:
            if dedup_stats_out is not None:
                dedup_stats_out.had_subtracted_homolog = True
                dedup_stats_out.ref_masked_bp += b_ref_bp

            if not any(
                _is_kept_split_residual(u_s, u_e, config.min_sv_len, prot_ins_ivs)
                for u_s, u_e in ref_unmasked_ivs
            ):
                if dedup_stats_out is not None:
                    dedup_stats_out.short_residual_bp += sum(
                        u_e - u_s for u_s, u_e in ref_unmasked_ivs
                    )
                logs_out.append(
                    _make_log(
                        cand_id=raw_cand.candidate_id,
                        parent_id=None,
                        prov=raw_contig_prov,
                        length=raw_len,
                        revisited_fraction=rev_frac,
                        masked_ivs=ref_masked_ivs,
                        win_ratios=None,
                        final_reason="REFERENCE_LIKE",
                    )
                )
                return kept_out, unres_out, logs_out, had_masked, next_source_order

            logs_out.append(
                _make_log(
                    cand_id=raw_cand.candidate_id,
                    parent_id=None,
                    prov=raw_contig_prov,
                    length=raw_len,
                    revisited_fraction=rev_frac,
                    masked_ivs=ref_masked_ivs,
                    win_ratios=None,
                    final_reason="SPLIT_BY_REFERENCE_SUBTRACTION",
                )
            )
            ref_kept_slices, _ = slice_candidate_by_intervals(
                steps=raw_cand.steps,
                provenance=raw_cand.provenance,
                nodes=graph.nodes,
                keep_intervals=ref_unmasked_ivs,
                mask_intervals=(),
            )
            for r_idx, (r_start, r_end, r_steps, r_prov, r_seq) in enumerate(
                ref_kept_slices, start=1
            ):
                r_len = len(r_seq)
                r_id = f"{raw_cand.candidate_id}_r{r_idx}"
                if not _is_kept_split_residual(
                    r_start, r_end, config.min_sv_len, prot_ins_ivs
                ):
                    if dedup_stats_out is not None:
                        dedup_stats_out.short_residual_bp += r_len
                    r_contig = merge_contiguous_provenance(r_prov, r_seq)[0][0]
                    r_rev_frac = _calc_rev_frac(r_steps, r_len)
                    logs_out.append(
                        _make_log(
                            cand_id=r_id,
                            parent_id=raw_cand.candidate_id,
                            prov=r_contig,
                            length=r_len,
                            revisited_fraction=r_rev_frac,
                            masked_ivs=[],
                            win_ratios=None,
                            final_reason="SHORT_RESIDUAL",
                        )
                    )
                    continue
                step1_items.append(
                    (
                        r_id,
                        raw_cand.candidate_id,
                        r_steps,
                        r_prov,
                        r_seq,
                        True,
                        (r_start == 0 and raw_cand.left_anchor_contiguous),
                    )
                )
        else:
            step1_items.append(
                (
                    raw_cand.candidate_id,
                    None,
                    raw_cand.steps,
                    raw_cand.provenance,
                    raw_cand.seq,
                    raw_cand.partial_content,
                    raw_cand.left_anchor_contiguous,
                )
            )
    else:
        step1_items.append(
            (
                raw_cand.candidate_id,
                None,
                raw_cand.steps,
                raw_cand.provenance,
                raw_cand.seq,
                raw_cand.partial_content,
                raw_cand.left_anchor_contiguous,
            )
        )

    # Step 2 (15-mer repeat guard) & Step 3 (tandem cycle folding)
    for (
        r_id,
        r_parent,
        r_steps,
        r_prov,
        r_seq,
        r_partial,
        r_left_contig,
    ) in step1_items:
        r_len = len(r_seq)
        r_contig_prov = (
            raw_contig_prov
            if r_parent is None
            else merge_contiguous_provenance(r_prov, r_seq)[0][0]
        )
        r_rev_frac = rev_frac if r_parent is None else _calc_rev_frac(r_steps, r_len)

        if (
            not raw_cand.repeat_screened
            and config.repeat_guard == "on"
            and r_len >= REPEAT_MIN_SEQ_LEN
        ):
            masked_intervals, window_diags = repeat_mask_intervals(r_seq)
            win_ratios: list[float | None] | None = (
                [d["singleton_ratio"] for d in window_diags] if window_diags else None
            )
            unmasked_intervals = complement_intervals(r_len, masked_intervals)
            kept_slices, masked_slices = slice_candidate_by_intervals(
                steps=r_steps,
                provenance=r_prov,
                nodes=graph.nodes,
                keep_intervals=unmasked_intervals,
                mask_intervals=masked_intervals,
            )

            if masked_slices:
                had_masked = True
                for _, _, m_prov, m_seq in masked_slices:
                    m_len = len(m_seq)
                    if m_len >= config.min_sv_len:
                        m_contig = merge_contiguous_provenance(m_prov, m_seq)[0][0]
                        rec_id = f"{graph.ref_chrom}_UNRES_{unres_counter_ref[0]}"
                        unres_counter_ref[0] += 1
                        if config.dump_repeat_sequences:
                            key = (
                                m_contig.src_path,
                                m_contig.src_start,
                                m_contig.src_end,
                                m_contig.src_strand,
                            )
                            exp_id = seen_exported_intervals.setdefault(key, rec_id)
                        else:
                            exp_id = "."
                        unres_out.append(
                            UnresolvedRecord(
                                record_id=rec_id,
                                region_id=region_id,
                                event_id=".",
                                src_path=m_contig.src_path,
                                src_start=m_contig.src_start,
                                src_end=m_contig.src_end,
                                src_strand=m_contig.src_strand,
                                length=m_contig.length,
                                reason="REPEAT_LIKE",
                                seq=m_seq if config.dump_repeat_sequences else "",
                                export_to_fasta=config.dump_repeat_sequences,
                                exported_fasta_id=exp_id,
                            )
                        )

            if not kept_slices:
                logs_out.append(
                    _make_log(
                        cand_id=r_id,
                        parent_id=r_parent,
                        prov=r_contig_prov,
                        length=r_len,
                        revisited_fraction=r_rev_frac,
                        masked_ivs=masked_intervals,
                        win_ratios=win_ratios,
                        final_reason="REPEAT_LIKE",
                    )
                )
                continue

            if masked_intervals:
                logs_out.append(
                    _make_log(
                        cand_id=r_id,
                        parent_id=r_parent,
                        prov=r_contig_prov,
                        length=r_len,
                        revisited_fraction=r_rev_frac,
                        masked_ivs=masked_intervals,
                        win_ratios=win_ratios,
                        final_reason="SPLIT_BY_REPEAT_MASK",
                    )
                )

            for c_idx, (u_start, _, k_steps, k_prov, k_seq) in enumerate(
                kept_slices, start=1
            ):
                k_len = len(k_seq)
                c_id = r_id if not masked_intervals else f"{r_id}_c{c_idx}"
                c_parent = r_parent if not masked_intervals else r_id
                k_contig = merge_contiguous_provenance(k_prov, k_seq)[0][0]
                k_rev_frac = _calc_rev_frac(k_steps, k_len)

                if k_len < config.min_sv_len:
                    logs_out.append(
                        _make_log(
                            cand_id=c_id,
                            parent_id=c_parent,
                            prov=k_contig,
                            length=k_len,
                            revisited_fraction=k_rev_frac,
                            masked_ivs=[],
                            win_ratios=None,
                            final_reason="SHORT_RESIDUAL",
                        )
                    )
                    continue

                fold_res = fold_tandem_cycles(
                    k_steps, k_prov, graph.global_ref_nodes, config.max_copy
                )
                folded_seq = spell_steps(fold_res.folded_steps, graph.nodes)
                if len(folded_seq) < config.min_sv_len:
                    continue

                kept_out.append(
                    ExtractedCandidate(
                        candidate_id=c_id,
                        parent_id=c_parent,
                        hap_id=raw_cand.hap_id,
                        src_path=raw_cand.src_path,
                        left_anchor_rank=raw_cand.left_anchor_rank,
                        right_anchor_rank=raw_cand.right_anchor_rank,
                        source_order=next_source_order,
                        steps=fold_res.folded_steps,
                        provenance=fold_res.folded_provenance,
                        seq=folded_seq,
                        piece_boundaries=fold_res.piece_boundaries,
                        repeat_screened=True,
                        partial_content=(r_partial or bool(masked_intervals)),
                        repeat_residual=raw_cand.repeat_residual,
                        multi_hit=raw_cand.multi_hit,
                        left_anchor_contiguous=(u_start == 0 and r_left_contig),
                    )
                )
                logs_out.append(
                    _make_log(
                        cand_id=c_id,
                        parent_id=c_parent,
                        prov=k_contig,
                        length=len(folded_seq),
                        revisited_fraction=k_rev_frac,
                        masked_ivs=[] if masked_intervals else masked_intervals,
                        win_ratios=None if masked_intervals else win_ratios,
                        final_reason="ACCEPTED_CANDIDATE",
                    )
                )
                next_source_order += 1
            continue

        # Repeat-guard off or residual < 500 bp (or already screened)
        if r_len < config.min_sv_len:
            continue

        fold_res = fold_tandem_cycles(
            r_steps, r_prov, graph.global_ref_nodes, config.max_copy
        )
        folded_seq = spell_steps(fold_res.folded_steps, graph.nodes)
        if len(folded_seq) < config.min_sv_len:
            continue

        kept_out.append(
            ExtractedCandidate(
                candidate_id=r_id,
                parent_id=r_parent,
                hap_id=raw_cand.hap_id,
                src_path=raw_cand.src_path,
                left_anchor_rank=raw_cand.left_anchor_rank,
                right_anchor_rank=raw_cand.right_anchor_rank,
                source_order=next_source_order,
                steps=fold_res.folded_steps,
                provenance=fold_res.folded_provenance,
                seq=folded_seq,
                piece_boundaries=fold_res.piece_boundaries,
                repeat_screened=True,
                partial_content=r_partial,
                repeat_residual=raw_cand.repeat_residual,
                multi_hit=raw_cand.multi_hit,
                left_anchor_contiguous=r_left_contig,
            )
        )
        logs_out.append(
            _make_log(
                cand_id=r_id,
                parent_id=r_parent,
                prov=r_contig_prov,
                length=len(folded_seq),
                revisited_fraction=r_rev_frac,
                masked_ivs=None,
                win_ratios=None,
                final_reason="ACCEPTED_CANDIDATE",
            )
        )
        next_source_order += 1

    return kept_out, unres_out, logs_out, had_masked, next_source_order


# ============================================================================
# §3.6.1–§3.6.5 Parallel Branch Group Solver, Component Recursion & Clustering
# ============================================================================


@dataclass
class DedupCandidate:
    """Unique directed step+slice path within a parallel branch group (§3.6.2 Step 1)."""

    step_key: StepSliceKey
    steps: tuple[Step, ...]
    seq: str
    pieces: tuple[Piece, ...]
    support_haps: frozenset[str]
    occurrences: tuple[ExtractedCandidate, ...]
    exemplar: ExtractedCandidate
    token_str: str
    min_hap: str


@dataclass
class ComponentResult:
    """Result of solving a single-member or multi-member Union-Find component (§3.6.2 Step 3)."""

    is_synthetic: bool
    seq: str
    length_bp_no_n: int
    pieces: tuple[Piece, ...]
    support_haps: set[str]
    token_str: str
    min_hap: str
    exemplar: ExtractedCandidate
    member_occurrences: list[ExtractedCandidate]
    nested_choices_by_cand_id: dict[str, tuple[tuple[Any, tuple[int, ...]], ...]]
    reconstructed_len_by_cand_id: dict[str, int]
    piece_cand_ids: tuple[frozenset[str], ...]
    partial_content: bool = False
    repeat_residual: bool = False
    multi_hit: bool = False
    cand_to_flags: dict[str, tuple[bool, bool, bool]] = field(default_factory=dict)


@dataclass
class ClusterRepresentative:
    """A final cluster representative `R_k` (`k >= 1`) in `G(a, b)` (§3.6.2 Step 4, §3.6.4)."""

    rep_idx: int
    is_synthetic: bool
    seq: str
    length_bp_no_n: int
    pieces: tuple[Piece, ...]
    support_haps: set[str]
    token_str: str
    min_hap: str
    exemplar: ExtractedCandidate
    member_occurrences: list[ExtractedCandidate]
    nested_choices_by_cand_id: dict[str, tuple[tuple[Any, tuple[int, ...]], ...]]
    reconstructed_len_by_cand_id: dict[str, int]
    piece_cand_ids: tuple[frozenset[str], ...]
    partial_content: bool = False
    repeat_residual: bool = False
    multi_hit: bool = False
    cand_to_flags: dict[str, tuple[bool, bool, bool]] = field(default_factory=dict)
    aligner: Any | None = None
    support_hap_count: int = 0
    short_aligner: Any | None = None


@dataclass
class ParallelGroupSolution:
    """Complete solution of a parallel branch group `G(a, b)`."""

    left_anchor_rank: int | Literal["START"]
    right_anchor_rank: int | Literal["END"]
    has_nonempty_backbone: bool
    backbone_seq: str
    non_backbone_reps: tuple[ClusterRepresentative, ...]
    cand_to_rep_idx: dict[str, int]
    cand_to_nested_sig: dict[str, tuple[tuple[Any, tuple[int, ...]], ...]]
    cand_to_reconstructed_len: dict[str, int]
    cand_to_flags: dict[str, tuple[bool, bool, bool]] = field(default_factory=dict)
    rep0_cand_spans: dict[str, tuple[int, int, int, int]] = field(
        default_factory=dict
    )


def steps_to_pieces(
    steps: Sequence[Step],
    provenance: Sequence[StepProvenance],
    piece_boundaries: Sequence[int],
    nodes: Mapping[str, str],
    members: Sequence[str],
    first_join_before: Literal["source_contiguous", "spacer", "synthetic"] = (
        "source_contiguous"
    ),
) -> tuple[Piece, ...]:
    """
    Convert a sequence of `steps` and `provenance` into `Piece`s, splitting at cycle-folding
    `piece_boundaries` (with `join_before = "synthetic"`) and at any source discontinuities.
    """
    if not steps:
        return ()

    cut_set = set(piece_boundaries)
    chunks: list[tuple[list[Step], list[StepProvenance]]] = []
    cur_s: list[Step] = []
    cur_p: list[StepProvenance] = []
    for idx, (st, pv) in enumerate(zip(steps, provenance)):
        if idx in cut_set and cur_s:
            chunks.append((cur_s, cur_p))
            cur_s = []
            cur_p = []
        cur_s.append(st)
        cur_p.append(pv)
    if cur_s:
        chunks.append((cur_s, cur_p))

    members_tuple = tuple(sorted(set(members)))
    pieces: list[Piece] = []
    for chunk_s, chunk_p in chunks:
        chunk_seq = spell_steps(chunk_s, nodes)
        merged = merge_contiguous_provenance(chunk_p, chunk_seq)
        for m_prov, m_seq in merged:
            join_type: Literal["source_contiguous", "spacer", "synthetic"] = (
                first_join_before if len(pieces) == 0 else "synthetic"
            )
            pieces.append(
                Piece(
                    src_hap=m_prov.src_hap,
                    src_path=m_prov.src_path,
                    src_start=m_prov.src_start,
                    src_end=m_prov.src_end,
                    src_strand=m_prov.src_strand,
                    seq=m_seq,
                    join_before=join_type,
                    members=members_tuple,
                )
            )
    return tuple(pieces)


def _merge_adjacent_source_contiguous_pieces(
    pieces: Sequence[Piece],
    piece_cands: Sequence[frozenset[str]],
    require_same_cands: bool = False,
) -> tuple[tuple[Piece, ...], tuple[frozenset[str], ...]]:
    """Merge adjacent `Piece`s when `curr.join_before == 'source_contiguous'` and source intervals touch."""
    if not pieces:
        return (), ()
    out_p: list[Piece] = [pieces[0]]
    out_c: list[frozenset[str]] = [piece_cands[0]]

    for p, cset in zip(pieces[1:], piece_cands[1:]):
        prev = out_p[-1]
        if (
            p.join_before == "source_contiguous"
            and prev.src_hap == p.src_hap
            and prev.src_path == p.src_path
            and prev.src_strand == p.src_strand
            and prev.members == p.members
            and (not require_same_cands or out_c[-1] == cset)
        ):
            if prev.src_strand == "+" and prev.src_end == p.src_start:
                out_p[-1] = replace(
                    prev,
                    src_end=p.src_end,
                    seq=prev.seq + p.seq,
                )
                out_c[-1] = out_c[-1] | cset
                continue
            if prev.src_strand == "-" and prev.src_start == p.src_end:
                out_p[-1] = replace(
                    prev,
                    src_start=p.src_start,
                    seq=prev.seq + p.seq,
                )
                out_c[-1] = out_c[-1] | cset
                continue
        out_p.append(p)
        out_c.append(cset)

    return tuple(out_p), tuple(out_c)


def _solve_multi_member_component(
    comp: Sequence[DedupCandidate],
    graph: GFAGraph,
    config: BuildConfig,
    parent_state_key: SubproblemStateKey | None,
    ancestor_keys: frozenset[SubproblemStateKey],
) -> list[ComponentResult]:
    """
    §3.6.2 Step 3: Select secondary backbone `B_sec` (`support` or `longest`), verify progress
    metric `(|M_child|, len(B_sec)) < parent_state_key.metric`, recursively solve child groups
    along `B_sec`, and assemble the resulting synthetic sequence and pieces.
    """
    node_haps: dict[str, set[str]] = collections.defaultdict(set)
    for d in comp:
        full_nids = {st.node_id for st in d.steps if _is_full_step(st)}
        for nid in full_nids:
            node_haps[nid].update(d.support_haps)

    def _sec_backbone_key(
        d: DedupCandidate,
    ) -> tuple[int, int, str, str, str, int, str]:
        if config.sec_backbone == "support":
            full_nids = {st.node_id for st in d.steps if _is_full_step(st)}
            full_score = sum(
                len(graph.nodes[nid]) * len(node_haps[nid]) for nid in full_nids
            )
            partial_score = sum(
                st.step_len(graph.nodes) * len(d.support_haps)
                for st in d.steps
                if not _is_full_step(st)
            )
            score = full_score + partial_score
        else:
            score = len(d.seq)
        p0 = d.exemplar.provenance[0]
        return (
            -score,
            -len(d.seq),
            d.token_str,
            d.min_hap,
            p0.src_path,
            p0.src_start,
            p0.src_strand,
        )

    b_sec = min(comp, key=_sec_backbone_key)
    m_child = [d for d in comp if d is not b_sec]

    b_sec_prov_key = make_provenance_key(b_sec.exemplar.provenance)
    m_child_keys = tuple(
        sorted({make_provenance_key(d.exemplar.provenance) for d in m_child})
    )
    child_state_key = SubproblemStateKey(
        b_id=b_sec_prov_key,
        lo=0,
        hi=len(b_sec.steps),
        has_logical_start=True,
        has_logical_end=True,
        m_key=m_child_keys,
    )

    if parent_state_key is not None and not can_transition(
        parent_state_key, child_state_key, ancestor_keys
    ):
        fallback: list[ComponentResult] = []
        for d in comp:
            all_occ_ids = frozenset(occ.candidate_id for occ in d.occurrences)
            fallback.append(
                ComponentResult(
                    is_synthetic=False,
                    seq=d.seq,
                    length_bp_no_n=len(d.seq),
                    pieces=d.pieces,
                    support_haps=set(d.support_haps),
                    token_str=d.token_str,
                    min_hap=d.min_hap,
                    exemplar=d.exemplar,
                    member_occurrences=list(d.occurrences),
                    nested_choices_by_cand_id={
                        occ.candidate_id: () for occ in d.occurrences
                    },
                    reconstructed_len_by_cand_id={
                        occ.candidate_id: len(d.seq) for occ in d.occurrences
                    },
                    piece_cand_ids=tuple(all_occ_ids for _ in d.pieces),
                    partial_content=any(occ.partial_content for occ in d.occurrences),
                    repeat_residual=any(occ.repeat_residual for occ in d.occurrences),
                    multi_hit=any(occ.multi_hit for occ in d.occurrences),
                    cand_to_flags={
                        occ.candidate_id: (
                            occ.partial_content,
                            occ.repeat_residual,
                            occ.multi_hit,
                        )
                        for occ in d.occurrences
                    },
                )
            )
        return fallback

    next_ancestors = (
        ancestor_keys | {parent_state_key} if parent_state_key is not None else ancestor_keys
    )

    b_steps = b_sec.steps
    b_prov = b_sec.exemplar.provenance
    n_b = len(b_steps)
    track_exact_b_sec = config.dedup_mode != "off"
    sec_b_counts = collections.Counter(
        st.node_id for st in b_steps if _is_full_step(st)
    )
    sec_b_interval_nodes = set(sec_b_counts.keys())
    sec_mc_nonref = {
        nid
        for nid, cnt in sec_b_counts.items()
        if cnt > 1 and nid not in graph.global_ref_nodes
    }
    sec_sc_nonref = {
        nid
        for nid in sec_b_interval_nodes
        if nid not in graph.global_ref_nodes and nid not in sec_mc_nonref
    }
    sec_b_sets: tuple[AbstractSet[str], set[str], set[str]] = (
        sec_b_interval_nodes,
        sec_mc_nonref,
        sec_sc_nonref,
    )

    child_group_cands: dict[
        tuple[int | Literal["START"], int | Literal["END"]], list[ExtractedCandidate]
    ] = collections.defaultdict(list)
    child_cid_to_parent_cids: dict[str, set[str]] = collections.defaultdict(set)
    member_cands_at_group: dict[
        tuple[int, tuple[int | Literal["START"], int | Literal["END"]]],
        list[ExtractedCandidate],
    ] = collections.defaultdict(list)
    member_covered_anchors: dict[int, set[int | Literal["START", "END"]]] = {}
    member_local_flags: dict[int, tuple[bool, bool]] = {}
    extra_repeat_residual = any(
        occ.repeat_residual for d in comp for occ in d.occurrences
    )
    extra_multi_hit = any(occ.multi_hit for d in comp for occ in d.occurrences)
    extra_partial_content = any(
        occ.partial_content for d in comp for occ in d.occurrences
    )

    sec_anchor_map = build_backbone_anchor_map(b_steps, lo=0, hi=n_b)
    next_child_order = 0
    for m_idx, d in enumerate(m_child):
        d_ex = d.exemplar
        anchors = project_steps_onto_backbone(
            d.steps,
            d_ex.provenance,
            b_steps,
            graph.nodes,
            lo=0,
            hi=n_b,
            precomputed_anchor_map=sec_anchor_map,
        )
        main_chain, d_mh = compute_weighted_lis(anchors)
        m_rep_res = False
        m_mh = bool(d_mh)
        if d_mh:
            extra_multi_hit = True

        cov: set[int | Literal["START", "END"]] = {"START", "END"}
        for anc in main_chain:
            cov.add(anc.rank_in_b)

        if not main_chain:
            if d.steps == b_steps:
                for r in range(n_b):
                    cov.add(r)
        else:
            first_a = main_chain[0]
            if d.steps[0 : first_a.branch_step_idx] == b_steps[0 : first_a.rank_in_b]:
                for r in range(0, first_a.rank_in_b + 1):
                    cov.add(r)
            for k in range(len(main_chain) - 1):
                al = main_chain[k]
                ar = main_chain[k + 1]
                if (
                    d.steps[al.branch_step_idx + 1 : ar.branch_step_idx]
                    == b_steps[al.rank_in_b + 1 : ar.rank_in_b]
                ):
                    for r in range(al.rank_in_b, ar.rank_in_b + 1):
                        cov.add(r)
            last_a = main_chain[-1]
            if (
                d.steps[last_a.branch_step_idx + 1 :]
                == b_steps[last_a.rank_in_b + 1 : n_b]
            ):
                for r in range(last_a.rank_in_b, n_b):
                    cov.add(r)

        d_frag = _make_temp_fragment(
            d_ex.hap_id, d_ex.src_path, d.steps, d_ex.provenance, graph.nodes
        )
        raw_devs = extract_deviations(
            fragment=d_frag,
            main_chain=main_chain,
            backbone_steps=b_steps,
            is_top_level=False,
            lo=0,
            hi=n_b,
            all_projected_anchors=anchors,
        )

        local_cov: set[int] = set()
        term_devs: list[DeviationSegment] = []
        for rdev in raw_devs:
            term_devs.extend(
                reanchor_deviation(
                    dev=rdev,
                    backbone_steps=b_steps,
                    nodes=graph.nodes,
                    lo=0,
                    hi=n_b,
                    parent_key=child_state_key,
                    ancestor_keys=next_ancestors,
                    covered_ranks_out=local_cov,
                )
            )
        cov.update(local_cov)
        member_covered_anchors[m_idx] = cov

        for tdev in term_devs:
            if tdev.multi_hit_nodes:
                extra_multi_hit = True
                m_mh = True
            raw_blocks = extract_candidate_blocks(
                dev=tdev,
                backbone_steps=b_steps,
                nodes=graph.nodes,
                global_ref_nodes=graph.global_ref_nodes,
                min_sv_len=config.min_sv_len,
                is_top_level=False,
                lo=0,
                hi=n_b,
                already_screened=True,
                cand_id_prefix=f"{d_ex.candidate_id}_sub",
                base_source_order=next_child_order,
                precomputed_b_sets=sec_b_sets,
            )
            next_child_order += len(raw_blocks)

            g_key = (tdev.left_anchor_rank, tdev.right_anchor_rank)
            for rb in raw_blocks:
                if rb.repeat_residual:
                    extra_repeat_residual = True
                    m_rep_res = True
                fold_res = fold_tandem_cycles(
                    rb.steps,
                    rb.provenance,
                    graph.global_ref_nodes,
                    config.max_copy,
                )
                f_seq = spell_steps(fold_res.folded_steps, graph.nodes)
                if len(f_seq) < config.min_sv_len:
                    continue
                for occ_idx, parent_occ in enumerate(d.occurrences):
                    ext_c = ExtractedCandidate(
                        candidate_id=f"{rb.candidate_id}_o{occ_idx}",
                        parent_id=parent_occ.candidate_id,
                        hap_id=parent_occ.hap_id,
                        src_path=parent_occ.src_path,
                        left_anchor_rank=rb.left_anchor_rank,
                        right_anchor_rank=rb.right_anchor_rank,
                        source_order=rb.source_order,
                        steps=fold_res.folded_steps,
                        provenance=fold_res.folded_provenance,
                        seq=f_seq,
                        piece_boundaries=fold_res.piece_boundaries,
                        repeat_screened=True,
                        partial_content=parent_occ.partial_content,
                        repeat_residual=rb.repeat_residual or parent_occ.repeat_residual,
                        multi_hit=rb.multi_hit or m_mh or parent_occ.multi_hit,
                        left_anchor_contiguous=(
                            (
                                rb.left_anchor_contiguous
                                and d.exemplar.left_anchor_contiguous
                            )
                            if rb.left_anchor_rank == "START"
                            else rb.left_anchor_contiguous
                        ),
                    )
                    child_group_cands[g_key].append(ext_c)
                    child_cid_to_parent_cids[ext_c.candidate_id].add(
                        parent_occ.candidate_id
                    )
                    if occ_idx == 0:
                        member_cands_at_group[(m_idx, g_key)].append(ext_c)
        member_local_flags[m_idx] = (m_rep_res, m_mh)

    def _child_group_sort_key(
        g_key: tuple[int | Literal["START"], int | Literal["END"]],
    ) -> tuple[int, int, int]:
        a_r, b_r = g_key
        a_pos = -1 if a_r == "START" else int(a_r)
        b_pos = n_b if b_r == "END" else int(b_r)
        return (b_pos, b_pos - a_pos, a_pos)

    sorted_child_keys = sorted(child_group_cands.keys(), key=_child_group_sort_key)
    active_child_solutions: list[
        tuple[
            tuple[int | Literal["START"], int | Literal["END"]],
            int,
            int,
            int,
            ParallelGroupSolution,
        ]
    ] = []

    old_rec_limit = sys.getrecursionlimit()
    needed_rec_limit = min(100_000, len(comp) * 4 + 1024)
    raised_rec_limit = needed_rec_limit > old_rec_limit
    if raised_rec_limit:
        sys.setrecursionlimit(needed_rec_limit)
    try:
        for g_key in sorted_child_keys:
            a_r, b_r = g_key
            lo_ab = 0 if a_r == "START" else int(a_r) + 1
            hi_ab = n_b if b_r == "END" else int(b_r)
            b_slice_steps = b_steps[lo_ab:hi_ab]
            sol = solve_parallel_group(
                left_anchor_rank=a_r,
                right_anchor_rank=b_r,
                backbone_slice_steps=b_slice_steps,
                candidates=child_group_cands[g_key],
                graph=graph,
                config=config,
                parent_state_key=child_state_key,
                ancestor_keys=next_ancestors,
            )
            if sol.non_backbone_reps:
                a_pos = -1 if a_r == "START" else int(a_r)
                b_pos = n_b if b_r == "END" else int(b_r)
                active_child_solutions.append((g_key, b_pos, b_pos - a_pos, a_pos, sol))
                for r in sol.non_backbone_reps:
                    if r.repeat_residual:
                        extra_repeat_residual = True
                    if r.multi_hit:
                        extra_multi_hit = True
                    if r.partial_content:
                        extra_partial_content = True
    finally:
        if raised_rec_limit:
            sys.setrecursionlimit(old_rec_limit)

    all_comp_occurrences: list[ExtractedCandidate] = []
    for d in comp:
        all_comp_occurrences.extend(d.occurrences)
    all_comp_cand_ids = frozenset(occ.candidate_id for occ in all_comp_occurrences)
    comp_support_haps = set().union(*(d.support_haps for d in comp))

    nested_choices_by_cand_id: dict[
        str, tuple[tuple[Any, tuple[int, ...]], ...]
    ] = {}
    reconstructed_len_by_cand_id: dict[str, int] = {}
    cand_flags: dict[str, tuple[bool, bool, bool]] = {}
    rep_used_by_parent_cands: dict[tuple[Any, int], set[str]] = collections.defaultdict(
        set
    )
    step_excluded_cands: list[set[str]] = (
        [set() for _ in range(n_b)] if track_exact_b_sec else []
    )
    b_step_lens: list[int] = (
        [st.step_len(graph.nodes) for st in b_steps] if track_exact_b_sec else []
    )

    for occ in b_sec.occurrences:
        choices_b: list[tuple[Any, tuple[int, ...]]] = [
            (g_key, (0,)) for g_key, _, _, _, _ in active_child_solutions
        ]
        nested_choices_by_cand_id[occ.candidate_id] = tuple(choices_b)
        reconstructed_len_by_cand_id[occ.candidate_id] = len(b_sec.seq)
        cand_flags[occ.candidate_id] = (
            occ.partial_content,
            occ.repeat_residual,
            occ.multi_hit,
        )

    for m_idx, d in enumerate(m_child):
        cov = member_covered_anchors.get(m_idx, {"START", "END"})
        d_choices: list[tuple[Any, tuple[int, ...]]] = []
        rec_len = len(b_sec.seq)
        child_non_rep0_bp = 0
        m_rep_res, m_mh = member_local_flags.get(m_idx, (False, False))
        m_part = False
        d_parent_cids = [p_occ.candidate_id for p_occ in d.occurrences]

        for g_key, _, _, _, sol in active_child_solutions:
            a_r, b_r = g_key
            lo_ab = 0 if a_r == "START" else int(a_r) + 1
            hi_ab = n_b if b_r == "END" else int(b_r)
            cands_here = member_cands_at_group.get((m_idx, g_key), [])
            if cands_here:
                rep_list: list[int] = []
                sub_nested_entries: list[tuple[Any, tuple[int, ...]]] = []
                rep_len_sum = 0
                for ch_c in sorted(cands_here, key=lambda x: x.source_order):
                    ch_part, ch_rep, ch_mh = sol.cand_to_flags.get(
                        ch_c.candidate_id,
                        (
                            ch_c.partial_content,
                            ch_c.repeat_residual,
                            ch_c.multi_hit,
                        ),
                    )
                    m_part = m_part or ch_part
                    m_rep_res = m_rep_res or ch_rep
                    m_mh = m_mh or ch_mh
                    r_idx = sol.cand_to_rep_idx.get(ch_c.candidate_id, 0)
                    rep_list.append(r_idx)
                    if r_idx > 0:
                        for p_cid in d_parent_cids:
                            rep_used_by_parent_cands[(g_key, r_idx)].add(p_cid)
                        ch_len = sol.cand_to_reconstructed_len.get(
                            ch_c.candidate_id,
                            sol.non_backbone_reps[r_idx - 1].length_bp_no_n,
                        )
                        rep_len_sum += ch_len
                        child_non_rep0_bp += ch_len
                    else:
                        rep_len_sum += len(sol.backbone_seq)
                    sub_sig = sol.cand_to_nested_sig.get(ch_c.candidate_id, ())
                    for sub_k, sub_v in sub_sig:
                        sub_nested_entries.append(((g_key, sub_k), sub_v))

                d_choices.append((g_key, tuple(rep_list)))
                d_choices.extend(sub_nested_entries)
                if rep_list != [0]:
                    rec_len += rep_len_sum - len(sol.backbone_seq)
                    if track_exact_b_sec and lo_ab < hi_ab and all(r > 0 for r in rep_list):
                        for st_i in range(lo_ab, hi_ab):
                            step_excluded_cands[st_i].update(d_parent_cids)
            elif a_r in cov and b_r in cov:
                d_choices.append((g_key, (0,)))
            else:
                d_choices.append((g_key, (-1,)))

        if track_exact_b_sec and active_child_solutions:
            d_rep_cid = d_parent_cids[0]
            retained_b_bp = sum(
                b_step_lens[st_i]
                for st_i in range(n_b)
                if d_rep_cid not in step_excluded_cands[st_i]
            )
            exact_rec_len = retained_b_bp + child_non_rep0_bp
        else:
            exact_rec_len = max(len(d.seq), rec_len)

        for p_occ in d.occurrences:
            nested_choices_by_cand_id[p_occ.candidate_id] = tuple(d_choices)
            reconstructed_len_by_cand_id[p_occ.candidate_id] = exact_rec_len
            cand_flags[p_occ.candidate_id] = (
                p_occ.partial_content or m_part,
                p_occ.repeat_residual or m_rep_res,
                p_occ.multi_hit or m_mh,
            )

    if not active_child_solutions:
        b_pieces = tuple(
            replace(p, members=tuple(sorted(comp_support_haps))) for p in b_sec.pieces
        )
        return [
            ComponentResult(
                is_synthetic=(config.dedup_mode == "off"),
                seq=b_sec.seq,
                length_bp_no_n=len(b_sec.seq),
                pieces=b_pieces,
                support_haps=comp_support_haps,
                token_str=b_sec.token_str,
                min_hap=min(comp_support_haps),
                exemplar=b_sec.exemplar,
                member_occurrences=all_comp_occurrences,
                nested_choices_by_cand_id=nested_choices_by_cand_id,
                reconstructed_len_by_cand_id=reconstructed_len_by_cand_id,
                piece_cand_ids=tuple(all_comp_cand_ids for _ in b_pieces),
                partial_content=extra_partial_content,
                repeat_residual=extra_repeat_residual,
                multi_hit=extra_multi_hit,
                cand_to_flags=cand_flags,
            )
        ]

    groups_by_slot: dict[
        int,
        list[
            tuple[
                tuple[int | Literal["START"], int | Literal["END"]],
                int,
                int,
                ParallelGroupSolution,
            ]
        ],
    ] = collections.defaultdict(list)
    for g_key, b_pos, g_span, a_pos, sol in active_child_solutions:
        groups_by_slot[b_pos].append((g_key, g_span, a_pos, sol))
    for slot_list in groups_by_slot.values():
        slot_list.sort(key=lambda item: (item[1], item[2]))

    def _provs_contiguous(
        p_prev: StepProvenance, p_next: StepProvenance
    ) -> bool:
        if (
            p_prev.src_hap != p_next.src_hap
            or p_prev.src_path != p_next.src_path
            or p_prev.src_strand != p_next.src_strand
        ):
            return False
        if p_prev.src_strand == "+":
            return p_prev.src_end == p_next.src_start
        return p_prev.src_start == p_next.src_end

    b_sec_cut_set = set(b_sec.exemplar.piece_boundaries)
    has_excluded_b_steps = track_exact_b_sec and any(step_excluded_cands)
    comp_members_sorted = tuple(sorted(comp_support_haps))
    cand_id_to_hap = {occ.candidate_id: occ.hap_id for occ in all_comp_occurrences}

    raw_out_pieces: list[Piece] = []
    raw_out_cands: list[frozenset[str]] = []
    cur_b_steps: list[Step] = []
    cur_b_prov: list[StepProvenance] = []
    cur_b_cands: frozenset[str] | None = None
    cur_b_first_join: Literal["source_contiguous", "spacer", "synthetic"] = (
        b_sec.pieces[0].join_before if b_sec.pieces else "synthetic"
    )

    def _flush_b_run() -> None:
        nonlocal cur_b_steps, cur_b_prov, cur_b_cands, cur_b_first_join
        if not cur_b_steps:
            return
        run_cands = cur_b_cands if cur_b_cands is not None else all_comp_cand_ids
        run_members = (
            comp_members_sorted
            if run_cands == all_comp_cand_ids
            else tuple(sorted({cand_id_to_hap[c] for c in run_cands}))
        )
        run_seq = spell_steps(cur_b_steps, graph.nodes)
        merged = merge_contiguous_provenance(cur_b_prov, run_seq)
        for idx_m, (m_prov, m_seq) in enumerate(merged):
            j_type: Literal["source_contiguous", "spacer", "synthetic"] = (
                cur_b_first_join if idx_m == 0 else "synthetic"
            )
            raw_out_pieces.append(
                Piece(
                    src_hap=m_prov.src_hap,
                    src_path=m_prov.src_path,
                    src_start=m_prov.src_start,
                    src_end=m_prov.src_end,
                    src_strand=m_prov.src_strand,
                    seq=m_seq,
                    join_before=j_type,
                    members=run_members,
                )
            )
            raw_out_cands.append(run_cands)
        cur_b_steps = []
        cur_b_prov = []
        cur_b_cands = None
        cur_b_first_join = "source_contiguous"

    for idx in range(n_b + 1):
        if idx in b_sec_cut_set and cur_b_steps:
            _flush_b_run()
            cur_b_first_join = "synthetic"

        slot_groups = groups_by_slot.get(idx, [])
        if slot_groups:
            _flush_b_run()
            for m_g, (g_key, _, _, sol) in enumerate(slot_groups):
                for j_r, rep in enumerate(sol.non_backbone_reps):
                    if m_g > 0 or j_r > 0 or sol.has_nonempty_backbone:
                        first_join: Literal[
                            "source_contiguous", "spacer", "synthetic"
                        ] = "spacer"
                    else:
                        first_join = (
                            "synthetic"
                            if len(raw_out_pieces) > 0
                            else (
                                rep.pieces[0].join_before
                                if rep.pieces
                                else "synthetic"
                            )
                        )
                    used_by = frozenset(
                        rep_used_by_parent_cands.get(
                            (g_key, rep.rep_idx), set(all_comp_cand_ids)
                        )
                    )
                    for p_i, rp in enumerate(rep.pieces):
                        translated_cands: set[str] = set()
                        if p_i < len(rep.piece_cand_ids):
                            for cc in rep.piece_cand_ids[p_i]:
                                p_set = child_cid_to_parent_cids.get(cc)
                                if p_set:
                                    translated_cands.update(p_set)
                        p_cands = (
                            frozenset(translated_cands) & used_by
                            if translated_cands
                            else used_by
                        )
                        if not p_cands:
                            p_cands = used_by
                        if p_i == 0:
                            raw_out_pieces.append(replace(rp, join_before=first_join))
                        else:
                            raw_out_pieces.append(rp)
                        raw_out_cands.append(p_cands or all_comp_cand_ids)
            if idx < n_b:
                cur_b_first_join = "synthetic"

        if idx < n_b:
            step_cands = (
                all_comp_cand_ids - step_excluded_cands[idx]
                if has_excluded_b_steps and step_excluded_cands[idx]
                else all_comp_cand_ids
            )
            if cur_b_steps and step_cands != cur_b_cands:
                prev_prov = cur_b_prov[-1]
                _flush_b_run()
                cur_b_first_join = (
                    "source_contiguous"
                    if _provs_contiguous(prev_prov, b_prov[idx])
                    else "synthetic"
                )
            if not cur_b_steps:
                cur_b_cands = step_cands
            cur_b_steps.append(b_steps[idx])
            cur_b_prov.append(b_prov[idx])

    _flush_b_run()

    merged_pieces, merged_cands = _merge_adjacent_source_contiguous_pieces(
        raw_out_pieces,
        raw_out_cands,
        require_same_cands=has_excluded_b_steps,
    )
    seq_parts: list[str] = []
    for p_i, p in enumerate(merged_pieces):
        if p_i > 0 and p.join_before == "spacer":
            seq_parts.append("N" * config.spacer_n)
        seq_parts.append(p.seq)
    full_seq = "".join(seq_parts)
    len_no_n = sum(len(p.seq) for p in merged_pieces)

    return [
        ComponentResult(
            is_synthetic=True,
            seq=full_seq,
            length_bp_no_n=len_no_n,
            pieces=merged_pieces,
            support_haps=comp_support_haps,
            token_str=b_sec.token_str,
            min_hap=min(comp_support_haps),
            exemplar=b_sec.exemplar,
            member_occurrences=all_comp_occurrences,
            nested_choices_by_cand_id=nested_choices_by_cand_id,
            reconstructed_len_by_cand_id=reconstructed_len_by_cand_id,
            piece_cand_ids=merged_cands,
            partial_content=extra_partial_content,
            repeat_residual=extra_repeat_residual,
            multi_hit=extra_multi_hit,
            cand_to_flags=cand_flags,
        )
    ]


def solve_parallel_group(
    left_anchor_rank: int | Literal["START"],
    right_anchor_rank: int | Literal["END"],
    backbone_slice_steps: Sequence[Step],
    candidates: Sequence[ExtractedCandidate],
    graph: GFAGraph,
    config: BuildConfig,
    parent_state_key: SubproblemStateKey | None = None,
    ancestor_keys: frozenset[SubproblemStateKey] = frozenset(),
) -> ParallelGroupSolution:
    """
    §3.6.1–§3.6.4 (`F16`, `F17`, `F18`, `T1`–`T5`, `T12`, `T18`, `T20`):
    Solve a parallel branch group `G(a, b)`:
    1. Exact deduplication of identical directed step+slice paths.
    2. Union-Find component partitioning on shared full non-reference node IDs.
    3. Multi-member component recursion via secondary backbone (`support` or `longest`).
    4. 4-criterion similarity clustering on real sequences (`is_synthetic == False`) and
       exact deduplication on synthetic sequences (`is_synthetic == True`).
    5. Representative ordering by support count DESC, length DESC, token string ASC.
    """
    rep0_seq = spell_steps(backbone_slice_steps, graph.nodes)
    has_rep0 = len(rep0_seq) > 0

    if not candidates:
        return ParallelGroupSolution(
            left_anchor_rank=left_anchor_rank,
            right_anchor_rank=right_anchor_rank,
            has_nonempty_backbone=has_rep0,
            backbone_seq=rep0_seq,
            non_backbone_reps=(),
            cand_to_rep_idx={},
            cand_to_nested_sig={},
            cand_to_reconstructed_len={},
            cand_to_flags={},
        )

    def _build_components_from_candidates(
        cands_subset: Sequence[ExtractedCandidate],
    ) -> list[ComponentResult]:
        # Step 1: Exact deduplication by directed step+slice key
        by_step_key: dict[StepSliceKey, list[ExtractedCandidate]] = (
            collections.defaultdict(list)
        )
        for c in cands_subset:
            by_step_key[make_step_slice_key(c.steps)].append(c)

        dedup_list: list[DedupCandidate] = []
        for skey, occs in by_step_key.items():
            occs_sorted = sorted(
                occs,
                key=lambda c: (
                    c.hap_id,
                    c.provenance[0].src_path,
                    c.provenance[0].src_start,
                    c.provenance[0].src_strand,
                    c.source_order,
                    c.candidate_id,
                ),
            )
            exemplar = occs_sorted[0]
            sup_haps = frozenset(c.hap_id for c in occs_sorted)
            min_hap = min(sup_haps)
            t_str = make_token_str(exemplar.steps)
            pieces = steps_to_pieces(
                steps=exemplar.steps,
                provenance=exemplar.provenance,
                piece_boundaries=exemplar.piece_boundaries,
                nodes=graph.nodes,
                members=tuple(sorted(sup_haps)),
                first_join_before=(
                    "source_contiguous"
                    if exemplar.left_anchor_contiguous
                    else "synthetic"
                ),
            )
            dedup_list.append(
                DedupCandidate(
                    step_key=skey,
                    steps=exemplar.steps,
                    seq=exemplar.seq,
                    pieces=pieces,
                    support_haps=sup_haps,
                    occurrences=tuple(occs_sorted),
                    exemplar=exemplar,
                    token_str=t_str,
                    min_hap=min_hap,
                )
            )

        dedup_list.sort(
            key=lambda d: (
                d.token_str,
                d.min_hap,
                d.exemplar.provenance[0].src_path,
                d.exemplar.provenance[0].src_start,
                d.exemplar.provenance[0].src_strand,
            )
        )

        # Step 2: Union-Find component partitioning on shared full non-reference node IDs
        n_dedup = len(dedup_list)
        uf_parent = list(range(n_dedup))

        def _find(x: int) -> int:
            while uf_parent[x] != x:
                uf_parent[x] = uf_parent[uf_parent[x]]
                x = uf_parent[x]
            return x

        def _union(a: int, b: int) -> None:
            ra, rb = _find(a), _find(b)
            if ra != rb:
                if ra < rb:
                    uf_parent[rb] = ra
                else:
                    uf_parent[ra] = rb

        first_by_nid: dict[str, int] = {}
        for idx_d, d in enumerate(dedup_list):
            for st in d.steps:
                if _is_full_step(st) and st.node_id not in graph.global_ref_nodes:
                    if st.node_id in first_by_nid:
                        _union(idx_d, first_by_nid[st.node_id])
                    else:
                        first_by_nid[st.node_id] = idx_d

        comp_map: dict[int, list[DedupCandidate]] = collections.defaultdict(list)
        for idx_d, d in enumerate(dedup_list):
            comp_map[_find(idx_d)].append(d)

        # Step 3: Solve each component (single-member -> real; multi-member -> recursive synthetic)
        built_results: list[ComponentResult] = []
        for root_idx in sorted(comp_map.keys()):
            comp = comp_map[root_idx]
            if len(comp) == 1:
                d = comp[0]
                occ_ids = frozenset(occ.candidate_id for occ in d.occurrences)
                built_results.append(
                    ComponentResult(
                        is_synthetic=False,
                        seq=d.seq,
                        length_bp_no_n=len(d.seq),
                        pieces=d.pieces,
                        support_haps=set(d.support_haps),
                        token_str=d.token_str,
                        min_hap=d.min_hap,
                        exemplar=d.exemplar,
                        member_occurrences=list(d.occurrences),
                        nested_choices_by_cand_id={
                            occ.candidate_id: () for occ in d.occurrences
                        },
                        reconstructed_len_by_cand_id={
                            occ.candidate_id: len(d.seq) for occ in d.occurrences
                        },
                        piece_cand_ids=tuple(occ_ids for _ in d.pieces),
                        partial_content=any(
                            occ.partial_content for occ in d.occurrences
                        ),
                        repeat_residual=any(
                            occ.repeat_residual for occ in d.occurrences
                        ),
                        multi_hit=any(occ.multi_hit for occ in d.occurrences),
                        cand_to_flags={
                            occ.candidate_id: (
                                occ.partial_content,
                                occ.repeat_residual,
                                occ.multi_hit,
                            )
                            for occ in d.occurrences
                        },
                    )
                )
            else:
                built_results.extend(
                    _solve_multi_member_component(
                        comp=comp,
                        graph=graph,
                        config=config,
                        parent_state_key=parent_state_key,
                        ancestor_keys=ancestor_keys,
                    )
                )
        return built_results

    def _real_comp_sort_key(c: ComponentResult) -> tuple[Any, ...]:
        return (
            -c.length_bp_no_n,
            c.token_str,
            c.min_hap,
            c.exemplar.provenance[0].src_path,
            c.exemplar.provenance[0].src_start,
            c.exemplar.provenance[0].src_strand,
        )

    def _synth_comp_sort_key(c: ComponentResult) -> tuple[Any, ...]:
        return (
            -len(c.support_haps),
            -c.length_bp_no_n,
            c.token_str,
            c.min_hap,
            c.exemplar.provenance[0].src_path,
            c.exemplar.provenance[0].src_start,
            c.exemplar.provenance[0].src_strand,
        )

    comp_results = _build_components_from_candidates(candidates)

    # Step 4: 4-criterion similarity clustering for real sequences & exact dedup for synthetic
    real_comps = [c for c in comp_results if not c.is_synthetic]
    synth_comps = [c for c in comp_results if c.is_synthetic]
    real_comps.sort(key=_real_comp_sort_key)
    synth_comps.sort(key=_synth_comp_sort_key)

    rep0_aligner: Any | None = None
    rep0_short_aligner: Any | None = None
    rep0_occurrences: list[ExtractedCandidate] = []
    rep0_cand_flags: dict[str, tuple[bool, bool, bool]] = {}
    rep0_cand_spans: dict[str, tuple[int, int, int, int]] = {}
    rep0_occ_span_cache: dict[str, tuple[bool, int, int, int]] = {}

    def _get_rep0_short_aligner() -> Any:
        nonlocal rep0_short_aligner
        if rep0_short_aligner is None:
            rep0_short_aligner = _make_short_mappy_aligner(rep0_seq)
        return rep0_short_aligner

    def _get_occ_rep0_span(occ_seq: str) -> tuple[bool, int, int, int]:
        nonlocal rep0_aligner
        cached = rep0_occ_span_cache.get(occ_seq)
        if cached is None:
            if (
                len(occ_seq) > EDLIB_MAX_LEN or len(rep0_seq) > EDLIB_MAX_LEN
            ) and rep0_aligner is None:
                rep0_aligner = mappy.Aligner(seq=rep0_seq, preset="asm20")
            cached = _check_similarity_merge_with_span(
                seq_s=occ_seq,
                seq_r=rep0_seq,
                min_sv_len=config.min_sv_len,
                cluster_id=config.cluster_id,
                cluster_win_id=config.cluster_win_id,
                aligner=rep0_aligner,
                cluster_cov=config.cluster_cov,
                short_aligner=_get_rep0_short_aligner,
            )
            rep0_occ_span_cache[occ_seq] = cached
        return cached

    # Step 4a: Match against rep0 (splitting non-merging occurrences under dedup_mode != "off")
    remaining_real_comps: list[ComponentResult] = []
    remaining_synth_comps: list[ComponentResult] = []
    had_rep0_split = False

    if has_rep0:
        len_rep0 = len(rep0_seq)
        for rc in real_comps:
            if (
                len(rc.seq) > EDLIB_MAX_LEN or len_rep0 > EDLIB_MAX_LEN
            ) and rep0_aligner is None:
                rep0_aligner = mappy.Aligner(seq=rep0_seq, preset="asm20")
            merged_rep0, rep0_ts, rep0_te, rep0_del_bp = (
                _check_similarity_merge_with_span(
                    seq_s=rc.seq,
                    seq_r=rep0_seq,
                    min_sv_len=config.min_sv_len,
                    cluster_id=config.cluster_id,
                    cluster_win_id=config.cluster_win_id,
                    aligner=rep0_aligner,
                    cluster_cov=config.cluster_cov,
                    short_aligner=_get_rep0_short_aligner,
                )
            )
            if not merged_rep0:
                remaining_real_comps.append(rc)
                continue

            span_info = (len(rc.seq), rep0_ts, rep0_te, rep0_del_bp)
            rc_failing_occs: list[ExtractedCandidate] = []
            for occ in rc.member_occurrences:
                if occ.seq == rc.seq:
                    rep0_cand_spans[occ.candidate_id] = span_info
                    rep0_occurrences.append(occ)
                    if occ.candidate_id in rc.cand_to_flags:
                        rep0_cand_flags[occ.candidate_id] = rc.cand_to_flags[
                            occ.candidate_id
                        ]
                else:
                    merged_occ, o_ts, o_te, o_del = _get_occ_rep0_span(occ.seq)
                    if merged_occ:
                        rep0_cand_spans[occ.candidate_id] = (
                            len(occ.seq),
                            o_ts,
                            o_te,
                            o_del,
                        )
                        rep0_occurrences.append(occ)
                        if occ.candidate_id in rc.cand_to_flags:
                            rep0_cand_flags[occ.candidate_id] = rc.cand_to_flags[
                                occ.candidate_id
                            ]
                    elif config.dedup_mode == "off" or len(occ.seq) <= len(rc.seq):
                        rep0_occurrences.append(occ)
                        if occ.candidate_id in rc.cand_to_flags:
                            rep0_cand_flags[occ.candidate_id] = rc.cand_to_flags[
                                occ.candidate_id
                            ]
                    else:
                        rc_failing_occs.append(occ)
            if rc_failing_occs:
                had_rep0_split = True
                for sub_c in _build_components_from_candidates(rc_failing_occs):
                    if sub_c.is_synthetic:
                        remaining_synth_comps.append(sub_c)
                    else:
                        remaining_real_comps.append(sub_c)

        for sc in synth_comps:
            if sc.seq != rep0_seq:
                remaining_synth_comps.append(sc)
                continue
            for occ in sc.member_occurrences:
                if occ.seq == rep0_seq:
                    rep0_cand_spans[occ.candidate_id] = (len_rep0, 0, len_rep0, 0)
                else:
                    merged_occ, o_ts, o_te, o_del = _get_occ_rep0_span(occ.seq)
                    if merged_occ:
                        rep0_cand_spans[occ.candidate_id] = (
                            len(occ.seq),
                            o_ts,
                            o_te,
                            o_del,
                        )
            rep0_occurrences.extend(sc.member_occurrences)
            rep0_cand_flags.update(sc.cand_to_flags)

        if had_rep0_split:
            remaining_real_comps.sort(key=_real_comp_sort_key)
            remaining_synth_comps.sort(key=_synth_comp_sort_key)
    else:
        remaining_real_comps = real_comps
        remaining_synth_comps = synth_comps

    # Step 4b: 4-criterion similarity clustering among surviving real sequences
    def _make_rep_short_getter(rep_obj: ClusterRepresentative) -> Any:
        def _get() -> Any:
            if rep_obj.short_aligner is None:
                rep_obj.short_aligner = _make_short_mappy_aligner(rep_obj.seq)
            return rep_obj.short_aligner

        return _get

    real_reps: list[ClusterRepresentative] = []
    for rc in remaining_real_comps:
        merged_into: ClusterRepresentative | None = None
        for rep in real_reps:
            if (
                config.dedup_mode == "pan"
                and abs(len(rep.seq) - len(rc.seq)) >= config.min_sv_len
            ):
                continue
            if (
                len(rc.seq) > EDLIB_MAX_LEN or len(rep.seq) > EDLIB_MAX_LEN
            ) and rep.aligner is None:
                rep.aligner = mappy.Aligner(seq=rep.seq, preset="asm20")
            if config.dedup_mode == "pan":
                merged_ok, m_ts, m_te, m_del = _check_similarity_merge_with_span(
                    seq_s=rc.seq,
                    seq_r=rep.seq,
                    min_sv_len=config.min_sv_len,
                    cluster_id=config.cluster_id,
                    cluster_win_id=config.cluster_win_id,
                    aligner=rep.aligner,
                    cluster_cov=config.cluster_cov,
                    short_aligner=_make_rep_short_getter(rep),
                )
                if (
                    merged_ok
                    and (m_ts + (len(rep.seq) - m_te) + m_del) < config.min_sv_len
                ):
                    merged_into = rep
                    break
            elif check_similarity_merge(
                seq_s=rc.seq,
                seq_r=rep.seq,
                min_sv_len=config.min_sv_len,
                cluster_id=config.cluster_id,
                cluster_win_id=config.cluster_win_id,
                aligner=rep.aligner,
                cluster_cov=config.cluster_cov,
                short_aligner=_make_rep_short_getter(rep),
            ):
                merged_into = rep
                break

        if merged_into is not None:
            merged_into.support_haps.update(rc.support_haps)
            merged_into.member_occurrences.extend(rc.member_occurrences)
            merged_into.nested_choices_by_cand_id.update(rc.nested_choices_by_cand_id)
            merged_into.reconstructed_len_by_cand_id.update(
                {
                    occ.candidate_id: merged_into.length_bp_no_n
                    for occ in rc.member_occurrences
                }
            )
            new_occ_ids = frozenset(occ.candidate_id for occ in rc.member_occurrences)
            merged_into.piece_cand_ids = tuple(
                cset | new_occ_ids for cset in merged_into.piece_cand_ids
            )
            merged_into.partial_content = (
                merged_into.partial_content or rc.partial_content
            )
            merged_into.repeat_residual = (
                merged_into.repeat_residual or rc.repeat_residual
            )
            merged_into.multi_hit = merged_into.multi_hit or rc.multi_hit
            merged_into.cand_to_flags.update(rc.cand_to_flags)
            merged_into.min_hap = min(merged_into.support_haps)
        else:
            real_reps.append(
                ClusterRepresentative(
                    rep_idx=0,
                    is_synthetic=False,
                    seq=rc.seq,
                    length_bp_no_n=rc.length_bp_no_n,
                    pieces=rc.pieces,
                    support_haps=set(rc.support_haps),
                    token_str=rc.token_str,
                    min_hap=rc.min_hap,
                    exemplar=rc.exemplar,
                    member_occurrences=list(rc.member_occurrences),
                    nested_choices_by_cand_id=dict(rc.nested_choices_by_cand_id),
                    reconstructed_len_by_cand_id=dict(rc.reconstructed_len_by_cand_id),
                    piece_cand_ids=rc.piece_cand_ids,
                    partial_content=rc.partial_content,
                    repeat_residual=rc.repeat_residual,
                    multi_hit=rc.multi_hit,
                    cand_to_flags=dict(rc.cand_to_flags),
                )
            )

    # Synthetic sequences: exact sequence deduplication only (§3.6.2 Step 4)
    synth_reps: list[ClusterRepresentative] = []
    for sc in remaining_synth_comps:
        exact_target: ClusterRepresentative | None = None
        for rep in real_reps + synth_reps:
            if rep.seq == sc.seq:
                exact_target = rep
                break
        if exact_target is not None:
            exact_target.support_haps.update(sc.support_haps)
            exact_target.member_occurrences.extend(sc.member_occurrences)
            exact_target.nested_choices_by_cand_id.update(sc.nested_choices_by_cand_id)
            exact_target.reconstructed_len_by_cand_id.update(
                sc.reconstructed_len_by_cand_id
            )
            if (
                len(exact_target.pieces) == len(sc.pieces)
                and len(exact_target.piece_cand_ids) == len(exact_target.pieces)
                and len(sc.piece_cand_ids) == len(sc.pieces)
                and all(
                    len(p1.seq) == len(p2.seq)
                    for p1, p2 in zip(exact_target.pieces, sc.pieces)
                )
            ):
                exact_target.piece_cand_ids = tuple(
                    c1 | c2
                    for c1, c2 in zip(exact_target.piece_cand_ids, sc.piece_cand_ids)
                )
            else:
                new_occ_ids = frozenset(
                    occ.candidate_id for occ in sc.member_occurrences
                )
                exact_target.piece_cand_ids = tuple(
                    cset | new_occ_ids for cset in exact_target.piece_cand_ids
                )
            exact_target.partial_content = (
                exact_target.partial_content or sc.partial_content
            )
            exact_target.repeat_residual = (
                exact_target.repeat_residual or sc.repeat_residual
            )
            exact_target.multi_hit = exact_target.multi_hit or sc.multi_hit
            exact_target.cand_to_flags.update(sc.cand_to_flags)
            exact_target.min_hap = min(exact_target.support_haps)
        else:
            synth_reps.append(
                ClusterRepresentative(
                    rep_idx=0,
                    is_synthetic=True,
                    seq=sc.seq,
                    length_bp_no_n=sc.length_bp_no_n,
                    pieces=sc.pieces,
                    support_haps=set(sc.support_haps),
                    token_str=sc.token_str,
                    min_hap=sc.min_hap,
                    exemplar=sc.exemplar,
                    member_occurrences=list(sc.member_occurrences),
                    nested_choices_by_cand_id=dict(sc.nested_choices_by_cand_id),
                    reconstructed_len_by_cand_id=dict(sc.reconstructed_len_by_cand_id),
                    piece_cand_ids=sc.piece_cand_ids,
                    partial_content=sc.partial_content,
                    repeat_residual=sc.repeat_residual,
                    multi_hit=sc.multi_hit,
                    cand_to_flags=dict(sc.cand_to_flags),
                )
            )

    all_non_backbone = real_reps + synth_reps
    for rep in all_non_backbone:
        rep.support_hap_count = len(rep.support_haps)

    all_non_backbone.sort(
        key=lambda r: (
            -r.support_hap_count,
            -r.length_bp_no_n,
            r.token_str,
            r.min_hap,
            r.exemplar.provenance[0].src_path,
            r.exemplar.provenance[0].src_start,
            r.exemplar.provenance[0].src_strand,
        )
    )

    cand_to_rep_idx: dict[str, int] = {}
    cand_to_nested_sig: dict[str, tuple[tuple[Any, tuple[int, ...]], ...]] = {}
    cand_to_reconstructed_len: dict[str, int] = {}
    cand_to_flags: dict[str, tuple[bool, bool, bool]] = {}

    for occ in rep0_occurrences:
        cand_to_rep_idx[occ.candidate_id] = 0
        cand_to_nested_sig[occ.candidate_id] = ()
        cand_to_reconstructed_len[occ.candidate_id] = len(rep0_seq)
        cand_to_flags[occ.candidate_id] = rep0_cand_flags.get(
            occ.candidate_id,
            (occ.partial_content, occ.repeat_residual, occ.multi_hit),
        )

    rep0_aligner = None
    rep0_short_aligner = None
    for idx_r, rep in enumerate(all_non_backbone, start=1):
        rep.rep_idx = idx_r
        rep.aligner = None
        rep.short_aligner = None
        if not rep.is_synthetic:
            sup_sorted = tuple(sorted(rep.support_haps))
            rep.pieces = tuple(
                replace(p, members=sup_sorted) for p in rep.pieces
            )
        for occ in rep.member_occurrences:
            cand_to_rep_idx[occ.candidate_id] = idx_r
            cand_to_nested_sig[occ.candidate_id] = rep.nested_choices_by_cand_id.get(
                occ.candidate_id, ()
            )
            cand_to_reconstructed_len[occ.candidate_id] = (
                rep.reconstructed_len_by_cand_id.get(
                    occ.candidate_id, rep.length_bp_no_n
                )
            )
            cand_to_flags[occ.candidate_id] = rep.cand_to_flags.get(
                occ.candidate_id,
                (occ.partial_content, occ.repeat_residual, occ.multi_hit),
            )

    return ParallelGroupSolution(
        left_anchor_rank=left_anchor_rank,
        right_anchor_rank=right_anchor_rank,
        has_nonempty_backbone=has_rep0,
        backbone_seq=rep0_seq,
        non_backbone_reps=tuple(all_non_backbone),
        cand_to_rep_idx=cand_to_rep_idx,
        cand_to_nested_sig=cand_to_nested_sig,
        cand_to_reconstructed_len=cand_to_reconstructed_len,
        cand_to_flags=cand_to_flags,
        rep0_cand_spans=rep0_cand_spans,
    )

# ============================================================================
# §3.6.4, §3.8.4-D & §5.1–§5.3 Right-Anchor Slot Assembly & Coordinate Backfilling
# ============================================================================


def assemble_pan_and_offsets(
    graph: GFAGraph,
    slot_blocks_by_step: Mapping[int, Sequence[InsertionSlotBlock]],
    sv_events: Sequence[SVEvent],
    spacer_n: int = 100,
) -> tuple[
    str,
    Sequence[StepOffsetRow],
    tuple[SVEvent, ...],
    tuple[dict[str, Any], ...],
]:
    """
    §3.6.4, §3.8.4-D & §5.1–§5.3:
    Walk reference steps `0 .. len(ref_steps) - 1`, mount all `InsertionSlotBlock`s immediately
    before right anchor `r_idx` (with `CEN_ISLAND` blocks first, followed by normal groups ordered
    by `group_span = b - a` ASC, `a` ASC, separated by single `N * spacer_n` blocks), emit
    `StepOffsetRow`s and `inserts_rows` dicts with final `[pan_start, pan_end)` coordinates, and
    backfill `pan_start` and `pan_end` on all `SVEvent`s.
    """
    pan_chunks: list[str] = []
    pan_cursor = 0
    inserts_rows: list[dict[str, Any]] = []
    ins_event_spans: dict[str, tuple[int, int]] = {}
    pieces_by_event: dict[str, list[Piece]] = collections.defaultdict(list)

    # Pre-index CEN_ISLAND event IDs for each island slot block
    cen_events_by_step: dict[int, list[SVEvent]] = collections.defaultdict(list)
    ref_cum_off = graph._ref_cum_offsets
    for ev in sv_events:
        if ev.event_type == "CEN_ISLAND":
            if ref_cum_off is not None and int(ref_cum_off.shape[0]) > 1:
                starts_arr = ref_cum_off[:-1]
                pos = int(np.searchsorted(starts_arr, ev.ref_start, side="left"))
                if pos < int(starts_arr.shape[0]) and int(starts_arr[pos]) == ev.ref_start:
                    cen_events_by_step[pos].append(ev)
                    continue
            for r_i, (rs, _) in enumerate(graph.ref_step_ranges):
                if rs == ev.ref_start:
                    cen_events_by_step[r_i].append(ev)
                    break

    n_ref = len(graph.ref_fragment.steps)
    frags_by_src_path: dict[str, list[PathFragment]] | None = None
    frag_cum_cache: dict[int, np.ndarray | list[int]] = {}

    def _find_orig_frag(
        src_path: str, src_start: int, src_end: int
    ) -> PathFragment | None:
        nonlocal frags_by_src_path
        if frags_by_src_path is None:
            frags_by_src_path = collections.defaultdict(list)
            frags_by_src_path[graph.ref_fragment.src_path].append(
                graph.ref_fragment
            )
            for af in graph.alt_fragments:
                frags_by_src_path[af.src_path].append(af)
        cands = frags_by_src_path.get(src_path, ())
        for f in cands:
            if f.base_offset <= src_start <= src_end <= f.base_offset + f.total_len:
                return f
        return cands[0] if cands else None

    def _verify_first_piece_source_contiguous(r_idx: int, p: Piece) -> bool:
        if r_idx == 0:
            if graph.alt_fragments:
                frag = _find_orig_frag(p.src_path, p.src_start, p.src_end)
                if frag is not None:
                    return (
                        p.src_start == frag.base_offset
                        if p.src_strand == "+"
                        else p.src_end == frag.base_offset + frag.total_len
                    )
            else:
                if ":" in p.src_path:
                    try:
                        w_s_str, w_e_str = p.src_path.rsplit(":", 1)[1].split(
                            "-", 1
                        )
                        w_s, w_e = int(w_s_str), int(w_e_str)
                        return (
                            p.src_start == w_s
                            if p.src_strand == "+"
                            else p.src_end == w_e
                        )
                    except ValueError:
                        return False
                return p.src_start == 0 if p.src_strand == "+" else False
            return False

        if 1 <= r_idx <= n_ref:
            if not graph.alt_fragments:
                return True
            frag = _find_orig_frag(p.src_path, p.src_start, p.src_end)
            if frag is None or len(frag.steps) == 0:
                return True
            ref_prev = graph.ref_fragment.steps[r_idx - 1]
            l_prev = (
                graph.ref_step_ranges[r_idx - 1][1]
                - graph.ref_step_ranges[r_idx - 1][0]
            )
            if p.src_strand == "+":
                want_s = p.src_start - l_prev
                want_e = p.src_start
                want_orient = ref_prev.orient
            else:
                want_s = p.src_end
                want_e = p.src_end + l_prev
                want_orient = "-" if ref_prev.orient == "+" else "+"
            if (
                want_s < frag.base_offset
                or want_e > frag.base_offset + frag.total_len
            ):
                return False
            fid = id(frag)
            cum = frag_cum_cache.get(fid)
            if cum is None:
                if isinstance(frag.provenance, LazyProvenanceTuple):
                    cum = frag.provenance._get_cum()
                else:
                    cum = [pv.src_start for pv in frag.provenance] + [
                        frag.base_offset + frag.total_len
                    ]
                frag_cum_cache[fid] = cum
            if isinstance(cum, np.ndarray):
                k = int(np.searchsorted(cum, want_s, side="left"))
            else:
                k = bisect.bisect_left(cum, want_s)
            if (
                0 <= k < len(frag.steps)
                and int(cum[k]) == want_s
                and int(cum[k + 1]) == want_e
            ):
                pred_st = frag.steps[k]
                return (
                    _is_full_step(pred_st)
                    and pred_st.node_id == ref_prev.node_id
                    and pred_st.orient == want_orient
                )
            return False

        return False

    def _emit_slot_blocks_at_step(
        r_idx: int,
        blocks: list[InsertionSlotBlock],
    ) -> int:
        nonlocal pan_cursor
        slot_start_pan = pan_cursor
        blocks.sort(
            key=lambda blk: (
                0 if blk.is_centromere_island else 1,
                blk.group_span,
                blk.left_anchor_ref_step,
                blk.event_id,
            )
        )
        prev_trailing_spacer = False
        cen_ev_cursor = 0
        cen_evs_here = cen_events_by_step.get(r_idx, [])

        for b_idx, blk in enumerate(blocks):
            if not blk.representatives:
                continue

            has_nonempty_backbone = (
                (not blk.is_centromere_island) and (blk.group_span > 1)
            )
            need_leading_spacer = (
                blk.is_centromere_island
                or has_nonempty_backbone
                or (b_idx > 0)
                or prev_trailing_spacer
            )
            if need_leading_spacer and spacer_n > 0:
                pan_chunks.append("N" * spacer_n)
                pan_cursor += spacer_n

            blk_first_piece_start = pan_cursor
            for rep_i, rep_pieces in enumerate(blk.representatives):
                if rep_i > 0 and spacer_n > 0:
                    pan_chunks.append("N" * spacer_n)
                    pan_cursor += spacer_n

                if blk.is_centromere_island and cen_ev_cursor < len(cen_evs_here):
                    ev_id_rep = cen_evs_here[cen_ev_cursor].event_id
                    cen_ev_cursor += 1
                else:
                    ev_id_rep = blk.event_id

                rep_start_pan = pan_cursor
                for p_i, p in enumerate(rep_pieces):
                    if p_i > 0 and p.join_before == "spacer" and spacer_n > 0:
                        pan_chunks.append("N" * spacer_n)
                        pan_cursor += spacer_n
                    if p_i == 0:
                        if need_leading_spacer or rep_i > 0:
                            eff_join: Literal[
                                "source_contiguous", "spacer", "synthetic"
                            ] = "spacer"
                        elif (
                            p.join_before == "source_contiguous"
                            and not _verify_first_piece_source_contiguous(
                                r_idx, p
                            )
                        ):
                            eff_join = "synthetic"
                        else:
                            eff_join = p.join_before
                    else:
                        eff_join = p.join_before

                    p_start = pan_cursor
                    p_end = p_start + len(p.seq)
                    pan_chunks.append(p.seq.upper())
                    pan_cursor = p_end

                    placed_piece = replace(p, join_before=eff_join)
                    pieces_by_event[ev_id_rep].append(placed_piece)
                    inserts_rows.append(
                        {
                            "chrom": graph.ref_chrom,
                            "pan_start": p_start,
                            "pan_end": p_end,
                            "event_id": ev_id_rep,
                            "allele": placed_piece.allele_str,
                            "piece": placed_piece.piece_idx,
                            "src_hap": placed_piece.src_hap,
                            "src_path": placed_piece.src_path,
                            "src_intervals": placed_piece.src_intervals_str,
                            "src_strand": placed_piece.src_strand,
                            "join_before": placed_piece.join_before,
                            "members": ",".join(placed_piece.members),
                            "seq": placed_piece.seq.upper(),
                        }
                    )

                rep_end_pan = pan_cursor
                if blk.is_centromere_island and ev_id_rep:
                    ins_event_spans[ev_id_rep] = (rep_start_pan, rep_end_pan)

            blk_last_piece_end = pan_cursor
            if not blk.is_centromere_island and blk.event_id:
                ins_event_spans[blk.event_id] = (
                    blk_first_piece_start,
                    blk_last_piece_end,
                )

            prev_trailing_spacer = blk.trailing_spacer

        if prev_trailing_spacer and spacer_n > 0:
            pan_chunks.append("N" * spacer_n)
            pan_cursor += spacer_n

        return pan_cursor - slot_start_pan

    # Fast vectorized path on chromosome-scale LazyStepTuple reference backbone
    if (
        isinstance(graph.ref_fragment.steps, LazyStepTuple)
        and ref_cum_off is not None
        and n_ref > 10_000
    ):
        slot_ins_lens = np.zeros(n_ref, dtype=np.int64)
        active_slot_steps = sorted(
            r_idx for r_idx, blks in slot_blocks_by_step.items() if blks and 0 <= r_idx < n_ref
        )
        prev_r_idx = 0
        ref_seq_upper = graph.ref_seq.upper()
        for r_idx in active_slot_steps:
            if r_idx > prev_r_idx:
                r_s = int(ref_cum_off[prev_r_idx])
                r_e = int(ref_cum_off[r_idx])
                chunk = ref_seq_upper[r_s:r_e]
                pan_chunks.append(chunk)
                pan_cursor += len(chunk)
            blocks = list(slot_blocks_by_step[r_idx])
            slot_ins_lens[r_idx] = _emit_slot_blocks_at_step(r_idx, blocks)
            prev_r_idx = r_idx

        if prev_r_idx < n_ref:
            r_s = int(ref_cum_off[prev_r_idx])
            r_e = int(ref_cum_off[n_ref])
            chunk = ref_seq_upper[r_s:r_e]
            pan_chunks.append(chunk)
            pan_cursor += len(chunk)

        trailing_blocks_fast = list(slot_blocks_by_step.get(n_ref, ()))
        if trailing_blocks_fast:
            _emit_slot_blocks_at_step(n_ref, trailing_blocks_fast)

        pan_seq = "".join(pan_chunks)
        ref_starts = ref_cum_off[:-1]
        ref_ends = ref_cum_off[1:]
        cum_slot_ins = np.cumsum(slot_ins_lens)
        pan_starts = ref_starts + cum_slot_ins
        pan_ends = ref_ends + cum_slot_ins
        ref_nids = np.abs(graph.ref_fragment.steps._codes)

        step_offsets_seq: Sequence[StepOffsetRow] = LazyStepOffsetSequence(
            chrom=graph.ref_chrom,
            ref_nids=ref_nids,
            ref_starts=ref_starts,
            ref_ends=ref_ends,
            pan_starts=pan_starts,
            pan_ends=pan_ends,
            slot_ins_lens=slot_ins_lens,
        )

        def _map_ref_coord_start_fast(r_coord: int) -> int:
            idx = int(np.searchsorted(ref_ends, r_coord, side="right"))
            if idx < n_ref and int(ref_starts[idx]) <= r_coord < int(ref_ends[idx]):
                return int(pan_starts[idx]) + (r_coord - int(ref_starts[idx]))
            if n_ref > 0 and r_coord == int(ref_ends[-1]):
                return int(pan_ends[-1])
            return 0

        def _map_ref_coord_end_fast(r_coord: int) -> int:
            idx = int(np.searchsorted(ref_ends, r_coord, side="left"))
            if idx < n_ref and int(ref_starts[idx]) < r_coord <= int(ref_ends[idx]):
                return int(pan_starts[idx]) + (r_coord - int(ref_starts[idx]))
            if n_ref > 0 and r_coord == 0:
                return int(pan_starts[0])
            return int(pan_ends[-1]) if n_ref > 0 else len(pan_seq)

        updated_events_fast: list[SVEvent] = []
        for ev in sv_events:
            if ev.event_type in ("INS", "CEN_ISLAND") and ev.event_id in ins_event_spans:
                p_s, p_e = ins_event_spans[ev.event_id]
                ev_pieces = tuple(pieces_by_event.get(ev.event_id, ev.pieces))
                updated_events_fast.append(
                    replace(ev, pan_start=p_s, pan_end=p_e, pieces=ev_pieces)
                )
            else:
                if ev.ref_start == ev.ref_end:
                    p_s = _map_ref_coord_start_fast(ev.ref_start)
                    p_e = p_s
                else:
                    p_s = _map_ref_coord_start_fast(ev.ref_start)
                    p_e = _map_ref_coord_end_fast(ev.ref_end)
                updated_events_fast.append(replace(ev, pan_start=p_s, pan_end=p_e))

        return (
            pan_seq,
            step_offsets_seq,
            tuple(updated_events_fast),
            tuple(inserts_rows),
        )

    step_offsets: list[StepOffsetRow] = []
    for r_idx, ref_st in enumerate(graph.ref_fragment.steps):
        blocks = list(slot_blocks_by_step.get(r_idx, ()))
        if blocks:
            slot_ins_len = _emit_slot_blocks_at_step(r_idx, blocks)
        else:
            slot_ins_len = 0

        ref_s, ref_e = graph.ref_step_ranges[r_idx]
        step_seq = graph.ref_seq[ref_s:ref_e].upper()
        pan_s = pan_cursor
        pan_e = pan_s + len(step_seq)
        pan_chunks.append(step_seq)
        pan_cursor = pan_e

        step_offsets.append(
            StepOffsetRow(
                chrom=graph.ref_chrom,
                ref_step=r_idx,
                node_id=ref_st.node_id,
                ref_start=ref_s,
                ref_end=ref_e,
                pan_start=pan_s,
                pan_end=pan_e,
                slot_ins_len=slot_ins_len,
            )
        )

    trailing_blocks = list(slot_blocks_by_step.get(n_ref, ()))
    if trailing_blocks:
        _emit_slot_blocks_at_step(n_ref, trailing_blocks)

    pan_seq = "".join(pan_chunks)

    ref_start_to_step = {row.ref_start: row for row in step_offsets}
    ref_end_to_step = {row.ref_end: row for row in step_offsets}

    def _map_ref_coord_start(r_coord: int) -> int:
        if r_coord in ref_start_to_step:
            return ref_start_to_step[r_coord].pan_start
        for row in step_offsets:
            if row.ref_start <= r_coord < row.ref_end:
                return row.pan_start + (r_coord - row.ref_start)
        if step_offsets and r_coord == step_offsets[-1].ref_end:
            return step_offsets[-1].pan_end
        return 0

    def _map_ref_coord_end(r_coord: int) -> int:
        if r_coord in ref_end_to_step:
            return ref_end_to_step[r_coord].pan_end
        for row in step_offsets:
            if row.ref_start < r_coord <= row.ref_end:
                return row.pan_start + (r_coord - row.ref_start)
        if step_offsets and r_coord == 0:
            return step_offsets[0].pan_start
        return len(pan_seq)

    updated_events: list[SVEvent] = []
    for ev in sv_events:
        if ev.event_type in ("INS", "CEN_ISLAND") and ev.event_id in ins_event_spans:
            p_s, p_e = ins_event_spans[ev.event_id]
            ev_pieces = tuple(pieces_by_event.get(ev.event_id, ev.pieces))
            updated_events.append(
                replace(ev, pan_start=p_s, pan_end=p_e, pieces=ev_pieces)
            )
        else:
            if ev.ref_start == ev.ref_end:
                p_s = _map_ref_coord_start(ev.ref_start)
                p_e = p_s
            else:
                p_s = _map_ref_coord_start(ev.ref_start)
                p_e = _map_ref_coord_end(ev.ref_end)
            updated_events.append(replace(ev, pan_start=p_s, pan_end=p_e))

    return pan_seq, tuple(step_offsets), tuple(updated_events), tuple(inserts_rows)


# ============================================================================
# §3.3–§3.8, §5.1–§5.5 Single-Chromosome Pipeline Orchestrator
# ============================================================================


@dataclass(frozen=True, slots=True)
class _ContigFragMeta:
    """Lightweight per-contig metadata avoiding retention of full PathFragment in _ContigAnalysis."""

    hap_id: str
    src_path: str


@dataclass
class _ContigAnalysis:
    """Per-contig post-normalization main-chain and deviation analysis at top level."""

    raw_fragment: _ContigFragMeta | PathFragment
    lis_multi_hit: bool
    covered_ranks: set[int] | CompactRankSet
    unnormalized_rank_spans: list[tuple[int, int]]
    large_jump_rank_spans: list[tuple[int, int]]
    node_visit_counts: Mapping[str, int]
    has_main_chain: bool = False
    contig_idx: int = -1
    normalized_inv_rank_spans: list[tuple[int, int]] = field(
        default_factory=list
    )
    small_dev_bp_spans: list[tuple[int, int, int]] = field(
        default_factory=list
    )
    unnormalized_gap_spans: list[tuple[int, int]] = field(
        default_factory=list
    )


def _supports_fork() -> bool:
    return "fork" in multiprocessing.get_all_start_methods()


def _force_fork_enabled() -> bool:
    return os.environ.get("PANFLAT_FORCE_FORK", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _resolve_max_fork_workers(threads: int) -> int:
    cap = max(1, int(threads))
    raw = os.environ.get("PANFLAT_MAX_FORK_WORKERS", "").strip()
    if raw:
        try:
            parsed = int(raw)
            if parsed >= 1:
                cap = min(cap, parsed)
        except ValueError:
            pass
    return cap


@contextlib.contextmanager
def _fork_gc_frozen() -> Iterator[None]:
    _repeat_mask_intervals_cached.cache_clear()
    gc.collect()
    froze = False
    if hasattr(gc, "freeze") and hasattr(gc, "unfreeze"):
        gc.freeze()
        froze = True
    try:
        yield
    finally:
        if froze:
            gc.unfreeze()


def _resolve_graph_node_lens(graph: GFAGraph) -> np.ndarray | None:
    if graph._node_lens is not None:
        return graph._node_lens
    if isinstance(graph.nodes, CompactNodeStore):
        return graph.nodes._node_lens
    return None


def _strip_dev_node_lens(
    dev: DeviationSegment,
    target_node_lens: np.ndarray | None,
) -> DeviationSegment:
    if (
        target_node_lens is not None
        and isinstance(dev.branch_provenance, LazyProvenanceTuple)
        and dev.branch_provenance._node_lens is target_node_lens
    ):
        return replace(
            dev,
            branch_provenance=dev.branch_provenance.without_node_lens(),
        )
    return dev


def _strip_chain_node_lens(
    ch: ReverseChainRecord,
    target_node_lens: np.ndarray | None,
) -> ReverseChainRecord:
    if target_node_lens is None or not ch.novel_unresolved_slices:
        return ch
    changed = False
    new_slices: list[tuple[Any, Any]] = []
    for sub_steps, sub_provs in ch.novel_unresolved_slices:
        if (
            isinstance(sub_provs, LazyProvenanceTuple)
            and sub_provs._node_lens is target_node_lens
        ):
            new_slices.append((sub_steps, sub_provs.without_node_lens()))
            changed = True
        else:
            new_slices.append((sub_steps, sub_provs))
    if not changed:
        return ch
    return replace(ch, novel_unresolved_slices=tuple(new_slices))


@dataclass(slots=True)
class _Stage4ForkContext:
    graph: GFAGraph
    config: BuildConfig
    normal_fragments_sorted: list[PathFragment]
    ref_steps: Any
    n_ref: int
    top_state_key: SubproblemStateKey
    claimed_source_intervals: set[tuple[str, int, int]]
    target_node_lens: np.ndarray | None


@dataclass(slots=True)
class _PhysicalRunGroup:
    span_start: int
    span_end: int
    period: int
    phases: list[tuple[int, int, int, tuple[tuple[str, str], ...]]]


@dataclass(frozen=True, slots=True)
class _SolvedContigWindow:
    anc_l: int
    anc_r: int
    member_tdev_indices: tuple[int, ...]
    is_single_full_tdev: bool
    win_has_mh: bool
    fallback_reason: str | None
    unambiguous_cnvs: tuple[WindowCNVObservation, ...] = ()
    subthreshold_cnvs: tuple[WindowCNVObservation, ...] = ()
    ambiguous_cnv_loci: tuple[CNVLocusKey, ...] = ()
    unambiguous_dels: tuple[tuple[int, int], ...] = ()
    has_del_ambiguity: bool = False
    equal_copy_spans: tuple[
        tuple[int, int, tuple[tuple[str, str], ...], int], ...
    ] = ()
    non_preserved_ref_bp_ivs: tuple[tuple[int, int], ...] = ()
    matched_1to1_ranks: tuple[int, ...] = ()
    internal_ins_ranks: tuple[int, ...] = ()
    unmatched_ins_node_ids: tuple[str, ...] = ()
    optimal_score: ScoreTuple | None = None
    n_optimal_paths: int = 0
    replay_verified: bool = False
    single_consumption_verified: bool = False
    solve_status: Literal["complete", "partial", "unresolved"] = "complete"
    fallback_stop_reasons: tuple[str, ...] = ()
    unknown_ref_bp_ivs: tuple[tuple[int, int], ...] = ()
    unknown_ref_rank_spans: tuple[tuple[int, int], ...] = ()
    unknown_query_rank_spans: tuple[tuple[int, int], ...] = ()
    del_consensus_suspended: bool = False


@dataclass(slots=True)
class _FragmentStage4Result:
    frag_idx: int
    analysis: _ContigAnalysis
    visit_counts_ipc: np.ndarray | dict[str, int] | None
    inv_chains: list[ReverseChainRecord]
    terminal_devs: list[tuple[tuple[int, int], DeviationSegment]]
    large_jump_devs: list[tuple[tuple[int, int], DeviationSegment]]
    pending_unanchored_unresolved: list[tuple[StepProvenance, str]]
    solved_windows: list[_SolvedContigWindow] = field(default_factory=list)
    micro_ins_ranks: tuple[int, ...] = ()


def _find_mandatory_disjoint_segments(
    r_slice: Sequence[Step],
    b_slice: Sequence[Step],
    b_toks: Sequence[tuple[str, str] | None],
    q_toks: Sequence[tuple[str, str] | None],
    b_lens: Sequence[int],
) -> list[tuple[int, int, int, int]]:
    """
    Find maximal contiguous full-step positive-length identical segments
    `(b_s, b_e, q_s, q_e)` whose node IDs occur exclusively inside `[b_s, b_e)`
    and `[q_s, q_e)` and satisfy strict order-monotonic cross-exclusion on both
    sides (`O(m + n)` time). Any optimal 6-tuple path MUST consume every step of
    each returned segment via 1-to-1 `STEP_MATCH`.
    """
    m_w = len(b_toks)
    n_w = len(q_toks)
    if m_w == 0 or n_w == 0:
        return []

    if isinstance(r_slice, LazyStepTuple):
        b_nids = [str(abs(c)) for c in r_slice._codes.tolist()]
    else:
        b_nids = [
            tk[0] if tk is not None else r_slice[idx].node_id
            for idx, tk in enumerate(b_toks)
        ]
    if isinstance(b_slice, LazyStepTuple):
        q_nids = [str(abs(c)) for c in b_slice._codes.tolist()]
    else:
        q_nids = [
            tk[0] if tk is not None else b_slice[idx].node_id
            for idx, tk in enumerate(q_toks)
        ]

    b_min: dict[str, int] = {}
    b_max: dict[str, int] = {}
    for idx, nid in enumerate(b_nids):
        if nid not in b_min:
            b_min[nid] = idx
        b_max[nid] = idx

    q_min: dict[str, int] = {}
    q_max: dict[str, int] = {}
    for idx, nid in enumerate(q_nids):
        if nid not in q_min:
            q_min[nid] = idx
        q_max[nid] = idx

    pref_b_max_q = [-1] * (m_w + 1)
    for idx, nid in enumerate(b_nids):
        cur_q = q_max.get(nid, -1)
        prev = pref_b_max_q[idx]
        pref_b_max_q[idx + 1] = cur_q if cur_q > prev else prev

    suff_b_min_q = [n_w + 1] * (m_w + 1)
    for idx in range(m_w - 1, -1, -1):
        cur_q = q_min.get(b_nids[idx], n_w + 1)
        nxt = suff_b_min_q[idx + 1]
        suff_b_min_q[idx] = cur_q if cur_q < nxt else nxt

    pref_q_max_b = [-1] * (n_w + 1)
    for idx, nid in enumerate(q_nids):
        cur_b = b_max.get(nid, -1)
        prev = pref_q_max_b[idx]
        pref_q_max_b[idx + 1] = cur_b if cur_b > prev else prev

    suff_q_min_b = [m_w + 1] * (n_w + 1)
    for idx in range(n_w - 1, -1, -1):
        cur_b = b_min.get(q_nids[idx], m_w + 1)
        nxt = suff_q_min_b[idx + 1]
        suff_q_min_b[idx] = cur_b if cur_b < nxt else nxt

    segs: list[tuple[int, int, int, int]] = []
    i = 0
    while i < m_w:
        tk_i = b_toks[i]
        nid0 = b_nids[i]
        if (
            tk_i is None
            or b_lens[i] <= 0
            or b_min[nid0] != i
            or nid0 not in q_min
        ):
            i += 1
            continue
        j = q_min[nid0]
        if tk_i != q_toks[j] or pref_b_max_q[i] >= j or pref_q_max_b[j] >= i:
            i += 1
            continue

        max_bi = -1
        max_qj = -1
        k = 0
        found_k = 0
        while (
            i + k < m_w
            and j + k < n_w
            and b_toks[i + k] is not None
            and b_toks[i + k] == q_toks[j + k]
            and b_lens[i + k] > 0
        ):
            nid_k = b_nids[i + k]
            bm_k = b_max[nid_k]
            qm_k = q_max[nid_k]
            if bm_k > max_bi:
                max_bi = bm_k
            if qm_k > max_qj:
                max_qj = qm_k
            k += 1
            if (
                max_bi == i + k - 1
                and max_qj == j + k - 1
                and suff_b_min_q[i + k] >= j + k
                and suff_q_min_b[j + k] >= i + k
            ):
                found_k = k
                break
        if found_k > 0:
            if segs and segs[-1][1] == i and segs[-1][3] == j:
                p_bs, _, p_qs, _ = segs[-1]
                segs[-1] = (p_bs, i + found_k, p_qs, j + found_k)
            else:
                segs.append((i, i + found_k, j, j + found_k))
            i += found_k
        else:
            i += 1
    return segs


def _solve_window_fallback_on_slices(
    r_slice: Sequence[Step],
    b_slice: Sequence[Step],
    anc_l_w: int,
    anc_r_w: int,
    kept_tup: tuple[int, ...],
    is_single_full: bool,
    mh_w: bool,
    fb_reason: str,
    graph: GFAGraph,
    config: BuildConfig,
) -> _SolvedContigWindow:
    res_win, _ = _solve_window_fallback_core(
        r_slice=r_slice,
        b_slice=b_slice,
        anc_l_w=anc_l_w,
        anc_r_w=anc_r_w,
        kept_tup=kept_tup,
        is_single_full=is_single_full,
        mh_w=mh_w,
        fb_reason=fb_reason,
        graph=graph,
        config=config,
    )
    return res_win


def _solve_window_fallback_core(
    r_slice: Sequence[Step],
    b_slice: Sequence[Step],
    anc_l_w: int,
    anc_r_w: int,
    kept_tup: tuple[int, ...],
    is_single_full: bool,
    mh_w: bool,
    fb_reason: str,
    graph: GFAGraph,
    config: BuildConfig,
    *,
    _allow_mandatory_split: bool = True,
    _min_hom_bp_override: int | None = None,
) -> tuple[_SolvedContigWindow, tuple[tuple[_TransitionEdge, ...], ...] | None]:
    """
    Consensus-preserving atomic-window fallback solver operating directly on the
    coalesced window `(r_slice, b_slice)`:
      1. Generates candidate periodic arrays from actual contiguous periodic runs
         on each side (never merging distinct loci solely because they share a node ID,
         so `(AB)^32 (AC)^2` and `A^61 B^2 A^3` retain all distinct array loci) with a
         single unified phase/periodicity predicate across SV, subthreshold, and equal arrays.
      2. Solves a sparse macro-transition DAG (forward + backward DP) and projects
         events by **consensus across all tied optimal chains**: only events supported
         by 100% of optimal explanations are emitted deterministically, while tied
         crossing/competing explanations (such as `A^33 B^33 -> B^34 A^34`, `U D U -> U^130`,
         or tied shared-step/homolog deletions) record locus/window ambiguity without
         wiping out independent unanimous events in the same window.
    """
    from panflat.normalizer import canonical_rotation

    r_lo_w = anc_l_w + 1
    r_hi_w = anc_r_w
    m_w = len(r_slice)
    n_w = len(b_slice)
    ref_s_w = graph.ref_step_ranges[anc_l_w][1]
    ref_e_w = graph.ref_step_ranges[anc_r_w][0]

    def _unit_bp_local(u_toks: Sequence[tuple[str, str]]) -> int:
        if isinstance(graph.nodes, CompactNodeStore):
            return sum(graph.nodes.node_len(nid) for nid, _ in u_toks)
        return sum(len(graph.nodes[nid]) for nid, _ in u_toks)

    def _slice_nids_str(steps_seq: Sequence[Step]) -> set[str]:
        if isinstance(steps_seq, LazyStepTuple):
            return {
                str(x)
                for x in np.unique(np.abs(steps_seq._codes)).tolist()
            }
        return {st.node_id for st in steps_seq}

    def _merge_rank_spans(
        spans: Iterable[tuple[int, int]],
    ) -> tuple[tuple[int, int], ...]:
        pos_ivs: list[tuple[int, int]] = []
        pts: set[int] = set()
        for s0, e0 in spans:
            if e0 > s0:
                pos_ivs.append((s0, e0))
            elif e0 == s0:
                pts.add(s0)
        merged: list[tuple[int, int]] = list(merge_intervals(pos_ivs)) if pos_ivs else []
        for pt in sorted(pts):
            if not any(lo < pt < hi for lo, hi in merged):
                merged.append((pt, pt))
        merged.sort()
        return tuple(merged)

    def _rank_span_overlaps(
        lo: int,
        hi: int,
        unk_spans: Sequence[tuple[int, int]],
    ) -> bool:
        if hi <= lo:
            return any(u_lo <= lo <= u_hi for u_lo, u_hi in unk_spans)
        return any(
            max(u_lo, lo) < min(u_hi, hi) or (u_lo == u_hi and lo < u_lo < hi)
            for u_lo, u_hi in unk_spans
        )

    def _rank_spans_to_bp_ivs(
        unk_spans: Sequence[tuple[int, int]],
    ) -> tuple[tuple[int, int], ...]:
        raw_bp: list[tuple[int, int]] = []
        for u_lo, u_hi in unk_spans:
            if u_hi > u_lo:
                s_bp = graph.ref_step_ranges[u_lo][0]
                e_bp = graph.ref_step_ranges[u_hi - 1][1]
                if e_bp > s_bp:
                    raw_bp.append((s_bp, e_bp))
        return tuple(merge_intervals(raw_bp)) if raw_bp else ()

    def _complement_spans(
        src_x: int,
        snk_x: int,
        covered_ivs: Iterable[tuple[int, int]],
        zero_pts: Iterable[int] = (),
    ) -> tuple[tuple[int, int], ...]:
        pos_cov = [
            (max(src_x, lo), min(snk_x, hi))
            for lo, hi in covered_ivs
            if hi > lo and max(src_x, lo) < min(snk_x, hi)
        ]
        merged_cov = list(merge_intervals(pos_cov)) if pos_cov else []
        out_sp: list[tuple[int, int]] = []
        cur = src_x
        for c_lo, c_hi in merged_cov:
            if c_lo > cur:
                out_sp.append((cur, c_lo))
            cur = max(cur, c_hi)
        if snk_x > cur:
            out_sp.append((cur, snk_x))
        for pt in zero_pts:
            if src_x <= pt <= snk_x:
                out_sp.append((pt, pt))
        return _merge_rank_spans(out_sp)

    if m_w == 0:
        unm_nids_pure = tuple(sorted(_slice_nids_str(b_slice))) if n_w > 0 else ()
        pure_ins_edges = (
            (
                (
                    _TransitionEdge(
                        "INS",
                        0,
                        0,
                        0,
                        n_w,
                        (0, 0, 0, 0, 0, -1),
                    ),
                ),
            )
            if n_w > 0
            else ((),)
        )
        return (
            _SolvedContigWindow(
                anc_l=anc_l_w,
                anc_r=anc_r_w,
                member_tdev_indices=kept_tup,
                is_single_full_tdev=is_single_full,
                win_has_mh=bool(mh_w),
                fallback_reason=fb_reason,
                internal_ins_ranks=(r_lo_w,) if n_w > 0 else (),
                unmatched_ins_node_ids=unm_nids_pure,
                optimal_score=(0, 0, 0, 0, 0, -1) if n_w > 0 else _ZERO_SCORE,
                n_optimal_paths=1,
                replay_verified=True,
                single_consumption_verified=True,
            ),
            pure_ins_edges,
        )

    def _extract_tok_list(
        steps_seq: Sequence[Step],
    ) -> list[tuple[str, str] | None]:
        if isinstance(steps_seq, LazyStepTuple):
            return [
                (str(abs(c)), "+" if c > 0 else "-")
                for c in steps_seq._codes.tolist()
            ]
        return [
            (st.node_id, st.orient) if _is_full_step(st) else None
            for st in steps_seq
        ]

    b_toks = _extract_tok_list(r_slice)
    q_toks = _extract_tok_list(b_slice)

    def _compute_b_lens_local() -> list[int]:
        if isinstance(r_slice, LazyStepTuple) and graph._node_lens is not None:
            rc_abs = np.abs(r_slice._codes)
            if m_w == 0 or int(rc_abs.max()) < int(graph._node_lens.shape[0]):
                return [int(x) for x in graph._node_lens[rc_abs].tolist()]
        return [_step_bp_len(st, graph.nodes) for st in r_slice]

    def _make_sub_scfg() -> _SHADOW_SOLVER_CONFIG_CLS:
        if isinstance(config, _SHADOW_SOLVER_CONFIG_CLS):
            return replace(config, verify_small_windows_with_oracle=False)
        return ShadowSolverConfig(
            min_sv_len=config.min_sv_len,
            cluster_id=config.cluster_id,
            cluster_win_id=config.cluster_win_id,
            verify_small_windows_with_oracle=False,
        )

    def _score_compressed_path(path: Sequence[_TransitionEdge]) -> ScoreTuple:
        acc = _ZERO_SCORE
        mode = 0
        for e in path:
            if e.kind == "DEL":
                step_sc = (0, 0, 0, 0, 0, -1) if mode == 0 else _ZERO_SCORE
                mode = 1
            elif e.kind == "INS":
                step_sc = (0, 0, 0, 0, 0, -1) if mode != 2 else _ZERO_SCORE
                mode = 2
            else:
                step_sc = e.base_score
                mode = 0
            acc = _add_score(acc, step_sc)
        return acc

    def _shift_compressed_path(
        path: Sequence[_TransitionEdge], di: int, dj: int
    ) -> tuple[_TransitionEdge, ...]:
        if di == 0 and dj == 0:
            return tuple(path)
        return tuple(
            replace(e, i1=e.i1 + di, i2=e.i2 + di, j1=e.j1 + dj, j2=e.j2 + dj)
            for e in path
        )

    # A reference-only gap can join two arrays, including composite units
    # with many competing rotations. If removing all query-absent node IDs
    # leaves exactly the directed query, STEP matches attain the maximum
    # graph coverage AND retain every query base one-to-one. No CNV or
    # alternative placement can attain both scores with different losses.
    if m_w > n_w and None not in b_toks and None not in q_toks:
        query_ids = {token[0] for token in q_toks if token is not None}
        kept = [i for i, token in enumerate(b_toks) if token and token[0] in query_ids]
        if len(kept) == n_w and all(b_toks[i] == q_toks[j] for j, i in enumerate(kept)):
            b_lens_k = _compute_b_lens_local()
            ref_cum_k = [0] * (m_w + 1)
            for idx_bk, ln_bk in enumerate(b_lens_k):
                ref_cum_k[idx_bk + 1] = ref_cum_k[idx_bk] + ln_bk
            gap_edges_sc: list[_TransitionEdge] = []
            prev_i = 0
            cur_j = 0
            for idx_k in kept:
                if idx_k > prev_i:
                    gap_edges_sc.append(
                        _TransitionEdge(
                            "DEL",
                            prev_i,
                            idx_k,
                            cur_j,
                            cur_j,
                            (0, 0, 0, 0, 0, -1),
                        )
                    )
                s_bp = b_lens_k[idx_k]
                gap_edges_sc.append(
                    _TransitionEdge(
                        "STEP_MATCH",
                        idx_k,
                        idx_k + 1,
                        cur_j,
                        cur_j + 1,
                        (2 * s_bp, s_bp, 0, 0, 0, 0),
                    )
                )
                prev_i = idx_k + 1
                cur_j += 1
            if prev_i < m_w:
                gap_edges_sc.append(
                    _TransitionEdge(
                        "DEL",
                        prev_i,
                        m_w,
                        cur_j,
                        cur_j,
                        (0, 0, 0, 0, 0, -1),
                    )
                )
            kept_path = (tuple(gap_edges_sc),)
            agg_k = _aggregate_compressed_path_projections(
                prob=WindowProblem(
                    ref_steps=tuple(r_slice),
                    branch_steps=tuple(b_slice),
                    nodes=graph.nodes,
                    ref_rank_offset=r_lo_w,
                    ref_bp_offset=ref_s_w,
                ),
                opt_score=_score_compressed_path(kept_path[0]),
                opt_paths=kept_path,
                ref_cum=ref_cum_k,
                cfg=_make_sub_scfg(),
            )
            return (
                _SolvedContigWindow(
                    anc_l=anc_l_w,
                    anc_r=anc_r_w,
                    member_tdev_indices=kept_tup,
                    is_single_full_tdev=is_single_full,
                    win_has_mh=bool(mh_w),
                    fallback_reason=fb_reason,
                    unambiguous_cnvs=agg_k.unambiguous_cnvs,
                    subthreshold_cnvs=agg_k.subthreshold_cnvs,
                    ambiguous_cnv_loci=agg_k.ambiguous_cnv_loci,
                    unambiguous_dels=agg_k.unambiguous_dels,
                    has_del_ambiguity=agg_k.has_del_ambiguity,
                    equal_copy_spans=agg_k.equal_copy_spans,
                    non_preserved_ref_bp_ivs=agg_k.non_preserved_ref_bp_ivs,
                    matched_1to1_ranks=agg_k.matched_1to1_ranks,
                    internal_ins_ranks=agg_k.internal_ins_ranks,
                    unmatched_ins_node_ids=agg_k.unmatched_ins_node_ids,
                    optimal_score=agg_k.optimal_score,
                    n_optimal_paths=agg_k.n_optimal_paths,
                    replay_verified=agg_k.replay_verified,
                    single_consumption_verified=agg_k.single_consumption_verified,
                ),
                kept_path,
            )

    # An exact whole-array transition attains the upper bounds on graph
    # coverage, retained bases and tandem span with a single block. Do
    # this before suffix indexing, including units with internal repeats.
    if m_w != n_w and n_w:
        b_period = _extract_primitive_period(r_slice)
        q_period = _extract_primitive_period(b_slice)
        if b_period and q_period and b_period[0] == q_period[0]:
            unit, kr = b_period
            ka = q_period[1]
            if min(kr, ka) > 1 or b_toks[: len(unit)] == q_toks[: len(unit)]:
                unit_bp = _unit_bp_local(unit)
                if unit_bp > 0:
                    is_sv = abs(kr - ka) * unit_bp >= config.min_sv_len
                    obs = WindowCNVObservation(r_lo_w, r_hi_w, unit, unit_bp, kr, ka, is_sv)
                    p_u_len = len(unit)
                    r_sh_w = _find_rotation_shift(
                        tuple(b_toks[:p_u_len]),  # type: ignore[arg-type]
                        tuple(q_toks[:p_u_len]),  # type: ignore[arg-type]
                    )
                    tot_u_bp = (kr + ka) * unit_bp
                    m_u_bp = min(kr, ka) * unit_bp
                    sc_w: ScoreTuple = (tot_u_bp, m_u_bp, 0, 0, tot_u_bp, -1)
                    cnv_edge_w = _TransitionEdge(
                        kind="TANDEM_CNV",
                        i1=0,
                        i2=m_w,
                        j1=0,
                        j2=n_w,
                        base_score=sc_w,
                        unit_tokens=unit,
                        unit_bp=unit_bp,
                        k_ref=kr,
                        k_alt=ka,
                        rot_shift=max(0, r_sh_w),
                        is_sv_cnv=is_sv,
                    )
                    return (
                        _SolvedContigWindow(
                            anc_l=anc_l_w,
                            anc_r=anc_r_w,
                            member_tdev_indices=kept_tup,
                            is_single_full_tdev=is_single_full,
                            win_has_mh=bool(mh_w),
                            fallback_reason=fb_reason,
                            unambiguous_cnvs=(obs,) if is_sv else (),
                            subthreshold_cnvs=() if is_sv else (obs,),
                            non_preserved_ref_bp_ivs=((ref_s_w, ref_e_w),)
                            if is_sv and ka < kr
                            else (),
                            optimal_score=sc_w,
                            n_optimal_paths=1,
                            replay_verified=True,
                            single_consumption_verified=True,
                        ),
                        ((cnv_edge_w,),),
                    )

    def _try_exact_zero_gap_pinned_path(
        sub_r: Sequence[Step],
        sub_b: Sequence[Step],
        sub_b_toks: Sequence[tuple[str, str] | None],
        sub_q_toks: Sequence[tuple[str, str] | None],
        sub_b_lens: Sequence[int],
        sub_ref_cum: Sequence[int],
    ) -> tuple[_TransitionEdge, ...] | None:
        """
        Exact polynomial-time solver when unique 1-to-1 anchor tokens partition
        `(sub_r, sub_b)` into zero-gap pieces, each either empty, token-identical
        (`STEP_MATCH`), or a single canonical tandem CNV (`TANDEM_CNV`).
        """
        sm = len(sub_b_toks)
        sn = len(sub_q_toks)
        if sm == 0 or sn == 0:
            return None
        if None in sub_b_toks or None in sub_q_toks or any(ln <= 0 for ln in sub_b_lens):
            return None

        b_cnt: dict[str, int] = {}
        for tk in sub_b_toks:
            assert tk is not None
            b_cnt[tk[0]] = b_cnt.get(tk[0], 0) + 1
        q_cnt: dict[str, int] = {}
        q_pos: dict[str, int] = {}
        for jj, tk in enumerate(sub_q_toks):
            assert tk is not None
            q_cnt[tk[0]] = q_cnt.get(tk[0], 0) + 1
            q_pos[tk[0]] = jj

        anchors: list[tuple[int, int]] = []
        last_q = -1
        for ii, tk in enumerate(sub_b_toks):
            assert tk is not None
            nid = tk[0]
            if b_cnt.get(nid) == 1 and q_cnt.get(nid) == 1:
                jj = q_pos[nid]
                if tk == sub_q_toks[jj]:
                    if jj <= last_q:
                        return None
                    anchors.append((ii, jj))
                    last_q = jj
        if not anchors:
            return None

        edges_out: list[_TransitionEdge] = []

        def _append_step_edge(bi: int, be: int, qi: int, qe: int) -> None:
            bp_s = sub_ref_cum[be] - sub_ref_cum[bi]
            if (
                edges_out
                and edges_out[-1].kind == "STEP_MATCH"
                and edges_out[-1].i2 == bi
                and edges_out[-1].j2 == qi
            ):
                prev = edges_out[-1]
                nbp = prev.base_score[1] + bp_s
                edges_out[-1] = _TransitionEdge(
                    "STEP_MATCH",
                    prev.i1,
                    be,
                    prev.j1,
                    qe,
                    (2 * nbp, nbp, 0, 0, 0, 0),
                )
            else:
                edges_out.append(
                    _TransitionEdge(
                        "STEP_MATCH",
                        bi,
                        be,
                        qi,
                        qe,
                        (2 * bp_s, bp_s, 0, 0, 0, 0),
                    )
                )

        def _emit_piece(bi: int, be: int, qi: int, qe: int) -> bool:
            lm = be - bi
            ln = qe - qi
            if lm == 0 and ln == 0:
                return True
            if lm == 0 or ln == 0:
                return False
            if lm == ln and sub_b_toks[bi:be] == sub_q_toks[qi:qe]:
                _append_step_edge(bi, be, qi, qe)
                return True
            if lm == ln:
                return False
            pb = _extract_primitive_period(sub_r[bi:be])
            pq = _extract_primitive_period(sub_b[qi:qe])
            if not pb or not pq or pb[0] != pq[0]:
                return False
            can_u_p, k_r = pb
            k_a = pq[1]
            if k_r == k_a or max(k_r, k_a) < 2:
                return False
            p_len = len(can_u_p)
            raw_b_u = tuple(sub_b_toks[bi : bi + p_len])
            raw_q_u = tuple(sub_q_toks[qi : qi + p_len])
            if min(k_r, k_a) == 1 and raw_b_u != raw_q_u:
                return False
            r_sh_p = _find_rotation_shift(raw_b_u, raw_q_u)  # type: ignore[arg-type]
            if r_sh_p < 0:
                return False
            if not _is_maximal_and_unorphaned_tandem_pair(
                sub_r, sub_b, bi, be, raw_b_u, qi, qe, raw_q_u  # type: ignore[arg-type]
            ):
                return False
            u_bp_p = (sub_ref_cum[be] - sub_ref_cum[bi]) // k_r
            if u_bp_p <= 0:
                return False
            tot_p = (k_r + k_a) * u_bp_p
            edges_out.append(
                _TransitionEdge(
                    kind="TANDEM_CNV",
                    i1=bi,
                    i2=be,
                    j1=qi,
                    j2=qe,
                    base_score=(tot_p, min(k_r, k_a) * u_bp_p, 0, 0, tot_p, -1),
                    unit_tokens=can_u_p,
                    unit_bp=u_bp_p,
                    k_ref=k_r,
                    k_alt=k_a,
                    rot_shift=r_sh_p,
                    is_sv_cnv=abs(k_a - k_r) * u_bp_p >= config.min_sv_len,
                )
            )
            return True

        cur_bi = 0
        cur_qi = 0
        for anc_i, anc_j in anchors:
            if not _emit_piece(cur_bi, anc_i, cur_qi, anc_j):
                return None
            _append_step_edge(anc_i, anc_i + 1, anc_j, anc_j + 1)
            cur_bi = anc_i + 1
            cur_qi = anc_j + 1
        if not _emit_piece(cur_bi, sm, cur_qi, sn):
            return None
        return tuple(edges_out)

    # Full-window exact zero-gap pinned-spacer fast path
    if _allow_mandatory_split and m_w > 0 and n_w > 0:
        b_lens_z0 = _compute_b_lens_local()
        ref_cum_z0 = [0] * (m_w + 1)
        for idx_z0, ln_z0 in enumerate(b_lens_z0):
            ref_cum_z0[idx_z0 + 1] = ref_cum_z0[idx_z0] + ln_z0
        pinned_full = _try_exact_zero_gap_pinned_path(
            r_slice, b_slice, b_toks, q_toks, b_lens_z0, ref_cum_z0
        )
        if pinned_full is not None:
            sc_z0 = _score_compressed_path(pinned_full)
            prob_z0 = WindowProblem(
                ref_steps=tuple(r_slice),
                branch_steps=tuple(b_slice),
                nodes=graph.nodes,
                ref_rank_offset=r_lo_w,
                ref_bp_offset=ref_s_w,
            )
            agg_z0 = _aggregate_compressed_path_projections(
                prob=prob_z0,
                opt_score=sc_z0,
                opt_paths=(pinned_full,),
                ref_cum=ref_cum_z0,
                cfg=_make_sub_scfg(),
            )
            return (
                _SolvedContigWindow(
                    anc_l=anc_l_w,
                    anc_r=anc_r_w,
                    member_tdev_indices=kept_tup,
                    is_single_full_tdev=is_single_full,
                    win_has_mh=bool(mh_w),
                    fallback_reason=fb_reason,
                    unambiguous_cnvs=agg_z0.unambiguous_cnvs,
                    subthreshold_cnvs=agg_z0.subthreshold_cnvs,
                    ambiguous_cnv_loci=agg_z0.ambiguous_cnv_loci,
                    unambiguous_dels=agg_z0.unambiguous_dels,
                    has_del_ambiguity=agg_z0.has_del_ambiguity,
                    equal_copy_spans=agg_z0.equal_copy_spans,
                    non_preserved_ref_bp_ivs=agg_z0.non_preserved_ref_bp_ivs,
                    matched_1to1_ranks=agg_z0.matched_1to1_ranks,
                    internal_ins_ranks=agg_z0.internal_ins_ranks,
                    unmatched_ins_node_ids=agg_z0.unmatched_ins_node_ids,
                    optimal_score=agg_z0.optimal_score,
                    n_optimal_paths=agg_z0.n_optimal_paths,
                    replay_verified=agg_z0.replay_verified,
                    single_consumption_verified=agg_z0.single_consumption_verified,
                ),
                (pinned_full,),
            )

    # Phase 1: Provably mandatory disjoint-ID identical segment decomposition
    if _allow_mandatory_split and m_w > 0 and n_w > 0:
        b_lens_p1 = _compute_b_lens_local()
        m_segs = _find_mandatory_disjoint_segments(
            r_slice, b_slice, b_toks, q_toks, b_lens_p1
        )
        if m_segs:
            full_ref_cum_p1 = [0] * (m_w + 1)
            for idx_b, ln_b in enumerate(b_lens_p1):
                full_ref_cum_p1[idx_b + 1] = full_ref_cum_p1[idx_b] + ln_b
            full_min_hom_bp_p1 = min(19, full_ref_cum_p1[m_w])
            sub_scfg = _make_sub_scfg()
            full_prob = WindowProblem(
                ref_steps=tuple(r_slice),
                branch_steps=tuple(b_slice),
                nodes=graph.nodes,
                ref_rank_offset=r_lo_w,
                ref_bp_offset=ref_s_w,
            )
            if len(m_segs) == 1 and m_segs[0] == (0, m_w, 0, n_w):
                tot_seg_bp = full_ref_cum_p1[m_w]
                only_path = (
                    (
                        _TransitionEdge(
                            "STEP_MATCH",
                            0,
                            m_w,
                            0,
                            n_w,
                            (2 * tot_seg_bp, tot_seg_bp, 0, 0, 0, 0),
                        ),
                    ),
                )
                agg = _aggregate_compressed_path_projections(
                    prob=full_prob,
                    opt_score=(2 * tot_seg_bp, tot_seg_bp, 0, 0, 0, 0),
                    opt_paths=only_path,
                    ref_cum=full_ref_cum_p1,
                    cfg=sub_scfg,
                )
                return (
                    _SolvedContigWindow(
                        anc_l=anc_l_w,
                        anc_r=anc_r_w,
                        member_tdev_indices=kept_tup,
                        is_single_full_tdev=is_single_full,
                        win_has_mh=bool(mh_w),
                        fallback_reason=fb_reason,
                        unambiguous_cnvs=agg.unambiguous_cnvs,
                        subthreshold_cnvs=agg.subthreshold_cnvs,
                        ambiguous_cnv_loci=agg.ambiguous_cnv_loci,
                        unambiguous_dels=agg.unambiguous_dels,
                        has_del_ambiguity=agg.has_del_ambiguity,
                        equal_copy_spans=agg.equal_copy_spans,
                        non_preserved_ref_bp_ivs=agg.non_preserved_ref_bp_ivs,
                        matched_1to1_ranks=agg.matched_1to1_ranks,
                        internal_ins_ranks=agg.internal_ins_ranks,
                        unmatched_ins_node_ids=agg.unmatched_ins_node_ids,
                        optimal_score=agg.optimal_score,
                        n_optimal_paths=agg.n_optimal_paths,
                        replay_verified=agg.replay_verified,
                        single_consumption_verified=agg.single_consumption_verified,
                    ),
                    only_path,
                )

            # Build alternating sequence of subproblems and mandatory segments
            piece_options: list[tuple[tuple[_TransitionEdge, ...], ...]] = []
            piece_wins: list[tuple[_SolvedContigWindow, int]] = []
            all_pieces_complete = True
            prod_paths = 1
            max_stitch_paths = 64

            def _solve_subproblem_interval(
                sb_lo: int, sb_hi: int, sq_lo: int, sq_hi: int
            ) -> None:
                nonlocal all_pieces_complete, prod_paths
                sm = sb_hi - sb_lo
                sn = sq_hi - sq_lo
                if sm == 0 and sn == 0:
                    return
                if sm > 0 and sn == 0:
                    ep = (
                        _TransitionEdge(
                            "DEL", sb_lo, sb_hi, sq_lo, sq_lo, (0, 0, 0, 0, 0, -1)
                        ),
                    )
                    piece_options.append((ep,))
                    return
                if sm == 0 and sn > 0:
                    ep = (
                        _TransitionEdge(
                            "INS", sb_lo, sb_lo, sq_lo, sq_hi, (0, 0, 0, 0, 0, -1)
                        ),
                    )
                    piece_options.append((ep,))
                    piece_wins.append(
                        (
                            _SolvedContigWindow(
                                anc_l=anc_l_w + sb_lo,
                                anc_r=r_lo_w + sb_hi,
                                member_tdev_indices=kept_tup,
                                is_single_full_tdev=is_single_full,
                                win_has_mh=bool(mh_w),
                                fallback_reason=fb_reason,
                                internal_ins_ranks=(r_lo_w + sb_lo,),
                                unmatched_ins_node_ids=tuple(
                                    sorted(
                                        _slice_nids_str(b_slice[sq_lo:sq_hi])
                                    )
                                ),
                            ),
                            sq_lo,
                        )
                    )
                    return

                sub_prob = WindowProblem(
                    ref_steps=full_prob.ref_steps[sb_lo:sb_hi],
                    branch_steps=full_prob.branch_steps[sq_lo:sq_hi],
                    nodes=graph.nodes,
                    ref_rank_offset=r_lo_w + sb_lo,
                    ref_bp_offset=ref_s_w + full_ref_cum_p1[sb_lo],
                )
                sub_paths_out: tuple[tuple[_TransitionEdge, ...], ...] | None = None
                sub_ref_cum_p = [
                    v - full_ref_cum_p1[sb_lo]
                    for v in full_ref_cum_p1[sb_lo : sb_hi + 1]
                ]
                sub_pinned = _try_exact_zero_gap_pinned_path(
                    r_slice[sb_lo:sb_hi],
                    b_slice[sq_lo:sq_hi],
                    b_toks[sb_lo:sb_hi],
                    q_toks[sq_lo:sq_hi],
                    b_lens_p1[sb_lo:sb_hi],
                    sub_ref_cum_p,
                )
                if sub_pinned is not None:
                    sub_res_p = _aggregate_compressed_path_projections(
                        prob=sub_prob,
                        opt_score=_score_compressed_path(sub_pinned),
                        opt_paths=(sub_pinned,),
                        ref_cum=sub_ref_cum_p,
                        cfg=sub_scfg,
                    )
                    sub_paths_out = (_shift_compressed_path(sub_pinned, sb_lo, sq_lo),)
                    piece_wins.append(
                        (
                            _SolvedContigWindow(
                                anc_l=anc_l_w + sb_lo,
                                anc_r=r_lo_w + sb_hi,
                                member_tdev_indices=kept_tup,
                                is_single_full_tdev=is_single_full,
                                win_has_mh=bool(mh_w),
                                fallback_reason=None,
                                unambiguous_cnvs=sub_res_p.unambiguous_cnvs,
                                subthreshold_cnvs=sub_res_p.subthreshold_cnvs,
                                ambiguous_cnv_loci=sub_res_p.ambiguous_cnv_loci,
                                unambiguous_dels=sub_res_p.unambiguous_dels,
                                has_del_ambiguity=sub_res_p.has_del_ambiguity,
                                equal_copy_spans=sub_res_p.equal_copy_spans,
                                non_preserved_ref_bp_ivs=sub_res_p.non_preserved_ref_bp_ivs,
                                matched_1to1_ranks=sub_res_p.matched_1to1_ranks,
                                internal_ins_ranks=sub_res_p.internal_ins_ranks,
                                unmatched_ins_node_ids=sub_res_p.unmatched_ins_node_ids,
                            ),
                            sq_lo,
                        )
                    )
                elif (
                    sm <= sub_scfg.dag_max_steps_per_side
                    and sn <= sub_scfg.dag_max_steps_per_side
                    and (sm + 1) * (sn + 1) <= sub_scfg.dag_max_state_cells
                ):
                    sub_res, sub_paths_raw = _solve_window_dag_raw(
                        sub_prob, sub_scfg, min_hom_bp_override=full_min_hom_bp_p1
                    )
                    if sub_res.fallback_reason is None and sub_paths_raw is not None:
                        sub_paths_out = tuple(
                            _shift_compressed_path(p, sb_lo, sq_lo)
                            for p in sub_paths_raw
                        )
                        piece_wins.append(
                            (
                                _SolvedContigWindow(
                                    anc_l=anc_l_w + sb_lo,
                                    anc_r=r_lo_w + sb_hi,
                                    member_tdev_indices=kept_tup,
                                    is_single_full_tdev=is_single_full,
                                    win_has_mh=bool(mh_w),
                                    fallback_reason=None,
                                    unambiguous_cnvs=sub_res.unambiguous_cnvs,
                                    subthreshold_cnvs=sub_res.subthreshold_cnvs,
                                    ambiguous_cnv_loci=sub_res.ambiguous_cnv_loci,
                                    unambiguous_dels=sub_res.unambiguous_dels,
                                    has_del_ambiguity=sub_res.has_del_ambiguity,
                                    equal_copy_spans=sub_res.equal_copy_spans,
                                    non_preserved_ref_bp_ivs=sub_res.non_preserved_ref_bp_ivs,
                                    matched_1to1_ranks=sub_res.matched_1to1_ranks,
                                    internal_ins_ranks=sub_res.internal_ins_ranks,
                                    unmatched_ins_node_ids=sub_res.unmatched_ins_node_ids,
                                ),
                                sq_lo,
                            )
                        )
                    else:
                        sub_win_fb, sub_fb_paths = _solve_window_fallback_core(
                            r_slice=r_slice[sb_lo:sb_hi],
                            b_slice=b_slice[sq_lo:sq_hi],
                            anc_l_w=anc_l_w + sb_lo,
                            anc_r_w=r_lo_w + sb_hi,
                            kept_tup=kept_tup,
                            is_single_full=is_single_full,
                            mh_w=mh_w,
                            fb_reason=sub_res.fallback_reason or fb_reason,
                            graph=graph,
                            config=config,
                            _allow_mandatory_split=False,
                            _min_hom_bp_override=full_min_hom_bp_p1,
                        )
                        piece_wins.append((sub_win_fb, sq_lo))
                        if sub_fb_paths is not None:
                            sub_paths_out = tuple(
                                _shift_compressed_path(p, sb_lo, sq_lo)
                                for p in sub_fb_paths
                            )
                else:
                    sub_win_fb, sub_fb_paths = _solve_window_fallback_core(
                        r_slice=r_slice[sb_lo:sb_hi],
                        b_slice=b_slice[sq_lo:sq_hi],
                        anc_l_w=anc_l_w + sb_lo,
                        anc_r_w=r_lo_w + sb_hi,
                        kept_tup=kept_tup,
                        is_single_full=is_single_full,
                        mh_w=mh_w,
                        fb_reason=fb_reason,
                        graph=graph,
                        config=config,
                        _allow_mandatory_split=False,
                        _min_hom_bp_override=full_min_hom_bp_p1,
                    )
                    piece_wins.append((sub_win_fb, sq_lo))
                    if sub_fb_paths is not None:
                        sub_paths_out = tuple(
                            _shift_compressed_path(p, sb_lo, sq_lo)
                            for p in sub_fb_paths
                        )

                if sub_paths_out is None:
                    all_pieces_complete = False
                else:
                    prod_paths = min(
                        max_stitch_paths + 1, prod_paths * len(sub_paths_out)
                    )
                    piece_options.append(sub_paths_out)

            cur_b_p1 = 0
            cur_q_p1 = 0
            for seg_bs, seg_be, seg_qs, seg_qe in m_segs:
                _solve_subproblem_interval(cur_b_p1, seg_bs, cur_q_p1, seg_qs)
                seg_bp = full_ref_cum_p1[seg_be] - full_ref_cum_p1[seg_bs]
                seg_edge = _TransitionEdge(
                    "STEP_MATCH",
                    seg_bs,
                    seg_be,
                    seg_qs,
                    seg_qe,
                    (2 * seg_bp, seg_bp, 0, 0, 0, 0),
                )
                piece_options.append(((seg_edge,),))
                cur_b_p1, cur_q_p1 = seg_be, seg_qe
            _solve_subproblem_interval(cur_b_p1, m_w, cur_q_p1, n_w)

            if all_pieces_complete and prod_paths <= max_stitch_paths:
                stitched_paths = [
                    tuple(itertools.chain.from_iterable(parts))
                    for parts in itertools.product(*piece_options)
                ]
                opt_score_stitched = _score_compressed_path(stitched_paths[0])
                agg = _aggregate_compressed_path_projections(
                    prob=full_prob,
                    opt_score=opt_score_stitched,
                    opt_paths=stitched_paths,
                    ref_cum=full_ref_cum_p1,
                    cfg=sub_scfg,
                )
                return (
                    _SolvedContigWindow(
                        anc_l=anc_l_w,
                        anc_r=anc_r_w,
                        member_tdev_indices=kept_tup,
                        is_single_full_tdev=is_single_full,
                        win_has_mh=bool(mh_w),
                        fallback_reason=fb_reason,
                        unambiguous_cnvs=agg.unambiguous_cnvs,
                        subthreshold_cnvs=agg.subthreshold_cnvs,
                        ambiguous_cnv_loci=agg.ambiguous_cnv_loci,
                        unambiguous_dels=agg.unambiguous_dels,
                        has_del_ambiguity=agg.has_del_ambiguity,
                        equal_copy_spans=agg.equal_copy_spans,
                        non_preserved_ref_bp_ivs=agg.non_preserved_ref_bp_ivs,
                        matched_1to1_ranks=agg.matched_1to1_ranks,
                        internal_ins_ranks=agg.internal_ins_ranks,
                        unmatched_ins_node_ids=agg.unmatched_ins_node_ids,
                        optimal_score=agg.optimal_score,
                        n_optimal_paths=agg.n_optimal_paths,
                        replay_verified=agg.replay_verified,
                        single_consumption_verified=agg.single_consumption_verified,
                    ),
                    tuple(stitched_paths),
                )

            # Incomplete / >64 path stitching: keep independent proven CNVs, matched
            # ranks, and suspend whole-window DEL consensus.
            unamb_cnvs_p1: list[WindowCNVObservation] = []
            sub_cnvs_p1: list[WindowCNVObservation] = []
            ambig_loci_p1: set[CNVLocusKey] = set()
            matched_ranks_p1: set[int] = set()
            eq_spans_p1: set[tuple[int, int, tuple[tuple[str, str], ...], int]] = set()
            ins_ranks_p1: set[int] = set()
            unm_nids_p1: set[str] = set()
            stop_reasons_p1: list[str] = []
            unk_ref_spans_p1: list[tuple[int, int]] = []
            unk_q_spans_p1: list[tuple[int, int]] = []
            for pw, pw_sq_lo in piece_wins:
                unamb_cnvs_p1.extend(pw.unambiguous_cnvs)
                sub_cnvs_p1.extend(pw.subthreshold_cnvs)
                ambig_loci_p1.update(pw.ambiguous_cnv_loci)
                matched_ranks_p1.update(pw.matched_1to1_ranks)
                eq_spans_p1.update(pw.equal_copy_spans)
                ins_ranks_p1.update(pw.internal_ins_ranks)
                unm_nids_p1.update(pw.unmatched_ins_node_ids)
                stop_reasons_p1.extend(pw.fallback_stop_reasons)
                unk_ref_spans_p1.extend(pw.unknown_ref_rank_spans)
                for uq_s, uq_e in pw.unknown_query_rank_spans:
                    unk_q_spans_p1.append((pw_sq_lo + uq_s, pw_sq_lo + uq_e))
            if all_pieces_complete and prod_paths > max_stitch_paths:
                stop_reasons_p1.append("stitch_path_limit")
            for seg_bs, seg_be, _, _ in m_segs:
                matched_ranks_p1.update(range(r_lo_w + seg_bs, r_lo_w + seg_be))
                seg_len = seg_be - seg_bs
                seg_toks = tuple(
                    b_toks[ii] for ii in range(seg_bs, seg_be) if b_toks[ii] is not None
                )
                if len(seg_toks) == seg_len:
                    for st_r, en_r, p_r in primitive_runs(seg_toks):
                        if (en_r - st_r) % p_r == 0:
                            u_can = canonical_rotation(seg_toks[st_r : st_r + p_r])
                            eq_spans_p1.add(
                                (r_lo_w + seg_bs + st_r, r_lo_w + seg_bs + en_r, u_can, (en_r - st_r) // p_r)
                            )
            if unm_nids_p1 and eq_spans_p1:
                eq_spans_p1 = {
                    es for es in eq_spans_p1
                    if all(nid not in unm_nids_p1 for nid, _ in es[2])
                }
            unk_ref_merged_p1 = _merge_rank_spans(unk_ref_spans_p1)
            unk_q_merged_p1 = _merge_rank_spans(unk_q_spans_p1)
            if unk_ref_merged_p1:
                kept_unamb_p1: list[WindowCNVObservation] = []
                for o_p1 in unamb_cnvs_p1:
                    if _rank_span_overlaps(o_p1.r_lo, o_p1.r_hi, unk_ref_merged_p1):
                        ambig_loci_p1.add((o_p1.r_lo, o_p1.r_hi, o_p1.unit_tokens))
                    else:
                        kept_unamb_p1.append(o_p1)
                unamb_cnvs_p1 = kept_unamb_p1
                kept_sub_p1: list[WindowCNVObservation] = []
                for o_p1 in sub_cnvs_p1:
                    if _rank_span_overlaps(o_p1.r_lo, o_p1.r_hi, unk_ref_merged_p1):
                        ambig_loci_p1.add((o_p1.r_lo, o_p1.r_hi, o_p1.unit_tokens))
                    else:
                        kept_sub_p1.append(o_p1)
                sub_cnvs_p1 = kept_sub_p1
                eq_spans_p1 = {
                    es for es in eq_spans_p1
                    if not _rank_span_overlaps(es[0], es[1], unk_ref_merged_p1)
                }
                matched_ranks_p1 = {
                    r for r in matched_ranks_p1
                    if not _rank_span_overlaps(r, r + 1, unk_ref_merged_p1)
                }
            has_proven_p1 = bool(
                unamb_cnvs_p1 or sub_cnvs_p1 or matched_ranks_p1 or eq_spans_p1
            )
            return (
                _SolvedContigWindow(
                    anc_l=anc_l_w,
                    anc_r=anc_r_w,
                    member_tdev_indices=kept_tup,
                    is_single_full_tdev=is_single_full,
                    win_has_mh=bool(mh_w),
                    fallback_reason=fb_reason,
                    unambiguous_cnvs=tuple(sorted(unamb_cnvs_p1, key=lambda o: (o.r_lo, o.r_hi, o.unit_tokens))),
                    subthreshold_cnvs=tuple(sorted(sub_cnvs_p1, key=lambda o: (o.r_lo, o.r_hi, o.unit_tokens))),
                    ambiguous_cnv_loci=tuple(sorted(ambig_loci_p1)),
                    unambiguous_dels=(),
                    has_del_ambiguity=True,
                    equal_copy_spans=tuple(sorted(eq_spans_p1)),
                    non_preserved_ref_bp_ivs=((ref_s_w, ref_e_w),),
                    matched_1to1_ranks=tuple(sorted(matched_ranks_p1)),
                    internal_ins_ranks=tuple(sorted(ins_ranks_p1)),
                    unmatched_ins_node_ids=tuple(sorted(unm_nids_p1)),
                    solve_status="partial" if has_proven_p1 else "unresolved",
                    fallback_stop_reasons=tuple(dict.fromkeys(stop_reasons_p1)),
                    unknown_ref_bp_ivs=_rank_spans_to_bp_ivs(unk_ref_merged_p1),
                    unknown_ref_rank_spans=unk_ref_merged_p1,
                    unknown_query_rank_spans=unk_q_merged_p1,
                    del_consensus_suspended=True,
                ),
                None,
            )

    # Lyndon roots give base-maximal runs. For a whole-unit maximal
    # interval, each possible start is in the first period of such a run.
    # A simple aligned pair with private flanks has only one complete
    # phase, so no competing rotation can improve its graph coverage.
    b_runs = list(primitive_runs(b_toks))
    q_runs = list(primitive_runs(q_toks))
    single_phase = False
    if len(b_runs) == len(q_runs) == 1:
        bl, be, bp = b_runs[0]
        ql, qe, qp = q_runs[0]
        if (
            bp == qp
            and (be - bl) % bp == (qe - ql) % qp == 0
            and b_toks[bl : bl + bp] == q_toks[ql : ql + qp]
        ):
            unit_ids = _slice_nids_str(r_slice[bl : bl + bp])
            b_flank = _slice_nids_str(r_slice[:bl]) | _slice_nids_str(r_slice[be:])
            q_flank = _slice_nids_str(b_slice[:ql]) | _slice_nids_str(b_slice[qe:])
            single_phase = not (unit_ids & (b_flank | q_flank) or b_flank & q_flank)

    # A non-simple period p can otherwise materialize p phase tuples
    # of length p before the pair budget even sees a candidate. Refuse
    # an incomplete index rather than selecting a phase by iteration order.
    if not single_phase and sum(
        p * min(p, end - start - 2 * p + 1)
        for start, end, p in itertools.chain(b_runs, q_runs)
    ) > max(262_144, 8 * (m_w + n_w)):
        return (
            _SolvedContigWindow(
                anc_l=anc_l_w,
                anc_r=anc_r_w,
                member_tdev_indices=kept_tup,
                is_single_full_tdev=is_single_full,
                win_has_mh=bool(mh_w),
                fallback_reason=fb_reason,
                has_del_ambiguity=True,
                non_preserved_ref_bp_ivs=((ref_s_w, ref_e_w),) if ref_e_w > ref_s_w else (),
                unmatched_ins_node_ids=tuple(sorted(_slice_nids_str(b_slice))),
                solve_status="unresolved",
                fallback_stop_reasons=("phase_index_limit",),
                unknown_ref_bp_ivs=((ref_s_w, ref_e_w),) if ref_e_w > ref_s_w else (),
                unknown_ref_rank_spans=((r_lo_w, r_hi_w),),
                unknown_query_rank_spans=((0, n_w),),
                del_consensus_suspended=True,
            ),
            None,
        )

    Unit = tuple[tuple[str, str], ...]
    Run = tuple[int, int, int, Unit, Unit]

    def _enumerate_maximal_k2_runs(
        toks: Sequence[tuple[str, str] | None],
        runs: Sequence[tuple[int, int, int]],
    ) -> Iterator[Run]:
        for left, right, period in runs:
            phase_count = (
                1 if single_phase else min(period, right - left - 2 * period + 1)
            )
            for start in range(left, left + phase_count):
                copies = (right - start) // period
                # Partial steps are unique sentinels in primitive_runs.
                raw = tuple(toks[start : start + period])
                yield (
                    start,
                    start + copies * period,
                    copies,
                    raw,
                    canonical_rotation(raw),
                )

    b_groups_by_can: dict[Unit, list[_PhysicalRunGroup]] = collections.defaultdict(list)
    q_groups_by_can: dict[Unit, list[_PhysicalRunGroup]] = collections.defaultdict(list)
    b_k2_runs: list[Run] = []
    q_k2_runs: list[Run] = []
    q_seen_occ: set[tuple[int, int, Unit]] = set()

    for left, right, period in b_runs:
        phase_count = (
            1 if single_phase else min(period, right - left - 2 * period + 1)
        )
        phases_b: list[tuple[int, int, int, Unit]] = []
        can_u_b: Unit | None = None
        for start in range(left, left + phase_count):
            copies = (right - start) // period
            raw = tuple(b_toks[start : start + period])
            if can_u_b is None:
                can_u_b = canonical_rotation(raw)
            phases_b.append((start, start + copies * period, copies, raw))
            b_k2_runs.append((start, start + copies * period, copies, raw, can_u_b))
        if can_u_b is not None and phases_b:
            b_groups_by_can[can_u_b].append(
                _PhysicalRunGroup(
                    span_start=left,
                    span_end=right,
                    period=period,
                    phases=phases_b,
                )
            )

    for left, right, period in q_runs:
        phase_count = (
            1 if single_phase else min(period, right - left - 2 * period + 1)
        )
        phases_q: list[tuple[int, int, int, Unit]] = []
        can_u_q: Unit | None = None
        for start in range(left, left + phase_count):
            copies = (right - start) // period
            raw = tuple(q_toks[start : start + period])
            if can_u_q is None:
                can_u_q = canonical_rotation(raw)
            occ_q = (start, start + copies * period, copies, raw)
            phases_q.append(occ_q)
            q_seen_occ.add((start, start + copies * period, raw))
            q_k2_runs.append((start, start + copies * period, copies, raw, can_u_q))
        if can_u_q is not None and phases_q:
            q_groups_by_can[can_u_q].append(
                _PhysicalRunGroup(
                    span_start=left,
                    span_end=right,
                    period=period,
                    phases=phases_q,
                )
            )

    # For a one-copy match the phase must be identical. Index starts
    # once rather than scanning both slices for each distinct rotation.
    def _single_copies(
        toks: Sequence[tuple[str, str] | None], opposite_runs: Sequence[Run]
    ) -> Iterator[tuple[int, int, Unit, Unit]]:
        by_first = collections.defaultdict(list)
        for pos, token in enumerate(toks):
            by_first[token].append(pos)
        for raw, unit in sorted({(r[3], r[4]) for r in opposite_runs}):
            period = len(raw)
            for start in by_first.get(raw[0], ()):
                end = start + period
                if end > len(toks) or tuple(toks[start:end]) != raw:
                    continue
                if start >= period and tuple(toks[start - period : start]) == raw:
                    continue
                if end + period <= len(toks) and tuple(toks[end : end + period]) == raw:
                    continue
                yield start, end, raw, unit

    def _attach_single_copy(
        groups: list[_PhysicalRunGroup],
        start: int,
        end: int,
        raw: Unit,
    ) -> None:
        period = len(raw)
        occ = (start, end, 1, raw)
        for grp in groups:
            if (
                grp.period == period
                and grp.span_start <= start
                and end <= grp.span_end
            ):
                if occ not in grp.phases:
                    grp.phases.append(occ)
                return
        groups.append(
            _PhysicalRunGroup(
                span_start=start,
                span_end=end,
                period=period,
                phases=[occ],
            )
        )

    if not single_phase:
        for start, end, raw, unit in _single_copies(b_toks, q_k2_runs):
            _attach_single_copy(b_groups_by_can[unit], start, end, raw)
        for start, end, raw, unit in _single_copies(q_toks, b_k2_runs):
            if (start, end, raw) not in q_seen_occ:
                q_seen_occ.add((start, end, raw))
                _attach_single_copy(q_groups_by_can[unit], start, end, raw)

    # Split a query run at copy boundaries supported by reference loci.  Include
    # contiguous sums for internal loci and shifts for the net copy difference;
    # the latter lets competing placements of an expansion/contraction tie.
    max_unit_pairs = 4096
    max_macro_edges_gen = 512
    generation_budget = 65_536
    split_generation_unknown: set[tuple[tuple[str, str], ...]] = set()
    split_stop_reason_by_can: dict[tuple[tuple[str, str], ...], str] = {}
    deferred_split_units: list[
        tuple[
            Unit,
            set[str],
            tuple[tuple[int, int, int, Unit], ...],
            tuple[tuple[int, int, int, Unit], ...],
        ]
    ] = []

    def _disjoint_groups(
        groups: Sequence[_PhysicalRunGroup],
    ) -> list[_PhysicalRunGroup]:
        end = -1
        picked: list[_PhysicalRunGroup] = []
        for grp in sorted(groups, key=lambda g: (g.span_end, g.span_start)):
            if grp.span_start >= end:
                picked.append(grp)
                end = grp.span_end
        return picked

    def _slice_has_unit_nid_outside(
        steps_seq: Sequence[Step],
        toks_seq: Sequence[tuple[str, str] | None],
        unit_nids: set[str],
        covered_spans: Sequence[tuple[int, int]],
    ) -> bool:
        for idx, tok in enumerate(toks_seq):
            if any(lo <= idx < hi for lo, hi in covered_spans):
                continue
            nid = tok[0] if tok is not None else steps_seq[idx].node_id
            if nid in unit_nids:
                return True
        return False

    b_occs_by_can: dict[
        Unit, list[tuple[int, int, int, Unit]]
    ] = {}
    q_occs_by_can: dict[
        Unit, list[tuple[int, int, int, Unit]]
    ] = {}
    b_split_by_can: dict[Unit, set[tuple[int, int, Unit]]] = {}
    for can_u, b_groups in b_groups_by_can.items():
        b_sorted = sorted(b_groups, key=lambda g: (g.span_start, g.span_end))
        q_groups = q_groups_by_can.get(can_u)
        if not q_groups:
            b_occs_by_can[can_u] = [ph for grp in b_sorted for ph in grp.phases]
            continue
        q_sorted = sorted(q_groups, key=lambda g: (g.span_start, g.span_end))

        p_l = len(can_u)
        unit_nids = {nid for nid, _ in can_u}
        # Aligned clean-boundary phase dominance: when every occurrence of
        # `unit_nids` in both B and Q lies in mutually disjoint full-step runs
        # of exact period multiple and identical starting rotation `raw0`, any
        # rotated interior phase leaves matching prefixes/suffixes inside the
        # same run and is dominated by `raw0` (or equivalent STEP_MATCHes).
        all_aligned_single_phase = False
        if p_l >= 2:
            b_disjoint_ok = all(
                b_sorted[i].span_end <= b_sorted[i + 1].span_start
                for i in range(len(b_sorted) - 1)
            )
            q_disjoint_ok = all(
                q_sorted[i].span_end <= q_sorted[i + 1].span_start
                for i in range(len(q_sorted) - 1)
            )
            if (
                b_disjoint_ok
                and q_disjoint_ok
                and all((g.span_end - g.span_start) % p_l == 0 for g in b_sorted)
                and all((g.span_end - g.span_start) % p_l == 0 for g in q_sorted)
            ):
                raw0 = tuple(
                    b_toks[b_sorted[0].span_start : b_sorted[0].span_start + p_l]
                )
                if (
                    all(
                        tuple(b_toks[g.span_start : g.span_start + p_l]) == raw0
                        for g in b_sorted
                    )
                    and all(
                        tuple(q_toks[g.span_start : g.span_start + p_l]) == raw0
                        for g in q_sorted
                    )
                    and not _slice_has_unit_nid_outside(
                        r_slice,
                        b_toks,
                        unit_nids,
                        [(g.span_start, g.span_end) for g in b_sorted],
                    )
                    and not _slice_has_unit_nid_outside(
                        b_slice,
                        q_toks,
                        unit_nids,
                        [(g.span_start, g.span_end) for g in q_sorted],
                    )
                ):
                    all_aligned_single_phase = True
                    for g in b_sorted:
                        g.phases = [ph for ph in g.phases if ph[0] == g.span_start]
                    for g in q_sorted:
                        g.phases = [ph for ph in g.phases if ph[0] == g.span_start]

        b_list = [ph for grp in b_sorted for ph in grp.phases]
        b_seen_occ: set[tuple[int, int, Unit]] = {
            (s_i, e_i, raw_b_u) for s_i, e_i, _, raw_b_u in b_list
        }
        b_occs_by_can[can_u] = b_list
        q_list = [ph for grp in q_sorted for ph in grp.phases]
        q_occs_by_can[can_u] = q_list

        b_disjoint = _disjoint_groups(b_sorted)
        b_loci = len(b_disjoint)
        q_disjoint = _disjoint_groups(q_sorted)
        q_loci = len(q_disjoint)
        has_extra_b_unit = _slice_has_unit_nid_outside(
            r_slice,
            b_toks,
            unit_nids,
            [(g.span_start, g.span_end) for g in b_disjoint],
        )
        has_extra_q_unit = _slice_has_unit_nid_outside(
            b_slice,
            q_toks,
            unit_nids,
            [(g.span_start, g.span_end) for g in q_disjoint],
        )

        # 1. Split query runs at reference-supported boundaries when multiple
        #    reference loci (or extra out-of-run unit steps) compete for Q.
        extra_q: list[tuple[int, int, int, Unit]] = []
        q_split_over_budget = False
        if b_loci >= 2 or (b_loci >= 1 and has_extra_b_unit):
            if len(b_list) ** 2 * len(q_list) > max_unit_pairs:
                q_split_over_budget = True
            else:
                is_clean_2to1 = False
                if (
                    b_loci == 2
                    and len(b_sorted) == 2
                    and len(q_sorted) == 1
                    and b_sorted[0].span_end <= b_sorted[1].span_start
                    and (b_sorted[0].span_end - b_sorted[0].span_start) % p_l == 0
                    and (b_sorted[1].span_end - b_sorted[1].span_start) % p_l == 0
                    and (q_sorted[0].span_end - q_sorted[0].span_start) % p_l == 0
                ):
                    bg0, bg1 = b_sorted
                    qg0 = q_sorted[0]
                    if all_aligned_single_phase or (
                        not _slice_has_unit_nid_outside(
                            r_slice,
                            b_toks,
                            unit_nids,
                            ((bg0.span_start, bg0.span_end), (bg1.span_start, bg1.span_end)),
                        )
                        and not _slice_has_unit_nid_outside(
                            b_slice,
                            q_toks,
                            unit_nids,
                            ((qg0.span_start, qg0.span_end),),
                        )
                    ):
                        is_clean_2to1 = True

                allow_internal_q = (
                    False
                    if is_clean_2to1
                    else (
                        b_loci >= 3
                        or (b_loci >= 2 and (q_loci >= 2 or has_extra_b_unit))
                    )
                )
                if is_clean_2to1:
                    a_counts = {ph[2] for ph in b_sorted[0].phases}
                    b_counts = {ph[2] for ph in b_sorted[1].phases}
                else:
                    counts = [max(ph[2] for ph in grp.phases) for grp in b_disjoint]
                    min_counts = [min(ph[2] for ph in grp.phases) for grp in b_disjoint]
                    total_max = sum(counts)
                    total_min = sum(min_counts)
                    total_q = sum(max(ph[2] for ph in grp.phases) for grp in q_disjoint)

                for s_j, e_j, k_j, raw_q_u in q_list:
                    if k_j < 2:
                        continue
                    if b_loci < 2:
                        n_extra_b_u = sum(
                            1
                            for ii_x, tk_x in enumerate(b_toks)
                            if not any(g.span_start <= ii_x < g.span_end for g in b_disjoint)
                            and (
                                (tk_x[0] if tk_x is not None else r_slice[ii_x].node_id)
                                in unit_nids
                            )
                        )
                        lim_x = min(k_j, n_extra_b_u + 1)
                        boundaries = set(range(0, lim_x + 1)) | set(
                            range(max(0, k_j - lim_x), k_j + 1)
                        )
                        allow_int_here = False
                    elif is_clean_2to1:
                        # For clean disjoint 2->1 splits (`x` left, `k_j - x` right), every
                        # score term and CNV/threshold boundary is piecewise linear between
                        # `{0, 1, 2, a_cnts, k_j - b_cnts, k_j - 2, k_j - 1, k_j}` and +-1
                        # neighbors; internal segments are impossible because no non-unit
                        # separator exists inside the single query run.
                        pivots = (
                            {0, 1, 2, k_j - 2, k_j - 1, k_j}
                            | a_counts
                            | {k_j - bc for bc in b_counts}
                        )
                        boundaries = {0, k_j}
                        for pivot in pivots:
                            boundaries.update(
                                x for x in (pivot - 1, pivot, pivot + 1) if 0 < x < k_j
                            )
                        allow_int_here = False
                    else:
                        allow_int_here = allow_internal_q
                        q_other = max(0, total_q - k_j)
                        lo_shift = min(0, k_j - total_max) - q_other
                        hi_shift = max(0, k_j + q_other - total_min)
                        if k_j <= 2 * len(counts) + 2:
                            boundaries = set(range(k_j + 1))
                        elif (hi_shift - lo_shift + 1) * len(counts) ** 2 > max_unit_pairs:
                            q_split_over_budget = True
                            break
                        else:
                            boundaries = {0, 1, k_j - 1, k_j}
                            for a in range(len(counts)):
                                subtotal = 0
                                for count in counts[a:]:
                                    subtotal += count
                                    for shift in range(lo_shift, hi_shift + 1):
                                        value = subtotal + shift
                                        if 0 < value < k_j:
                                            boundaries.update((value, k_j - value))
                    points = sorted(boundaries)
                    n_points = len(points)
                    pairs = (
                        n_points * (n_points - 1) // 2 - 1
                        if allow_int_here
                        else 2 * (n_points - 2)
                    )
                    if (pairs + len(extra_q) + len(q_list)) * len(b_list) > max_unit_pairs:
                        q_split_over_budget = True
                        break
                    for idx, left in enumerate(points[:-1]):
                        ends = points[idx + 1 :] if allow_int_here or left == 0 else (k_j,)
                        for right in ends:
                            if left == 0 and right == k_j:
                                continue
                            qs, qe = s_j + left * p_l, s_j + right * p_l
                            if (qs, qe, raw_q_u) not in q_seen_occ:
                                q_seen_occ.add((qs, qe, raw_q_u))
                                extra_q.append((qs, qe, right - left, raw_q_u))

        # 2. Symmetric EQUAL-only B-run splitting when multiple Q loci (or
        #    out-of-run Q steps) partition a B run into exact EQUAL sub-runs.
        #    Split pieces are strictly marked non-maximal (`b_split_by_can`)
        #    so they ONLY ever produce EQUAL edges, never TANDEM_CNV edges.
        extra_b: list[tuple[int, int, int, Unit]] = []
        b_splits_u: set[tuple[int, int, Unit]] = set()
        b_split_over_budget = False
        if not q_split_over_budget and (
            q_loci >= 2 or (q_loci >= 1 and has_extra_q_unit)
        ):
            if (len(q_list) + len(extra_q)) ** 2 * len(b_list) > max_unit_pairs:
                b_split_over_budget = True
            else:
                counts_q = [max(ph[2] for ph in grp.phases) for grp in q_disjoint]
                min_counts_q = [min(ph[2] for ph in grp.phases) for grp in q_disjoint]
                total_max_q = sum(counts_q)
                total_min_q = sum(min_counts_q)
                total_b_all = sum(max(ph[2] for ph in grp.phases) for grp in b_disjoint)
                allow_internal_b = (q_loci >= 3) or (
                    q_loci >= 2 and (b_loci >= 2 or has_extra_q_unit)
                )
                for s_i, e_i, k_i, raw_b_u in b_list:
                    if k_i < 2:
                        continue
                    if q_loci < 2:
                        n_extra_q_u = sum(
                            1
                            for jj_x, tk_x in enumerate(q_toks)
                            if not any(g.span_start <= jj_x < g.span_end for g in q_disjoint)
                            and (
                                (tk_x[0] if tk_x is not None else b_slice[jj_x].node_id)
                                in unit_nids
                            )
                        )
                        lim_qx = min(k_i, n_extra_q_u + 1)
                        boundaries_b = set(range(0, lim_qx + 1)) | set(
                            range(max(0, k_i - lim_qx), k_i + 1)
                        )
                        allow_int_b_here = False
                    else:
                        allow_int_b_here = allow_internal_b
                        b_other = max(0, total_b_all - k_i)
                        lo_b = min(0, k_i - total_max_q) - b_other
                        hi_b = max(0, k_i + b_other - total_min_q)
                        if k_i <= 2 * len(counts_q) + 2:
                            boundaries_b = set(range(k_i + 1))
                        elif (hi_b - lo_b + 1) * len(counts_q) ** 2 > max_unit_pairs:
                            b_split_over_budget = True
                            break
                        else:
                            boundaries_b = {0, 1, k_i - 1, k_i}
                            for a in range(len(counts_q)):
                                subtotal = 0
                                for count in counts_q[a:]:
                                    subtotal += count
                                    for shift in range(lo_b, hi_b + 1):
                                        value = subtotal + shift
                                        if 0 < value < k_i:
                                            boundaries_b.update((value, k_i - value))
                    points_b = sorted(boundaries_b)
                    n_points_b = len(points_b)
                    pairs_b = (
                        n_points_b * (n_points_b - 1) // 2 - 1
                        if allow_int_b_here
                        else 2 * (n_points_b - 2)
                    )
                    if (pairs_b + len(extra_b) + len(b_list)) * (len(q_list) + len(extra_q)) > max_unit_pairs:
                        b_split_over_budget = True
                        break
                    for idx, left in enumerate(points_b[:-1]):
                        ends = (
                            points_b[idx + 1 :]
                            if allow_int_b_here or left == 0
                            else (k_i,)
                        )
                        for right in ends:
                            if left == 0 and right == k_i:
                                continue
                            bs, be = s_i + left * p_l, s_i + right * p_l
                            occ_b = (bs, be, raw_b_u)
                            if occ_b not in b_seen_occ:
                                b_seen_occ.add(occ_b)
                                extra_b.append((bs, be, right - left, raw_b_u))
                                b_splits_u.add(occ_b)

        split_pair_cnt = (len(b_list) + len(extra_b)) * (len(q_list) + len(extra_q))
        if q_split_over_budget or b_split_over_budget:
            split_generation_unknown.add(can_u)
            split_stop_reason_by_can[can_u] = "unit_pair_limit"
        elif (extra_q or extra_b) and split_pair_cnt > max_macro_edges_gen:
            unsplit_pair_cnt = len(b_list) * len(q_list)
            if unsplit_pair_cnt <= min(max_unit_pairs, max_macro_edges_gen):
                deferred_split_units.append(
                    (can_u, unit_nids, tuple(b_list), tuple(q_list))
                )
            else:
                split_generation_unknown.add(can_u)
                split_stop_reason_by_can[can_u] = (
                    "unit_pair_limit"
                    if unsplit_pair_cnt > max_unit_pairs
                    else "split_edge_limit"
                )
        else:
            if extra_q:
                q_list.extend(extra_q)
            if extra_b:
                b_list.extend(extra_b)
                b_split_by_can[can_u] = b_splits_u

    # Macro-edge tuple:
    # (i1, i2, j1, j2, kind, can_u, u_bp, k_ref, k_alt, base_sc_6, rot_shift)
    MacroEdge = tuple[
        int,
        int,
        int,
        int,
        Literal["SV_CNV", "SUB_CNV", "EQUAL", "STEP", "INV_STEP"],
        tuple[tuple[str, str], ...],
        int,
        int,
        int,
        ScoreTuple,
        int,
    ]
    macro_edges: list[MacroEdge] = []
    step_overlaps: set[tuple[int, int, int, int]] = set()
    eq_diag_cells: set[tuple[int, int]] = set()
    multi_locus_single_step_pairs: set[tuple[int, int]] = set()
    # Bound the Cartesian product before constructing any macro edges.
    # Unbuilt products are unknown regions, not evidence for a particular path.
    generation_unknown: list[tuple[int, int, int, int]] = []
    generation_ambiguous: set[CNVLocusKey] = set()
    gen_stop_reasons: list[str] = []

    def _node_bounds(
        steps_seq: Sequence[Step],
    ) -> dict[str, tuple[int, int]]:
        bounds: dict[str, tuple[int, int]] = {}
        if isinstance(steps_seq, LazyStepTuple):
            for pos, code in enumerate(steps_seq._codes.tolist()):
                nid = str(abs(code))
                bounds[nid] = (bounds.get(nid, (pos, pos))[0], pos)
        else:
            for pos, st in enumerate(steps_seq):
                nid = st.node_id
                bounds[nid] = (bounds.get(nid, (pos, pos))[0], pos)
        return bounds

    b_bounds = _node_bounds(r_slice)
    q_bounds = _node_bounds(b_slice)
    # Fund smaller independent products first, using the canonical unit
    # as a deterministic tie breaker.
    for can_u, b_list in sorted(
        b_occs_by_can.items(),
        key=lambda item: (len(item[1]) * len(q_occs_by_can.get(item[0], ())), item[0]),
    ):
        q_list = q_occs_by_can.get(can_u)
        if not q_list:
            continue
        pair_cost = len(b_list) * len(q_list)
        if can_u in split_generation_unknown or pair_cost > min(
            max_unit_pairs, generation_budget
        ):
            if can_u in split_generation_unknown:
                gen_stop_reasons.append(
                    split_stop_reason_by_can.get(can_u, "unit_pair_limit")
                )
            elif pair_cost > max_unit_pairs:
                gen_stop_reasons.append("unit_pair_limit")
            else:
                gen_stop_reasons.append("generation_budget")
            generation_ambiguous.update(
                (r_lo_w + x[0], r_lo_w + x[1], can_u) for x in b_list
            )
            generation_unknown.append(
                (
                    min(x[0] for x in b_list),
                    max(x[1] for x in b_list),
                    min(x[0] for x in q_list),
                    max(x[1] for x in q_list),
                )
            )
            continue
        generation_budget -= pair_cost
        u_bp = _unit_bp_local(can_u)
        unit_nids = {nid for nid, _ in can_u}
        first_b_u = min(b_bounds[nid][0] for nid in unit_nids)
        last_b_u = max(b_bounds[nid][1] for nid in unit_nids)
        first_q_u = min(q_bounds[nid][0] for nid in unit_nids)
        last_q_u = max(q_bounds[nid][1] for nid in unit_nids)

        b_splits_u = b_split_by_can.get(can_u, set())
        for i1, i2, k_ref, raw_b in b_list:
            b_has_left = first_b_u < i1
            b_has_right = last_b_u >= i2
            is_maximal_b = (i1, i2, raw_b) not in b_splits_u
            for j1, j2, k_alt, raw_q in q_list:
                if k_ref == k_alt:
                    if raw_b != raw_q:
                        if is_maximal_b:
                            shift = _find_rotation_shift(raw_b, raw_q)
                            if shift > 0:
                                for r_off, q_off in ((shift, 0), (0, len(raw_b) - shift)):
                                    length = i2 - i1 - max(r_off, q_off)
                                    if length > 0:
                                        r_start, q_start = i1 + r_off, j1 + q_off
                                        step_overlaps.add(
                                            (r_start, r_start + length, q_start, q_start + length)
                                        )
                        continue
                    if k_ref == 1 and len(can_u) == 1:
                        if len(b_list) >= 2:
                            multi_locus_single_step_pairs.add((i1, j1))
                        continue
                    sc6_eq: ScoreTuple = (2 * k_ref * u_bp, k_ref * u_bp, 0, 0, 0, 0)
                    if i2 - i1 == j2 - j1 and (i2 - i1) <= 256:
                        for d_off in range(i2 - i1):
                            eq_diag_cells.add((i1 + d_off, j1 + d_off))
                    macro_edges.append(
                        (i1, i2, j1, j2, "EQUAL", can_u, u_bp, k_ref, k_alt, sc6_eq, 0)
                    )
                    continue
                if not is_maximal_b:
                    continue
                if max(k_ref, k_alt) < 2:
                    continue
                if min(k_ref, k_alt) == 1 and raw_b != raw_q:
                    continue
                if not b_has_left and first_q_u < j1:
                    continue
                if not b_has_right and last_q_u >= j2:
                    continue
                r_sh_m = _find_rotation_shift(raw_b, raw_q)
                if r_sh_m < 0:
                    continue
                is_sv = abs(k_alt - k_ref) * u_bp >= config.min_sv_len
                e_kind: Literal["SV_CNV", "SUB_CNV", "EQUAL", "STEP", "INV_STEP"] = (
                    "SV_CNV" if is_sv else "SUB_CNV"
                )
                tot_bp = (k_ref + k_alt) * u_bp
                sc6_cnv: ScoreTuple = (tot_bp, min(k_ref, k_alt) * u_bp, 0, 0, tot_bp, -1)
                macro_edges.append(
                    (i1, i2, j1, j2, e_kind, can_u, u_bp, k_ref, k_alt, sc6_cnv, r_sh_m)
                )

    for i1, i2, j1, j2 in sorted(step_overlaps):
        bp = (
            graph.ref_step_ranges[r_lo_w + i2 - 1][1]
            - graph.ref_step_ranges[r_lo_w + i1][0]
        )
        macro_edges.append(
            (i1, i2, j1, j2, "STEP", (), bp, 1, 1, (2 * bp, bp, 0, 0, 0, 0), 0)
        )

    # Add shared 1-to-1 STEP_MATCH and opposite-orient INV_STEP_MATCH candidates
    # within budget and track high-multiplicity tokens for post-solve verification.
    deferred_step_tokens: list[tuple[tuple[str, str], list[int], list[int]]] = []
    b_pos_by_tok: dict[tuple[str, str], list[int]] = collections.defaultdict(list)
    q_pos_by_tok: dict[tuple[str, str], list[int]] = collections.defaultdict(list)
    b_pos_by_nid_or: dict[str, tuple[list[int], list[int]]] = {}
    q_pos_by_nid_or: dict[str, tuple[list[int], list[int]]] = {}
    for ii, tk_b in enumerate(b_toks):
        if tk_b is not None:
            b_pos_by_tok[tk_b].append(ii)
            ent_b = b_pos_by_nid_or.setdefault(tk_b[0], ([], []))
            ent_b[0 if tk_b[1] == "+" else 1].append(ii)
    for jj, tk_q in enumerate(q_toks):
        if tk_q is not None:
            if tk_q in b_pos_by_tok:
                q_pos_by_tok[tk_q].append(jj)
            if tk_q[0] in b_pos_by_nid_or:
                ent_q = q_pos_by_nid_or.setdefault(tk_q[0], ([], []))
                ent_q[0 if tk_q[1] == "+" else 1].append(jj)

    added_step_pairs: set[tuple[int, int]] = set()
    max_macro_edges = 512
    step_edge_budget = min(256, max(16, max_macro_edges - len(macro_edges)))
    for pair_cnt, tk_s, b_ps, q_ps in sorted(
        (
            (len(b_pos_by_tok[tk]) * len(q_pos_by_tok[tk]), tk, b_pos_by_tok[tk], q_pos_by_tok[tk])
            for tk in q_pos_by_tok
        ),
        key=lambda item: (item[0], item[1]),
    ):
        if pair_cnt <= min(step_edge_budget, generation_budget):
            st_bp = _unit_bp_local((tk_s,))
            generation_budget -= pair_cnt
            for ii in b_ps:
                for jj in q_ps:
                    if (ii, jj) not in eq_diag_cells:
                        added_step_pairs.add((ii, jj))
                        macro_edges.append(
                            (
                                ii,
                                ii + 1,
                                jj,
                                jj + 1,
                                "STEP",
                                (tk_s,),
                                st_bp,
                                1,
                                1,
                                (2 * st_bp, st_bp, 0, 0, 0, 0),
                                0,
                            )
                        )
                        step_edge_budget -= 1
        else:
            deferred_step_tokens.append((tk_s, b_ps, q_ps))
    for ii, jj in sorted(multi_locus_single_step_pairs):
        if (ii, jj) not in added_step_pairs and (ii, jj) not in eq_diag_cells:
            tk_m = b_toks[ii]
            assert tk_m is not None
            st_bp = _unit_bp_local((tk_m,))
            macro_edges.append(
                (
                    ii,
                    ii + 1,
                    jj,
                    jj + 1,
                    "STEP",
                    (tk_m,),
                    st_bp,
                    1,
                    1,
                    (2 * st_bp, st_bp, 0, 0, 0, 0),
                    0,
                )
            )

    # Opposite-orientation INV_STEP_MATCH candidates (scored on S3 = 2 * L)
    deferred_inv_tokens: list[tuple[str, list[int], list[int]]] = []
    inv_edge_budget = min(256, max(16, max_macro_edges - len(macro_edges)))
    inv_candidates: list[tuple[int, str, list[int], list[int], tuple[tuple[list[int], list[int]], ...]]] = []
    for nid_i in sorted(q_pos_by_nid_or):
        b_p, b_m = b_pos_by_nid_or[nid_i]
        q_p, q_m = q_pos_by_nid_or[nid_i]
        pc_i = len(b_p) * len(q_m) + len(b_m) * len(q_p)
        if pc_i > 0:
            inv_candidates.append(
                (pc_i, nid_i, b_p + b_m, q_p + q_m, ((b_p, q_m), (b_m, q_p)))
            )
    inv_candidates.sort(key=lambda item: (item[0], item[1]))
    for pc_i, nid_i, all_b_i, all_q_i, opp_pairs_list in inv_candidates:
        if pc_i <= min(inv_edge_budget, generation_budget):
            st_bp_i = _unit_bp_local(((nid_i, "+"),))
            generation_budget -= pc_i
            inv_edge_budget -= pc_i
            sc6_inv: ScoreTuple = (0, 0, 2 * st_bp_i, 0, 0, 0)
            for b_list_o, q_list_o in opp_pairs_list:
                for ii in b_list_o:
                    for jj in q_list_o:
                        macro_edges.append(
                            (
                                ii,
                                ii + 1,
                                jj,
                                jj + 1,
                                "INV_STEP",
                                ((nid_i, "+"),),
                                st_bp_i,
                                1,
                                1,
                                sc6_inv,
                                0,
                            )
                        )
        else:
            deferred_inv_tokens.append((nid_i, all_b_i, all_q_i))

    # Canonicalize overlapping/touching EQUAL & STEP edges on each diagonal into
    # non-overlapping elementary segments at all active row/col breakpoints so every
    # competing diagonal entry/exit is reachable without duplicate diagonal paths.
    b_lens_p2 = _compute_b_lens_local()
    ref_cum_p2 = [0] * (m_w + 1)
    for idx_r_p2, ln_r_p2 in enumerate(b_lens_p2):
        ref_cum_p2[idx_r_p2 + 1] = ref_cum_p2[idx_r_p2] + ln_r_p2

    non_diag_macro: list[MacroEdge] = []
    diag_by_offset: dict[int, list[tuple[int, int]]] = collections.defaultdict(list)
    row_cuts: set[int] = {0, m_w}
    col_cuts: set[int] = {0, n_w}
    for me in macro_edges:
        if me[4] in ("EQUAL", "STEP"):
            diag_by_offset[me[0] - me[2]].append((me[0], me[1]))
        else:
            non_diag_macro.append(me)
        row_cuts.add(me[0])
        row_cuts.add(me[1])
        col_cuts.add(me[2])
        col_cuts.add(me[3])
    if diag_by_offset:
        canon_diag_macro: list[MacroEdge] = []
        for d_off, iv_list in sorted(diag_by_offset.items()):
            iv_list.sort()
            merged_d: list[tuple[int, int]] = []
            for s_iv, e_iv in iv_list:
                if merged_d and s_iv <= merged_d[-1][1]:
                    merged_d[-1] = (merged_d[-1][0], max(merged_d[-1][1], e_iv))
                else:
                    merged_d.append((s_iv, e_iv))
            cuts_d = sorted(row_cuts | {c + d_off for c in col_cuts})
            for u_s, u_e in merged_d:
                pos_c = bisect.bisect_right(cuts_d, u_s)
                cur_c = u_s
                while pos_c < len(cuts_d) and cuts_d[pos_c] < u_e:
                    nxt_c = cuts_d[pos_c]
                    if nxt_c > cur_c:
                        seg_bp = ref_cum_p2[nxt_c] - ref_cum_p2[cur_c]
                        tk_seg = (
                            (b_toks[cur_c],)
                            if (nxt_c - cur_c == 1 and b_toks[cur_c] is not None)
                            else ()
                        )
                        canon_diag_macro.append(
                            (
                                cur_c,
                                nxt_c,
                                cur_c - d_off,
                                nxt_c - d_off,
                                "STEP",
                                tk_seg,  # type: ignore[arg-type]
                                seg_bp,
                                1,
                                1,
                                (2 * seg_bp, seg_bp, 0, 0, 0, 0),
                                0,
                            )
                        )
                        cur_c = nxt_c
                    pos_c += 1
                if cur_c < u_e:
                    seg_bp = ref_cum_p2[u_e] - ref_cum_p2[cur_c]
                    tk_seg = (
                        (b_toks[cur_c],)
                        if (u_e - cur_c == 1 and b_toks[cur_c] is not None)
                        else ()
                    )
                    canon_diag_macro.append(
                        (
                            cur_c,
                            u_e,
                            cur_c - d_off,
                            u_e - d_off,
                            "STEP",
                            tk_seg,  # type: ignore[arg-type]
                            seg_bp,
                            1,
                            1,
                            (2 * seg_bp, seg_bp, 0, 0, 0, 0),
                            0,
                        )
                    )
        macro_edges = non_diag_macro + canon_diag_macro

    q_cum_rel: list[int] | None = None

    def _ensure_q_cum_rel() -> list[int]:
        nonlocal q_cum_rel
        if q_cum_rel is None:
            q_cum_rel = [0] * (n_w + 1)
            if (
                isinstance(b_slice, LazyStepTuple)
                and graph._node_lens is not None
            ):
                qc_abs = np.abs(b_slice._codes)
                if n_w == 0 or int(qc_abs.max()) < int(
                    graph._node_lens.shape[0]
                ):
                    q_lens_arr = graph._node_lens[qc_abs]
                    acc_q = 0
                    for idx_q, ln_q in enumerate(q_lens_arr.tolist()):
                        acc_q += int(ln_q)
                        q_cum_rel[idx_q + 1] = acc_q
                    return q_cum_rel
            acc_q = 0
            for idx_q, st_q in enumerate(b_slice):
                acc_q += _step_bp_len(st_q, graph.nodes)
                q_cum_rel[idx_q + 1] = acc_q
        return q_cum_rel

    b_seq_up_win: str | None = None
    br_seq_up_win: str | None = None
    min_hom_bp_win = (
        _min_hom_bp_override
        if _min_hom_bp_override is not None
        else min(19, max(0, ref_e_w - ref_s_w))
    )

    def _ensure_win_seqs() -> tuple[str, str]:
        nonlocal b_seq_up_win, br_seq_up_win
        if b_seq_up_win is None:
            ref_seq_attr = getattr(graph, "ref_seq", None)
            if ref_seq_attr is not None:
                b_seq_up_win = ref_seq_attr[ref_s_w:ref_e_w].upper()
            else:
                b_seq_up_win = spell_steps(r_slice, graph.nodes).upper()
        if br_seq_up_win is None:
            br_seq_up_win = spell_steps(b_slice, graph.nodes).upper()
        return b_seq_up_win, br_seq_up_win

    def _cnv_observation(edge: MacroEdge) -> WindowCNVObservation:
        i1, i2, _, _, kind, unit, unit_bp, k_ref, k_alt, _, _ = edge
        return WindowCNVObservation(
            r_lo=r_lo_w + i1,
            r_hi=r_lo_w + i2,
            unit_tokens=unit,
            unit_bp=unit_bp,
            k_ref=k_ref,
            k_alt=k_alt,
            is_sv_cnv=kind == "SV_CNV",
        )

    def _macro_to_transition(edge: MacroEdge) -> _TransitionEdge:
        i1, i2, j1, j2, ek, can_u, u_bp, k_ref, k_alt, sc6, r_sh = edge
        if ek in ("EQUAL", "STEP"):
            return _TransitionEdge("STEP_MATCH", i1, i2, j1, j2, sc6)
        if ek == "INV_STEP":
            return _TransitionEdge("INV_STEP_MATCH", i1, i2, j1, j2, sc6)
        return _TransitionEdge(
            kind="TANDEM_CNV",
            i1=i1,
            i2=i2,
            j1=j1,
            j2=j2,
            base_score=sc6,
            unit_tokens=can_u,
            unit_bp=u_bp,
            k_ref=k_ref,
            k_alt=k_alt,
            rot_shift=r_sh,
            is_sv_cnv=(ek == "SV_CNV"),
        )

    def _extract_incomplete_observables(
        edges_or_t: Sequence[MacroEdge | _TransitionEdge],
    ) -> tuple[
        dict[CNVLocusKey, WindowCNVObservation],
        set[tuple[int, int, tuple[tuple[str, str], ...], int]],
        list[tuple[int, int]],
        set[int],
        set[int],
        set[str],
    ]:
        c_map: dict[CNVLocusKey, WindowCNVObservation] = {}
        eq_set: set[tuple[int, int, tuple[tuple[str, str], ...], int]] = set()
        sv_loss_ivs: list[tuple[int, int]] = []
        matched_ranks_c: set[int] = set()
        ins_ranks_c: set[int] = set()
        unm_nids_c: set[str] = set()
        prv_b = 0
        prv_q = 0
        step_runs_c: list[tuple[int, int]] = []
        prev_was_step = False
        for edge in edges_or_t:
            if isinstance(edge, _TransitionEdge):
                i1, i2, j1, j2 = edge.i1, edge.i2, edge.j1, edge.j2
                ek_t = edge.kind
                if ek_t in ("DEL", "INS", "HOMOLOG_BLOCK"):
                    prev_was_step = False
                    if ek_t == "INS" and j2 > j1:
                        ins_ranks_c.add(r_lo_w + i1)
                        unm_nids_c.update(_slice_nids_str(b_slice[j1:j2]))
                    elif ek_t == "HOMOLOG_BLOCK":
                        sv_loss_ivs.extend(
                            (hds, hde)
                            for hds, hde in edge.hom_residual_dels_abs
                            if (hde - hds) >= config.min_sv_len
                        )
                    prv_b = i2
                    prv_q = j2
                    continue
                is_step_e = ek_t == "STEP_MATCH"
                is_inv_e = ek_t == "INV_STEP_MATCH"
                can_u_e = edge.unit_tokens
                kr_e, ka_e, is_sv_e = edge.k_ref, edge.k_alt, edge.is_sv_cnv
                obs_e = (
                    WindowCNVObservation(
                        r_lo_w + i1,
                        r_lo_w + i2,
                        can_u_e,
                        edge.unit_bp,
                        kr_e,
                        ka_e,
                        is_sv_e,
                    )
                    if ek_t == "TANDEM_CNV"
                    else None
                )
            else:
                i1, i2, j1, j2, ek_m, can_u_e, u_bp_e, kr_e, ka_e, _, _ = edge
                if j1 > prv_q:
                    ins_ranks_c.update(range(r_lo_w + prv_b, r_lo_w + i1 + 1))
                    unm_nids_c.update(_slice_nids_str(b_slice[prv_q:j1]))
                is_step_e = ek_m in ("EQUAL", "STEP")
                is_inv_e = ek_m == "INV_STEP"
                is_sv_e = ek_m == "SV_CNV"
                obs_e = _cnv_observation(edge) if ek_m in ("SV_CNV", "SUB_CNV") else None

            c_abs_lo = r_lo_w + i1
            c_abs_hi = r_lo_w + i2
            c_bp_s = graph.ref_step_ranges[c_abs_lo][0]
            c_bp_e = graph.ref_step_ranges[c_abs_hi - 1][1]
            if is_step_e:
                matched_ranks_c.update(range(c_abs_lo, c_abs_hi))
                if prev_was_step and prv_b == i1 and prv_q == j1:
                    step_runs_c[-1] = (step_runs_c[-1][0], i2)
                else:
                    step_runs_c.append((i1, i2))
                prev_was_step = True
            elif is_inv_e:
                prev_was_step = False
                if (c_bp_e - c_bp_s) >= config.min_sv_len:
                    sv_loss_ivs.append((c_bp_s, c_bp_e))
            else:
                prev_was_step = False
                assert obs_e is not None
                ck_l: CNVLocusKey = (c_abs_lo, c_abs_hi, can_u_e)
                c_map[ck_l] = obs_e
                if is_sv_e and ka_e < kr_e:
                    sv_loss_ivs.append((c_bp_s, c_bp_e))
            prv_b = i2
            prv_q = j2
        if not (edges_or_t and isinstance(edges_or_t[0], _TransitionEdge)) and n_w > prv_q:
            ins_ranks_c.update(range(r_lo_w + prv_b, r_lo_w + m_w + 1))
            unm_nids_c.update(_slice_nids_str(b_slice[prv_q:n_w]))

        for sr_lo, sr_hi in step_runs_c:
            run_len = sr_hi - sr_lo
            if run_len <= 32:
                for off_a in range(run_len):
                    for off_b in range(off_a, run_len):
                        span_l = off_b - off_a + 1
                        toks_sr = tuple(
                            b_toks[ii]
                            for ii in range(sr_lo + off_a, sr_lo + off_a + span_l)
                        )
                        if any(tk is None for tk in toks_sr):
                            continue
                        for p_try in range(1, span_l + 1):
                            if span_l % p_try == 0 and toks_sr == toks_sr[:p_try] * (
                                span_l // p_try
                            ):
                                u_can = canonical_rotation(toks_sr[:p_try])  # type: ignore[arg-type]
                                eq_set.add(
                                    (
                                        r_lo_w + sr_lo + off_a,
                                        r_lo_w + sr_lo + off_a + span_l,
                                        u_can,
                                        span_l // p_try,
                                    )
                                )
                                break
            else:
                run_toks = tuple(b_toks[ii] for ii in range(sr_lo, sr_hi))
                if all(tk is not None for tk in run_toks):
                    for st_r, en_r, p_r in primitive_runs(run_toks):
                        if (en_r - st_r) % p_r == 0:
                            u_can = canonical_rotation(run_toks[st_r : st_r + p_r])  # type: ignore[arg-type]
                            eq_set.add(
                                (
                                    r_lo_w + sr_lo + st_r,
                                    r_lo_w + sr_lo + en_r,
                                    u_can,
                                    (en_r - st_r) // p_r,
                                )
                            )
                    per_full = _extract_primitive_period(r_slice[sr_lo:sr_hi])
                    if per_full is not None:
                        u_can_f, k_full = per_full
                        eq_set.add((r_lo_w + sr_lo, r_lo_w + sr_hi, u_can_f, k_full))
        if unm_nids_c and eq_set:
            eq_set = {
                es for es in eq_set
                if all(nid not in unm_nids_c for nid, _ in es[2])
            }
        return c_map, eq_set, sv_loss_ivs, matched_ranks_c, ins_ranks_c, unm_nids_c

    gen_unk_ref_spans: list[tuple[int, int]] = []
    gen_unk_q_spans: list[tuple[int, int]] = []
    if generation_unknown:
        # Partition the combined rectangles at cuts ordered on BOTH axes.
        # This closes unknown regions transitively over all competitors
        # in one sorted sweep, including edges crossing a rejected edge.
        boxes = [(e[:4], e) for e in macro_edges]
        boxes.extend((bounds, None) for bounds in generation_unknown)
        boxes.sort(key=lambda item: item[0])
        suffix_q = [n_w] * (len(boxes) + 1)
        for idx in range(len(boxes) - 1, -1, -1):
            suffix_q[idx] = min(suffix_q[idx + 1], boxes[idx][0][2])
        macro_edges = []
        cur_b0 = m_w
        cur_q0 = n_w
        end_b = end_q = 0
        block: list[MacroEdge] = []
        unknown = False
        for idx, ((i1_b, i2, j1_b, j2), edge) in enumerate(boxes):
            cur_b0 = min(cur_b0, i1_b)
            cur_q0 = min(cur_q0, j1_b)
            end_b, end_q = max(end_b, i2), max(end_q, j2)
            if edge is None:
                unknown = True
            else:
                block.append(edge)
            if idx + 1 < len(boxes) and (
                end_b > boxes[idx + 1][0][0] or end_q > suffix_q[idx + 1]
            ):
                continue
            if unknown:
                generation_ambiguous.update(
                    (r_lo_w + e[0], r_lo_w + e[1], e[5])
                    for e in block if e[4] in ("SV_CNV", "SUB_CNV")
                )
                gen_unk_ref_spans.append((r_lo_w + cur_b0, r_lo_w + end_b))
                gen_unk_q_spans.append((cur_q0, end_q))
            else:
                macro_edges.extend(block)
            cur_b0 = m_w
            cur_q0 = n_w
            end_b = end_q = 0
            block = []
            unknown = False
    macro_edges.sort(key=lambda e: (e[0], e[1], e[2], e[3]))
    max_macro_edges = 512
    max_macro_paths = 64
    sub_scfg_p2 = _make_sub_scfg()
    qc_p2 = _ensure_q_cum_rel()

    def _cnv_loci(edges: Iterable[MacroEdge]) -> set[CNVLocusKey]:
        return {
            (r_lo_w + i1, r_lo_w + i2, can_u)
            for i1, i2, _, _, kind, can_u, _, _, _, _, _ in edges
            if kind in ("SV_CNV", "SUB_CNV")
        }

    # Window-wide exact gap-homology DP cache keyed by `(g_bi, g_be, g_qi, g_qe)`.
    # Returns `(gap_s4, gap_s6, gap_t_paths, gap_ok, gap_path_overflow)`.
    gap_hom_cache: dict[
        tuple[int, int, int, int],
        tuple[int, int, tuple[tuple[_TransitionEdge, ...], ...], bool, bool],
    ] = {}
    gap_2sided_evals = 0
    max_2sided_gaps = 64

    def _solve_gap_exact(
        g_bi: int, g_be: int, g_qi: int, g_qe: int
    ) -> tuple[int, int, tuple[tuple[_TransitionEdge, ...], ...], bool, bool]:
        nonlocal gap_2sided_evals
        ck_g = (g_bi, g_be, g_qi, g_qe)
        cached_g = gap_hom_cache.get(ck_g)
        if cached_g is not None:
            return cached_g

        gm = g_be - g_bi
        gn = g_qe - g_qi
        if gm == 0 and gn == 0:
            res_g = (0, 0, ((),), True, False)
            gap_hom_cache[ck_g] = res_g
            return res_g
        if gm > 0 and gn == 0:
            ep_d = (_TransitionEdge("DEL", g_bi, g_be, g_qi, g_qi, (0, 0, 0, 0, 0, -1)),)
            res_g = (0, -1, (ep_d,), True, False)
            gap_hom_cache[ck_g] = res_g
            return res_g
        if gm == 0 and gn > 0:
            ep_i = (_TransitionEdge("INS", g_bi, g_bi, g_qi, g_qe, (0, 0, 0, 0, 0, -1)),)
            res_g = (0, -1, (ep_i,), True, False)
            gap_hom_cache[ck_g] = res_g
            return res_g

        direct_p = (
            _TransitionEdge("DEL", g_bi, g_be, g_qi, g_qi, (0, 0, 0, 0, 0, -1)),
            _TransitionEdge("INS", g_be, g_be, g_qi, g_qe, (0, 0, 0, 0, 0, -1)),
        )
        r_gap_bp = ref_cum_p2[g_be] - ref_cum_p2[g_bi]
        q_gap_bp = qc_p2[g_qe] - qc_p2[g_qi]
        if min_hom_bp_win <= 0 or r_gap_bp < min_hom_bp_win or q_gap_bp < min_hom_bp_win:
            res_g = (0, -2, (direct_p,), True, False)
            gap_hom_cache[ck_g] = res_g
            return res_g

        if gap_2sided_evals >= max_2sided_gaps:
            res_g = (0, -2, (), False, False)
            gap_hom_cache[ck_g] = res_g
            return res_g
        gap_2sided_evals += 1

        if (
            gm <= sub_scfg_p2.dag_max_steps_per_side
            and gn <= sub_scfg_p2.dag_max_steps_per_side
            and (gm + 1) * (gn + 1) <= sub_scfg_p2.dag_max_state_cells
        ):
            gap_prob = WindowProblem(
                ref_steps=tuple(r_slice[g_bi:g_be]),
                branch_steps=tuple(b_slice[g_qi:g_qe]),
                nodes=graph.nodes,
                ref_rank_offset=r_lo_w + g_bi,
                ref_bp_offset=ref_s_w + ref_cum_p2[g_bi],
            )
            gap_ref_cum = [ref_cum_p2[ii] - ref_cum_p2[g_bi] for ii in range(g_bi, g_be + 1)]
            hom_edges, _, fb_hom = _compute_homolog_blocks(
                gap_prob,
                b_lens_p2[g_bi:g_be],
                gap_ref_cum,
                sub_scfg_p2,
                min_hom_bp_override=min_hom_bp_win,
            )
            if fb_hom is not None or len(hom_edges) > max_macro_edges:
                res_g = (0, -2, (), False, False)
                gap_hom_cache[ck_g] = res_g
                return res_g
            if not hom_edges:
                res_g = (0, -2, (direct_p,), True, False)
                gap_hom_cache[ck_g] = res_g
                return res_g

            hom_edges.sort(key=lambda e: (e.i1, e.i2, e.j1, e.j2))
            kh = len(hom_edges)
            src_h = kh
            snk_h = kh + 1
            neg_hg = (-10**18, -10**18)

            def _h_gap(a2: int, b2: int, c1: int, d1: int) -> int:
                return (-1 if c1 > a2 else 0) + (-1 if d1 > b2 else 0)

            fwd_hg = [neg_hg] * (kh + 2)
            fwd_hg[src_h] = (0, 0)
            for vi in range(kh):
                hv = hom_edges[vi]
                hv_sc = (hv.base_score[3], hv.base_score[5])
                best_in_h = (hv_sc[0], _h_gap(0, 0, hv.i1, hv.j1) + hv_sc[1])
                for ui in range(vi):
                    hu = hom_edges[ui]
                    if hu.i2 <= hv.i1 and hu.j2 <= hv.j1:
                        cand_h = (
                            fwd_hg[ui][0] + hv_sc[0],
                            fwd_hg[ui][1] + _h_gap(hu.i2, hu.j2, hv.i1, hv.j1) + hv_sc[1],
                        )
                        if cand_h > best_in_h:
                            best_in_h = cand_h
                fwd_hg[vi] = best_in_h

            best_hg = (0, -2)
            for ui in range(kh):
                hu = hom_edges[ui]
                cand_snk_h = (fwd_hg[ui][0], fwd_hg[ui][1] + _h_gap(hu.i2, hu.j2, gm, gn))
                if cand_snk_h > best_hg:
                    best_hg = cand_snk_h

            bwd_hg = [neg_hg] * (kh + 2)
            bwd_hg[snk_h] = (0, 0)
            for ui in range(kh - 1, -1, -1):
                hu = hom_edges[ui]
                best_out_h = (0, _h_gap(hu.i2, hu.j2, gm, gn))
                for vi in range(ui + 1, kh):
                    hv = hom_edges[vi]
                    if hu.i2 <= hv.i1 and hu.j2 <= hv.j1:
                        hv_sc = (hv.base_score[3], hv.base_score[5])
                        cand_out_h = (
                            hv_sc[0] + bwd_hg[vi][0],
                            _h_gap(hu.i2, hu.j2, hv.i1, hv.j1) + hv_sc[1] + bwd_hg[vi][1],
                        )
                        if cand_out_h > best_out_h:
                            best_out_h = cand_out_h
                bwd_hg[ui] = best_out_h

            opt_adj_hg: dict[int, list[int]] = collections.defaultdict(list)
            ways_in_hg = [0] * (kh + 2)
            ways_in_hg[src_h] = 1
            if (0, -2) == best_hg:
                opt_adj_hg[src_h].append(snk_h)
                ways_in_hg[snk_h] += 1
            for vi in range(kh):
                hv = hom_edges[vi]
                hv_sc = (hv.base_score[3], hv.base_score[5])
                sc_s = (
                    hv_sc[0] + bwd_hg[vi][0],
                    _h_gap(0, 0, hv.i1, hv.j1) + hv_sc[1] + bwd_hg[vi][1],
                )
                if sc_s == best_hg:
                    opt_adj_hg[src_h].append(vi)
                    ways_in_hg[vi] += 1
            for ui in range(kh):
                if ways_in_hg[ui] == 0:
                    continue
                hu = hom_edges[ui]
                for vi in range(ui + 1, kh):
                    hv = hom_edges[vi]
                    if hu.i2 <= hv.i1 and hu.j2 <= hv.j1:
                        hv_sc = (hv.base_score[3], hv.base_score[5])
                        sc_uv = (
                            fwd_hg[ui][0] + hv_sc[0] + bwd_hg[vi][0],
                            fwd_hg[ui][1]
                            + _h_gap(hu.i2, hu.j2, hv.i1, hv.j1)
                            + hv_sc[1]
                            + bwd_hg[vi][1],
                        )
                        if sc_uv == best_hg:
                            opt_adj_hg[ui].append(vi)
                            ways_in_hg[vi] += ways_in_hg[ui]
                if (
                    fwd_hg[ui][0],
                    fwd_hg[ui][1] + _h_gap(hu.i2, hu.j2, gm, gn),
                ) == best_hg:
                    opt_adj_hg[ui].append(snk_h)
                    ways_in_hg[snk_h] += ways_in_hg[ui]

            n_opt_hg = ways_in_hg[snk_h]
            if n_opt_hg > max_macro_paths:
                res_g = (best_hg[0], best_hg[1], (), True, True)
                gap_hom_cache[ck_g] = res_g
                return res_g

            enum_hg_paths: list[tuple[_TransitionEdge, ...]] = []
            stk_hg: list[_TransitionEdge] = []

            def _append_gap_rel(
                dst: list[_TransitionEdge], a_r: int, c_r: int, b_r: int, d_r: int
            ) -> None:
                if c_r > a_r:
                    dst.append(
                        _TransitionEdge(
                            "DEL",
                            g_bi + a_r,
                            g_bi + c_r,
                            g_qi + b_r,
                            g_qi + b_r,
                            (0, 0, 0, 0, 0, -1),
                        )
                    )
                if d_r > b_r:
                    dst.append(
                        _TransitionEdge(
                            "INS",
                            g_bi + c_r,
                            g_bi + c_r,
                            g_qi + b_r,
                            g_qi + d_r,
                            (0, 0, 0, 0, 0, -1),
                        )
                    )

            def _enum_hg(cur_v: int, prev_i: int, prev_j: int) -> None:
                if cur_v == snk_h:
                    if not stk_hg and gm > 0 and gn > 0:
                        enum_hg_paths.append(direct_p)
                        return
                    tail: list[_TransitionEdge] = []
                    _append_gap_rel(tail, prev_i, gm, prev_j, gn)
                    enum_hg_paths.append(tuple(stk_hg + tail))
                    return
                for nxt_v in opt_adj_hg.get(cur_v, ()):
                    if nxt_v == snk_h:
                        _enum_hg(snk_h, prev_i, prev_j)
                    else:
                        hn = hom_edges[nxt_v]
                        pre: list[_TransitionEdge] = []
                        _append_gap_rel(pre, prev_i, hn.i1, prev_j, hn.j1)
                        sh_hn = replace(
                            hn,
                            i1=hn.i1 + g_bi,
                            i2=hn.i2 + g_bi,
                            j1=hn.j1 + g_qi,
                            j2=hn.j2 + g_qi,
                        )
                        stk_len0 = len(stk_hg)
                        stk_hg.extend(pre)
                        stk_hg.append(sh_hn)
                        _enum_hg(nxt_v, hn.i2, hn.j2)
                        del stk_hg[stk_len0:]

            _enum_hg(src_h, 0, 0)
            res_g = (best_hg[0], best_hg[1], tuple(enum_hg_paths), True, False)
            gap_hom_cache[ck_g] = res_g
            return res_g

        k_pig = (
            _guaranteed_exact_seed_len(min_hom_bp_win, sub_scfg_p2.cluster_id)
            if sub_scfg_p2.cluster_id > 0.5 and min_hom_bp_win >= 6
            else 0
        )
        if k_pig >= 6 and (r_gap_bp + q_gap_bp) <= sub_scfg_p2.max_homolog_index_bytes:
            b_up_g, q_up_g = _ensure_win_seqs()
            if not _sequences_share_kmer_chunked(
                b_up_g[ref_cum_p2[g_bi] : ref_cum_p2[g_be]],
                q_up_g[qc_p2[g_qi] : qc_p2[g_qe]],
                k_pig,
            ):
                res_g = (0, -2, (direct_p,), True, False)
                gap_hom_cache[ck_g] = res_g
                return res_g

        res_g = (0, -2, (), False, False)
        gap_hom_cache[ck_g] = res_g
        return res_g

    def _solve_macro_block(
        edges: Sequence[MacroEdge],
        source: tuple[int, int],
        sink: tuple[int, int],
    ) -> tuple[
        list[tuple[_TransitionEdge, ...]],
        list[tuple[MacroEdge, ...]],
        dict[CNVLocusKey, WindowCNVObservation],
        set[CNVLocusKey],
        bool,
        tuple[tuple[int, int, int, int], ...],
        str | None,
        tuple[tuple[int, int], ...],
        tuple[tuple[int, int], ...],
    ]:
        # Two-stage exact lexicographic DP over macro edges (`Opt_6 <= Opt_3`):
        # Stage 1: maximize (S1, S2, S3) where gaps contribute (0, 0, 0).
        # Stage 2: evaluate exact (S4, S6) gap homology on active Opt_3 transitions
        #          and solve exact 6-tuple DP on Opt_3.
        k_me = len(edges)
        src_v = k_me
        snk_v = k_me + 1
        neg_inf3 = (-10**18, -10**18, -10**18)

        def _add3(
            a3: tuple[int, int, int], b3: tuple[int, int, int]
        ) -> tuple[int, int, int]:
            return (a3[0] + b3[0], a3[1] + b3[1], a3[2] + b3[2])

        fwd3: list[tuple[int, int, int]] = [neg_inf3] * (k_me + 2)
        fwd3[src_v] = (0, 0, 0)
        for vi in range(k_me):
            i1_v, _, j1_v, _, _, _, _, _, _, sc6_v, _ = edges[vi]
            sc3_v = sc6_v[:3]
            best_in3 = sc3_v
            for ui in range(vi):
                if edges[ui][1] <= i1_v and edges[ui][3] <= j1_v:
                    cand_in3 = _add3(fwd3[ui], sc3_v)
                    if cand_in3 > best_in3:
                        best_in3 = cand_in3
            fwd3[vi] = best_in3

        best_3 = (0, 0, 0)
        for ui in range(k_me):
            if fwd3[ui] > best_3:
                best_3 = fwd3[ui]
        fwd3[snk_v] = best_3

        bwd3: list[tuple[int, int, int]] = [neg_inf3] * (k_me + 2)
        bwd3[snk_v] = (0, 0, 0)
        for ui in range(k_me - 1, -1, -1):
            _, i2_u, _, j2_u, _, _, _, _, _, _, _ = edges[ui]
            best_out3 = (0, 0, 0)
            for vi in range(ui + 1, k_me):
                i1_v, _, j1_v, _, _, _, _, _, _, sc6_v, _ = edges[vi]
                if i2_u <= i1_v and j2_u <= j1_v:
                    cand_out3 = _add3(sc6_v[:3], bwd3[vi])
                    if cand_out3 > best_out3:
                        best_out3 = cand_out3
            bwd3[ui] = best_out3

        opt_adj_3: dict[int, list[int]] = collections.defaultdict(list)
        ways_in_3 = [0] * (k_me + 2)
        ways_in_3[src_v] = 1
        if (0, 0, 0) == best_3:
            opt_adj_3[src_v].append(snk_v)
            ways_in_3[snk_v] += 1
        for vi in range(k_me):
            sc3_v = edges[vi][9][:3]
            if _add3(sc3_v, bwd3[vi]) == best_3:
                opt_adj_3[src_v].append(vi)
                ways_in_3[vi] += 1
        for ui in range(k_me):
            if ways_in_3[ui] == 0:
                continue
            _, i2_u, _, j2_u, _, _, _, _, _, _, _ = edges[ui]
            for vi in range(ui + 1, k_me):
                i1_v, _, j1_v, _, _, _, _, _, _, sc6_v, _ = edges[vi]
                if i2_u <= i1_v and j2_u <= j1_v:
                    if _add3(fwd3[ui], _add3(sc6_v[:3], bwd3[vi])) == best_3:
                        opt_adj_3[ui].append(vi)
                        ways_in_3[vi] += ways_in_3[ui]
            if fwd3[ui] == best_3:
                opt_adj_3[ui].append(snk_v)
                ways_in_3[snk_v] += ways_in_3[ui]

        ways_out_3 = [0] * (k_me + 2)
        ways_out_3[snk_v] = 1
        for ui in range(k_me - 1, -1, -1):
            ways_out_3[ui] = sum(ways_out_3[v] for v in opt_adj_3.get(ui, ()))

        n_opt_3 = ways_in_3[snk_v]

        # Evaluate gaps on all active Opt_3 transitions (u -> v)
        trans_gap: dict[
            tuple[int, int],
            tuple[int, int, tuple[tuple[_TransitionEdge, ...], ...], bool],
        ] = {}
        unknown_boxes_blk: list[tuple[int, int, int, int]] = []
        any_gap_hom_unknown = False
        any_gap_overflow = False

        active_u_order = [src_v] + [
            ui for ui in range(k_me) if ways_in_3[ui] > 0 and ways_out_3[ui] > 0
        ]
        for ui in active_u_order:
            g_bi = source[0] if ui == src_v else edges[ui][1]
            g_qi = source[1] if ui == src_v else edges[ui][3]
            for vi in opt_adj_3.get(ui, ()):
                if vi != snk_v and ways_out_3[vi] == 0:
                    continue
                g_be = sink[0] if vi == snk_v else edges[vi][0]
                g_qe = sink[1] if vi == snk_v else edges[vi][2]
                g_s4, g_s6, g_paths, g_ok, g_ov = _solve_gap_exact(g_bi, g_be, g_qi, g_qe)
                if not g_ok:
                    any_gap_hom_unknown = True
                    unknown_boxes_blk.append((g_bi, g_be, g_qi, g_qe))
                if g_ov:
                    any_gap_overflow = True
                trans_gap[(ui, vi)] = (g_s4, g_s6, g_paths, g_ov)

        if any_gap_hom_unknown:
            unanimous_3: list[MacroEdge] = []
            partial_3: dict[tuple[CNVLocusKey, int], tuple[MacroEdge, int]] = {}
            for vi, edge in enumerate(edges):
                v_paths = ways_in_3[vi] * ways_out_3[vi]
                if v_paths == n_opt_3:
                    unanimous_3.append(edge)
                elif v_paths and edge[4] in ("SV_CNV", "SUB_CNV"):
                    i1, i2, _, _, _, unit, _, _, k_alt, _, _ = edge
                    locus_3: CNVLocusKey = (r_lo_w + i1, r_lo_w + i2, unit)
                    key_3 = locus_3, k_alt
                    _, sup_3 = partial_3.get(key_3, (edge, 0))
                    partial_3[key_3] = edge, sup_3 + v_paths
            conf_3: dict[CNVLocusKey, WindowCNVObservation] = {}
            ambig_3: set[CNVLocusKey] = set()
            for (loc_3, _), (ed_3, sup_3) in partial_3.items():
                if sup_3 == n_opt_3:
                    conf_3[loc_3] = _cnv_observation(ed_3)
                else:
                    ambig_3.add(loc_3)
            cov_r_3 = [
                (r_lo_w + ed_u[0], r_lo_w + ed_u[1]) for ed_u in unanimous_3
            ] + [(loc_3[0], loc_3[1]) for loc_3 in conf_3]
            cov_q_3 = [(ed_u[2], ed_u[3]) for ed_u in unanimous_3]
            zero_pts_3 = [
                r_lo_w + gb0 for gb0, gb1, _, _ in unknown_boxes_blk if gb0 == gb1
            ]
            blk_unk_r_3 = _merge_rank_spans(
                list(_complement_spans(r_lo_w + source[0], r_lo_w + sink[0], cov_r_3, zero_pts_3))
                + [(r_lo_w + gb0, r_lo_w + gb1) for gb0, gb1, _, _ in unknown_boxes_blk]
            )
            blk_unk_q_3 = _merge_rank_spans(
                list(_complement_spans(source[1], sink[1], cov_q_3))
                + [(gq0, gq1) for _, _, gq0, gq1 in unknown_boxes_blk]
            )
            return (
                [],
                [tuple(unanimous_3)],
                conf_3,
                ambig_3,
                False,
                tuple(unknown_boxes_blk),
                "gap_homolog_limit",
                blk_unk_r_3,
                blk_unk_q_3,
            )

        # Stage 2 exact 6-tuple DP on active Opt_3 sub-DAG
        def _gap_sc6(ui: int, vi: int) -> ScoreTuple:
            gs4, gs6, _, _ = trans_gap[(ui, vi)]
            return (0, 0, 0, gs4, 0, gs6)

        fwd6: list[ScoreTuple] = [_NEG_INF_SCORE] * (k_me + 2)
        fwd6[src_v] = _ZERO_SCORE
        for ui in active_u_order:
            fu = fwd6[ui]
            if fu == _NEG_INF_SCORE:
                continue
            for vi in opt_adj_3.get(ui, ()):
                if vi != snk_v and ways_out_3[vi] == 0:
                    continue
                step_sc6 = _add_score(fu, _gap_sc6(ui, vi))
                if vi != snk_v:
                    step_sc6 = _add_score(step_sc6, edges[vi][9])
                if step_sc6 > fwd6[vi]:
                    fwd6[vi] = step_sc6

        best_6 = fwd6[snk_v]
        bwd6: list[ScoreTuple] = [_NEG_INF_SCORE] * (k_me + 2)
        bwd6[snk_v] = _ZERO_SCORE
        for ui in reversed(active_u_order):
            best_out6 = _NEG_INF_SCORE
            for vi in opt_adj_3.get(ui, ()):
                if vi != snk_v and ways_out_3[vi] == 0:
                    continue
                bv = bwd6[vi]
                if bv == _NEG_INF_SCORE:
                    continue
                cand6 = _add_score(_gap_sc6(ui, vi), bv)
                if vi != snk_v:
                    cand6 = _add_score(cand6, edges[vi][9])
                if cand6 > best_out6:
                    best_out6 = cand6
            bwd6[ui] = best_out6

        opt_adj_6: dict[int, list[tuple[int, int, tuple[tuple[_TransitionEdge, ...], ...]]]] = (
            collections.defaultdict(list)
        )
        ways_in_6 = [0] * (k_me + 2)
        ways_in_6[src_v] = 1
        for ui in active_u_order:
            w_u = ways_in_6[ui]
            if w_u == 0:
                continue
            fu = fwd6[ui]
            for vi in opt_adj_3.get(ui, ()):
                if vi != snk_v and ways_out_3[vi] == 0:
                    continue
                tot6 = _add_score(fu, _add_score(_gap_sc6(ui, vi), bwd6[vi]))
                if vi != snk_v:
                    tot6 = _add_score(tot6, edges[vi][9])
                if tot6 == best_6:
                    _, _, g_paths, g_ov = trans_gap[(ui, vi)]
                    mult = max(1, len(g_paths)) if not g_ov else 1
                    opt_adj_6[ui].append((vi, mult, g_paths))
                    ways_in_6[vi] += w_u * mult

        n_opt_6 = ways_in_6[snk_v]
        if n_opt_6 <= max_macro_paths and not any_gap_overflow:
            exact_t_paths: list[tuple[_TransitionEdge, ...]] = []
            stk_t: list[_TransitionEdge] = []

            def _enum_t(cur_v: int) -> None:
                if cur_v == snk_v:
                    exact_t_paths.append(tuple(stk_t))
                    return
                for nxt_v, _, g_paths in opt_adj_6.get(cur_v, ()):
                    nxt_edge_t = None if nxt_v == snk_v else _macro_to_transition(edges[nxt_v])
                    for gp in g_paths:
                        s0 = len(stk_t)
                        stk_t.extend(gp)
                        if nxt_edge_t is not None:
                            stk_t.append(nxt_edge_t)
                        _enum_t(nxt_v)
                        del stk_t[s0:]

            _enum_t(src_v)
            return exact_t_paths, [], {}, set(), True, (), None, (), ()

        ways_out_6 = [0] * (k_me + 2)
        ways_out_6[snk_v] = 1
        for ui in reversed(active_u_order):
            ways_out_6[ui] = sum(
                mult * ways_out_6[vi] for vi, mult, _ in opt_adj_6.get(ui, ())
            )
        unanimous_6: list[MacroEdge] = []
        partial_6: dict[tuple[CNVLocusKey, int], tuple[MacroEdge, int]] = {}
        for vi, edge in enumerate(edges):
            v_paths = ways_in_6[vi] * ways_out_6[vi]
            if v_paths == n_opt_6:
                unanimous_6.append(edge)
            elif v_paths and edge[4] in ("SV_CNV", "SUB_CNV"):
                i1, i2, _, _, _, unit, _, _, k_alt, _, _ = edge
                locus_6: CNVLocusKey = (r_lo_w + i1, r_lo_w + i2, unit)
                key_6 = locus_6, k_alt
                _, sup_6 = partial_6.get(key_6, (edge, 0))
                partial_6[key_6] = edge, sup_6 + v_paths
        confirmed_6: dict[CNVLocusKey, WindowCNVObservation] = {}
        ambiguous_6: set[CNVLocusKey] = set()
        for (loc_6, _), (ed_6, sup_6) in partial_6.items():
            if sup_6 == n_opt_6:
                confirmed_6[loc_6] = _cnv_observation(ed_6)
            else:
                ambiguous_6.add(loc_6)
        zero_pts_6: list[int] = []
        for ui in active_u_order:
            w_u_z = ways_in_6[ui]
            if w_u_z == 0:
                continue
            g_bi_z = source[0] if ui == src_v else edges[ui][1]
            g_qi_z = source[1] if ui == src_v else edges[ui][3]
            for vi, mult_z, _ in opt_adj_6.get(ui, ()):
                if ways_out_6[vi] == 0:
                    continue
                g_be_z = sink[0] if vi == snk_v else edges[vi][0]
                g_qe_z = sink[1] if vi == snk_v else edges[vi][2]
                if g_bi_z == g_be_z and g_qe_z > g_qi_z:
                    if w_u_z * mult_z * ways_out_6[vi] < n_opt_6:
                        zero_pts_6.append(r_lo_w + g_bi_z)
        cov_r_6 = [
            (r_lo_w + ed_u[0], r_lo_w + ed_u[1]) for ed_u in unanimous_6
        ] + [(loc_6[0], loc_6[1]) for loc_6 in confirmed_6]
        cov_q_6 = [(ed_u[2], ed_u[3]) for ed_u in unanimous_6]
        blk_unk_r_6 = _complement_spans(
            r_lo_w + source[0], r_lo_w + sink[0], cov_r_6, zero_pts_6
        )
        blk_unk_q_6 = _complement_spans(source[1], sink[1], cov_q_6)
        return (
            [],
            [tuple(unanimous_6)],
            confirmed_6,
            ambiguous_6,
            False,
            (),
            "macro_path_limit",
            blk_unk_r_6,
            blk_unk_q_6,
        )

    whole_source, whole_sink = (0, 0), (m_w, n_w)
    counted_cnvs: dict[CNVLocusKey, WindowCNVObservation] = {}
    extra_ambig_cnvs: set[CNVLocusKey] = set()
    complete_t_paths: list[tuple[_TransitionEdge, ...]] = []
    chains_to_eval_inc: list[tuple[MacroEdge | _TransitionEdge, ...]] = []
    complete_macro = True
    gap_unknown_boxes: list[tuple[int, int, int, int]] = []
    stop_reasons_p2: list[str] = list(gen_stop_reasons)
    unk_ref_ranks_p2: list[tuple[int, int]] = list(gen_unk_ref_spans)
    unk_q_ranks_p2: list[tuple[int, int]] = list(gen_unk_q_spans)

    if len(macro_edges) <= max_macro_edges:
        (
            t_paths_s,
            m_chains_s,
            cnt_s,
            amb_s,
            blk_ok_s,
            g_unk_s,
            blk_stop_s,
            blk_unk_r_s,
            blk_unk_q_s,
        ) = _solve_macro_block(macro_edges, whole_source, whole_sink)
        counted_cnvs.update(cnt_s)
        extra_ambig_cnvs.update(amb_s)
        gap_unknown_boxes.extend(g_unk_s)
        if blk_ok_s:
            complete_t_paths = t_paths_s
        else:
            complete_macro = False
            chains_to_eval_inc = list(m_chains_s)
            if blk_stop_s is not None:
                stop_reasons_p2.append(blk_stop_s)
            unk_ref_ranks_p2.extend(blk_unk_r_s)
            unk_q_ranks_p2.extend(blk_unk_q_s)
    else:
        suffix_start = [whole_sink] * (len(macro_edges) + 1)
        for idx in range(len(macro_edges) - 1, -1, -1):
            edge = macro_edges[idx]
            next_i, next_j = suffix_start[idx + 1]
            suffix_start[idx] = min(edge[0], next_i), min(edge[2], next_j)

        blocks: list[tuple[int, int, tuple[int, int], tuple[int, int]]] = []
        bridges: list[MacroEdge] = []
        block_begin = 0
        block_source = whole_source
        prefix_i, prefix_j = whole_source
        for idx, edge in enumerate(macro_edges):
            next_i, next_j = suffix_start[idx + 1]
            if (
                edge[9][0] > 0
                and prefix_i <= edge[0] and prefix_j <= edge[2]
                and edge[1] <= next_i and edge[3] <= next_j
            ):
                blocks.append((block_begin, idx, block_source, (edge[0], edge[2])))
                bridges.append(edge)
                block_begin = idx + 1
                block_source = edge[1], edge[3]
            prefix_i, prefix_j = max(prefix_i, edge[1]), max(prefix_j, edge[3])
        blocks.append((block_begin, len(macro_edges), block_source, whole_sink))

        comparisons_left = max_macro_edges ** 2
        t_block_opts: list[list[tuple[_TransitionEdge, ...]]] = [[()]] * len(blocks)
        m_block_opts: list[list[tuple[MacroEdge | _TransitionEdge, ...]]] = [[()]] * len(blocks)
        n_global_paths = 1
        for block_idx in sorted(range(len(blocks)), key=lambda i: blocks[i][1] - blocks[i][0]):
            begin, end, source, sink = blocks[block_idx]
            cost = (end - begin) ** 2
            if not cost and source == sink:
                continue
            edges = macro_edges[begin:end]
            if cost > comparisons_left:
                extra_ambig_cnvs.update(_cnv_loci(edges))
                complete_macro = False
                stop_reasons_p2.append("macro_edge_limit")
                unk_ref_ranks_p2.append((r_lo_w + source[0], r_lo_w + sink[0]))
                unk_q_ranks_p2.append((source[1], sink[1]))
                continue
            comparisons_left -= cost
            (
                t_ch_b,
                m_ch_b,
                blk_cnvs,
                blk_amb,
                blk_ok,
                blk_g_unk,
                blk_stop,
                blk_unk_r,
                blk_unk_q,
            ) = _solve_macro_block(edges, source, sink)
            counted_cnvs.update(blk_cnvs)
            extra_ambig_cnvs.update(blk_amb)
            gap_unknown_boxes.extend(blk_g_unk)
            if blk_ok:
                t_block_opts[block_idx] = t_ch_b
                m_block_opts[block_idx] = list(t_ch_b)
                n_global_paths = min(max_macro_paths + 1, n_global_paths * len(t_ch_b))
            else:
                complete_macro = False
                m_block_opts[block_idx] = list(m_ch_b)
                n_global_paths = max_macro_paths + 1
                if blk_stop is not None:
                    stop_reasons_p2.append(blk_stop)
                unk_ref_ranks_p2.extend(blk_unk_r)
                unk_q_ranks_p2.extend(blk_unk_q)

        if n_global_paths > max_macro_paths:
            complete_macro = False
            stop_reasons_p2.append("macro_path_limit")
            for block_idx, t_choices in enumerate(t_block_opts):
                if len(t_choices) <= 1:
                    continue
                _, _, source_b, sink_b = blocks[block_idx]
                common_e_b = set.intersection(*(set(p_b) for p_b in t_choices))
                cov_rb = [
                    (r_lo_w + e_b.i1, r_lo_w + e_b.i2)
                    for e_b in common_e_b
                    if e_b.kind not in ("DEL", "INS")
                ]
                cov_qb = [
                    (e_b.j1, e_b.j2)
                    for e_b in common_e_b
                    if e_b.kind not in ("DEL", "INS")
                ]
                unk_ref_ranks_p2.extend(
                    _complement_spans(r_lo_w + source_b[0], r_lo_w + sink_b[0], cov_rb)
                )
                unk_q_ranks_p2.extend(
                    _complement_spans(source_b[1], sink_b[1], cov_qb)
                )

        if complete_macro:
            ordered_t: list[list[tuple[_TransitionEdge, ...]]] = []
            for block_idx, t_choices in enumerate(t_block_opts):
                ordered_t.append(t_choices)
                if block_idx < len(bridges):
                    ordered_t.append([(_macro_to_transition(bridges[block_idx]),)])
            complete_t_paths = [
                tuple(itertools.chain.from_iterable(parts))
                for parts in itertools.product(*ordered_t)
            ]
        else:
            ordered_inc: list[list[tuple[MacroEdge | _TransitionEdge, ...]]] = []
            for block_idx, m_choices in enumerate(m_block_opts):
                ordered_inc.append(m_choices)
                if block_idx < len(bridges):
                    ordered_inc.append([(bridges[block_idx],)])
            max_len_inc = max(map(len, ordered_inc)) if ordered_inc else 1
            chains_to_eval_inc = [
                tuple(
                    itertools.chain.from_iterable(
                        choices[path_idx % len(choices)] for choices in ordered_inc
                    )
                )
                for path_idx in range(max_len_inc)
            ]

    if generation_unknown:
        complete_macro = False
        extra_ambig_cnvs.update(generation_ambiguous)

    if complete_macro and deferred_split_units:
        for can_ds, u_nids_ds, _, _ in deferred_split_units:
            b_pos_ds = [ii for ii, tk in enumerate(b_toks) if tk is not None and tk[0] in u_nids_ds]
            q_pos_ds = [jj for jj, tk in enumerate(q_toks) if tk is not None and tk[0] in u_nids_ds]
            tot_b_bp_ds = sum(b_lens_p2[ii] for ii in b_pos_ds)
            tot_q_bp_ds = sum(qc_p2[jj + 1] - qc_p2[jj] for jj in q_pos_ds)
            req_ret_bp_ds = min(tot_b_bp_ds, tot_q_bp_ds)
            min_b_ds, max_b_ds = (b_pos_ds[0], b_pos_ds[-1] + 1) if b_pos_ds else (0, 0)
            min_q_ds, max_q_ds = (q_pos_ds[0], q_pos_ds[-1] + 1) if q_pos_ds else (0, 0)
            sat_ds = True
            for ch_ds in complete_t_paths:
                used_b_bp = 0
                used_q_bp = 0
                ret_bp_ds = 0
                cnv_bp_ds = 0
                for idx_e_ds, e_ds in enumerate(ch_ds):
                    if e_ds.kind in ("DEL", "INS", "HOMOLOG_BLOCK"):
                        if max(e_ds.i1, min_b_ds) < min(e_ds.i2, max_b_ds):
                            sat_ds = False
                            break
                        if max(e_ds.j1, min_q_ds) < min(e_ds.j2, max_q_ds):
                            sat_ds = False
                            break
                        continue
                    if e_ds.kind == "STEP_MATCH":
                        for ii in range(e_ds.i1, e_ds.i2):
                            tk_ii = b_toks[ii]
                            if tk_ii is not None and tk_ii[0] in u_nids_ds:
                                sbp = b_lens_p2[ii]
                                used_b_bp += sbp
                                used_q_bp += sbp
                                ret_bp_ds += sbp
                    elif e_ds.kind == "TANDEM_CNV":
                        if e_ds.unit_tokens == can_ds:
                            used_b_bp += e_ds.k_ref * e_ds.unit_bp
                            used_q_bp += e_ds.k_alt * e_ds.unit_bp
                            ret_bp_ds += min(e_ds.k_ref, e_ds.k_alt) * e_ds.unit_bp
                            cnv_bp_ds += (e_ds.k_ref + e_ds.k_alt) * e_ds.unit_bp
                            if tot_b_bp_ds != tot_q_bp_ds:
                                if idx_e_ds > 0:
                                    pe = ch_ds[idx_e_ds - 1]
                                    if pe.kind in ("DEL", "INS", "HOMOLOG_BLOCK") or pe.unit_tokens == can_ds:
                                        sat_ds = False
                                        break
                                if idx_e_ds + 1 < len(ch_ds):
                                    ne = ch_ds[idx_e_ds + 1]
                                    if ne.kind in ("DEL", "INS", "HOMOLOG_BLOCK") or ne.unit_tokens == can_ds:
                                        sat_ds = False
                                        break
                        elif any(tk_u[0] in u_nids_ds for tk_u in e_ds.unit_tokens):
                            sat_ds = False
                            break
                if not sat_ds:
                    break
                if (
                    used_b_bp != tot_b_bp_ds
                    or used_q_bp != tot_q_bp_ds
                    or ret_bp_ds != req_ret_bp_ds
                    or (tot_b_bp_ds != tot_q_bp_ds and cnv_bp_ds != tot_b_bp_ds + tot_q_bp_ds)
                ):
                    sat_ds = False
                    break
            if not sat_ds:
                complete_macro = False
                stop_reasons_p2.append("split_edge_limit")
                unk_ref_ranks_p2.append((r_lo_w + min_b_ds, r_lo_w + max_b_ds))
                unk_q_ranks_p2.append((min_q_ds, max_q_ds))
                generation_unknown.append((min_b_ds, max_b_ds, min_q_ds, max_q_ds))
                for ch_ds in complete_t_paths:
                    for e_ds in ch_ds:
                        if e_ds.kind == "TANDEM_CNV" and (
                            e_ds.unit_tokens == can_ds or max(e_ds.i1, min_b_ds) < min(e_ds.i2, max_b_ds)
                        ):
                            extra_ambig_cnvs.add((r_lo_w + e_ds.i1, r_lo_w + e_ds.i2, e_ds.unit_tokens))

    def _deferred_pairs_strictly_dominated(
        b_min_d: int,
        b_max_d: int,
        q_min_d: int,
        q_max_d: int,
        opt_sc_target: ScoreTuple,
        single_run_tk: tuple[str, str] | None = None,
    ) -> bool:
        """
        Return True iff ANY alignment path using at least one pair inside
        `[b_min_d, b_max_d) x [q_min_d, q_max_d)` has component-wise upper
        bound `(ub_s1, ub_s2, ub_s3) < opt_sc_target[:3]`.
        """
        q_tok_pre = {tk for tk in q_toks[: max(0, q_max_d - 1)] if tk is not None}
        q_tok_all = {tk for tk in q_toks if tk is not None}
        q_tok_post = {tk for tk in q_toks[min(n_w, q_min_d + 1) :] if tk is not None}
        b_tok_pre = {tk for tk in b_toks[: max(0, b_max_d - 1)] if tk is not None}
        b_tok_all = {tk for tk in b_toks if tk is not None}
        b_tok_post = {tk for tk in b_toks[min(m_w, b_min_d + 1) :] if tk is not None}

        c_r_z: dict[tuple[str, str], int] = {}
        c_q_z: dict[tuple[str, str], int] = {}
        o_r_z: dict[tuple[str, str], int] = {}
        o_q_z: dict[tuple[str, str], int] = {}
        tk_bp_z: dict[tuple[str, str], int] = {}

        for ii_z, tk_z in enumerate(b_toks):
            if tk_z is None:
                continue
            q_allow = (
                q_tok_pre
                if ii_z < b_min_d
                else (q_tok_post if ii_z >= b_max_d else q_tok_all)
            )
            if tk_z in q_allow:
                c_r_z[tk_z] = c_r_z.get(tk_z, 0) + 1
                tk_bp_z.setdefault(tk_z, b_lens_p2[ii_z])
            opp_z = (tk_z[0], "-" if tk_z[1] == "+" else "+")
            if opp_z in q_allow:
                o_r_z[tk_z] = o_r_z.get(tk_z, 0) + 1
                tk_bp_z.setdefault(tk_z, b_lens_p2[ii_z])

        for jj_z, tk_z in enumerate(q_toks):
            if tk_z is None:
                continue
            b_allow = (
                b_tok_pre
                if jj_z < q_min_d
                else (b_tok_post if jj_z >= q_max_d else b_tok_all)
            )
            if tk_z in b_allow:
                c_q_z[tk_z] = c_q_z.get(tk_z, 0) + 1
                if tk_z not in tk_bp_z:
                    tk_bp_z[tk_z] = qc_p2[jj_z + 1] - qc_p2[jj_z]
            opp_z = (tk_z[0], "-" if tk_z[1] == "+" else "+")
            if opp_z in b_allow:
                o_q_z[tk_z] = o_q_z.get(tk_z, 0) + 1
                if opp_z not in tk_bp_z:
                    tk_bp_z[opp_z] = qc_p2[jj_z + 1] - qc_p2[jj_z]

        ub_s1 = 0
        ub_s2 = 0
        for tk_z, cnt_r_z in c_r_z.items():
            cnt_q_z = c_q_z.get(tk_z, 0)
            if cnt_q_z <= 0:
                continue
            bp_z = tk_bp_z[tk_z]
            if single_run_tk is not None and tk_z == single_run_tk:
                ub_s1 += 2 * min(cnt_r_z, cnt_q_z) * bp_z
            else:
                ub_s1 += (cnt_r_z + cnt_q_z) * bp_z
            ub_s2 += min(cnt_r_z, cnt_q_z) * bp_z

        ub_s3 = 0
        for tk_z, cnt_r_o in o_r_z.items():
            opp_z = (tk_z[0], "-" if tk_z[1] == "+" else "+")
            cnt_q_o = o_q_z.get(opp_z, 0)
            if cnt_q_o > 0:
                ub_s3 += 2 * min(cnt_r_o, cnt_q_o) * tk_bp_z[tk_z]

        return (ub_s1, ub_s2, ub_s3) < opt_sc_target[:3]

    had_complete_t_paths_p2 = complete_macro and bool(complete_t_paths)
    opt_sc_chk_p2 = (
        _score_compressed_path(complete_t_paths[0])
        if had_complete_t_paths_p2
        else None
    )

    rotated_equal_cap: dict[tuple[str, str], tuple[int, int, int, int, int]] = {}
    if had_complete_t_paths_p2 and deferred_step_tokens:
        for can_u_rc, b_grps_rc in b_groups_by_can.items():
            q_grps_rc = q_groups_by_can.get(can_u_rc, ())
            if len(b_grps_rc) != 1 or len(q_grps_rc) != 1:
                continue
            bg0, qg0 = b_grps_rc[0], q_grps_rc[0]
            per_rc = bg0.period
            len_rc = bg0.span_end - bg0.span_start
            if (
                per_rc < 2
                or len_rc != qg0.span_end - qg0.span_start
                or len_rc % per_rc != 0
                or len_rc // per_rc < 2
            ):
                continue
            i1_rc, i2_rc = bg0.span_start, bg0.span_end
            j1_rc, j2_rc = qg0.span_start, qg0.span_end
            raw_b_rc = tuple(b_toks[i1_rc : i1_rc + per_rc])
            raw_q_rc = tuple(q_toks[j1_rc : j1_rc + per_rc])
            if (
                None in raw_b_rc
                or None in raw_q_rc
                or len(set(raw_b_rc)) != per_rc
                or _find_rotation_shift(raw_b_rc, raw_q_rc) <= 0  # type: ignore[arg-type]
            ):
                continue
            if all(
                i1_rc <= b_bounds[tk_rc[0]][0]
                and b_bounds[tk_rc[0]][1] < i2_rc
                and j1_rc <= q_bounds[tk_rc[0]][0]
                and q_bounds[tk_rc[0]][1] < j2_rc
                for tk_rc in raw_b_rc  # type: ignore[union-attr]
            ):
                min_step_bp_rc = min(b_lens_p2[i1_rc : i1_rc + per_rc])
                box_bp_cap_rc = (
                    ref_cum_p2[i2_rc] - ref_cum_p2[i1_rc] - min_step_bp_rc
                )
                for tk_rc in raw_b_rc:
                    assert tk_rc is not None
                    rotated_equal_cap[tk_rc] = (
                        i1_rc,
                        i2_rc,
                        j1_rc,
                        j2_rc,
                        box_bp_cap_rc,
                    )

        b_req_by_tok_d: dict[tuple[str, str], int] = {}
        for tk_b_d in b_toks:
            if tk_b_d is not None:
                b_req_by_tok_d[tk_b_d] = b_req_by_tok_d.get(tk_b_d, 0) + 1
        q_nids_all_d = _slice_nids_str(b_slice)

        def _q_surplus_boundary_blocked(
            ch_d: tuple[_TransitionEdge, ...],
            tk_d: tuple[str, str],
            b_ps_d: list[int],
            q_ps_d: list[int],
        ) -> bool:
            if any(e_c.kind not in ("STEP_MATCH", "DEL", "INS") for e_c in ch_d):
                return False
            used_b_map: dict[tuple[str, str], int] = {}
            used_b_step = [False] * m_w
            used_q_step = [False] * n_w
            for e_c in ch_d:
                if e_c.kind == "STEP_MATCH":
                    for ii in range(e_c.i1, e_c.i2):
                        used_b_step[ii] = True
                        tk_ii = b_toks[ii]
                        if tk_ii is not None:
                            used_b_map[tk_ii] = used_b_map.get(tk_ii, 0) + 1
                    for jj in range(e_c.j1, e_c.j2):
                        used_q_step[jj] = True
            if any(
                b_toks[ii] is None or b_toks[ii][0] in q_nids_all_d  # type: ignore[index]
                for ii in range(m_w)
                if not used_b_step[ii]
            ):
                return False

            def _locked_flank(lo_f: int, hi_f: int) -> bool:
                return lo_f < hi_f and all(
                    (tk_f := b_toks[ii]) is not None
                    and tk_f != tk_d
                    and used_b_map.get(tk_f, 0) == b_req_by_tok_d.get(tk_f, -1)
                    for ii in range(lo_f, hi_f)
                )

            return all(
                used_q_step[jj]
                or (jj == 0 and _locked_flank(0, b_ps_d[0]))
                or (jj == n_w - 1 and _locked_flank(b_ps_d[-1] + 1, m_w))
                for jj in q_ps_d
            )

        for tk_d, b_ps_d, q_ps_d in deferred_step_tokens:
            req_b = len(b_ps_d)
            req_q = len(q_ps_d)
            req_ret = min(req_b, req_q)
            saturated_all = True
            for ch_d in complete_t_paths:
                used_b_d = 0
                used_q_d = 0
                ret_d = 0
                for e_d in ch_d:
                    if e_d.kind == "STEP_MATCH":
                        cnt_d = sum(1 for ii in range(e_d.i1, e_d.i2) if b_toks[ii] == tk_d)
                        used_b_d += cnt_d
                        used_q_d += cnt_d
                        ret_d += cnt_d
                    elif e_d.kind == "TANDEM_CNV":
                        cnt_u_d = sum(1 for tk_u in e_d.unit_tokens if tk_u == tk_d)
                        if cnt_u_d:
                            used_b_d += e_d.k_ref * cnt_u_d
                            used_q_d += e_d.k_alt * cnt_u_d
                            ret_d += min(e_d.k_ref, e_d.k_alt) * cnt_u_d
                if used_b_d == req_b and used_q_d == req_q and ret_d == req_ret:
                    continue
                if (
                    used_b_d == req_b
                    and ret_d == req_ret
                    and used_q_d < req_q
                    and _q_surplus_boundary_blocked(ch_d, tk_d, b_ps_d, q_ps_d)
                ):
                    continue
                saturated_all = False
                break
            if not saturated_all:
                rc_info = rotated_equal_cap.get(tk_d)
                if rc_info is not None:
                    rc_bi, rc_be, rc_qi, rc_qe, rc_cap = rc_info
                    if all(
                        sum(
                            (
                                ref_cum_p2[min(e_d.i2, rc_be, rc_qe + (e_d.i1 - e_d.j1))]
                                - ref_cum_p2[max(e_d.i1, rc_bi, rc_qi + (e_d.i1 - e_d.j1))]
                            )
                            for e_d in ch_d
                            if e_d.kind == "STEP_MATCH"
                            and min(e_d.i2, rc_be, rc_qe + (e_d.i1 - e_d.j1))
                            > max(e_d.i1, rc_bi, rc_qi + (e_d.i1 - e_d.j1))
                        )
                        >= rc_cap
                        for ch_d in complete_t_paths
                    ):
                        continue
                ub_lo, ub_hi = b_ps_d[0], b_ps_d[-1] + 1
                uq_lo_d, uq_hi_d = q_ps_d[0], q_ps_d[-1] + 1
                nid_d = tk_d[0]
                is_pure_single_run = (
                    b_bounds.get(nid_d) == (ub_lo, ub_hi - 1)
                    and q_bounds.get(nid_d) == (uq_lo_d, uq_hi_d - 1)
                    and req_b == ub_hi - ub_lo
                    and req_q == uq_hi_d - uq_lo_d
                )
                if (
                    opt_sc_chk_p2 is not None
                    and _deferred_pairs_strictly_dominated(
                        ub_lo,
                        ub_hi,
                        uq_lo_d,
                        uq_hi_d,
                        opt_sc_chk_p2,
                        single_run_tk=tk_d if is_pure_single_run else None,
                    )
                ):
                    continue
                complete_macro = False
                stop_reasons_p2.append("step_edge_limit")
                unk_ref_ranks_p2.append((r_lo_w + ub_lo, r_lo_w + ub_hi))
                unk_q_ranks_p2.append((uq_lo_d, uq_hi_d))
                generation_unknown.append((ub_lo, ub_hi, uq_lo_d, uq_hi_d))
                for ch_d in complete_t_paths:
                    for e_d in ch_d:
                        if e_d.kind == "TANDEM_CNV" and max(e_d.i1, ub_lo) < min(e_d.i2, ub_hi):
                            extra_ambig_cnvs.add((r_lo_w + e_d.i1, r_lo_w + e_d.i2, e_d.unit_tokens))

    if had_complete_t_paths_p2 and deferred_inv_tokens:
        for nid_inv, all_b_inv, all_q_inv in deferred_inv_tokens:
            tot_b_inv = sum(b_lens_p2[ii] for ii in all_b_inv)
            tot_q_inv = sum(qc_p2[jj + 1] - qc_p2[jj] for jj in all_q_inv)
            sat_inv = True
            for ch_i in complete_t_paths:
                used_b_s1 = 0
                used_q_s1 = 0
                for e_i in ch_i:
                    if e_i.kind == "STEP_MATCH":
                        for ii in range(e_i.i1, e_i.i2):
                            tk_ii = b_toks[ii]
                            if tk_ii is not None and tk_ii[0] == nid_inv:
                                sbp = b_lens_p2[ii]
                                used_b_s1 += sbp
                                used_q_s1 += sbp
                    elif e_i.kind == "TANDEM_CNV":
                        cnt_i = sum(1 for tk_u in e_i.unit_tokens if tk_u[0] == nid_inv)
                        if cnt_i:
                            n_bp = _unit_bp_local(((nid_inv, "+"),))
                            used_b_s1 += e_i.k_ref * cnt_i * n_bp
                            used_q_s1 += e_i.k_alt * cnt_i * n_bp
                if used_b_s1 != tot_b_inv and used_q_s1 != tot_q_inv:
                    sat_inv = False
                    break
            if not sat_inv:
                ub_lo_i, ub_hi_i = min(all_b_inv), max(all_b_inv) + 1
                uq_lo_i, uq_hi_i = min(all_q_inv), max(all_q_inv) + 1
                if (
                    opt_sc_chk_p2 is not None
                    and _deferred_pairs_strictly_dominated(
                        ub_lo_i,
                        ub_hi_i,
                        uq_lo_i,
                        uq_hi_i,
                        opt_sc_chk_p2,
                    )
                ):
                    continue
                complete_macro = False
                stop_reasons_p2.append("inv_edge_limit")
                unk_ref_ranks_p2.append((r_lo_w + ub_lo_i, r_lo_w + ub_hi_i))
                unk_q_ranks_p2.append((uq_lo_i, uq_hi_i))
                generation_unknown.append((ub_lo_i, ub_hi_i, uq_lo_i, uq_hi_i))
                for ch_i in complete_t_paths:
                    for e_i in ch_i:
                        if e_i.kind == "TANDEM_CNV" and max(e_i.i1, ub_lo_i) < min(e_i.i2, ub_hi_i):
                            extra_ambig_cnvs.add((r_lo_w + e_i.i1, r_lo_w + e_i.i2, e_i.unit_tokens))

    if complete_macro:
        full_prob_p2 = WindowProblem(
            ref_steps=tuple(r_slice),
            branch_steps=tuple(b_slice),
            nodes=graph.nodes,
            ref_rank_offset=r_lo_w,
            ref_bp_offset=ref_s_w,
        )
        opt_sc_p2 = _score_compressed_path(complete_t_paths[0])
        agg_p2 = _aggregate_compressed_path_projections(
            prob=full_prob_p2,
            opt_score=opt_sc_p2,
            opt_paths=complete_t_paths,
            ref_cum=ref_cum_p2,
            cfg=sub_scfg_p2,
        )
        return (
            _SolvedContigWindow(
                anc_l=anc_l_w,
                anc_r=anc_r_w,
                member_tdev_indices=kept_tup,
                is_single_full_tdev=is_single_full,
                win_has_mh=bool(mh_w),
                fallback_reason=fb_reason,
                unambiguous_cnvs=agg_p2.unambiguous_cnvs,
                subthreshold_cnvs=agg_p2.subthreshold_cnvs,
                ambiguous_cnv_loci=agg_p2.ambiguous_cnv_loci,
                unambiguous_dels=agg_p2.unambiguous_dels,
                has_del_ambiguity=agg_p2.has_del_ambiguity,
                equal_copy_spans=agg_p2.equal_copy_spans,
                non_preserved_ref_bp_ivs=agg_p2.non_preserved_ref_bp_ivs,
                matched_1to1_ranks=agg_p2.matched_1to1_ranks,
                internal_ins_ranks=agg_p2.internal_ins_ranks,
                unmatched_ins_node_ids=agg_p2.unmatched_ins_node_ids,
                optimal_score=agg_p2.optimal_score,
                n_optimal_paths=agg_p2.n_optimal_paths,
                replay_verified=agg_p2.replay_verified,
                single_consumption_verified=agg_p2.single_consumption_verified,
            ),
            tuple(complete_t_paths),
        )

    # Incomplete solve (budget limit or >64 optimal chains): emit only independently
    # proven unanimous CNV observations and suspend whole-window DEL consensus.
    if not chains_to_eval_inc:
        chains_to_eval_inc = list(complete_t_paths) if complete_t_paths else [()]
    per_c_cnvs: list[dict[CNVLocusKey, WindowCNVObservation]] = []
    per_c_eq: list[set[tuple[int, int, tuple[tuple[str, str], ...], int]]] = []
    per_c_mr: list[set[int]] = []
    all_loss_ivs: list[tuple[int, int]] = [(ref_s_w, ref_e_w)]
    all_loss_ivs.extend(
        (
            graph.ref_step_ranges[obs.r_lo][0],
            graph.ref_step_ranges[obs.r_hi - 1][1],
        )
        for obs in counted_cnvs.values()
        if obs.is_sv_cnv and obs.k_alt < obs.k_ref
    )
    union_ins_r: set[int] = set()
    union_unm_nids: set[str] = set()
    all_cnv_keys_fb: set[CNVLocusKey] = set()

    for ch_e in chains_to_eval_inc:
        c_m, eq_s, loss_l, mr_s, ir_s, un_s = _extract_incomplete_observables(ch_e)
        c_m.update(counted_cnvs)
        per_c_cnvs.append(c_m)
        per_c_eq.append(eq_s)
        per_c_mr.append(mr_s)
        all_loss_ivs.extend(loss_l)
        union_ins_r.update(ir_s)
        union_unm_nids.update(un_s)
        all_cnv_keys_fb.update(c_m.keys())

    # 2D ref+query crossing propagation against unknown boxes (generation_unknown + gap_unknown_boxes):
    # an observable (r_lo, r_hi, q_lo, q_hi) is separable from unknown box (ub_lo, ub_hi, uq_lo, uq_hi)
    # ONLY if (r_hi <= ub_lo and q_hi <= uq_lo) or (r_lo >= ub_hi and q_lo >= uq_hi).
    cur_unk_2d = list(dict.fromkeys([*generation_unknown, *gap_unknown_boxes]))
    if cur_unk_2d:
        uniq_edges_2d: list[tuple[int, int, int, int, bool, CNVLocusKey | None]] = []
        seen_edges_2d: set[tuple[int, int, int, int, bool, CNVLocusKey | None]] = set()
        for ch_e in chains_to_eval_inc:
            for e_k in ch_e:
                if isinstance(e_k, _TransitionEdge):
                    if e_k.kind in ("DEL", "INS"):
                        continue
                    ent_2d: tuple[int, int, int, int, bool, CNVLocusKey | None] = (
                        e_k.i1,
                        e_k.i2,
                        e_k.j1,
                        e_k.j2,
                        e_k.kind == "STEP_MATCH",
                        (r_lo_w + e_k.i1, r_lo_w + e_k.i2, e_k.unit_tokens)
                        if e_k.kind == "TANDEM_CNV"
                        else None,
                    )
                else:
                    i1_k, i2_k, j1_k, j2_k, ek_k, can_k = e_k[:6]
                    ent_2d = (
                        i1_k,
                        i2_k,
                        j1_k,
                        j2_k,
                        ek_k in ("EQUAL", "STEP"),
                        (r_lo_w + i1_k, r_lo_w + i2_k, can_k)
                        if ek_k in ("SV_CNV", "SUB_CNV")
                        else None,
                    )
                if ent_2d not in seen_edges_2d:
                    seen_edges_2d.add(ent_2d)
                    uniq_edges_2d.append(ent_2d)

        while True:
            unk_r_cuts = {0, m_w}
            unk_q_cuts = {0, n_w}
            for ub0, ub1, uq0, uq1 in cur_unk_2d:
                unk_r_cuts.add(ub0)
                unk_r_cuts.add(ub1)
                unk_q_cuts.add(uq0)
                unk_q_cuts.add(uq1)
            sweep_boxes: list[tuple[tuple[int, int, int, int], bool, CNVLocusKey | None]] = [
                (ubx, True, None) for ubx in cur_unk_2d
            ]
            for i1_k, i2_k, j1_k, j2_k, is_step_k, cnv_k in uniq_edges_2d:
                if is_step_k and i2_k - i1_k > 1:
                    d_k = i1_k - j1_k
                    cuts_k = sorted(unk_r_cuts | {qc_u + d_k for qc_u in unk_q_cuts})
                    pos_k = bisect.bisect_right(cuts_k, i1_k)
                    cur_k = i1_k
                    while pos_k < len(cuts_k) and cuts_k[pos_k] < i2_k:
                        nxt_k = cuts_k[pos_k]
                        if nxt_k > cur_k:
                            sweep_boxes.append(((cur_k, nxt_k, cur_k - d_k, nxt_k - d_k), False, None))
                            cur_k = nxt_k
                        pos_k += 1
                    if cur_k < i2_k:
                        sweep_boxes.append(((cur_k, i2_k, cur_k - d_k, i2_k - d_k), False, None))
                else:
                    sweep_boxes.append(((i1_k, i2_k, j1_k, j2_k), False, cnv_k))

            sweep_boxes.sort(key=lambda item: item[0])
            suffix_q_2d = [n_w] * (len(sweep_boxes) + 1)
            for idx_s in range(len(sweep_boxes) - 1, -1, -1):
                suffix_q_2d[idx_s] = min(suffix_q_2d[idx_s + 1], sweep_boxes[idx_s][0][2])
            new_unk_2d: list[tuple[int, int, int, int]] = []
            ambig_from_2d: set[CNVLocusKey] = set()
            cur_b0 = m_w
            cur_q0 = n_w
            end_b = end_q = 0
            blk_cnvs_2d: list[CNVLocusKey] = []
            blk_unk = False
            for idx_s, ((i1_b, i2_b, j1_b, j2_b), is_unk_b, cnv_b) in enumerate(sweep_boxes):
                cur_b0 = min(cur_b0, i1_b)
                cur_q0 = min(cur_q0, j1_b)
                end_b = max(end_b, i2_b)
                end_q = max(end_q, j2_b)
                if is_unk_b:
                    blk_unk = True
                elif cnv_b is not None:
                    blk_cnvs_2d.append(cnv_b)
                if idx_s + 1 < len(sweep_boxes) and (
                    end_b > sweep_boxes[idx_s + 1][0][0] or end_q > suffix_q_2d[idx_s + 1]
                ):
                    continue
                if blk_unk:
                    new_unk_2d.append((cur_b0, end_b, cur_q0, end_q))
                    ambig_from_2d.update(blk_cnvs_2d)
                cur_b0 = m_w
                cur_q0 = n_w
                end_b = end_q = 0
                blk_cnvs_2d = []
                blk_unk = False
            if new_unk_2d == cur_unk_2d:
                for ub0, ub1, uq0, uq1 in new_unk_2d:
                    unk_ref_ranks_p2.append((r_lo_w + ub0, r_lo_w + ub1))
                    unk_q_ranks_p2.append((uq0, uq1))
                extra_ambig_cnvs.update(ambig_from_2d)
                break
            cur_unk_2d = new_unk_2d

    unk_ref_merged_p2 = _merge_rank_spans(unk_ref_ranks_p2)
    if not unk_ref_merged_p2:
        unk_ref_merged_p2 = ((r_lo_w, r_hi_w),)
    unk_q_merged_p2 = _merge_rank_spans(unk_q_ranks_p2)
    if not unk_q_merged_p2 and n_w > 0:
        unk_q_merged_p2 = ((0, n_w),)

    unamb_cnvs_out: list[WindowCNVObservation] = []
    sub_cnvs_out: list[WindowCNVObservation] = []
    ambig_cnvs_out: set[CNVLocusKey] = set(extra_ambig_cnvs)
    for lk in sorted(all_cnv_keys_fb):
        if lk in ambig_cnvs_out or _rank_span_overlaps(lk[0], lk[1], unk_ref_merged_p2):
            ambig_cnvs_out.add(lk)
            continue
        obs0 = per_c_cnvs[0].get(lk)
        if obs0 is not None and all(
            (lk in cm and cm[lk].k_alt == obs0.k_alt) for cm in per_c_cnvs[1:]
        ):
            if obs0.is_sv_cnv:
                unamb_cnvs_out.append(obs0)
            else:
                sub_cnvs_out.append(obs0)
        else:
            ambig_cnvs_out.add(lk)

    common_eq_fb = tuple(
        es
        for es in sorted(set.intersection(*per_c_eq) if per_c_eq else ())
        if not _rank_span_overlaps(es[0], es[1], unk_ref_merged_p2)
    )
    common_mr_fb = tuple(
        r_m
        for r_m in sorted(set.intersection(*per_c_mr) if per_c_mr else ())
        if not _rank_span_overlaps(r_m, r_m + 1, unk_ref_merged_p2)
    )
    merged_np_out = (
        tuple(merge_intervals(all_loss_ivs)) if all_loss_ivs else ()
    )
    has_proven_p2 = bool(
        unamb_cnvs_out or sub_cnvs_out or common_eq_fb or common_mr_fb
    )

    return (
        _SolvedContigWindow(
            anc_l=anc_l_w,
            anc_r=anc_r_w,
            member_tdev_indices=kept_tup,
            is_single_full_tdev=is_single_full,
            win_has_mh=bool(mh_w),
            fallback_reason=fb_reason,
            unambiguous_cnvs=tuple(unamb_cnvs_out),
            subthreshold_cnvs=tuple(sub_cnvs_out),
            ambiguous_cnv_loci=tuple(sorted(ambig_cnvs_out)),
            unambiguous_dels=(),
            has_del_ambiguity=True,
            equal_copy_spans=common_eq_fb,
            non_preserved_ref_bp_ivs=merged_np_out,
            matched_1to1_ranks=common_mr_fb,
            internal_ins_ranks=tuple(sorted(union_ins_r)),
            unmatched_ins_node_ids=tuple(sorted(union_unm_nids)),
            solve_status="partial" if has_proven_p2 else "unresolved",
            fallback_stop_reasons=tuple(dict.fromkeys(stop_reasons_p2)),
            unknown_ref_bp_ivs=_rank_spans_to_bp_ivs(unk_ref_merged_p2),
            unknown_ref_rank_spans=unk_ref_merged_p2,
            unknown_query_rank_spans=unk_q_merged_p2,
            del_consensus_suspended=True,
        ),
        None,
    )


def _solve_atomic_windows_for_fragment(
    norm_frag: PathFragment,
    ref_steps: Sequence[Step],
    analysis: _ContigAnalysis,
    main_chain: Sequence[ProjectedAnchor],
    all_normal_subdevs: Sequence[tuple[int, int, int, int, bool, int]],
    terminal_devs: Sequence[tuple[tuple[int, int], DeviationSegment]],
    unnormalized_branch_ranges: Sequence[tuple[int, int]],
    graph: GFAGraph,
    config: BuildConfig,
) -> tuple[list[_SolvedContigWindow], tuple[int, ...]]:
    """
    Coalesce touching normal sub-deviations and boundary-absorbed `main_chain`
    anchors on `norm_frag` into disjoint atomic competition windows, and run
    `solve_window_dag` on each window containing at least one kept `terminal_dev`.
    """
    micro_ins: set[int] = set()
    for ta_m, tb_m, bs_m, be_m, _, k_idx_m in all_normal_subdevs:
        if k_idx_m < 0 and ta_m + 1 == tb_m and be_m > bs_m:
            micro_ins.add(tb_m)

    if not terminal_devs or not all_normal_subdevs:
        return [], tuple(sorted(micro_ins))

    n_ref = len(ref_steps)
    n_frag = len(norm_frag.steps)
    use_lazy_both = isinstance(norm_frag.steps, LazyStepTuple) and isinstance(
        ref_steps, LazyStepTuple
    )
    f_codes = norm_frag.steps._codes if use_lazy_both else None  # type: ignore[union-attr]
    r_codes = ref_steps._codes if use_lazy_both else None  # type: ignore[union-attr]

    def _ov_unnorm(bs: int, be: int) -> bool:
        for us, ue in unnormalized_branch_ranges:
            if bs == be:
                if us <= bs <= ue:
                    return True
            elif max(bs, us) < min(be, ue):
                return True
        return False

    def _inv_boundary_between(
        anc_l_c: int, r_lo_c: int, r_hi_c: int, anc_r_c: int
    ) -> bool:
        return any(
            max(r_lo_c, n_lo) <= min(r_hi_c - 1, n_hi)
            and not (n_lo <= anc_l_c and anc_r_c <= n_hi)
            for n_lo, n_hi in analysis.normalized_inv_rank_spans
        )

    sub_sorted = sorted(all_normal_subdevs, key=lambda x: (x[0], x[1]))
    tdev_rank_to_b: dict[int, int] = {}
    for ta_s, tb_s, bs_s, be_s, _, _ in sub_sorted:
        if 0 < bs_s <= n_frag:
            tdev_rank_to_b.setdefault(ta_s, bs_s - 1)
        if 0 <= be_s < n_frag:
            tdev_rank_to_b.setdefault(tb_s, be_s)

    is_lazy_mc = isinstance(main_chain, LazyProjectedAnchorSequence)
    mc_r_arr = main_chain.rank_in_b if is_lazy_mc else None  # type: ignore[union-attr]
    mc_b_arr = main_chain.branch_step_idx if is_lazy_mc else None  # type: ignore[union-attr]
    mc_dict: dict[int, int] | None = None
    mc_sorted_r: list[int] | None = None

    def _frag_idx_of_rank(r: int) -> int:
        if r not in analysis.covered_ranks:
            return -1
        if r in tdev_rank_to_b:
            return tdev_rank_to_b[r]
        if is_lazy_mc:
            assert mc_r_arr is not None and mc_b_arr is not None
            n_mc = int(mc_r_arr.shape[0])
            pos = int(np.searchsorted(mc_r_arr, r, side="left"))
            if pos < n_mc and int(mc_r_arr[pos]) == r:
                return int(mc_b_arr[pos])
            if 0 < pos:
                rp = int(mc_r_arr[pos - 1])
                cb = int(mc_b_arr[pos - 1]) + (r - rp)
                if 0 <= cb < n_frag:
                    if use_lazy_both:
                        assert f_codes is not None and r_codes is not None
                        if int(f_codes[cb]) == int(r_codes[r]):
                            return cb
                    elif norm_frag.steps[cb].token == ref_steps[r].token:
                        return cb
            return -1
        nonlocal mc_dict, mc_sorted_r
        if mc_dict is None:
            mc_dict = {
                anc.rank_in_b: anc.branch_step_idx for anc in main_chain
            }
            mc_dict.update(tdev_rank_to_b)
            mc_sorted_r = sorted(mc_dict.keys())
        if r in mc_dict:
            return mc_dict[r]
        assert mc_sorted_r is not None
        pos = bisect.bisect_left(mc_sorted_r, r)
        if 0 < pos < len(mc_sorted_r):
            rp = mc_sorted_r[pos - 1]
            cb = mc_dict[rp] + (r - rp)
            if 0 <= cb < n_frag and norm_frag.steps[cb].token == ref_steps[r].token:
                return cb
        return -1

    def _branch_contains_ref_rank_nid(b_lo_c: int, b_hi_c: int, r_anc: int) -> bool:
        if b_hi_c <= b_lo_c:
            return False
        if use_lazy_both:
            assert f_codes is not None and r_codes is not None
            target_nid = abs(int(r_codes[r_anc]))
            return bool(np.any(np.abs(f_codes[b_lo_c:b_hi_c]) == target_nid))
        target_s = ref_steps[r_anc].node_id
        return any(
            norm_frag.steps[jj].node_id == target_s
            for jj in range(b_lo_c, b_hi_c)
        )

    # [anc_l, anc_r, b_lo, b_hi, has_mh, kept_tdev_indices]
    win_list: list[list[Any]] = [
        [
            ta_s,
            tb_s,
            bs_s,
            be_s,
            mh_s,
            [k_idx_s] if k_idx_s >= 0 else [],
        ]
        for ta_s, tb_s, bs_s, be_s, mh_s, k_idx_s in sub_sorted
    ]

    changed = True
    while changed:
        changed = False
        idx_w = 0
        while idx_w < len(win_list):
            anc_l_w, anc_r_w, b_lo_w, b_hi_w, mh_w, kept_w = win_list[idx_w]
            if not kept_w:
                idx_w += 1
                continue

            if anc_l_w >= 1 and _branch_contains_ref_rank_nid(
                b_lo_w, b_hi_w, anc_l_w
            ):
                if idx_w > 0 and win_list[idx_w - 1][1] == anc_l_w:
                    prev_w = win_list[idx_w - 1]
                    new_l = prev_w[0]
                    new_blo = prev_w[2]
                    if (
                        (
                            graph.ref_step_ranges[anc_r_w][0]
                            - graph.ref_step_ranges[new_l][1]
                        )
                        <= config.max_jump
                        and _contig_covers_anchor_pair(analysis, new_l, anc_r_w)
                        and not _ov_unnorm(new_blo - 1, b_hi_w + 1)
                        and not _inv_boundary_between(
                            new_l, new_l + 1, anc_r_w, anc_r_w
                        )
                    ):
                        win_list[idx_w - 1] = [
                            new_l,
                            anc_r_w,
                            new_blo,
                            b_hi_w,
                            bool(prev_w[4] or mh_w),
                            prev_w[5] + kept_w,
                        ]
                        del win_list[idx_w]
                        changed = True
                        continue
                else:
                    cand_l = anc_l_w - 1
                    cand_b_anc = _frag_idx_of_rank(cand_l)
                    if (
                        cand_b_anc >= 0
                        and cand_b_anc + 1 == b_lo_w - 1
                        and (
                            graph.ref_step_ranges[anc_r_w][0]
                            - graph.ref_step_ranges[cand_l][1]
                        )
                        <= config.max_jump
                        and _contig_covers_anchor_pair(analysis, cand_l, anc_r_w)
                        and not _ov_unnorm(cand_b_anc, b_hi_w + 1)
                        and not _inv_boundary_between(
                            cand_l, cand_l + 1, anc_r_w, anc_r_w
                        )
                    ):
                        win_list[idx_w] = [
                            cand_l,
                            anc_r_w,
                            b_lo_w - 1,
                            b_hi_w,
                            mh_w,
                            kept_w,
                        ]
                        changed = True
                        continue

            if anc_r_w <= n_ref - 2 and _branch_contains_ref_rank_nid(
                b_lo_w, b_hi_w, anc_r_w
            ):
                if idx_w + 1 < len(win_list) and win_list[idx_w + 1][0] == anc_r_w:
                    next_w = win_list[idx_w + 1]
                    new_r = next_w[1]
                    new_bhi = next_w[3]
                    if (
                        (
                            graph.ref_step_ranges[new_r][0]
                            - graph.ref_step_ranges[anc_l_w][1]
                        )
                        <= config.max_jump
                        and _contig_covers_anchor_pair(analysis, anc_l_w, new_r)
                        and not _ov_unnorm(b_lo_w - 1, new_bhi + 1)
                        and not _inv_boundary_between(
                            anc_l_w, anc_l_w + 1, new_r, new_r
                        )
                    ):
                        win_list[idx_w] = [
                            anc_l_w,
                            new_r,
                            b_lo_w,
                            new_bhi,
                            bool(mh_w or next_w[4]),
                            kept_w + next_w[5],
                        ]
                        del win_list[idx_w + 1]
                        changed = True
                        continue
                else:
                    cand_r = anc_r_w + 1
                    cand_b_anc = _frag_idx_of_rank(cand_r)
                    if (
                        cand_b_anc >= 0
                        and cand_b_anc == b_hi_w + 1
                        and (
                            graph.ref_step_ranges[cand_r][0]
                            - graph.ref_step_ranges[anc_l_w][1]
                        )
                        <= config.max_jump
                        and _contig_covers_anchor_pair(analysis, anc_l_w, cand_r)
                        and not _ov_unnorm(b_lo_w - 1, cand_b_anc + 1)
                        and not _inv_boundary_between(
                            anc_l_w, anc_l_w + 1, cand_r, cand_r
                        )
                    ):
                        win_list[idx_w] = [
                            anc_l_w,
                            cand_r,
                            b_lo_w,
                            b_hi_w + 1,
                            mh_w,
                            kept_w,
                        ]
                        changed = True
                        continue

            idx_w += 1

    scfg = ShadowSolverConfig(
        min_sv_len=config.min_sv_len,
        cluster_id=config.cluster_id,
        cluster_win_id=config.cluster_win_id,
        verify_small_windows_with_oracle=False,
    )
    solved_out: list[_SolvedContigWindow] = []
    for anc_l_w, anc_r_w, b_lo_w, b_hi_w, mh_w, kept_w in win_list:
        if not kept_w:
            continue
        r_lo_w = anc_l_w + 1
        r_hi_w = anc_r_w
        m_w = r_hi_w - r_lo_w
        n_w = b_hi_w - b_lo_w
        if m_w <= 0 and n_w <= 0:
            continue
        kept_tup = tuple(kept_w)
        is_single_full = (
            len(kept_tup) == 1
            and terminal_devs[kept_tup[0]][0] == (anc_l_w, anc_r_w)
        )
        if m_w > scfg.dag_max_steps_per_side or n_w > scfg.dag_max_steps_per_side:
            solved_out.append(
                _solve_window_fallback_on_slices(
                    r_slice=ref_steps[r_lo_w:r_hi_w],
                    b_slice=norm_frag.steps[b_lo_w:b_hi_w],
                    anc_l_w=anc_l_w,
                    anc_r_w=anc_r_w,
                    kept_tup=kept_tup,
                    is_single_full=is_single_full,
                    mh_w=bool(mh_w),
                    fb_reason=f"step_limit({m_w}x{n_w}>{scfg.dag_max_steps_per_side})",
                    graph=graph,
                    config=config,
                )
            )
            continue
        if (m_w + 1) * (n_w + 1) > scfg.dag_max_state_cells:
            solved_out.append(
                _solve_window_fallback_on_slices(
                    r_slice=ref_steps[r_lo_w:r_hi_w],
                    b_slice=norm_frag.steps[b_lo_w:b_hi_w],
                    anc_l_w=anc_l_w,
                    anc_r_w=anc_r_w,
                    kept_tup=kept_tup,
                    is_single_full=is_single_full,
                    mh_w=bool(mh_w),
                    fb_reason=f"cell_limit({(m_w + 1) * (n_w + 1)}>{scfg.dag_max_state_cells})",
                    graph=graph,
                    config=config,
                )
            )
            continue

        prob = WindowProblem(
            ref_steps=tuple(ref_steps[r_lo_w:r_hi_w]),
            branch_steps=tuple(norm_frag.steps[b_lo_w:b_hi_w]),
            nodes=graph.nodes,
            ref_rank_offset=r_lo_w,
            ref_bp_offset=graph.ref_step_ranges[anc_l_w][1],
        )
        w_res = solve_window_dag(prob, scfg)
        if w_res.fallback_reason is not None:
            solved_out.append(
                _solve_window_fallback_on_slices(
                    r_slice=prob.ref_steps,
                    b_slice=prob.branch_steps,
                    anc_l_w=anc_l_w,
                    anc_r_w=anc_r_w,
                    kept_tup=kept_tup,
                    is_single_full=is_single_full,
                    mh_w=bool(mh_w),
                    fb_reason=w_res.fallback_reason,
                    graph=graph,
                    config=config,
                )
            )
            continue
        solved_out.append(
            _SolvedContigWindow(
                anc_l=anc_l_w,
                anc_r=anc_r_w,
                member_tdev_indices=kept_tup,
                is_single_full_tdev=is_single_full,
                win_has_mh=bool(mh_w),
                fallback_reason=None,
                unambiguous_cnvs=w_res.unambiguous_cnvs,
                subthreshold_cnvs=w_res.subthreshold_cnvs,
                ambiguous_cnv_loci=w_res.ambiguous_cnv_loci,
                unambiguous_dels=w_res.unambiguous_dels,
                has_del_ambiguity=w_res.has_del_ambiguity,
                equal_copy_spans=w_res.equal_copy_spans,
                non_preserved_ref_bp_ivs=w_res.non_preserved_ref_bp_ivs,
                matched_1to1_ranks=w_res.matched_1to1_ranks,
                internal_ins_ranks=w_res.internal_ins_ranks,
                unmatched_ins_node_ids=w_res.unmatched_ins_node_ids,
                optimal_score=w_res.optimal_score,
                n_optimal_paths=w_res.n_optimal_paths,
                replay_verified=w_res.replay_verified,
                single_consumption_verified=w_res.single_consumption_verified,
            )
        )

    return solved_out, tuple(sorted(micro_ins))


_STAGE4_FORK_CTX: _Stage4ForkContext | None = None


def _rebind_stage4_result_after_ipc(
    res: _FragmentStage4Result,
    target_node_lens: np.ndarray | None,
) -> None:
    if target_node_lens is not None:
        for ch in res.inv_chains:
            for _, sub_provs in ch.novel_unresolved_slices:
                if (
                    isinstance(sub_provs, LazyProvenanceTuple)
                    and int(sub_provs._node_lens.shape[0]) == 0
                ):
                    sub_provs.rebind_node_lens(target_node_lens)
        for _, dev in res.terminal_devs:
            if (
                isinstance(dev.branch_provenance, LazyProvenanceTuple)
                and int(dev.branch_provenance._node_lens.shape[0]) == 0
            ):
                dev.branch_provenance.rebind_node_lens(target_node_lens)
        for _, dev in res.large_jump_devs:
            if (
                isinstance(dev.branch_provenance, LazyProvenanceTuple)
                and int(dev.branch_provenance._node_lens.shape[0]) == 0
            ):
                dev.branch_provenance.rebind_node_lens(target_node_lens)
    vc_ipc = res.visit_counts_ipc
    if isinstance(vc_ipc, np.ndarray):
        res.analysis.node_visit_counts = CompactVisitCounts(multi_nids=vc_ipc)
    elif isinstance(vc_ipc, dict):
        res.analysis.node_visit_counts = vc_ipc
    res.visit_counts_ipc = None


def _analyze_single_normal_fragment(
    frag_idx: int,
    ctx: _Stage4ForkContext,
    *,
    for_ipc: bool,
) -> _FragmentStage4Result:
    """
    Pure per-fragment Stage 2.4 analysis: inversion normalization, weighted LIS,
    deviation extraction, local re-anchoring, micro-variant filtering, and IPC stripping.
    """
    graph = ctx.graph
    config = ctx.config
    normal_fragments_sorted = ctx.normal_fragments_sorted
    ref_steps = ctx.ref_steps
    n_ref = ctx.n_ref
    top_state_key = ctx.top_state_key
    claimed_source_intervals = ctx.claimed_source_intervals
    target_node_lens = ctx.target_node_lens
    frag = normal_fragments_sorted[frag_idx]

    had_cum = (
        isinstance(frag.provenance, LazyProvenanceTuple)
        and frag.provenance._cum_cache[0] is not None
    )

    inv_res = normalize_inversions_top_level(frag, graph, config)
    norm_frag = inv_res.normalized_fragment
    proj_anchors = project_steps_onto_backbone(
        norm_frag.steps,
        norm_frag.provenance,
        ref_steps,
        graph.nodes,
        lo=0,
        hi=n_ref,
    )
    main_chain, lis_mh = compute_weighted_lis(proj_anchors)

    if (
        isinstance(main_chain, LazyProjectedAnchorSequence)
        and isinstance(norm_frag.steps, LazyStepTuple)
        and isinstance(ref_steps, LazyStepTuple)
    ):
        cov_ranks: set[int] | CompactRankSet = CompactRankSet(n_ref)
        mc_b = main_chain.branch_step_idx
        mc_r = main_chain.rank_in_b
        cov_ranks.add_array(mc_r)
        exact_ref_match_mask: np.ndarray | None = None
        if int(mc_b.shape[0]) > 1:
            b_starts = mc_b[:-1] + 1
            b_ends = mc_b[1:]
            r_starts = mc_r[:-1] + 1
            r_ends = mc_r[1:]
            b_lens = b_ends - b_starts
            r_lens = r_ends - r_starts
            exact_ref_match_mask = (b_lens == 0) & (r_lens == 0)
            unnorm_ranges = inv_res.unnormalized_branch_ranges
            f_codes_arr = norm_frag.steps._codes
            r_codes_arr = ref_steps._codes

            is_1x1 = (b_lens == 1) & (r_lens == 1)
            if bool(np.any(is_1x1)):
                idx_1x1 = np.flatnonzero(is_1x1)
                b_1x1 = b_starts[idx_1x1]
                r_1x1 = r_starts[idx_1x1]
                eq_1x1_sub = f_codes_arr[b_1x1] == r_codes_arr[r_1x1]
                if bool(np.any(eq_1x1_sub)):
                    eq_1x1_k = idx_1x1[eq_1x1_sub]
                    if unnorm_ranges:
                        kept_1x1_k = [
                            k
                            for k in eq_1x1_k.tolist()
                            if not any(
                                max(int(b_starts[k]), u_s)
                                < min(int(b_ends[k]), u_e)
                                for u_s, u_e in unnorm_ranges
                            )
                        ]
                        if kept_1x1_k:
                            kept_arr = np.asarray(kept_1x1_k, dtype=np.int32)
                            exact_ref_match_mask[kept_arr] = True
                            cov_ranks.add_array(r_starts[kept_arr])
                    else:
                        exact_ref_match_mask[eq_1x1_k] = True
                        cov_ranks.add_array(r_starts[eq_1x1_k])

            eq_gt1_k = np.flatnonzero(
                (r_lens > 1) & (b_lens == r_lens)
            ).tolist()
            for k in eq_gt1_k:
                b_s = int(b_starts[k])
                b_e = int(b_ends[k])
                overlaps_unnorm = any(
                    max(b_s, u_s) < min(b_e, u_e) for u_s, u_e in unnorm_ranges
                )
                if not overlaps_unnorm:
                    r_s = int(r_starts[k])
                    r_e = int(r_ends[k])
                    if bool(
                        np.array_equal(
                            f_codes_arr[b_s:b_e], r_codes_arr[r_s:r_e]
                        )
                    ):
                        exact_ref_match_mask[k] = True
                        cov_ranks.add_range(r_s, r_e)
    else:
        exact_ref_match_mask = None
        cov_ranks = {anc.rank_in_b for anc in main_chain}
        for k in range(len(main_chain) - 1):
            al = main_chain[k]
            ar = main_chain[k + 1]
            b_s = al.branch_step_idx + 1
            b_e = ar.branch_step_idx
            overlaps_unnorm = any(
                max(b_s, u_s) < min(b_e, u_e)
                for u_s, u_e in inv_res.unnormalized_branch_ranges
            )
            if not overlaps_unnorm and norm_frag.steps[b_s:b_e] == tuple(
                ref_steps[al.rank_in_b + 1 : ar.rank_in_b]
            ):
                for r in range(al.rank_in_b, ar.rank_in_b + 1):
                    cov_ranks.add(r)

    unnorm_rank_spans: list[tuple[int, int]] = []
    unnorm_gap_spans: list[tuple[int, int]] = []
    norm_inv_rank_spans: list[tuple[int, int]] = []
    for ch in inv_res.chains:
        if not ch.normalized:
            unnorm_rank_spans.append((ch.rmin, ch.rmax))
        else:
            norm_inv_rank_spans.append((ch.rmin, ch.rmax))
    if inv_res.unnormalized_branch_ranges and main_chain:
        u_ranges_sp = inv_res.unnormalized_branch_ranges
        if isinstance(main_chain, LazyProjectedAnchorSequence):
            mc_b_u = main_chain.branch_step_idx
            mc_r_u = main_chain.rank_in_b
            for k_u in range(int(mc_b_u.shape[0]) - 1):
                bs_u = int(mc_b_u[k_u]) + 1
                be_u = int(mc_b_u[k_u + 1])
                if any(max(bs_u, us) < min(be_u, ue) for us, ue in u_ranges_sp):
                    r_lo_u = int(mc_r_u[k_u])
                    r_hi_u = int(mc_r_u[k_u + 1])
                    if r_lo_u + 1 <= r_hi_u - 1:
                        unnorm_rank_spans.append((r_lo_u + 1, r_hi_u - 1))
                    else:
                        unnorm_gap_spans.append((r_lo_u, r_hi_u))
        else:
            for k_u in range(len(main_chain) - 1):
                bs_u = main_chain[k_u].branch_step_idx + 1
                be_u = main_chain[k_u + 1].branch_step_idx
                if any(max(bs_u, us) < min(be_u, ue) for us, ue in u_ranges_sp):
                    r_lo_u = main_chain[k_u].rank_in_b
                    r_hi_u = main_chain[k_u + 1].rank_in_b
                    if r_lo_u + 1 <= r_hi_u - 1:
                        unnorm_rank_spans.append((r_lo_u + 1, r_hi_u - 1))
                    else:
                        unnorm_gap_spans.append((r_lo_u, r_hi_u))
    if len(unnorm_rank_spans) > 1:
        unnorm_rank_spans = sorted(set(unnorm_rank_spans))

    visit_counts = compute_raw_visit_counts(norm_frag.steps)
    analysis = _ContigAnalysis(
        raw_fragment=_ContigFragMeta(
            hap_id=frag.hap_id, src_path=frag.src_path
        ),
        lis_multi_hit=lis_mh,
        covered_ranks=cov_ranks,
        unnormalized_rank_spans=unnorm_rank_spans,
        large_jump_rank_spans=[],
        node_visit_counts=visit_counts,
        has_main_chain=bool(main_chain),
        contig_idx=frag_idx,
        normalized_inv_rank_spans=norm_inv_rank_spans,
        unnormalized_gap_spans=unnorm_gap_spans,
    )

    if for_ipc:
        inv_chains = [
            _strip_chain_node_lens(ch, target_node_lens)
            for ch in inv_res.chains
        ]
    else:
        inv_chains = list(inv_res.chains)

    # Fast vectorized filtering of micro-SNP deviations (< min_sv_len with 0 ref nodes)
    # on chromosome-scale contigs before allocating DeviationSegment objects
    if (
        isinstance(main_chain, LazyProjectedAnchorSequence)
        and isinstance(norm_frag.steps, LazyStepTuple)
        and isinstance(ref_steps, LazyStepTuple)
        and graph._node_lens is not None
        and (
            int(norm_frag.steps._codes.shape[0]) == 0
            or int(np.abs(norm_frag.steps._codes).max())
            < int(graph._node_lens.shape[0])
        )
        and graph._ref_cum_offsets is not None
        and graph._nid_to_ref_rank is not None
        and isinstance(graph.global_ref_nodes, CompactRefNodeSet)
        and len(graph.global_ref_nodes._extra) == 0
    ):
        raw_devs: list[DeviationSegment] = []
        n_frag_steps = len(norm_frag.steps)
        unnorm_ranges = inv_res.unnormalized_branch_ranges

        def _ov_unnorm(bs: int, be: int) -> bool:
            if not unnorm_ranges:
                return False
            for us, ue in unnorm_ranges:
                if bs == be:
                    if us <= bs <= ue:
                        return True
                elif max(bs, us) < min(be, ue):
                    return True
            return False

        mh_flag = (
            ("1",)
            if (
                isinstance(proj_anchors, LazyProjectedAnchorSequence)
                and proj_anchors.has_multi_hit
            )
            else ()
        )

        mc_b = main_chain.branch_step_idx
        mc_r = main_chain.rank_in_b
        if int(mc_b.shape[0]) == 0:
            if n_frag_steps > 0 and not _ov_unnorm(0, n_frag_steps):
                raw_devs.append(
                    DeviationSegment(
                        hap_id=norm_frag.hap_id,
                        src_path=norm_frag.src_path,
                        left_anchor_rank="START",
                        right_anchor_rank="END",
                        branch_start_idx=0,
                        branch_end_idx=n_frag_steps,
                        branch_steps=norm_frag.steps[0:n_frag_steps],
                        branch_provenance=norm_frag.provenance[0:n_frag_steps],
                        backbone_steps=(),
                        multi_hit_nodes=mh_flag,
                        is_unanchored_start=True,
                        is_unanchored_end=True,
                    )
                )
        else:
            first_b = int(mc_b[0])
            if first_b > 0 and not _ov_unnorm(0, first_b):
                raw_devs.append(
                    DeviationSegment(
                        hap_id=norm_frag.hap_id,
                        src_path=norm_frag.src_path,
                        left_anchor_rank="START",
                        right_anchor_rank=int(mc_r[0]),
                        branch_start_idx=0,
                        branch_end_idx=first_b,
                        branch_steps=norm_frag.steps[0:first_b],
                        branch_provenance=norm_frag.provenance[0:first_b],
                        backbone_steps=(),
                        multi_hit_nodes=mh_flag,
                        is_unanchored_start=True,
                        is_unanchored_end=False,
                    )
                )

            if int(mc_b.shape[0]) > 1:
                f_nids = np.abs(norm_frag.steps._codes)
                f_lens = graph._node_lens[f_nids]
                frag_cum_bp = np.empty(n_frag_steps + 1, dtype=np.int64)
                frag_cum_bp[0] = 0
                np.cumsum(f_lens, dtype=np.int64, out=frag_cum_bp[1:])

                m_len_ref = int(graph.global_ref_nodes._mask.shape[0])
                f_is_ref = (
                    (f_nids < m_len_ref)
                    & graph.global_ref_nodes._mask[
                        np.minimum(f_nids, max(0, m_len_ref - 1))
                    ]
                ).astype(np.int32)
                frag_cum_ref = np.empty(n_frag_steps + 1, dtype=np.int32)
                frag_cum_ref[0] = 0
                np.cumsum(f_is_ref, dtype=np.int32, out=frag_cum_ref[1:])

                r_rank_len = int(graph._nid_to_ref_rank.shape[0])
                f_is_uniq_ref = (
                    (f_nids < r_rank_len)
                    & (
                        graph._nid_to_ref_rank[
                            np.minimum(f_nids, max(0, r_rank_len - 1))
                        ]
                        >= 0
                    )
                ).astype(np.int32)
                frag_cum_uniq_ref = np.empty(
                    n_frag_steps + 1, dtype=np.int32
                )
                frag_cum_uniq_ref[0] = 0
                np.cumsum(
                    f_is_uniq_ref, dtype=np.int32, out=frag_cum_uniq_ref[1:]
                )

                b_starts = mc_b[:-1] + 1
                b_ends = mc_b[1:]
                r_starts = mc_r[:-1] + 1
                r_ends = mc_r[1:]

                b_bp = frag_cum_bp[b_ends] - frag_cum_bp[b_starts]
                r_bp = (
                    graph._ref_cum_offsets[r_ends]
                    - graph._ref_cum_offsets[r_starts]
                )
                b_ref_hits = frag_cum_ref[b_ends] - frag_cum_ref[b_starts]
                b_uniq_ref_hits = (
                    frag_cum_uniq_ref[b_ends] - frag_cum_uniq_ref[b_starts]
                )

                # Keep only non-identical pairs that can produce an SV >= min_sv_len, LARGE_JUMP, DUP_TRA, or local re-anchoring
                cand_mask = (
                    (b_bp >= config.min_sv_len)
                    | (r_bp >= config.min_sv_len)
                    | (r_bp > config.max_jump)
                    | (b_uniq_ref_hits > 0)
                    | ((r_bp > 0) & (b_ref_hits > 0))
                )
                if exact_ref_match_mask is not None:
                    cand_mask &= ~exact_ref_match_mask

                ref_codes_abs = np.abs(ref_steps._codes)
                for k in np.flatnonzero(cand_mask).tolist():
                    b_s = int(b_starts[k])
                    b_e = int(b_ends[k])
                    if _ov_unnorm(b_s, b_e):
                        continue
                    r_left = int(mc_r[k])
                    r_right = int(mc_r[k + 1])
                    r_s = r_left + 1
                    if (
                        int(b_bp[k]) < config.min_sv_len
                        and int(r_bp[k]) < config.min_sv_len
                        and int(r_bp[k]) <= config.max_jump
                        and int(b_uniq_ref_hits[k]) == 0
                    ):
                        if b_e - b_s == 1 and r_right - r_s == 1:
                            if int(f_nids[b_s]) != int(ref_codes_abs[r_s]):
                                continue
                        elif set(f_nids[b_s:b_e].tolist()).isdisjoint(
                            ref_codes_abs[r_s:r_right].tolist()
                        ):
                            continue
                    br_st = norm_frag.steps[b_s:b_e]
                    b_st: Any = ref_steps[r_s:r_right]
                    if br_st != b_st:
                        raw_devs.append(
                            DeviationSegment(
                                hap_id=norm_frag.hap_id,
                                src_path=norm_frag.src_path,
                                left_anchor_rank=r_left,
                                right_anchor_rank=r_right,
                                branch_start_idx=b_s,
                                branch_end_idx=b_e,
                                branch_steps=br_st,
                                branch_provenance=norm_frag.provenance[b_s:b_e],
                                backbone_steps=b_st,
                                multi_hit_nodes=mh_flag,
                                is_unanchored_start=False,
                                is_unanchored_end=False,
                                left_anchor_contiguous=(
                                    True
                                    if b_s >= b_e
                                    else _step_boundary_contiguous(
                                        norm_frag.provenance, b_s
                                    )
                                ),
                            )
                        )

            last_b = int(mc_b[-1])
            if last_b + 1 < n_frag_steps and not _ov_unnorm(last_b + 1, n_frag_steps):
                raw_devs.append(
                    DeviationSegment(
                        hap_id=norm_frag.hap_id,
                        src_path=norm_frag.src_path,
                        left_anchor_rank=int(mc_r[-1]),
                        right_anchor_rank="END",
                        branch_start_idx=last_b + 1,
                        branch_end_idx=n_frag_steps,
                        branch_steps=norm_frag.steps[last_b + 1 : n_frag_steps],
                        branch_provenance=norm_frag.provenance[
                            last_b + 1 : n_frag_steps
                        ],
                        backbone_steps=(),
                        multi_hit_nodes=mh_flag,
                        is_unanchored_start=False,
                        is_unanchored_end=True,
                    )
                )
    else:
        raw_devs = extract_deviations(
            fragment=norm_frag,
            main_chain=main_chain,
            backbone_steps=ref_steps,
            is_top_level=True,
            lo=0,
            hi=n_ref,
            unnormalized_branch_ranges=inv_res.unnormalized_branch_ranges,
            all_projected_anchors=proj_anchors,
        )

    pending_unanchored_unresolved: list[tuple[StepProvenance, str]] = []
    large_jump_devs: list[tuple[tuple[int, int], DeviationSegment]] = []
    terminal_devs: list[tuple[tuple[int, int], DeviationSegment]] = []
    all_normal_subdevs: list[tuple[int, int, int, int, bool, int]] = []

    for dev in raw_devs:
        if dev.is_unanchored_start or dev.is_unanchored_end:
            unanch_runs = _extract_contiguous_nonref_runs_for_unresolved(
                steps=dev.branch_steps,
                provenance=dev.branch_provenance,
                nodes=graph.nodes,
                global_ref_nodes=graph.global_ref_nodes,
                min_sv_len=config.min_sv_len,
                claimed_source_intervals=claimed_source_intervals,
            )
            for u_prov, u_seq in unanch_runs:
                pending_unanchored_unresolved.append((u_prov, u_seq))
            continue

        rank_a = int(dev.left_anchor_rank)
        rank_b = int(dev.right_anchor_rank)
        span_bp = graph.ref_step_ranges[rank_b][0] - graph.ref_step_ranges[rank_a][1]

        if span_bp > config.max_jump:
            analysis.large_jump_rank_spans.append((rank_a, rank_b))
            det_lj = dev.detached()
            if for_ipc:
                det_lj = _strip_dev_node_lens(det_lj, target_node_lens)
            large_jump_devs.append(((rank_a, rank_b), det_lj))
            continue

        can_reanchor = rank_a + 1 < rank_b and bool(dev.branch_steps)
        if (
            can_reanchor
            and isinstance(dev.branch_steps, LazyStepTuple)
            and isinstance(graph.global_ref_nodes, CompactRefNodeSet)
            and len(graph.global_ref_nodes._extra) == 0
        ):
            br_nids_ra = np.abs(dev.branch_steps._codes)
            m_len_ra = int(graph.global_ref_nodes._mask.shape[0])
            if int(br_nids_ra.shape[0]) == 0:
                can_reanchor = False
            elif int(br_nids_ra.max()) < m_len_ra:
                can_reanchor = bool(
                    np.any(graph.global_ref_nodes._mask[br_nids_ra])
                )

        if can_reanchor and not _shares_canonical_tandem_unit(
            ref_steps[rank_a + 1 : rank_b], dev.branch_steps
        ):
            reanchored_devs = reanchor_deviation(
                dev=dev,
                backbone_steps=ref_steps,
                nodes=graph.nodes,
                lo=0,
                hi=n_ref,
                parent_key=top_state_key,
                ancestor_keys=frozenset(),
                covered_ranks_out=analysis.covered_ranks,
            )
        else:
            reanchored_devs = [dev]

        for tdev in reanchored_devs:
            ta = int(tdev.left_anchor_rank)
            tb = int(tdev.right_anchor_rank)
            t_span_bp = (
                graph.ref_step_ranges[tb][0] - graph.ref_step_ranges[ta][1]
            )
            if t_span_bp > config.max_jump:
                analysis.large_jump_rank_spans.append((ta, tb))
                det_lj = tdev.detached()
                if for_ipc:
                    det_lj = _strip_dev_node_lens(det_lj, target_node_lens)
                large_jump_devs.append(((ta, tb), det_lj))
            else:
                if t_span_bp < config.min_sv_len:
                    if (
                        isinstance(tdev.branch_steps, LazyStepTuple)
                        and isinstance(ref_steps, LazyStepTuple)
                        and graph._node_lens is not None
                        and (
                            int(tdev.branch_steps._codes.shape[0]) == 0
                            or int(np.abs(tdev.branch_steps._codes).max())
                            < int(graph._node_lens.shape[0])
                        )
                        and graph._nid_to_ref_rank is not None
                    ):
                        t_nids = np.abs(tdev.branch_steps._codes)
                        t_alt_bp = int(graph._node_lens[t_nids].sum())
                        if t_alt_bp < config.min_sv_len:
                            r_rank_len_t = int(
                                graph._nid_to_ref_rank.shape[0]
                            )
                            has_uniq_ref = bool(
                                np.any(
                                    (t_nids < r_rank_len_t)
                                    & (
                                        graph._nid_to_ref_rank[
                                            np.minimum(
                                                t_nids,
                                                max(0, r_rank_len_t - 1),
                                            )
                                        ]
                                        >= 0
                                    )
                                )
                            )
                            if not has_uniq_ref:
                                r_slice_c = ref_steps._codes[ta + 1 : tb]
                                t_slice_c = tdev.branch_steps._codes
                                keep_sub_tdev = False
                                if (
                                    ta + 1 < tb
                                    and int(t_nids.shape[0]) > 0
                                    and (
                                        int(r_slice_c.shape[0]) >= 2
                                        or int(t_slice_c.shape[0]) >= 2
                                    )
                                ):
                                    r_u_c, r_cnt_c = np.unique(
                                        r_slice_c, return_counts=True
                                    )
                                    t_u_c, t_cnt_c = np.unique(
                                        t_slice_c, return_counts=True
                                    )
                                    keep_sub_tdev = (
                                        bool(np.array_equal(t_u_c, r_u_c))
                                        or bool(
                                            np.any(
                                                np.isin(
                                                    r_u_c[r_cnt_c >= 2], t_u_c
                                                )
                                            )
                                        )
                                        or bool(
                                            np.any(
                                                np.isin(
                                                    t_u_c[t_cnt_c >= 2], r_u_c
                                                )
                                            )
                                        )
                                    )
                                if not keep_sub_tdev:
                                    all_normal_subdevs.append(
                                        (
                                            ta,
                                            tb,
                                            tdev.branch_start_idx,
                                            tdev.branch_end_idx,
                                            bool(tdev.multi_hit_nodes),
                                            -1,
                                        )
                                    )
                                    continue
                    else:
                        t_alt_bp = sum(
                            _step_bp_len(st, graph.nodes)
                            for st in tdev.branch_steps
                        )
                        if t_alt_bp < config.min_sv_len:
                            has_uniq_ref = any(
                                _is_full_step(st)
                                and st.node_id in graph.unique_ref_step_by_node
                                for st in tdev.branch_steps
                            )
                            if not has_uniq_ref:
                                r_slice_steps = ref_steps[ta + 1 : tb]
                                keep_sub_tdev_s = False
                                if (
                                    ta + 1 < tb
                                    and bool(tdev.branch_steps)
                                    and (
                                        len(r_slice_steps) >= 2
                                        or len(tdev.branch_steps) >= 2
                                    )
                                ):
                                    r_tok_cnt = collections.Counter(
                                        (st.node_id, st.orient)
                                        for st in r_slice_steps
                                        if _is_full_step(st)
                                    )
                                    t_tok_cnt = collections.Counter(
                                        (st.node_id, st.orient)
                                        for st in tdev.branch_steps
                                        if _is_full_step(st)
                                    )
                                    shared_toks = (
                                        r_tok_cnt.keys() & t_tok_cnt.keys()
                                    )
                                    keep_sub_tdev_s = (
                                        r_tok_cnt.keys() == t_tok_cnt.keys()
                                        or any(
                                            r_tok_cnt[tk] >= 2
                                            or t_tok_cnt[tk] >= 2
                                            for tk in shared_toks
                                        )
                                    )
                                if not keep_sub_tdev_s:
                                    all_normal_subdevs.append(
                                        (
                                            ta,
                                            tb,
                                            tdev.branch_start_idx,
                                            tdev.branch_end_idx,
                                            bool(tdev.multi_hit_nodes),
                                            -1,
                                        )
                                    )
                                    continue
                keep_prov = True
                if (
                    isinstance(tdev.branch_steps, LazyStepTuple)
                    and isinstance(graph.global_ref_nodes, CompactRefNodeSet)
                    and len(graph.global_ref_nodes._extra) == 0
                    and graph._node_lens is not None
                ):
                    t_nids_p = np.abs(tdev.branch_steps._codes)
                    m_len_p = int(graph.global_ref_nodes._mask.shape[0])
                    nl_len_p = int(graph._node_lens.shape[0])
                    if int(t_nids_p.shape[0]) == 0:
                        keep_prov = False
                    elif int(t_nids_p.max()) < min(m_len_p, nl_len_p):
                        nonref_m = ~graph.global_ref_nodes._mask[t_nids_p]
                        if (
                            not bool(np.any(nonref_m))
                            or int(
                                graph._node_lens[t_nids_p[nonref_m]].sum()
                            )
                            < config.min_sv_len
                        ):
                            keep_prov = False
                det_tdev = tdev.detached(keep_provenance=keep_prov)
                if for_ipc:
                    det_tdev = _strip_dev_node_lens(det_tdev, target_node_lens)
                all_normal_subdevs.append(
                    (
                        ta,
                        tb,
                        tdev.branch_start_idx,
                        tdev.branch_end_idx,
                        bool(tdev.multi_hit_nodes),
                        len(terminal_devs),
                    )
                )
                terminal_devs.append(((ta, tb), det_tdev))

    solved_windows, micro_ins_ranks = _solve_atomic_windows_for_fragment(
        norm_frag=norm_frag,
        ref_steps=ref_steps,
        analysis=analysis,
        main_chain=main_chain,
        all_normal_subdevs=all_normal_subdevs,
        terminal_devs=terminal_devs,
        unnormalized_branch_ranges=inv_res.unnormalized_branch_ranges,
        graph=graph,
        config=config,
    )

    empty_i32 = np.empty(0, dtype=np.int32)
    visit_counts_ipc: np.ndarray | dict[str, int] | None = None
    if for_ipc:
        if isinstance(visit_counts, CompactVisitCounts):
            visit_counts_ipc = visit_counts._multi_nids
        else:
            visit_counts_ipc = {
                k: 2 for k, v in visit_counts.items() if v > 1
            }
        analysis.node_visit_counts = {}

    if norm_frag is not frag:
        frag_steps_codes = getattr(frag.steps, "_codes", None)
        frag_prov_codes = getattr(frag.provenance, "_orig_codes", None)
        if (
            isinstance(norm_frag.steps, LazyStepTuple)
            and norm_frag.steps is not frag.steps
            and norm_frag.steps._codes is not frag_steps_codes
            and getattr(norm_frag.steps._codes, "base", None) is not frag_steps_codes
            and norm_frag.steps._codes is not frag_prov_codes
            and getattr(norm_frag.steps._codes, "base", None) is not frag_prov_codes
        ):
            norm_frag.steps._codes = empty_i32
            norm_frag.steps._anchor_cache = None
        if isinstance(norm_frag.provenance, LazyProvenanceTuple):
            norm_frag.provenance._cum_cache[0] = None
            if (
                norm_frag.provenance is not frag.provenance
                and norm_frag.provenance._orig_codes is not frag_prov_codes
                and getattr(norm_frag.provenance._orig_codes, "base", None)
                is not frag_prov_codes
                and norm_frag.provenance._orig_codes is not frag_steps_codes
                and getattr(norm_frag.provenance._orig_codes, "base", None)
                is not frag_steps_codes
            ):
                norm_frag.provenance._orig_codes = empty_i32
    if not had_cum and isinstance(frag.provenance, LazyProvenanceTuple):
        frag.provenance._cum_cache[0] = None

    return _FragmentStage4Result(
        frag_idx=frag_idx,
        analysis=analysis,
        visit_counts_ipc=visit_counts_ipc,
        inv_chains=inv_chains,
        terminal_devs=terminal_devs,
        large_jump_devs=large_jump_devs,
        pending_unanchored_unresolved=pending_unanchored_unresolved,
        solved_windows=solved_windows,
        micro_ins_ranks=micro_ins_ranks,
    )


def _stage4_analyze_fragment_worker(frag_idx: int) -> _FragmentStage4Result:
    ctx = _STAGE4_FORK_CTX
    assert ctx is not None
    return _analyze_single_normal_fragment(frag_idx, ctx, for_ipc=True)


@dataclass(slots=True)
class _Stage5ForkContext:
    graph: GFAGraph
    config: BuildConfig
    ref_steps: Any
    n_ref: int
    top_state_key: SubproblemStateKey
    terminal_devs_by_pair: dict[
        tuple[int, int], list[tuple[_ContigAnalysis, DeviationSegment]]
    ]
    claimed_source_intervals: set[tuple[str, int, int]]
    ref_dedup_aligner: Any | None = None
    ref_dedup_short_aligner: Any | None = None


_STAGE5_FORK_CTX: _Stage5ForkContext | None = None
_STAGE5_WORKER_TBUF_CACHE: tuple[int, int, Any, Any] | None = None


def _case_a_rep0_matches_backbone(
    tdev_here: DeviationSegment,
    b_steps_slice: Sequence[Step],
    c_list_here: Sequence[ExtractedCandidate],
    cand_dev_loc: Mapping[str, tuple[int, int]],
    rep0_cand_spans: Mapping[str, tuple[int, int, int, int]],
    graph: GFAGraph,
    min_sv_len: int,
) -> bool:
    """Return True iff all kept candidates in `tdev_here` merged into `rep0` and cover `B(ta, tb)` within `< min_sv_len`."""
    b_step_starts: list[int] = []
    b_step_ends: list[int] = []
    b_positions_by_tok: dict[tuple[str, str], list[int]] = (
        collections.defaultdict(list)
    )
    cur_b_off = 0
    for b_i, b_st in enumerate(b_steps_slice):
        b_len = _step_bp_len(b_st, graph.nodes)
        b_step_starts.append(cur_b_off)
        cur_b_off += b_len
        b_step_ends.append(cur_b_off)
        b_positions_by_tok[(b_st.node_id, b_st.orient)].append(b_i)
    len_b = cur_b_off

    cands_at_step: dict[int, list[tuple[int, int, int, int]]] = (
        collections.defaultdict(list)
    )
    kept_nonref_bp = 0
    for kc in c_list_here:
        span = rep0_cand_spans.get(kc.candidate_id)
        loc = cand_dev_loc.get(kc.candidate_id)
        if span is None or loc is None:
            return False
        kept_nonref_bp += span[0]
        cands_at_step[loc[1]].append(span)

    nonref_br_bp = 0
    for st in tdev_here.branch_steps:
        if not (_is_full_step(st) and st.node_id in graph.global_ref_nodes):
            nonref_br_bp += _step_bp_len(st, graph.nodes)

    dropped_nonref_bp = max(0, nonref_br_bp - kept_nonref_bp)
    if dropped_nonref_bp >= min_sv_len:
        return False

    cursor_b = 0
    b_step_cursor = 0
    covered_b_bp = 0
    extra_ref_br_bp = 0
    total_internal_del_bp = 0
    ins_excess_bp = 0

    for step_idx, st in enumerate(tdev_here.branch_steps):
        if step_idx in cands_at_step:
            for kept_len, t_start, t_end, internal_del_bp in cands_at_step[
                step_idx
            ]:
                eff_start = max(t_start, cursor_b)
                new_b_cov = max(0, t_end - eff_start)
                if new_b_cov > 0:
                    covered_b_bp += new_b_cov
                    cursor_b = t_end
                    total_internal_del_bp += internal_del_bp
                    ins_excess_bp += max(
                        0, kept_len + internal_del_bp - new_b_cov
                    )
                else:
                    ins_excess_bp += kept_len
        if _is_full_step(st) and st.node_id in graph.global_ref_nodes:
            slen = _step_bp_len(st, graph.nodes)
            tok = (st.node_id, st.orient)
            pos_list = b_positions_by_tok.get(tok)
            matched_b_idx = -1
            if pos_list:
                p_lo = bisect.bisect_left(pos_list, b_step_cursor)
                while p_lo < len(pos_list):
                    cand_b_i = pos_list[p_lo]
                    if b_step_ends[cand_b_i] > cursor_b:
                        matched_b_idx = cand_b_i
                        break
                    p_lo += 1
            if matched_b_idx >= 0:
                bs_start = b_step_starts[matched_b_idx]
                bs_end = b_step_ends[matched_b_idx]
                ov_prev = max(0, cursor_b - bs_start)
                new_cov = bs_end - max(bs_start, cursor_b)
                covered_b_bp += new_cov
                cursor_b = bs_end
                b_step_cursor = matched_b_idx + 1
                ins_excess_bp += ov_prev
            else:
                extra_ref_br_bp += slen

    uncovered_b_bp = (len_b - covered_b_bp) + total_internal_del_bp
    return (
        extra_ref_br_bp + dropped_nonref_bp + uncovered_b_bp < min_sv_len
        and extra_ref_br_bp + dropped_nonref_bp + ins_excess_bp < min_sv_len
    )


def _screen_and_solve_one_pair(
    pair: tuple[int, int],
    ctx: _Stage5ForkContext,
    *,
    unres_counter_ref: list[int],
    seen_exported_intervals: dict[tuple[str, int, int, str], str],
    ref_dedup_buf: Any | None = None,
    ref_dedup_short_buf: Any | None = None,
) -> tuple[GroupRepeatGuardResult, ParallelGroupSolution | None]:
    """
    Fused pure Stage 2.5a (`extract_candidate_blocks` + `screen_and_fold_candidate`) and
    Stage 2.5b (`solve_parallel_group`) for one active `(rank_a, rank_b)` group.
    Never mutates `ctx.terminal_devs_by_pair` so COW pages stay clean in forked workers.
    """
    rank_a, rank_b = pair
    graph = ctx.graph
    config = ctx.config
    ref_steps = ctx.ref_steps
    n_ref = ctx.n_ref
    top_state_key = ctx.top_state_key
    devs_at_pair = ctx.terminal_devs_by_pair[pair]
    claimed_source_intervals = ctx.claimed_source_intervals

    guard_res = GroupRepeatGuardResult()
    next_src_order = 0
    cand_seq_idx = 1

    for analysis, tdev in devs_at_pair:
        if not tdev.branch_provenance:
            cand_seq_idx += 1
            continue
        rb_run_starts: list[int] = []
        raw_blocks = extract_candidate_blocks(
            dev=tdev,
            backbone_steps=ref_steps,
            nodes=graph.nodes,
            global_ref_nodes=graph.global_ref_nodes,
            min_sv_len=config.min_sv_len,
            is_top_level=True,
            lo=0,
            hi=n_ref,
            already_screened=False,
            cand_id_prefix=(
                f"{graph.ref_chrom}_G_{rank_a}_{rank_b}_{tdev.hap_id}_{cand_seq_idx}"
            ),
            base_source_order=next_src_order,
            claimed_source_intervals=claimed_source_intervals,
            out_run_starts=rb_run_starts,
        )
        cand_seq_idx += 1

        for rb, rb_start_idx in zip(raw_blocks, rb_run_starts):
            c_dedup_stats = _CandidateDedupStats()
            kept_c, unres_c, logs_c, had_mask, next_src_order = (
                screen_and_fold_candidate(
                    raw_cand=rb,
                    graph=graph,
                    config=config,
                    region_id=".",
                    next_source_order=next_src_order,
                    unres_counter_ref=unres_counter_ref,
                    seen_exported_intervals=seen_exported_intervals,
                    node_visit_counts=analysis.node_visit_counts,
                    ref_dedup_aligner=ctx.ref_dedup_aligner,
                    ref_dedup_short_aligner=ctx.ref_dedup_short_aligner,
                    ref_dedup_buf=ref_dedup_buf,
                    ref_dedup_short_buf=ref_dedup_short_buf,
                    dedup_stats_out=c_dedup_stats,
                )
            )
            if had_mask:
                guard_res.hap_had_masked_repeat[rb.hap_id] = True
                guard_res.contig_had_masked_repeat.add(analysis.contig_idx)
            if c_dedup_stats.had_subtracted_homolog:
                guard_res.contig_had_subtracted_homolog.add(analysis.contig_idx)
                guard_res.ref_masked_bp += c_dedup_stats.ref_masked_bp
                guard_res.short_residual_bp += c_dedup_stats.short_residual_bp
            if kept_c:
                guard_res.hap_had_kept_candidate[rb.hap_id] = True
                guard_res.contig_had_kept_candidate.add(analysis.contig_idx)
                if any(kc.partial_content for kc in kept_c):
                    guard_res.has_partial_content = True
                for kc in kept_c:
                    guard_res.cand_dev_loc[kc.candidate_id] = (
                        analysis.contig_idx,
                        rb_start_idx,
                    )
            guard_res.kept_candidates.extend(kept_c)
            guard_res.unresolved_records.extend(unres_c)
            guard_res.json_log_entries.extend(logs_c)

    sol: ParallelGroupSolution | None = None
    if guard_res.kept_candidates:
        cands = guard_res.kept_candidates
        b_slice = ref_steps[rank_a + 1 : rank_b]
        m_keys = tuple(
            sorted({make_provenance_key(c.provenance) for c in cands if c.provenance})
        )
        g_state_key = SubproblemStateKey(
            b_id=(("REF", rank_a + 1, rank_b, "+"),),
            lo=rank_a + 1,
            hi=rank_b,
            has_logical_start=True,
            has_logical_end=True,
            m_key=m_keys,
        )
        sol = solve_parallel_group(
            left_anchor_rank=rank_a,
            right_anchor_rank=rank_b,
            backbone_slice_steps=b_slice,
            candidates=cands,
            graph=graph,
            config=config,
            parent_state_key=g_state_key,
            ancestor_keys=frozenset({top_state_key}),
        )
        cands_by_contig_s5: dict[int, list[ExtractedCandidate]] = (
            collections.defaultdict(list)
        )
        for kc in guard_res.kept_candidates:
            loc_kc = guard_res.cand_dev_loc.get(kc.candidate_id)
            if loc_kc is not None:
                cands_by_contig_s5[loc_kc[0]].append(kc)
        for analysis, tdev in devs_at_pair:
            ckey_s5 = analysis.contig_idx
            if (
                ckey_s5 in guard_res.contig_had_masked_repeat
                or ckey_s5 in guard_res.contig_had_subtracted_homolog
            ):
                continue
            c_list_s5 = cands_by_contig_s5.get(ckey_s5)
            if c_list_s5 and all(
                sol.cand_to_rep_idx.get(kc.candidate_id, 0) == 0
                for kc in c_list_s5
            ):
                if _case_a_rep0_matches_backbone(
                    tdev,
                    b_slice,
                    c_list_s5,
                    guard_res.cand_dev_loc,
                    sol.rep0_cand_spans,
                    graph,
                    config.min_sv_len,
                ):
                    guard_res.rep0_backbone_matched_contigs.add(ckey_s5)

        sol.backbone_seq = ""
        keep_token_str = config.dedup_mode == "pan"
        for rep in sol.non_backbone_reps:
            rep.aligner = None
            rep.short_aligner = None
            rep.member_occurrences = []
            rep.nested_choices_by_cand_id = {}
            rep.reconstructed_len_by_cand_id = {}
            rep.cand_to_flags = {}
            rep.support_haps = set()
            rep.exemplar = replace(rep.exemplar, steps=(), provenance=(), seq="")
            rep.seq = ""
            if not keep_token_str:
                rep.token_str = ""
        cand_contig_idx = {
            cid: loc[0] for cid, loc in guard_res.cand_dev_loc.items()
        }
        sol.rep0_cand_spans = {}
        guard_res.cand_dev_loc = {}
        if not sol.non_backbone_reps:
            sol.cand_to_rep_idx = {}
            sol.cand_to_nested_sig = {}
            sol.cand_to_reconstructed_len = {}
            sol.cand_to_flags = {}
        guard_res.kept_candidates = [
            replace(
                kc,
                steps=(),
                provenance=(),
                seq="",
                contig_idx=cand_contig_idx.get(kc.candidate_id, -1),
            )
            for kc in guard_res.kept_candidates
        ]

    return guard_res, sol


def _stage5_screen_and_solve_batch_worker(
    batch_pairs: list[tuple[int, int]],
) -> list[
    tuple[tuple[int, int], GroupRepeatGuardResult, ParallelGroupSolution | None]
]:
    global _STAGE5_WORKER_TBUF_CACHE
    ctx = _STAGE5_FORK_CTX
    assert ctx is not None
    ref_buf: Any | None = None
    ref_short_buf: Any | None = None
    if ctx.ref_dedup_aligner is not None and hasattr(mappy, "ThreadBuffer"):
        pid = os.getpid()
        aln_id = id(ctx.ref_dedup_aligner)
        if (
            _STAGE5_WORKER_TBUF_CACHE is not None
            and _STAGE5_WORKER_TBUF_CACHE[0] == pid
            and _STAGE5_WORKER_TBUF_CACHE[1] == aln_id
        ):
            ref_buf = _STAGE5_WORKER_TBUF_CACHE[2]
            ref_short_buf = _STAGE5_WORKER_TBUF_CACHE[3]
        else:
            ref_buf = mappy.ThreadBuffer()
            ref_short_buf = (
                mappy.ThreadBuffer()
                if ctx.ref_dedup_short_aligner is not None
                else None
            )
            _STAGE5_WORKER_TBUF_CACHE = (pid, aln_id, ref_buf, ref_short_buf)

    local_counter = [1]
    local_seen: dict[tuple[str, int, int, str], str] = {}
    out: list[
        tuple[
            tuple[int, int],
            GroupRepeatGuardResult,
            ParallelGroupSolution | None,
        ]
    ] = []
    for pair in batch_pairs:
        g_res, sol = _screen_and_solve_one_pair(
            pair,
            ctx,
            unres_counter_ref=local_counter,
            seen_exported_intervals=local_seen,
            ref_dedup_buf=ref_buf,
            ref_dedup_short_buf=ref_short_buf,
        )
        out.append((pair, g_res, sol))
    return out


def _contig_covers_anchor_pair(
    analysis: _ContigAnalysis,
    rank_a: int,
    rank_b: int,
) -> bool:
    """Return True iff `analysis` covers both `rank_a` and `rank_b` in its forward chain without an unnormalized/large-jump break."""
    if rank_a not in analysis.covered_ranks or rank_b not in analysis.covered_ranks:
        return False
    lo_r, hi_r = min(rank_a, rank_b), max(rank_a, rank_b)
    for u_lo, u_hi in analysis.unnormalized_rank_spans:
        if max(lo_r, u_lo) <= min(hi_r, u_hi):
            return False
    for g_lo, g_hi in analysis.unnormalized_gap_spans:
        if lo_r <= g_lo and g_hi <= hi_r:
            return False
    for lj_lo, lj_hi in analysis.large_jump_rank_spans:
        if lo_r <= lj_lo and lj_hi <= hi_r:
            return False
    return True


def _contig_covers_rank_interval(
    analysis: _ContigAnalysis,
    rmin: int,
    rmax: int,
    n_ref: int,
) -> bool:
    """Return True iff `analysis`'s forward main chain strictly flanks `[rmin, rmax]` with no overlapping inversion or large-jump break."""
    if not analysis.has_main_chain or not analysis.covered_ranks:
        return False
    if rmin <= 0 and rmax >= n_ref - 1:
        return False
    for u_lo, u_hi in analysis.unnormalized_rank_spans:
        if max(rmin, u_lo) <= min(rmax, u_hi):
            return False
    for g_lo, g_hi in analysis.unnormalized_gap_spans:
        if rmin <= g_lo and g_hi <= rmax:
            return False
    for n_lo, n_hi in analysis.normalized_inv_rank_spans:
        if max(rmin, n_lo) <= min(rmax, n_hi):
            return False
    for lj_lo, lj_hi in analysis.large_jump_rank_spans:
        if max(rmin, lj_lo) <= min(rmax, lj_hi):
            return False

    if isinstance(analysis.covered_ranks, CompactRankSet):
        min_cov = analysis.covered_ranks._min_val
        max_cov = analysis.covered_ranks._max_val
    else:
        min_cov = min(analysis.covered_ranks)
        max_cov = max(analysis.covered_ranks)

    left_ok = (min_cov < rmin) if rmin > 0 else (0 in analysis.covered_ranks)
    right_ok = (
        (max_cov > rmax)
        if rmax < n_ref - 1
        else ((n_ref - 1) in analysis.covered_ranks)
    )
    return left_ok and right_ok


def _branch_steps_bp(
    branch_steps: Sequence[Step],
    graph: GFAGraph,
) -> int:
    """Compute total base length of `branch_steps` without depending on `branch_provenance`."""
    if not branch_steps:
        return 0
    if (
        isinstance(branch_steps, LazyStepTuple)
        and graph._node_lens is not None
    ):
        br_nids = np.abs(branch_steps._codes)
        if int(br_nids.max()) < int(graph._node_lens.shape[0]):
            return int(graph._node_lens[br_nids].sum(dtype=np.int64))
    return sum(_step_bp_len(st, graph.nodes) for st in branch_steps)


def _resolve_haplotype_genotypes(
    all_haplotypes: Sequence[str],
    ref_hap_id: str,
    ref_default: str,
    contig_calls_by_hap: Mapping[str, Sequence[str]],
) -> dict[str, str]:
    """
    §5.2: Combine per-contig genotype calls for each haplotype.
    If multiple contigs of the same haplotype give contradictory non-`.` calls, emit `'.'`.
    """
    genotypes: dict[str, str] = {}
    for hap_id in all_haplotypes:
        if hap_id == ref_hap_id:
            genotypes[hap_id] = ref_default
            continue
        calls = [c for c in contig_calls_by_hap.get(hap_id, ()) if c != "."]
        if not calls:
            genotypes[hap_id] = "."
        elif len(set(calls)) == 1:
            genotypes[hap_id] = calls[0]
        else:
            genotypes[hap_id] = "."
    return genotypes


# ============================================================================
# DEDUP_PLAN Module C & D: Stage 5.5 Cross-Group Deterministic Pan Deduplication
# ============================================================================

_PAN_DEDUP_WAVE_BUDGET_BP: int = 1_500_000
_PAN_DEDUP_SUBWAVE_BP: int = 384_000
_PAN_DEDUP_SUBWAVE_MAX_PIECES: int = 256
_PAN_DEDUP_QUERY_BATCH_BP: int = 2_000_000
_PAN_DEDUP_WAVE_SEP: str = "N" * 200
_PAN_DEDUP_SEED_K: int = 13
_PAN_DEDUP_LONG_SEED_K: int = 19
_PAN_DEDUP_BLOOM_BITS: int = 24  # 16 MiB lazy byte-Bloom; freed at Stage 5.5 exit
_PAN_DEDUP_BLOOM_SHIFT = np.uint64(64 - _PAN_DEDUP_BLOOM_BITS)
_PAN_DEDUP_BLOOM_M1 = np.uint64(0x9E3779B97F4A7C15)
_PAN_DEDUP_BLOOM_M2 = np.uint64(0xBF58476D1CE4E5B9)
_PAN_DEDUP_BLOOM_M3 = np.uint64(0x94D049BB133111EB)
_PAN_DEDUP_BLOOM_M4 = np.uint64(0xD6E8FEB86659FD93)

_PAN_DEDUP_LUT_FWD_U32 = np.full(256, 4, dtype=np.uint32)
for _ch_u, _ch_l, _code in (
    ("A", "a", 0),
    ("C", "c", 1),
    ("G", "g", 2),
    ("T", "t", 3),
):
    _PAN_DEDUP_LUT_FWD_U32[ord(_ch_u)] = _code
    _PAN_DEDUP_LUT_FWD_U32[ord(_ch_l)] = _code

_PAN_DEDUP_LUT_RC_U32 = np.full(256, 4, dtype=np.uint32)
for _ch_u, _ch_l, _code in (
    ("A", "a", 3),
    ("C", "c", 2),
    ("G", "g", 1),
    ("T", "t", 0),
):
    _PAN_DEDUP_LUT_RC_U32[ord(_ch_u)] = _code
    _PAN_DEDUP_LUT_RC_U32[ord(_ch_l)] = _code


def _extract_canon_19mers(seq: str) -> tuple[np.ndarray | None, np.ndarray]:
    """Return `(valid_positions_or_None, canonical_19mer_uint64)` for all non-N 19-mers in `seq`.

    When `valid_positions_or_None` is `None`, all `len(seq) - 18` positions `0..n-19` are valid
    so array index equals sequence offset directly.
    """
    n = len(seq)
    if n < _PAN_DEDUP_LONG_SEED_K:
        return None, np.empty(0, dtype=np.uint64)
    raw = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    f1 = _PAN_DEDUP_LUT_FWD_U32[raw]
    f2 = (f1[:-1] << np.uint32(2)) | f1[1:]
    f4 = (f2[:-2] << np.uint32(4)) | f2[2:]
    f8 = (f4[:-4] << np.uint32(8)) | f4[4:]
    f16 = (f8[:-8] << np.uint32(16)) | f8[8:]
    f19 = (
        (f16[:-3].astype(np.uint64) << np.uint64(6))
        | (f2[16:-1].astype(np.uint64) << np.uint64(2))
        | f1[18:].astype(np.uint64)
    )

    r1 = _PAN_DEDUP_LUT_RC_U32[raw[::-1]]
    r2 = (r1[:-1] << np.uint32(2)) | r1[1:]
    r4 = (r2[:-2] << np.uint32(4)) | r2[2:]
    r8 = (r4[:-4] << np.uint32(8)) | r4[4:]
    r16 = (r8[:-8] << np.uint32(16)) | r8[8:]
    r19 = (
        (r16[:-3].astype(np.uint64) << np.uint64(6))
        | (r2[16:-1].astype(np.uint64) << np.uint64(2))
        | r1[18:].astype(np.uint64)
    )[::-1]

    canon = np.minimum(f19, r19)
    bad1 = f1 >= np.uint32(4)
    if np.any(bad1):
        b2 = bad1[:-1] | bad1[1:]
        b4 = b2[:-2] | b2[2:]
        b8 = b4[:-4] | b4[4:]
        b16 = b8[:-8] | b8[8:]
        b19 = b16[:-3] | b2[16:-1] | bad1[18:]
        valid = ~b19
        return np.flatnonzero(valid).astype(np.int32), canon[valid]
    return None, canon


class _TailSeedGate:
    """
    Dual-regime mathematically zero-false-negative seed gate for Stage 5.5 `tail_pieces`:
    - `len(sub_seq) > 500`: primary pass runs only `asm20` (`k=19, w=10, min_cnt=3, min_chain_score=40`);
      uses a lazy byte-Bloom over all stride-1 canonical non-N 19-mers and requires >=3 hits
      spanning >=21 bp (`19 + 21 = 40`).
    - `len(sub_seq) <= 500`: primary pass runs `short_aligner` (`k=13, w=5, min_cnt=2, min_chain_score=20,
      bw=500`) plus `asm20`; indexes forward non-N 13-mers with target coordinate (`-1` if multi-copy)
      and requires >=2 same-strand hits with `i - pi >= 7` (`13 + 7 = 20`) and diagonal consistency
      `r > pr and abs((r - pr) - (i - pi)) <= 600` (or multi-copy `-1`).
    """

    __slots__ = (
        "_bloom",
        "_idx_19",
        "_tail_13",
        "_idx_13",
        "_off_13",
        "_last_19_seq",
        "_last_19_arr",
    )

    def __init__(self) -> None:
        self._bloom: np.ndarray | None = None
        self._idx_19: int = 0
        self._tail_13: dict[str, int | tuple[int, ...]] = {}
        self._idx_13: int = 0
        self._off_13: int = 0
        self._last_19_seq: str | None = None
        self._last_19_arr: np.ndarray | None = None

    def clear(self) -> None:
        if self._bloom is not None and self._idx_19 > 0:
            self._bloom.fill(0)
        self._idx_19 = 0
        self._tail_13.clear()
        self._idx_13 = 0
        self._off_13 = 0
        self._last_19_seq = None
        self._last_19_arr = None

    def release(self) -> None:
        self._bloom = None
        self._idx_19 = 0
        self._tail_13.clear()
        self._idx_13 = 0
        self._off_13 = 0
        self._last_19_seq = None
        self._last_19_arr = None

    def _ensure_19mers(self, tail_pieces: Sequence[str]) -> None:
        n_tail = len(tail_pieces)
        if self._idx_19 >= n_tail:
            return
        if self._bloom is None:
            self._bloom = np.zeros(1 << _PAN_DEDUP_BLOOM_BITS, dtype=np.uint8)
        bloom = self._bloom
        sh = _PAN_DEDUP_BLOOM_SHIFT
        m1 = _PAN_DEDUP_BLOOM_M1
        m2 = _PAN_DEDUP_BLOOM_M2
        m3 = _PAN_DEDUP_BLOOM_M3
        m4 = _PAN_DEDUP_BLOOM_M4
        while self._idx_19 < n_tail:
            s = tail_pieces[self._idx_19]
            self._idx_19 += 1
            if s is self._last_19_seq and self._last_19_arr is not None:
                arr = self._last_19_arr
            else:
                _, arr = _extract_canon_19mers(s)
            if arr.size:
                bloom[(arr * m1) >> sh] = 1
                bloom[(arr * m2) >> sh] = 1
                bloom[(arr * m3) >> sh] = 1
                bloom[(arr * m4) >> sh] = 1

    def _ensure_13mers(self, tail_pieces: Sequence[str]) -> None:
        n_tail = len(tail_pieces)
        if self._idx_13 >= n_tail:
            return
        sep_len = len(_PAN_DEDUP_WAVE_SEP)
        t13 = self._tail_13
        k = _PAN_DEDUP_SEED_K
        while self._idx_13 < n_tail:
            s = tail_pieces[self._idx_13]
            off = self._off_13 + (sep_len if self._idx_13 > 0 else 0)
            self._idx_13 += 1
            if len(s) >= k:
                has_n = "N" in s
                end = len(s) - k + 1
                for i in range(end):
                    km = s[i : i + k]
                    if has_n and "N" in km:
                        continue
                    pos = off + i
                    prev = t13.get(km)
                    if prev is None:
                        t13[km] = pos
                    elif prev == -1:
                        continue
                    elif isinstance(prev, int):
                        t13[km] = (prev, pos)
                    elif len(prev) < 8:
                        t13[km] = (*prev, pos)
                    else:
                        t13[km] = -1
            self._off_13 = off + len(s)

    def has_seed_hit(self, sub_seq: str, tail_pieces: Sequence[str]) -> bool:
        sub_len = len(sub_seq)
        if not tail_pieces or sub_len < _PAN_DEDUP_SEED_K:
            return False
        if sub_len > 500:
            self._ensure_19mers(tail_pieces)
            bloom = self._bloom
            if bloom is None:
                return False
            q_pos, q_arr = _extract_canon_19mers(sub_seq)
            self._last_19_seq = sub_seq
            self._last_19_arr = q_arr
            if not q_arr.size:
                return False
            sh = _PAN_DEDUP_BLOOM_SHIFT
            m = bloom[(q_arr * _PAN_DEDUP_BLOOM_M1) >> sh] != 0
            if not np.any(m):
                return False
            idx = np.flatnonzero(m)
            ks = q_arr[idx]
            for mult in (
                _PAN_DEDUP_BLOOM_M2,
                _PAN_DEDUP_BLOOM_M3,
                _PAN_DEDUP_BLOOM_M4,
            ):
                keep = bloom[(ks * mult) >> sh] != 0
                if not np.any(keep):
                    return False
                idx = idx[keep]
                ks = ks[keep]
            if idx.size < 3:
                return False
            span = (
                int(q_pos[idx[-1]] - q_pos[idx[0]])
                if q_pos is not None
                else int(idx[-1] - idx[0])
            )
            return span >= 21
        self._ensure_13mers(tail_pieces)
        t13 = self._tail_13
        if not t13:
            return False
        t13_get = t13.get
        k = _PAN_DEDUP_SEED_K
        end = sub_len - k + 1
        for qs in (sub_seq, revcomp(sub_seq)):
            hits: list[tuple[int, int | tuple[int, ...]]] = []
            for i in range(end):
                r = t13_get(qs[i : i + k])
                if r is not None:
                    for pi, pr in hits:
                        if i - pi < 7:
                            continue
                        if r == -1 or pr == -1:
                            return True
                        dq = i - pi
                        if isinstance(r, int) and isinstance(pr, int):
                            if r > pr and abs((r - pr) - dq) <= 600:
                                return True
                        else:
                            r_iter = (r,) if isinstance(r, int) else r
                            pr_iter = (pr,) if isinstance(pr, int) else pr
                            for rv in r_iter:
                                for prv in pr_iter:
                                    if rv > prv and abs((rv - prv) - dq) <= 600:
                                        return True
                    hits.append((i, r))
        return False


@dataclass(slots=True)
class _WaveIndex:
    """Read-only concatenated mappy index (asm20 + lazy thread-safe short k=13,w=5) for a pan-dedup wave."""

    aligner_main: Any
    wave_seq: str
    t_starts: tuple[int, ...]
    t_ends: tuple[int, ...]
    total_bp: int
    _aligner_short: Any = None
    _short_lock: Any = field(default_factory=threading.Lock)

    def get_short_aligner(self) -> Any:
        saln = self._aligner_short
        if saln is not None:
            return saln
        with self._short_lock:
            saln = self._aligner_short
            if saln is None:
                saln = mappy.Aligner(
                    seq=self.wave_seq,
                    k=13,
                    w=5,
                    min_cnt=2,
                    min_chain_score=20,
                    best_n=50,
                )
                self._aligner_short = saln
                self.wave_seq = ""
            return saln


_RepPieceChain = tuple[tuple[int, ...], tuple[tuple[int, int], ...], str]


def _group_rep_pieces_into_chains(
    pieces: Sequence[Piece],
) -> tuple[_RepPieceChain, ...]:
    """
    Partition `pieces` into maximal `'N'`-free contiguous chains (breaking only where
    `orig_idx > 0 and p.join_before == 'spacer'`). Each chain is
    `(orig_piece_indices, piece_bounds_in_chain, chain_seq_upper)`.
    """
    if not pieces:
        return ()
    chains: list[_RepPieceChain] = []
    cur_idxs: list[int] = []
    cur_bounds: list[tuple[int, int]] = []
    cur_seqs: list[str] = []
    cur_off = 0
    for idx_p, p in enumerate(pieces):
        if idx_p > 0 and p.join_before == "spacer" and cur_idxs:
            chains.append((tuple(cur_idxs), tuple(cur_bounds), "".join(cur_seqs)))
            cur_idxs = []
            cur_bounds = []
            cur_seqs = []
            cur_off = 0
        s_up = p.seq.upper()
        cur_idxs.append(idx_p)
        cur_bounds.append((cur_off, cur_off + len(s_up)))
        cur_seqs.append(s_up)
        cur_off += len(s_up)
    if cur_idxs:
        chains.append((tuple(cur_idxs), tuple(cur_bounds), "".join(cur_seqs)))
    return tuple(chains)


@dataclass(slots=True)
class _PendingRepState:
    """Per-representative surviving `'N'`-free chain interval state tracked across Stage 5.5 batches."""

    pair: tuple[int, int]
    rep: ClusterRepresentative
    chains: tuple[_RepPieceChain, ...]
    chain_ivs: list[list[tuple[int, int]]]
    screened_sealed_waves: int = 0


def _build_pan_dedup_wave_index(piece_seqs: Sequence[str]) -> _WaveIndex:
    """Concatenate accepted piece sequences separated by `'N' * 200` and build `asm20` index (short index built lazily)."""
    sep = _PAN_DEDUP_WAVE_SEP
    sep_len = len(sep)
    parts: list[str] = []
    t_starts: list[int] = []
    t_ends: list[int] = []
    cursor = 0
    total_bp = 0
    for raw_s in piece_seqs:
        s = raw_s.upper()
        if not s:
            continue
        if parts:
            parts.append(sep)
            cursor += sep_len
        t_starts.append(cursor)
        cursor += len(s)
        t_ends.append(cursor)
        parts.append(s)
        total_bp += len(s)
    wave_seq = "".join(parts)
    aligner_main = mappy.Aligner(seq=wave_seq, preset="asm20", best_n=50)
    return _WaveIndex(
        aligner_main=aligner_main,
        wave_seq=wave_seq,
        t_starts=tuple(t_starts),
        t_ends=tuple(t_ends),
        total_bp=total_bp,
    )


def _subslice_piece(
    p: Piece,
    iv_s: int,
    iv_e: int,
    join_before: Literal["source_contiguous", "spacer", "synthetic"],
) -> Piece:
    """Safely sub-slice `Piece` `p` to half-open query coordinates `[iv_s, iv_e)` honoring strand and Global Invariant II."""
    if p.src_strand == "+":
        new_start = p.src_start + iv_s
        new_end = p.src_start + iv_e
    else:
        new_start = p.src_end - iv_e
        new_end = p.src_end - iv_s
    return replace(
        p,
        src_start=new_start,
        src_end=new_end,
        seq=p.seq[iv_s:iv_e],
        join_before=join_before,
    )


def _subtract_intervals_against_wave(
    seq_up: str,
    cur_ivs: Sequence[tuple[int, int]],
    wave: _WaveIndex,
    min_sv_len: int,
    dedup_id: float,
    buf_main: Any | None,
    buf_short: Any | None,
    collect_short_slices: list[tuple[int, int]] | None = None,
) -> tuple[list[tuple[int, int]], int, int]:
    """
    Subtract homologous blocks from `'N'`-free chain intervals `cur_ivs` (coordinates on `seq_up`)
    against a single `_WaveIndex`. Untouched `>= min_sv_len` intervals remain intact; split
    intervals retain `protected_ins` (`>= min_sv_len`) and `>= 150 bp` novel islands while
    counting `< min_sv_len` or `< 150 bp` boundary shards in `short_res_bp`.
    """
    next_ivs: list[tuple[int, int]] = []
    masked_bp = 0
    short_res_bp = 0
    for iv_s, iv_e in cur_ivs:
        if iv_e - iv_s < min_sv_len:
            short_res_bp += iv_e - iv_s
            continue
        sub_seq = seq_up[iv_s:iv_e]
        sub_short_slices: list[tuple[int, int]] | None = (
            [] if (collect_short_slices is not None and (iv_e - iv_s) > 500) else None
        )
        prot_sub: list[tuple[int, int]] = []
        masked_sub, unmasked_sub, b_masked = subtract_reference_intervals_mappy(
            query_seq=sub_seq,
            ref_region_seq="",
            min_sv_len=min_sv_len,
            aligner=wave.aligner_main,
            buf=buf_main,
            min_identity=dedup_id,
            short_aligner=wave.get_short_aligner,
            short_buf=buf_short,
            t_starts=wave.t_starts,
            t_ends=wave.t_ends,
            collect_short_slices=sub_short_slices,
            smooth_homolog_blocks=True,
            protected_ins_out=prot_sub,
        )
        if sub_short_slices:
            assert collect_short_slices is not None
            for ss, se in sub_short_slices:
                collect_short_slices.append((iv_s + ss, iv_s + se))
        if masked_sub:
            masked_bp += b_masked
            for u_s, u_e in unmasked_sub:
                if _is_kept_split_residual(u_s, u_e, min_sv_len, prot_sub):
                    next_ivs.append((iv_s + u_s, iv_s + u_e))
                else:
                    short_res_bp += u_e - u_s
        else:
            next_ivs.append((iv_s, iv_e))
    return next_ivs, masked_bp, short_res_bp


def _compact_rep_results_in_solutions(
    sorted_group_pairs: Sequence[tuple[int, int]],
    group_guard_by_pair: Mapping[tuple[int, int], GroupRepeatGuardResult],
    group_solutions: Mapping[tuple[int, int], ParallelGroupSolution],
    rep_results: Mapping[
        tuple[tuple[int, int], int],
        tuple[list[Piece], list[frozenset[str]], bool, bool, set[str] | None],
    ],
    clear_token_str: bool = True,
) -> int:
    """Compact surviving reps densely (`1..K'`), remap `cand_to_rep_idx`/`cand_to_flags`/`cand_to_reconstructed_len`, and return count of dropped groups."""
    dropped_groups = 0
    for pair in sorted_group_pairs:
        sol = group_solutions.get(pair)
        if sol is None or not sol.non_backbone_reps:
            continue
        if clear_token_str and (pair, sol.non_backbone_reps[0].rep_idx) not in rep_results:
            for rep in sol.non_backbone_reps:
                rep.token_str = ""
            continue
        if (pair, sol.non_backbone_reps[0].rep_idx) not in rep_results:
            continue
        guard_res = group_guard_by_pair[pair]
        kept_reps: list[ClusterRepresentative] = []
        old_to_new_rep_idx: dict[int, int] = {}
        trimmed_old_rep_mod_cands: dict[int, set[str] | None] = {}
        for rep in sol.non_backbone_reps:
            old_r = rep.rep_idx
            if clear_token_str:
                rep.token_str = ""
            (
                new_pieces,
                new_piece_cand_ids,
                pieces_changed,
                seq_trimmed,
                mod_cands,
            ) = rep_results[(pair, old_r)]
            if not new_pieces:
                old_to_new_rep_idx[old_r] = -1
            else:
                new_r = len(kept_reps) + 1
                old_to_new_rep_idx[old_r] = new_r
                rep.rep_idx = new_r
                if pieces_changed:
                    rep.pieces = tuple(new_pieces)
                    rep.piece_cand_ids = tuple(new_piece_cand_ids)
                    rep.length_bp_no_n = sum(len(p.seq) for p in new_pieces)
                if seq_trimmed:
                    trimmed_old_rep_mod_cands[old_r] = mod_cands
                    rep.partial_content = True
                kept_reps.append(rep)

        if not kept_reps:
            sol.non_backbone_reps = ()
            dropped_groups += 1
            dropped_cids = {
                cid for cid, r_idx in sol.cand_to_rep_idx.items() if r_idx > 0
            }
            for j_entry in guard_res.json_log_entries:
                if (
                    j_entry.get("final_reason") == "ACCEPTED_CANDIDATE"
                    and (
                        not dropped_cids
                        or j_entry.get("candidate_id") in dropped_cids
                    )
                ):
                    j_entry["final_reason"] = "PAN_HOMOLOG_SUBTRACTED"
            sol.cand_to_rep_idx = {}
            sol.cand_to_nested_sig = {}
            sol.cand_to_reconstructed_len = {}
            sol.cand_to_flags = {}
            sol.rep0_cand_spans = {}
        else:
            had_orig_cands = {
                old_r for old_r in sol.cand_to_rep_idx.values() if old_r > 0
            }
            new_cand_to_rep_idx: dict[str, int] = {}
            dropped_cids = set()
            for cid, old_r in sol.cand_to_rep_idx.items():
                if old_r <= 0:
                    new_cand_to_rep_idx[cid] = old_r
                    continue
                new_r = old_to_new_rep_idx[old_r]
                if new_r == -1:
                    new_cand_to_rep_idx[cid] = -1
                    dropped_cids.add(cid)
                    prev_f = sol.cand_to_flags.get(cid, (False, False, False))
                    sol.cand_to_flags[cid] = (True, prev_f[1], prev_f[2])
                    sol.cand_to_nested_sig.pop(cid, None)
                    sol.cand_to_reconstructed_len.pop(cid, None)
                elif old_r in trimmed_old_rep_mod_cands:
                    mod_cands = trimmed_old_rep_mod_cands[old_r]
                    kept_rep = kept_reps[new_r - 1]
                    if kept_rep.is_synthetic or (
                        kept_rep.piece_cand_ids
                        and len(kept_rep.piece_cand_ids) == len(kept_rep.pieces)
                    ):
                        cand_len = sum(
                            len(p.seq)
                            for p_i, p in enumerate(kept_rep.pieces)
                            if (
                                p_i >= len(kept_rep.piece_cand_ids)
                                or not kept_rep.piece_cand_ids[p_i]
                                or cid in kept_rep.piece_cand_ids[p_i]
                            )
                        )
                        if cand_len == 0:
                            new_cand_to_rep_idx[cid] = -1
                            dropped_cids.add(cid)
                            prev_f = sol.cand_to_flags.get(
                                cid, (False, False, False)
                            )
                            sol.cand_to_flags[cid] = (
                                True,
                                prev_f[1],
                                prev_f[2],
                            )
                            sol.cand_to_nested_sig.pop(cid, None)
                            sol.cand_to_reconstructed_len.pop(cid, None)
                        else:
                            new_cand_to_rep_idx[cid] = new_r
                            if mod_cands is None or cid in mod_cands:
                                prev_f = sol.cand_to_flags.get(
                                    cid, (False, False, False)
                                )
                                sol.cand_to_flags[cid] = (
                                    True,
                                    prev_f[1],
                                    prev_f[2],
                                )
                                sol.cand_to_reconstructed_len[cid] = cand_len
                    else:
                        new_cand_to_rep_idx[cid] = new_r
                        if mod_cands is None or cid in mod_cands:
                            prev_f = sol.cand_to_flags.get(
                                cid, (False, False, False)
                            )
                            sol.cand_to_flags[cid] = (
                                True,
                                prev_f[1],
                                prev_f[2],
                            )
                            sol.cand_to_reconstructed_len[cid] = (
                                kept_rep.length_bp_no_n
                            )
                else:
                    new_cand_to_rep_idx[cid] = new_r

            surviving_new_rs = {
                r for r in new_cand_to_rep_idx.values() if r > 0
            }
            new_to_old_rep_idx = {
                nr: or_ for or_, nr in old_to_new_rep_idx.items() if nr > 0
            }
            if any(
                (nr not in surviving_new_rs)
                and (new_to_old_rep_idx.get(nr) in had_orig_cands)
                for nr in range(1, len(kept_reps) + 1)
            ):
                final_reps: list[ClusterRepresentative] = []
                remap_nr: dict[int, int] = {}
                for old_nr, rep in enumerate(kept_reps, start=1):
                    if (old_nr not in surviving_new_rs) and (
                        new_to_old_rep_idx.get(old_nr) in had_orig_cands
                    ):
                        continue
                    final_nr = len(final_reps) + 1
                    remap_nr[old_nr] = final_nr
                    rep.rep_idx = final_nr
                    final_reps.append(rep)
                kept_reps = final_reps
                new_cand_to_rep_idx = {
                    cid: (remap_nr[r] if r > 0 else r)
                    for cid, r in new_cand_to_rep_idx.items()
                }

            if not kept_reps:
                sol.non_backbone_reps = ()
                dropped_groups += 1
                for j_entry in guard_res.json_log_entries:
                    if (
                        j_entry.get("final_reason") == "ACCEPTED_CANDIDATE"
                        and (
                            not dropped_cids
                            or j_entry.get("candidate_id") in dropped_cids
                        )
                    ):
                        j_entry["final_reason"] = "PAN_HOMOLOG_SUBTRACTED"
                sol.cand_to_rep_idx = {}
                sol.cand_to_nested_sig = {}
                sol.cand_to_reconstructed_len = {}
                sol.cand_to_flags = {}
                sol.rep0_cand_spans = {}
            else:
                sol.non_backbone_reps = tuple(kept_reps)
                sol.cand_to_rep_idx = new_cand_to_rep_idx
                if dropped_cids:
                    for j_entry in guard_res.json_log_entries:
                        if (
                            j_entry.get("final_reason") == "ACCEPTED_CANDIDATE"
                            and j_entry.get("candidate_id") in dropped_cids
                        ):
                            j_entry["final_reason"] = "PAN_HOMOLOG_SUBTRACTED"
    return dropped_groups


def _prune_short_spacer_chains_ref_mode(
    sorted_group_pairs: Sequence[tuple[int, int]],
    group_guard_by_pair: Mapping[tuple[int, int], GroupRepeatGuardResult],
    group_solutions: Mapping[tuple[int, int], ParallelGroupSolution],
    min_sv_len: int,
) -> tuple[int, int]:
    """Under `--dedup-mode ref`, drop any isolated `'N'`-bounded piece chain with total length `< min_sv_len`."""
    rep_results: dict[
        tuple[tuple[int, int], int],
        tuple[list[Piece], list[frozenset[str]], bool, bool, set[str] | None],
    ] = {}
    short_bp = 0
    for pair in sorted_group_pairs:
        sol = group_solutions.get(pair)
        if sol is None or not sol.non_backbone_reps:
            continue
        chains_per_rep = [
            _group_rep_pieces_into_chains(rep.pieces) for rep in sol.non_backbone_reps
        ]
        if not any(
            0 < len(c_seq) < min_sv_len
            for chs in chains_per_rep
            for _, _, c_seq in chs
        ):
            continue
        for rep, chains in zip(sol.non_backbone_reps, chains_per_rep):
            orig_pieces = rep.pieces
            orig_pc_list = rep.piece_cand_ids
            new_pieces: list[Piece] = []
            new_piece_cand_ids: list[frozenset[str]] = []
            pieces_changed = False
            seq_trimmed = False
            mod_cands: set[str] | None = set()
            for orig_indices, _, c_seq in chains:
                if len(c_seq) < min_sv_len:
                    short_bp += len(c_seq)
                    pieces_changed = True
                    seq_trimmed = True
                    for orig_p_idx in orig_indices:
                        orig_pc = (
                            orig_pc_list[orig_p_idx]
                            if orig_p_idx < len(orig_pc_list)
                            else frozenset()
                        )
                        if not orig_pc:
                            mod_cands = None
                        elif mod_cands is not None:
                            mod_cands.update(orig_pc)
                    continue
                for sub_pos, orig_p_idx in enumerate(orig_indices):
                    p = orig_pieces[orig_p_idx]
                    orig_pc = (
                        orig_pc_list[orig_p_idx]
                        if orig_p_idx < len(orig_pc_list)
                        else frozenset()
                    )
                    if sub_pos == 0:
                        if not new_pieces:
                            jb: Literal[
                                "source_contiguous", "spacer", "synthetic"
                            ] = (
                                p.join_before
                                if (orig_p_idx == 0 and p.join_before != "spacer")
                                else "synthetic"
                            )
                        else:
                            jb = "spacer"
                    else:
                        jb = p.join_before
                    if jb == p.join_before:
                        new_pieces.append(p)
                    else:
                        new_pieces.append(replace(p, join_before=jb))
                        pieces_changed = True
                    new_piece_cand_ids.append(orig_pc)
            rep_results[(pair, rep.rep_idx)] = (
                new_pieces,
                new_piece_cand_ids,
                pieces_changed,
                seq_trimmed,
                mod_cands,
            )
    if not rep_results:
        return 0, 0
    dropped = _compact_rep_results_in_solutions(
        sorted_group_pairs=sorted_group_pairs,
        group_guard_by_pair=group_guard_by_pair,
        group_solutions=group_solutions,
        rep_results=rep_results,
        clear_token_str=False,
    )
    return short_bp, dropped


def _deduplicate_representatives_across_chromosome(
    graph: GFAGraph,
    config: BuildConfig,
    sorted_group_pairs: Sequence[tuple[int, int]],
    group_guard_by_pair: Mapping[tuple[int, int], GroupRepeatGuardResult],
    group_solutions: Mapping[tuple[int, int], ParallelGroupSolution],
    cen_out: Any,
) -> tuple[int, int, int]:
    """
    DEDUP_PLAN Modules C & D (Stage 5.5, `--dedup-mode pan`):
    Execute deterministic global-priority cross-group/cross-representative homologous
    subtraction strictly AFTER all `fork` pools have exited (`MULTICORE_PLAN.md` §2.3),
    evaluating maximal `'N'`-free contiguous piece chains as unified sequences and
    eliminating `< min_sv_len` orphan islands, then compact/reindex surviving reps.

    Returns `(pan_masked_bp, pan_short_residual_bp, module_c_dropped_groups)`.
    """
    min_sv_len = config.min_sv_len
    dedup_id = config.dedup_id
    has_tbuf = hasattr(mappy, "ThreadBuffer")

    # Step 1: Priority-0 seeding from CEN_ISLAND `'N'`-free chains
    accepted_exact_seqs: set[str] = set()
    sealed_waves: list[_WaveIndex] = []
    cen_chunk: list[str] = []
    cen_chunk_bp = 0
    for c_blk in cen_out.island_slot_blocks:
        for rep_pieces in c_blk.representatives:
            for _, _, s_up in _group_rep_pieces_into_chains(rep_pieces):
                if len(s_up) >= min_sv_len:
                    accepted_exact_seqs.add(s_up)
                    accepted_exact_seqs.add(revcomp(s_up))
                    cen_chunk.append(s_up)
                    cen_chunk_bp += len(s_up)
                    if cen_chunk_bp >= _PAN_DEDUP_WAVE_BUDGET_BP:
                        sealed_waves.append(_build_pan_dedup_wave_index(cen_chunk))
                        cen_chunk = []
                        cen_chunk_bp = 0
    if cen_chunk:
        sealed_waves.append(_build_pan_dedup_wave_index(cen_chunk))
        cen_chunk = []

    # Step 2: Global deterministic priority queue (T22 total order, input-order invariant)
    entries: list[
        tuple[
            tuple[int, int, int, int, int, int, str],
            tuple[int, int],
            ClusterRepresentative,
        ]
    ] = []
    for pair in sorted_group_pairs:
        sol = group_solutions.get(pair)
        if sol is None or not sol.non_backbone_reps:
            continue
        rank_a, rank_b = pair
        ref_s_open = graph.ref_step_ranges[rank_a][1]
        ref_e_open = graph.ref_step_ranges[rank_b][0]
        span_bp = ref_e_open - ref_s_open
        for rep in sol.non_backbone_reps:
            priority_key = (
                -rep.support_hap_count,
                span_bp,
                -rep.length_bp_no_n,
                rank_a,
                rank_b,
                rep.rep_idx,
                rep.token_str,
            )
            entries.append((priority_key, pair, rep))

    if not entries:
        sealed_waves.clear()
        accepted_exact_seqs.clear()
        return 0, 0, 0

    entries.sort(key=lambda item: item[0])

    # Step 3: Wave-buffered parallel pre-screen + priority-ordered sequential active subtraction
    pan_masked_bp = 0
    pan_short_residual_bp = 0

    active_all_pieces: list[str] = []
    active_bp = 0
    active_subwaves: list[_WaveIndex] = []
    tail_pieces: list[str] = []
    tail_bp = 0
    tail_gate = _TailSeedGate()
    tail_delta_pieces: list[str] = []
    tail_delta_gate = _TailSeedGate()
    tail_wave: _WaveIndex | None = None
    tail_dirty = False

    rep_results: dict[
        tuple[tuple[int, int], int],
        tuple[list[Piece], list[frozenset[str]], bool, bool, set[str] | None],
    ] = {}

    seq_buf_main = mappy.ThreadBuffer() if has_tbuf else None
    seq_buf_short = mappy.ThreadBuffer() if has_tbuf else None

    def _screen_ivs_against_active(
        seq_up: str,
        ivs: list[tuple[int, int]],
        start_sub_idx: int,
    ) -> list[tuple[int, int]]:
        nonlocal pan_masked_bp, pan_short_residual_bp, tail_wave, tail_dirty
        if ivs and accepted_exact_seqs:
            kept_ex: list[tuple[int, int]] = []
            for iv_s, iv_e in ivs:
                if iv_e - iv_s < min_sv_len:
                    pan_short_residual_bp += iv_e - iv_s
                elif seq_up[iv_s:iv_e] in accepted_exact_seqs:
                    pan_masked_bp += iv_e - iv_s
                else:
                    kept_ex.append((iv_s, iv_e))
            ivs = kept_ex
        for sw_idx in range(start_sub_idx, len(active_subwaves)):
            if not ivs:
                return ivs
            ivs, dm, dsr = _subtract_intervals_against_wave(
                seq_up,
                ivs,
                active_subwaves[sw_idx],
                min_sv_len,
                dedup_id,
                seq_buf_main,
                seq_buf_short,
            )
            pan_masked_bp += dm
            pan_short_residual_bp += dsr
        if ivs and tail_pieces:
            if any(
                (iv_e - iv_s) >= min_sv_len
                and tail_gate.has_seed_hit(seq_up[iv_s:iv_e], tail_pieces)
                for iv_s, iv_e in ivs
            ):
                if tail_wave is None or not tail_dirty:
                    if tail_wave is None:
                        tail_wave = _build_pan_dedup_wave_index(tail_pieces)
                        tail_delta_pieces.clear()
                        tail_delta_gate.clear()
                        tail_dirty = False
                    ivs, dm, dsr = _subtract_intervals_against_wave(
                        seq_up,
                        ivs,
                        tail_wave,
                        min_sv_len,
                        dedup_id,
                        seq_buf_main,
                        seq_buf_short,
                    )
                    pan_masked_bp += dm
                    pan_short_residual_bp += dsr
                else:
                    ge_bp = sum(
                        iv_e - iv_s
                        for iv_s, iv_e in ivs
                        if iv_e - iv_s >= min_sv_len
                    )
                    short_slices_old: list[tuple[int, int]] = []
                    ivs_old, dm_old, dsr_old = _subtract_intervals_against_wave(
                        seq_up,
                        ivs,
                        tail_wave,
                        min_sv_len,
                        dedup_id,
                        seq_buf_main,
                        seq_buf_short,
                        collect_short_slices=short_slices_old,
                    )
                    if dm_old == ge_bp and dsr_old == 0:
                        ivs = ivs_old
                        pan_masked_bp += dm_old
                    else:
                        need_rebuild = any(
                            (iv_e - iv_s) >= min_sv_len
                            and tail_delta_gate.has_seed_hit(
                                seq_up[iv_s:iv_e], tail_delta_pieces
                            )
                            for iv_s, iv_e in ivs
                        )
                        if not need_rebuild and short_slices_old:
                            for u_s, u_e in short_slices_old:
                                if tail_delta_gate.has_seed_hit(
                                    seq_up[u_s:u_e], tail_delta_pieces
                                ):
                                    need_rebuild = True
                                    break
                        if need_rebuild:
                            tail_wave = _build_pan_dedup_wave_index(tail_pieces)
                            tail_delta_pieces.clear()
                            tail_delta_gate.clear()
                            tail_dirty = False
                            ivs, dm, dsr = _subtract_intervals_against_wave(
                                seq_up,
                                ivs,
                                tail_wave,
                                min_sv_len,
                                dedup_id,
                                seq_buf_main,
                                seq_buf_short,
                            )
                            pan_masked_bp += dm
                            pan_short_residual_bp += dsr
                        else:
                            ivs = ivs_old
                            pan_masked_bp += dm_old
                            pan_short_residual_bp += dsr_old
        return ivs

    def _accept_piece_seq(sp_up: str) -> None:
        nonlocal active_bp, tail_bp, tail_wave, tail_dirty
        if len(sp_up) < min_sv_len:
            return
        accepted_exact_seqs.add(sp_up)
        accepted_exact_seqs.add(revcomp(sp_up))
        active_all_pieces.append(sp_up)
        active_bp += len(sp_up)
        tail_pieces.append(sp_up)
        tail_bp += len(sp_up)
        if tail_wave is not None:
            tail_delta_pieces.append(sp_up)
        tail_dirty = True
        if (
            tail_bp >= _PAN_DEDUP_SUBWAVE_BP
            or len(tail_pieces) >= _PAN_DEDUP_SUBWAVE_MAX_PIECES
        ) and active_bp < _PAN_DEDUP_WAVE_BUDGET_BP:
            active_subwaves.append(_build_pan_dedup_wave_index(tail_pieces))
            tail_pieces.clear()
            tail_bp = 0
            tail_gate.clear()
            tail_delta_pieces.clear()
            tail_delta_gate.clear()
            tail_wave = None
            tail_dirty = False

    queue_pos = 0
    n_entries = len(entries)
    carryover: list[_PendingRepState] = []

    while carryover or queue_pos < n_entries:
        batch: list[_PendingRepState] = []
        batch_bp = 0
        if carryover:
            for c_item in carryover:
                batch.append(c_item)
                batch_bp += sum(e - s for ivs in c_item.chain_ivs for s, e in ivs)
            carryover = []
        while queue_pos < n_entries and (
            not batch or batch_bp < _PAN_DEDUP_QUERY_BATCH_BP
        ):
            _, pair, rep = entries[queue_pos]
            queue_pos += 1
            rep_chains = _group_rep_pieces_into_chains(rep.pieces)
            c_ivs: list[list[tuple[int, int]]] = []
            for _, _, c_seq_up in rep_chains:
                c_len = len(c_seq_up)
                if c_len >= min_sv_len:
                    c_ivs.append([(0, c_len)])
                    batch_bp += c_len
                else:
                    c_ivs.append([])
                    if c_len > 0:
                        pan_short_residual_bp += c_len
            batch.append(
                _PendingRepState(
                    pair=pair,
                    rep=rep,
                    chains=rep_chains,
                    chain_ivs=c_ivs,
                    screened_sealed_waves=0,
                )
            )

        n_sealed = len(sealed_waves)
        n_sub = len(active_subwaves)

        # Step 2.1: Parallel pre-screen against immutable sealed_waves + active_subwaves
        work_items: list[
            tuple[int, int, str, list[tuple[int, int]], int, int]
        ] = []
        for batch_i, item in enumerate(batch):
            start_sealed = item.screened_sealed_waves
            has_waves = (start_sealed < n_sealed) or (n_sub > 0)
            for c_idx, (_, _, c_seq_up) in enumerate(item.chains):
                cur_ivs = item.chain_ivs[c_idx]
                if not cur_ivs:
                    continue
                if accepted_exact_seqs:
                    kept_ex: list[tuple[int, int]] = []
                    for iv_s, iv_e in cur_ivs:
                        if iv_e - iv_s < min_sv_len:
                            pan_short_residual_bp += iv_e - iv_s
                        elif c_seq_up[iv_s:iv_e] in accepted_exact_seqs:
                            pan_masked_bp += iv_e - iv_s
                        else:
                            kept_ex.append((iv_s, iv_e))
                    cur_ivs = kept_ex
                    item.chain_ivs[c_idx] = cur_ivs
                if cur_ivs and has_waves:
                    q_bp = sum(e - s for s, e in cur_ivs)
                    work_items.append(
                        (batch_i, c_idx, c_seq_up, cur_ivs, start_sealed, q_bp)
                    )

        n_work = len(work_items)
        if n_work > 0:
            slot_out: list[tuple[list[tuple[int, int]], int, int]] = [
                ([], 0, 0) for _ in range(n_work)
            ]

            def _run_work_item(
                w_idx: int,
                buf_m: Any | None,
                buf_s: Any | None,
            ) -> tuple[list[tuple[int, int]], int, int]:
                _, _, w_seq_up, w_ivs, w_start_sealed, _ = work_items[w_idx]
                ivs = list(w_ivs)
                had_gt500 = any(e - s > 500 for s, e in ivs)
                m_bp = 0
                sr_bp = 0
                for sw_i in range(w_start_sealed, n_sealed):
                    if not ivs:
                        break
                    ivs, dm, dsr = _subtract_intervals_against_wave(
                        w_seq_up,
                        ivs,
                        sealed_waves[sw_i],
                        min_sv_len,
                        dedup_id,
                        buf_m,
                        buf_s,
                    )
                    m_bp += dm
                    sr_bp += dsr
                for sub_i in range(n_sub):
                    if not ivs:
                        break
                    ivs, dm, dsr = _subtract_intervals_against_wave(
                        w_seq_up,
                        ivs,
                        active_subwaves[sub_i],
                        min_sv_len,
                        dedup_id,
                        buf_m,
                        buf_s,
                    )
                    m_bp += dm
                    sr_bp += dsr
                if (
                    ivs
                    and had_gt500
                    and ivs != w_ivs
                    and any(e - s <= 500 for s, e in ivs)
                ):
                    for sw_i in range(w_start_sealed, n_sealed):
                        if not ivs:
                            break
                        ivs, dm, dsr = _subtract_intervals_against_wave(
                            w_seq_up,
                            ivs,
                            sealed_waves[sw_i],
                            min_sv_len,
                            dedup_id,
                            buf_m,
                            buf_s,
                        )
                        m_bp += dm
                        sr_bp += dsr
                    for sub_i in range(n_sub):
                        if not ivs:
                            break
                        ivs, dm, dsr = _subtract_intervals_against_wave(
                            w_seq_up,
                            ivs,
                            active_subwaves[sub_i],
                            min_sv_len,
                            dedup_id,
                            buf_m,
                            buf_s,
                        )
                        m_bp += dm
                        sr_bp += dsr
                return ivs, m_bp, sr_bp

            workers = min(max(1, config.threads), n_work) if has_tbuf else 1
            if workers <= 1:
                for w_idx in range(n_work):
                    slot_out[w_idx] = _run_work_item(
                        w_idx, seq_buf_main, seq_buf_short
                    )
            else:
                ordered_w = sorted(
                    range(n_work),
                    key=lambda idx: (-work_items[idx][5], idx),
                )
                cursor_w = 0
                cursor_lock = threading.Lock()

                def _thread_worker() -> None:
                    nonlocal cursor_w
                    t_buf_main = mappy.ThreadBuffer()
                    t_buf_short = mappy.ThreadBuffer()
                    while True:
                        with cursor_lock:
                            start = cursor_w
                            if start >= n_work:
                                return
                            if work_items[ordered_w[start]][5] >= 2000:
                                step = 1
                            else:
                                step = min(
                                    8, max(1, (n_work - start) // (workers * 4))
                                )
                            end = min(n_work, start + step)
                            cursor_w = end
                        for pos in range(start, end):
                            w_i = ordered_w[pos]
                            slot_out[w_i] = _run_work_item(
                                w_i, t_buf_main, t_buf_short
                            )

                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futs = [pool.submit(_thread_worker) for _ in range(workers)]
                    for fut in futs:
                        fut.result()

            for w_idx, (batch_i, c_idx, _, _, _, _) in enumerate(work_items):
                ivs_res, m_bp, sr_bp = slot_out[w_idx]
                batch[batch_i].chain_ivs[c_idx] = ivs_res
                pan_masked_bp += m_bp
                pan_short_residual_bp += sr_bp

        # Step 2.2: Strict priority-ordered sequential active-buffer subtraction & acceptance
        for batch_i, item in enumerate(batch):
            new_pieces: list[Piece] = []
            new_piece_cand_ids: list[frozenset[str]] = []
            pieces_changed = False
            seq_trimmed = False
            modified_piece_cands: set[str] | None = set()

            orig_pieces = item.rep.pieces
            orig_pc_list = item.rep.piece_cand_ids
            emitted_for_orig: list[list[tuple[int, int]]] = [
                [] for _ in orig_pieces
            ]

            for c_idx, (orig_indices, piece_bounds, c_seq_up) in enumerate(
                item.chains
            ):
                cur_ivs = item.chain_ivs[c_idx]
                if not cur_ivs:
                    continue
                orig_iv_set = set(cur_ivs)
                surv_ivs = _screen_ivs_against_active(c_seq_up, cur_ivs, n_sub)
                if surv_ivs and any(iv not in orig_iv_set for iv in surv_ivs):
                    refined_ivs: list[tuple[int, int]] = []
                    for s_iv in surv_ivs:
                        if s_iv in orig_iv_set:
                            refined_ivs.append(s_iv)
                            continue
                        r_ivs = [s_iv]
                        if s_iv[1] - s_iv[0] <= 500:
                            for sw_i in range(n_sealed):
                                if not r_ivs:
                                    break
                                r_ivs, dm_r, dsr_r = _subtract_intervals_against_wave(
                                    c_seq_up,
                                    r_ivs,
                                    sealed_waves[sw_i],
                                    min_sv_len,
                                    dedup_id,
                                    seq_buf_main,
                                    seq_buf_short,
                                )
                                pan_masked_bp += dm_r
                                pan_short_residual_bp += dsr_r
                        if r_ivs:
                            r_ivs = _screen_ivs_against_active(c_seq_up, r_ivs, 0)
                        refined_ivs.extend(r_ivs)
                    surv_ivs = refined_ivs
                sub_idx_before_c = len(active_subwaves)
                iv_queue: collections.deque[tuple[tuple[int, int], bool]] = (
                    collections.deque(
                        (iv, i > 0) for i, iv in enumerate(surv_ivs)
                    )
                )
                while iv_queue:
                    raw_iv, need_rescreen = iv_queue.popleft()
                    if need_rescreen:
                        sub_final_ivs = _screen_ivs_against_active(
                            c_seq_up, [raw_iv], sub_idx_before_c
                        )
                        if not sub_final_ivs:
                            continue
                        iv_s, iv_e = sub_final_ivs[0]
                        if len(sub_final_ivs) > 1:
                            for rem_iv in reversed(sub_final_ivs[1:]):
                                iv_queue.appendleft((rem_iv, True))
                    else:
                        iv_s, iv_e = raw_iv

                    first_sub_in_iv = True
                    for orig_p_idx, (c_s, c_e) in zip(
                        orig_indices, piece_bounds
                    ):
                        ov_s = max(iv_s, c_s)
                        ov_e = min(iv_e, c_e)
                        if ov_s >= ov_e:
                            continue
                        loc_s = ov_s - c_s
                        loc_e = ov_e - c_s
                        p = orig_pieces[orig_p_idx]
                        orig_pc = (
                            orig_pc_list[orig_p_idx]
                            if orig_p_idx < len(orig_pc_list)
                            else frozenset()
                        )
                        if first_sub_in_iv:
                            if not new_pieces:
                                if (
                                    orig_p_idx == 0
                                    and loc_s == 0
                                    and p.join_before != "spacer"
                                ):
                                    jb: Literal[
                                        "source_contiguous",
                                        "spacer",
                                        "synthetic",
                                    ] = p.join_before
                                else:
                                    jb = "synthetic"
                            else:
                                jb = "spacer"
                            first_sub_in_iv = False
                        else:
                            jb = p.join_before

                        is_full_orig = loc_s == 0 and loc_e == len(p.seq)
                        if is_full_orig and jb == p.join_before:
                            sp = p
                        else:
                            sp = _subslice_piece(p, loc_s, loc_e, jb)
                            pieces_changed = True
                        new_pieces.append(sp)
                        new_piece_cand_ids.append(orig_pc)
                        emitted_for_orig[orig_p_idx].append((loc_s, loc_e))

                    _accept_piece_seq(c_seq_up[iv_s:iv_e])

            for orig_p_idx, p in enumerate(orig_pieces):
                if emitted_for_orig[orig_p_idx] != [(0, len(p.seq))]:
                    pieces_changed = True
                    seq_trimmed = True
                    orig_pc = (
                        orig_pc_list[orig_p_idx]
                        if orig_p_idx < len(orig_pc_list)
                        else frozenset()
                    )
                    if not orig_pc:
                        modified_piece_cands = None
                    elif modified_piece_cands is not None:
                        modified_piece_cands.update(orig_pc)

            rep_results[(item.pair, item.rep.rep_idx)] = (
                new_pieces,
                new_piece_cand_ids,
                pieces_changed,
                seq_trimmed,
                modified_piece_cands,
            )

            # Mid-batch wave seal: seal active_all_pieces and carry remaining batch items
            if active_bp >= _PAN_DEDUP_WAVE_BUDGET_BP:
                sealed_waves.append(_build_pan_dedup_wave_index(active_all_pieces))
                active_all_pieces.clear()
                active_bp = 0
                active_subwaves.clear()
                tail_pieces.clear()
                tail_bp = 0
                tail_gate.clear()
                tail_delta_pieces.clear()
                tail_delta_gate.clear()
                tail_wave = None
                tail_dirty = False
                if batch_i + 1 < len(batch):
                    for rem_item in batch[batch_i + 1 :]:
                        rem_item.screened_sealed_waves = n_sealed
                        carryover.append(rem_item)
                break

    # Step 4 (Module D): Compact surviving reps densely, remap cand_to_rep_idx / flags / lengths
    module_c_dropped_groups = _compact_rep_results_in_solutions(
        sorted_group_pairs=sorted_group_pairs,
        group_guard_by_pair=group_guard_by_pair,
        group_solutions=group_solutions,
        rep_results=rep_results,
        clear_token_str=True,
    )

    # Explicit cleanup of Stage 5.5 indexes and scratch sets
    sealed_waves.clear()
    active_subwaves.clear()
    active_all_pieces.clear()
    tail_pieces.clear()
    tail_gate.release()
    tail_delta_pieces.clear()
    tail_delta_gate.release()
    tail_wave = None
    accepted_exact_seqs.clear()
    rep_results.clear()
    entries.clear()

    return pan_masked_bp, pan_short_residual_bp, module_c_dropped_groups


def run_chromosome_pipeline(
    graph: GFAGraph,
    config: BuildConfig,
) -> ChromosomeBuildResult:
    """
    Execute the complete PanFlat v1 chromosome build pipeline (§3.0–§3.8, §5.1–§5.5).
    """
    validate_build_config(config)

    t_pipe = time.monotonic()
    log_lines: list[str] = [
        f"INFO\tPanFlat build starting for chrom={graph.ref_chrom} "
        f"gfa={graph.gfa_path} gfa_sha256={graph.gfa_sha256} "
        f"ref_len={len(graph.ref_seq)} haplotypes={len(graph.all_haplotypes)}"
    ]

    # 1. Delimit centromere regions (§3.8.1)
    raw_regions, cen_delim_logs = delimit_centromere_regions(graph, config)
    regions: list[CentromereRegion] = []
    for reg in raw_regions:
        prefixed_id = (
            reg.region_id
            if reg.region_id.startswith(f"{graph.ref_chrom}_")
            else f"{graph.ref_chrom}_{reg.region_id}"
        )
        regions.append(replace(reg, region_id=prefixed_id))
    log_lines.extend(cen_delim_logs)

    # 2. Top-level whole-contig orientation (§3.3.0) on deterministically sorted alt fragments
    alt_sorted = sorted(
        graph.alt_fragments,
        key=lambda f: (f.hap_id, f.src_path, f.base_offset),
    )
    oriented_fragments: list[PathFragment] = []
    for frag in alt_sorted:
        oriented = orient_contig_top_level(frag, graph)
        if oriented.is_flipped_contig:
            log_lines.append(
                f"INFO\tORIENT_CONTIG\thap={oriented.hap_id}\tsrc_path={oriented.src_path}\tsrc_strand=-"
            )
        oriented_fragments.append(oriented)

    # 3. Partition fragments by centromere regions & process centromere mode (§3.8.1–3.8.5)
    partition = partition_fragments_by_centromere(
        oriented_fragments, regions, graph, config
    )
    cen_out = process_centromere_regions(partition, graph, config)
    if regions:
        log_progress(
            f"  Centromere processing done ({time.monotonic() - t_pipe:.2f}s): "
            f"regions={len(regions)}, mode={config.effective_centromere_mode}, "
            f"islands={len(cen_out.island_sv_events)}"
        )
    t_stage4 = time.monotonic()

    centromere_rows: list[CentromereRow] = list(cen_out.centromere_rows)
    unresolved_records: list[UnresolvedRecord] = list(cen_out.unresolved_records)
    json_log_entries: list[dict[str, Any]] = list(cen_out.json_log_entries)
    claimed_source_intervals: set[tuple[str, int, int]] = set(
        partition.claimed_source_intervals
    )

    seen_exported_intervals: dict[tuple[str, int, int, str], str] = {}
    for rec in unresolved_records:
        if rec.export_to_fasta and rec.exported_fasta_id != ".":
            seen_exported_intervals[
                (rec.src_path, rec.src_start, rec.src_end, rec.src_strand)
            ] = rec.exported_fasta_id

    unres_counter_ref = [len(unresolved_records) + 1]

    def _emit_normal_unresolved(
        region_id: str,
        event_id: str,
        prov: StepProvenance,
        seq: str,
        reason: str,
        export_to_fasta: bool,
    ) -> int:
        rec_id = f"{graph.ref_chrom}_UNRES_{unres_counter_ref[0]}"
        unres_counter_ref[0] += 1
        if export_to_fasta:
            key = (prov.src_path, prov.src_start, prov.src_end, prov.src_strand)
            exp_id = seen_exported_intervals.setdefault(key, rec_id)
        else:
            exp_id = "."
        rec = UnresolvedRecord(
            record_id=rec_id,
            region_id=region_id,
            event_id=event_id,
            src_path=prov.src_path,
            src_start=prov.src_start,
            src_end=prov.src_end,
            src_strand=prov.src_strand,
            length=prov.length,
            reason=reason,
            seq=seq,
            export_to_fasta=export_to_fasta,
            exported_fasta_id=exp_id,
        )
        idx = len(unresolved_records)
        unresolved_records.append(rec)
        return idx

    # 4. Normal fragments: Top-level inversion normalization, weighted LIS, and deviation extraction
    normal_fragments_sorted = sorted(
        partition.normal_fragments,
        key=lambda f: (
            f.hap_id,
            f.src_path,
            f.provenance[0].src_start if f.provenance else f.base_offset,
            f.provenance[-1].src_end if f.provenance else f.base_offset,
        ),
    )
    del alt_sorted, oriented_fragments, partition

    ref_steps = graph.ref_fragment.steps
    n_ref = len(ref_steps)
    ref_hap_id = graph.ref_fragment.hap_id
    top_state_key = SubproblemStateKey(
        b_id=(("REF", 0, n_ref, "+"),),
        lo=0,
        hi=n_ref,
        has_logical_start=False,
        has_logical_end=False,
        m_key=tuple(
            make_provenance_key(f.provenance)
            for f in normal_fragments_sorted
            if f.provenance
        ),
    )

    contig_analyses: list[_ContigAnalysis] = []
    inv_chains_by_key: dict[
        tuple[str, int, int],
        list[tuple[_ContigAnalysis, ReverseChainRecord]],
    ] = collections.defaultdict(list)
    terminal_devs_by_pair: dict[
        tuple[int, int], list[tuple[_ContigAnalysis, DeviationSegment]]
    ] = collections.defaultdict(list)
    large_jump_devs_by_pair: dict[
        tuple[int, int], list[tuple[_ContigAnalysis, DeviationSegment]]
    ] = collections.defaultdict(list)
    solved_windows_by_contig: dict[int, list[_SolvedContigWindow]] = (
        collections.defaultdict(list)
    )
    contig_micro_ins_ranks: dict[int, tuple[int, ...]] = {}

    force_fork = _force_fork_enabled()
    max_fork_workers = _resolve_max_fork_workers(config.threads)
    can_fork = config.threads > 1 and _supports_fork()
    target_node_lens = _resolve_graph_node_lens(graph)
    n_frags = len(normal_fragments_sorted)
    use_fork_s4 = (
        can_fork
        and (max_fork_workers > 1 or force_fork)
        and (n_frags >= 1 if force_fork else n_frags >= 2)
        and (n_ref >= 5_000 or force_fork)
    )

    stage4_ctx = _Stage4ForkContext(
        graph=graph,
        config=config,
        normal_fragments_sorted=normal_fragments_sorted,
        ref_steps=ref_steps,
        n_ref=n_ref,
        top_state_key=top_state_key,
        claimed_source_intervals=claimed_source_intervals,
        target_node_lens=target_node_lens,
    )

    def _merge_stage4_result(res: _FragmentStage4Result) -> None:
        analysis = res.analysis
        contig_analyses.append(analysis)
        for ch in res.inv_chains:
            inv_chains_by_key[(ch.classification, ch.rmin, ch.rmax)].append(
                (analysis, ch)
            )
        for u_prov, u_seq in res.pending_unanchored_unresolved:
            _emit_normal_unresolved(
                region_id=".",
                event_id=".",
                prov=u_prov,
                seq=u_seq,
                reason="UNANCHORED_END",
                export_to_fasta=True,
            )
        for lj_pair, lj_dev in res.large_jump_devs:
            large_jump_devs_by_pair[lj_pair].append((analysis, lj_dev))
        for t_pair, t_dev in res.terminal_devs:
            terminal_devs_by_pair[t_pair].append((analysis, t_dev))

        if res.micro_ins_ranks:
            contig_micro_ins_ranks[analysis.contig_idx] = res.micro_ins_ranks

        for sw in res.solved_windows:
            solved_windows_by_contig[analysis.contig_idx].append(sw)

    if use_fork_s4:
        if (
            isinstance(ref_steps, LazyStepTuple)
            and isinstance(graph.nodes, CompactNodeStore)
            and len(graph.nodes._extra) == 0
            and n_ref > 10_000
        ):
            _get_lazy_backbone_anchor_arrays(ref_steps, graph.nodes._max_nid)

        frag_step_lens = [len(f.steps) for f in normal_fragments_sorted]
        ordered_frag_indices = sorted(
            range(n_frags),
            key=lambda i: (-frag_step_lens[i], i),
        )
        n_workers_s4 = min(max_fork_workers, n_frags)
        results_by_idx: dict[int, _FragmentStage4Result] = {}
        global _STAGE4_FORK_CTX
        _STAGE4_FORK_CTX = stage4_ctx
        t_s4_pool = time.monotonic()
        last_s4_log = t_s4_pool
        done_s4 = 0
        try:
            with _fork_gc_frozen():
                with ProcessPoolExecutor(
                    max_workers=n_workers_s4,
                    mp_context=multiprocessing.get_context("fork"),
                ) as pool:
                    futs = [
                        pool.submit(_stage4_analyze_fragment_worker, f_idx)
                        for f_idx in ordered_frag_indices
                    ]
                    for fut in as_completed(futs):
                        f_res = fut.result()
                        results_by_idx[f_res.frag_idx] = f_res
                        done_s4 += 1
                        if n_frags >= 8:
                            now_t = time.monotonic()
                            if (
                                done_s4 == n_frags
                                or now_t - last_s4_log >= 10.0
                            ):
                                log_progress(
                                    f"  Normalizing & LIS contigs (fork, workers={n_workers_s4}): "
                                    f"{done_s4:,}/{n_frags:,} ({100.0 * done_s4 / n_frags:.1f}%, "
                                    f"{now_t - t_s4_pool:.1f}s)"
                                )
                                last_s4_log = now_t
        finally:
            _STAGE4_FORK_CTX = None

        for frag_idx in range(n_frags):
            f_res = results_by_idx.pop(frag_idx)
            _rebind_stage4_result_after_ipc(f_res, target_node_lens)
            _merge_stage4_result(f_res)
        del results_by_idx
    else:
        for frag_idx in range(n_frags):
            f_res = _analyze_single_normal_fragment(
                frag_idx, stage4_ctx, for_ipc=False
            )
            _merge_stage4_result(f_res)

    del stage4_ctx, normal_fragments_sorted

    # 5. Prepare candidate screening & group solving for all terminal normal groups G(a, b)
    sorted_group_pairs = sorted(
        terminal_devs_by_pair.keys(),
        key=lambda ab: (ab[1], ab[1] - ab[0], ab[0]),
    )
    log_progress(
        f"  Inversion normalization & weighted LIS done ({time.monotonic() - t_stage4:.2f}s): "
        f"contigs={len(contig_analyses)}, terminal_groups={len(sorted_group_pairs):,}"
    )
    t_stage5 = time.monotonic()

    group_guard_by_pair: dict[tuple[int, int], GroupRepeatGuardResult] = {}
    group_solutions: dict[tuple[int, int], ParallelGroupSolution] = {}

    active_pairs: list[tuple[int, int]] = []
    for pair in sorted_group_pairs:
        devs_at_pair = terminal_devs_by_pair[pair]
        if not any(tdev.branch_provenance for _, tdev in devs_at_pair):
            group_guard_by_pair[pair] = GroupRepeatGuardResult()
        else:
            active_pairs.append(pair)

    ref_dedup_aligner: Any | None = None
    ref_dedup_short_aligner: Any | None = None
    if config.dedup_mode in ("ref", "pan") and active_pairs and graph.ref_seq:
        t_ref_idx = time.monotonic()
        ref_seq_up = graph.ref_seq.upper()
        ref_dedup_aligner = mappy.Aligner(
            seq=ref_seq_up, preset="asm20", best_n=50
        )
        ref_dedup_short_aligner = mappy.Aligner(
            seq=ref_seq_up,
            k=13,
            w=5,
            min_cnt=2,
            min_chain_score=20,
            best_n=50,
        )
        del ref_seq_up
        log_progress(
            f"  Built read-only reference dedup indexes ({time.monotonic() - t_ref_idx:.2f}s, "
            f"ref_len={len(graph.ref_seq):,} bp, dedup_mode={config.dedup_mode}, "
            f"dedup_id={config.dedup_id})"
        )

    stage5_ctx = _Stage5ForkContext(
        graph=graph,
        config=config,
        ref_steps=ref_steps,
        n_ref=n_ref,
        top_state_key=top_state_key,
        terminal_devs_by_pair=terminal_devs_by_pair,
        claimed_source_intervals=claimed_source_intervals,
        ref_dedup_aligner=ref_dedup_aligner,
        ref_dedup_short_aligner=ref_dedup_short_aligner,
    )

    n_active = len(active_pairs)
    use_fork_s5 = (
        can_fork
        and (max_fork_workers > 1 or force_fork)
        and n_active >= 1
        and (n_active >= 32 or force_fork)
    )

    if use_fork_s5:
        pair_weights: dict[tuple[int, int], int] = {}
        for pair in active_pairs:
            ra, rb = pair
            cand_bp = 0
            for _, tdev in terminal_devs_by_pair[pair]:
                bp_prov = tdev.branch_provenance
                if bp_prov:
                    if isinstance(bp_prov, LazyProvenanceTuple):
                        cand_bp += bp_prov.total_bp()
                    else:
                        cand_bp += sum(p.length for p in bp_prov)
            ref_bp = max(
                0, graph.ref_step_ranges[rb][0] - graph.ref_step_ranges[ra][1]
            )
            pair_weights[pair] = cand_bp + ref_bp

        ordered_pairs = sorted(
            active_pairs, key=lambda p: (-pair_weights[p], p)
        )
        n_workers_s5 = min(max_fork_workers, n_active)
        eff_max_groups = min(64, max(1, n_active // (4 * n_workers_s5)))
        batches: list[list[tuple[int, int]]] = []
        cur_batch: list[tuple[int, int]] = []
        cur_bp = 0
        for pair in ordered_pairs:
            w = pair_weights[pair]
            if w >= 10_000:
                if cur_batch:
                    batches.append(cur_batch)
                    cur_batch = []
                    cur_bp = 0
                batches.append([pair])
            else:
                if cur_batch and (
                    len(cur_batch) >= eff_max_groups or cur_bp + w > 20_000
                ):
                    batches.append(cur_batch)
                    cur_batch = [pair]
                    cur_bp = w
                else:
                    cur_batch.append(pair)
                    cur_bp += w
        if cur_batch:
            batches.append(cur_batch)

        n_workers_s5 = min(n_workers_s5, len(batches))
        raw_results_by_pair: dict[
            tuple[int, int],
            tuple[GroupRepeatGuardResult, ParallelGroupSolution | None],
        ] = {}
        global _STAGE5_FORK_CTX
        _STAGE5_FORK_CTX = stage5_ctx
        t_solve = time.monotonic()
        last_solve_log = t_solve
        solved_count = 0
        try:
            with _fork_gc_frozen():
                with ProcessPoolExecutor(
                    max_workers=n_workers_s5,
                    mp_context=multiprocessing.get_context("fork"),
                ) as pool:
                    futs = [
                        pool.submit(_stage5_screen_and_solve_batch_worker, batch)
                        for batch in batches
                    ]
                    for fut in as_completed(futs):
                        batch_out = fut.result()
                        for pair, g_res, sol in batch_out:
                            raw_results_by_pair[pair] = (g_res, sol)
                        solved_count += len(batch_out)
                        if n_active >= 20:
                            now_t = time.monotonic()
                            if (
                                solved_count == n_active
                                or now_t - last_solve_log >= 10.0
                            ):
                                pct = 100.0 * solved_count / n_active
                                log_progress(
                                    f"  Screening & solving parallel groups (fork, "
                                    f"workers={n_workers_s5}): {solved_count:,}/{n_active:,} "
                                    f"({pct:.1f}%, {now_t - t_solve:.1f}s)"
                                )
                                last_solve_log = now_t
        finally:
            _STAGE5_FORK_CTX = None

        for pair in active_pairs:
            g_res, sol = raw_results_by_pair.pop(pair)
            if g_res.unresolved_records:
                remapped: list[UnresolvedRecord] = []
                for u_rec in g_res.unresolved_records:
                    rec_id = f"{graph.ref_chrom}_UNRES_{unres_counter_ref[0]}"
                    unres_counter_ref[0] += 1
                    if u_rec.export_to_fasta:
                        key = (
                            u_rec.src_path,
                            u_rec.src_start,
                            u_rec.src_end,
                            u_rec.src_strand,
                        )
                        exp_id = seen_exported_intervals.setdefault(key, rec_id)
                    else:
                        exp_id = "."
                    remapped.append(
                        replace(
                            u_rec,
                            record_id=rec_id,
                            exported_fasta_id=exp_id,
                        )
                    )
                g_res.unresolved_records = remapped
            group_guard_by_pair[pair] = g_res
            if sol is not None:
                group_solutions[pair] = sol
        del raw_results_by_pair
    else:
        has_tbuf_s5 = hasattr(mappy, "ThreadBuffer")
        serial_ref_buf = (
            mappy.ThreadBuffer()
            if ref_dedup_aligner is not None and has_tbuf_s5
            else None
        )
        serial_ref_short_buf = (
            mappy.ThreadBuffer()
            if ref_dedup_short_aligner is not None and has_tbuf_s5
            else None
        )
        try:
            for pair in active_pairs:
                g_res, sol = _screen_and_solve_one_pair(
                    pair,
                    stage5_ctx,
                    unres_counter_ref=unres_counter_ref,
                    seen_exported_intervals=seen_exported_intervals,
                    ref_dedup_buf=serial_ref_buf,
                    ref_dedup_short_buf=serial_ref_short_buf,
                )
                group_guard_by_pair[pair] = g_res
                if sol is not None:
                    group_solutions[pair] = sol
        finally:
            del serial_ref_buf, serial_ref_short_buf

    del stage5_ctx
    if ref_dedup_aligner is not None or ref_dedup_short_aligner is not None:
        ref_dedup_aligner = None
        ref_dedup_short_aligner = None
        gc.collect()
    for pair in active_pairs:
        devs_at_pair = terminal_devs_by_pair[pair]
        for d_idx, (analysis, tdev) in enumerate(devs_at_pair):
            if tdev.branch_provenance:
                devs_at_pair[d_idx] = (
                    analysis,
                    replace(tdev, branch_provenance=()),
                )
    for ca in contig_analyses:
        ca.node_visit_counts = {}

    log_progress(
        f"  Candidate screening & group solving done ({time.monotonic() - t_stage5:.2f}s): "
        f"solved_groups={len(group_solutions):,}"
    )

    # 5.5 Cross-group / cross-representative deterministic priority pan-dedup (strictly post-fork)
    dedup_ref_masked_bp = sum(
        g.ref_masked_bp for g in group_guard_by_pair.values()
    )
    dedup_short_residual_bp = sum(
        g.short_residual_bp for g in group_guard_by_pair.values()
    )
    dedup_dropped_groups = sum(
        1
        for pair in active_pairs
        if group_guard_by_pair[pair].contig_had_subtracted_homolog
        and not (pair in group_solutions and group_solutions[pair].non_backbone_reps)
    )
    dedup_pan_masked_bp = 0
    if config.dedup_mode == "pan" and group_solutions:
        t_stage55 = time.monotonic()
        pan_m_bp, pan_sr_bp, pan_drop_g = (
            _deduplicate_representatives_across_chromosome(
                graph=graph,
                config=config,
                sorted_group_pairs=sorted_group_pairs,
                group_guard_by_pair=group_guard_by_pair,
                group_solutions=group_solutions,
                cen_out=cen_out,
            )
        )
        dedup_pan_masked_bp = pan_m_bp
        dedup_short_residual_bp += pan_sr_bp
        dedup_dropped_groups += pan_drop_g
        log_progress(
            f"  Cross-group pan deduplication done ({time.monotonic() - t_stage55:.2f}s): "
            f"pan_masked_bp={dedup_pan_masked_bp:,}, dropped_groups={pan_drop_g:,}"
        )
    elif config.dedup_mode == "ref" and group_solutions:
        ref_sr_bp, ref_drop_g = _prune_short_spacer_chains_ref_mode(
            sorted_group_pairs=sorted_group_pairs,
            group_guard_by_pair=group_guard_by_pair,
            group_solutions=group_solutions,
            min_sv_len=config.min_sv_len,
        )
        dedup_short_residual_bp += ref_sr_bp
        dedup_dropped_groups += ref_drop_g

    # 6. Collect all top-level normal SV events before assigning region_id and event_id
    @dataclass
    class _PendingNormalEvent:
        locus_start: int
        locus_end: int
        event: SVEvent
        slot_block: InsertionSlotBlock | None = None
        guard_pair: tuple[int, int] | None = None
        chain_unres_indices: list[int] = field(default_factory=list)

    def _resolve_binary_event_allele_stats(
        contig_calls: Mapping[str, Sequence[str]],
        evidence_haps: Sequence[str],
    ) -> tuple[dict[str, str], str, int, int]:
        genotypes = _resolve_haplotype_genotypes(
            graph.all_haplotypes, ref_hap_id, "0", contig_calls
        )
        resolved_carriers = sorted(h for h, g in genotypes.items() if g == "1")
        exemplar_hap = (
            resolved_carriers[0] if resolved_carriers else min(evidence_haps)
        )
        n_carrier = sum(1 for g in genotypes.values() if g not in ("0", "."))
        n_called = sum(1 for g in genotypes.values() if g != ".")
        return genotypes, exemplar_hap, n_carrier, n_called

    pending_events: list[_PendingNormalEvent] = []
    contigs_by_hap: dict[str, list[_ContigAnalysis]] = collections.defaultdict(list)
    for ca in contig_analyses:
        contigs_by_hap[ca.raw_fragment.hap_id].append(ca)

    # 6a. Inversion events (INV, INV_DISPLACED, INV_EDGE, INV_CONFLICT)
    for inv_key in sorted(inv_chains_by_key.keys(), key=lambda x: (x[1], x[2], x[0])):
        cls_name, rmin, rmax = inv_key
        entries = inv_chains_by_key[inv_key]
        ref_s = graph.ref_step_ranges[rmin][0]
        ref_e = graph.ref_step_ranges[rmax][1]
        span_len = ref_e - ref_s

        chain_unres_idxs: list[int] = []
        if cls_name in ("INV_EDGE", "INV_CONFLICT"):
            for ca, ch in entries:
                for sub_steps, sub_provs in ch.novel_unresolved_slices:
                    sub_seq = spell_steps(sub_steps, graph.nodes)
                    for sl_prov, sl_seq in merge_contiguous_provenance(
                        sub_provs, sub_seq
                    ):
                        if (
                            sl_prov.src_path,
                            sl_prov.src_start,
                            sl_prov.src_end,
                        ) not in claimed_source_intervals:
                            idx_u = _emit_normal_unresolved(
                                region_id=".",
                                event_id=".",
                                prov=sl_prov,
                                seq=sl_seq,
                                reason=cls_name,
                                export_to_fasta=True,
                            )
                            chain_unres_idxs.append(idx_u)

        if span_len < config.min_sv_len:
            continue

        carrier_contig_ids = {ca.contig_idx for ca, _ in entries}
        first_ch = entries[0][1]
        l_flank = first_ch.left_flank_rank
        r_flank = first_ch.right_flank_rank

        contig_calls: dict[str, list[str]] = collections.defaultdict(list)
        for hap_id, ca_list in contigs_by_hap.items():
            for ca in ca_list:
                if ca.contig_idx in carrier_contig_ids:
                    contig_calls[hap_id].append("1")
                elif _contig_covers_rank_interval(ca, rmin, rmax, n_ref):
                    contig_calls[hap_id].append("0")
                else:
                    contig_calls[hap_id].append(".")

        genotypes, exemplar_hap, n_carrier, n_called = (
            _resolve_binary_event_allele_stats(
                contig_calls,
                [ca.raw_fragment.hap_id for ca, _ in entries],
            )
        )
        has_mh = any(ca.lis_multi_hit for ca, _ in entries)
        mh_tag = ",multi_hit=1" if has_mh else ""
        l_str = str(l_flank) if l_flank is not None else str(rmin)
        r_str = str(r_flank) if r_flank is not None else str(rmax)

        ev = SVEvent(
            chrom=graph.ref_chrom,
            pan_start=0,
            pan_end=0,
            event_id="",
            event_type=cls_name,  # type: ignore[arg-type]
            ref_start=ref_s,
            ref_end=ref_e,
            anchors=f"{l_str}..{r_str}",
            alleles_str=f"1:len={span_len},src={exemplar_hap},n={n_carrier}{mh_tag}",
            n_carrier=n_carrier,
            n_called=n_called,
            region_id=".",
            genotypes=genotypes,
            pieces=(),
        )
        pending_events.append(
            _PendingNormalEvent(
                locus_start=ref_s,
                locus_end=ref_e,
                event=ev,
                chain_unres_indices=chain_unres_idxs,
            )
        )

    # 6b. Large jump events (`LARGE_JUMP`)
    for pair in sorted(
        large_jump_devs_by_pair.keys(), key=lambda ab: (ab[0], ab[1])
    ):
        rank_a, rank_b = pair
        lj_entries = large_jump_devs_by_pair[pair]
        ref_s = graph.ref_step_ranges[rank_a][1]
        ref_e = graph.ref_step_ranges[rank_b][0]
        span_len = ref_e - ref_s

        lj_unres_idxs: list[int] = []
        for ca, dev in lj_entries:
            lj_runs = _extract_contiguous_nonref_runs_for_unresolved(
                steps=dev.branch_steps,
                provenance=dev.branch_provenance,
                nodes=graph.nodes,
                global_ref_nodes=graph.global_ref_nodes,
                min_sv_len=config.min_sv_len,
                claimed_source_intervals=claimed_source_intervals,
            )
            for u_prov, u_seq in lj_runs:
                idx_u = _emit_normal_unresolved(
                    region_id=".",
                    event_id=".",
                    prov=u_prov,
                    seq=u_seq,
                    reason="LARGE_JUMP",
                    export_to_fasta=True,
                )
                lj_unres_idxs.append(idx_u)

        carrier_contig_ids = {ca.contig_idx for ca, _ in lj_entries}
        contig_calls = collections.defaultdict(list)
        for hap_id, ca_list in contigs_by_hap.items():
            for ca in ca_list:
                if ca.contig_idx in carrier_contig_ids:
                    contig_calls[hap_id].append("1")
                elif _contig_covers_anchor_pair(ca, rank_a, rank_b):
                    contig_calls[hap_id].append("0")
                else:
                    contig_calls[hap_id].append(".")

        genotypes, exemplar_hap, n_carrier, n_called = (
            _resolve_binary_event_allele_stats(
                contig_calls,
                [ca.raw_fragment.hap_id for ca, _ in lj_entries],
            )
        )
        has_mh = any(bool(dev.multi_hit_nodes) for _, dev in lj_entries)
        mh_tag = ",multi_hit=1" if has_mh else ""

        ev = SVEvent(
            chrom=graph.ref_chrom,
            pan_start=0,
            pan_end=0,
            event_id="",
            event_type="LARGE_JUMP",
            ref_start=ref_s,
            ref_end=ref_e,
            anchors=f"{rank_a}..{rank_b}",
            alleles_str=f"1:len={span_len},src={exemplar_hap},n={n_carrier}{mh_tag}",
            n_carrier=n_carrier,
            n_called=n_called,
            region_id=".",
            genotypes=genotypes,
            pieces=(),
        )
        pending_events.append(
            _PendingNormalEvent(
                locus_start=ref_s,
                locus_end=ref_e,
                event=ev,
                chain_unres_indices=lj_unres_idxs,
            )
        )

    def _build_cnv_alleles_str(
        cnv_gt: dict[str, str],
        k_ref: int,
        unit_bp: int,
        unit_str: str,
        evidence_k_hap_pairs: Sequence[tuple[int, str]],
        mh_tag: str,
    ) -> tuple[str, int, int]:
        n_car = sum(1 for g in cnv_gt.values() if g not in (".", str(k_ref)))
        n_cal = sum(1 for g in cnv_gt.values() if g != ".")
        resolved_haps_by_k: dict[int, list[str]] = collections.defaultdict(list)
        for h_id, g_val in sorted(cnv_gt.items()):
            if g_val not in (".", str(k_ref)):
                resolved_haps_by_k[int(g_val)].append(h_id)
        fallback_haps_by_k: dict[int, list[str]] = collections.defaultdict(list)
        for k_val, h_id in evidence_k_hap_pairs:
            fallback_haps_by_k[k_val].append(h_id)
        all_k_vals = sorted(
            set(resolved_haps_by_k.keys()) | set(fallback_haps_by_k.keys()),
            key=lambda kv: (-len(resolved_haps_by_k.get(kv, ())), kv),
        )
        allele_parts: list[str] = []
        for a_i, k_val in enumerate(all_k_vals, start=1):
            r_list = resolved_haps_by_k.get(k_val, [])
            src_hap = (
                r_list[0]
                if r_list
                else min(fallback_haps_by_k[k_val])
            )
            allele_parts.append(
                f"{a_i}:len={k_val * unit_bp},src={src_hap},n={len(r_list)},"
                f"unit={unit_str},k_ref={k_ref},k_alt={k_val}{mh_tag}"
            )
        return ";".join(allele_parts), n_car, n_cal

    @dataclass(slots=True)
    class _AggregatedCNVLocus:
        k_ref: int
        unit_bp: int
        has_threshold_obs: bool = False
        has_multi_hit: bool = False
        contig_k_obs: dict[int, set[int]] = field(
            default_factory=lambda: collections.defaultdict(set)
        )
        evidence_k_hap_pairs: list[tuple[int, str]] = field(default_factory=list)

    aggregated_cnv_loci: dict[
        tuple[int, int, tuple[tuple[str, str], ...]], _AggregatedCNVLocus
    ] = {}

    non_preserved_bp_by_contig: dict[int, list[tuple[int, int]]] = (
        collections.defaultdict(list)
    )

    def _record_cnv_observation(
        cnv_key: tuple[int, int, tuple[tuple[str, str], ...]],
        *,
        k_ref: int,
        unit_bp: int,
        contig_idx: int,
        hap_id: str,
        k_alt: int,
        has_mh: bool,
        passes_threshold: bool,
    ) -> None:
        locus = aggregated_cnv_loci.get(cnv_key)
        if locus is None:
            locus = _AggregatedCNVLocus(k_ref=k_ref, unit_bp=unit_bp)
            aggregated_cnv_loci[cnv_key] = locus
        locus.contig_k_obs[contig_idx].add(k_alt)
        if has_mh and k_alt != k_ref:
            locus.has_multi_hit = True
        if passes_threshold:
            locus.has_threshold_obs = True
            locus.evidence_k_hap_pairs.append((k_alt, hap_id))
            if k_alt < k_ref:
                c_r_lo, c_r_hi, _ = cnv_key
                non_preserved_bp_by_contig[contig_idx].append(
                    (
                        graph.ref_step_ranges[c_r_lo][0],
                        graph.ref_step_ranges[c_r_hi - 1][1],
                    )
                )

    @dataclass(slots=True)
    class _AggregatedDELLocus:
        anc_lo: int
        anc_hi: int
        carrier_contigs: set[int] = field(default_factory=set)
        evidence_haps: list[str] = field(default_factory=list)
        has_multi_hit: bool = False

    aggregated_del_loci: dict[tuple[int, int], _AggregatedDELLocus] = {}
    contig_ambig_cnv_loci: dict[
        int, set[tuple[int, int, tuple[tuple[str, str], ...]]]
    ] = collections.defaultdict(set)
    contig_eq_cnv_spans: dict[
        int, set[tuple[int, int, tuple[tuple[str, str], ...], int]]
    ] = collections.defaultdict(set)
    matched_win_ranks_by_contig: dict[int, set[int]] = collections.defaultdict(
        set
    )
    unknown_rank_spans_by_contig: dict[int, list[tuple[int, int]]] = (
        collections.defaultdict(list)
    )
    unknown_del_bp_by_contig: dict[int, list[tuple[int, int]]] = (
        collections.defaultdict(list)
    )

    def _enclosing_ref_step_span(
        d_lo: int, d_hi: int, abs_s: int, abs_e: int
    ) -> tuple[int, int]:
        if graph._ref_cum_offsets is not None:
            cum = graph._ref_cum_offsets
            sub = cum[d_lo : d_hi + 1]
            r_lo = d_lo + max(
                0, int(np.searchsorted(sub, abs_s, side="right")) - 1
            )
            r_lo = min(r_lo, d_hi - 1)
            r_hi = d_lo + int(np.searchsorted(sub, abs_e, side="left"))
            r_hi = max(r_lo + 1, min(d_hi, r_hi))
            return r_lo, r_hi
        r_lo = d_lo
        while r_lo + 1 < d_hi and graph.ref_step_ranges[r_lo + 1][0] <= abs_s:
            r_lo += 1
        r_hi = r_lo + 1
        while r_hi < d_hi and graph.ref_step_ranges[r_hi - 1][1] < abs_e:
            r_hi += 1
        return r_lo, r_hi

    def _record_del_observation(
        d_s: int,
        d_e: int,
        anc_lo: int,
        anc_hi: int,
        contig_idx: int,
        hap_id: str,
        has_mh: bool,
    ) -> None:
        d_loc = aggregated_del_loci.get((d_s, d_e))
        if d_loc is None:
            d_loc = _AggregatedDELLocus(anc_lo=anc_lo, anc_hi=anc_hi)
            aggregated_del_loci[(d_s, d_e)] = d_loc
        else:
            d_loc.anc_lo = min(d_loc.anc_lo, anc_lo)
            d_loc.anc_hi = max(d_loc.anc_hi, anc_hi)
        d_loc.carrier_contigs.add(contig_idx)
        d_loc.evidence_haps.append(hap_id)
        if has_mh:
            d_loc.has_multi_hit = True
        non_preserved_bp_by_contig[contig_idx].append((d_s, d_e))

    # Ingest per-contig threshold-passing normalized inversion spans and all solved
    # atomic competition windows (both DAG-solved and self-contained fallback-solved)
    for ca_sw in contig_analyses:
        c_idx_sw = ca_sw.contig_idx
        hap_sw = ca_sw.raw_fragment.hap_id
        for n_lo_inv, n_hi_inv in ca_sw.normalized_inv_rank_spans:
            inv_s_bp = graph.ref_step_ranges[n_lo_inv][0]
            inv_e_bp = graph.ref_step_ranges[n_hi_inv][1]
            if (inv_e_bp - inv_s_bp) >= config.min_sv_len:
                non_preserved_bp_by_contig[c_idx_sw].append(
                    (inv_s_bp, inv_e_bp)
                )
        for sw in solved_windows_by_contig.get(c_idx_sw, ()):
            contig_eq_cnv_spans[c_idx_sw].update(sw.equal_copy_spans)
            matched_win_ranks_by_contig[c_idx_sw].update(sw.matched_1to1_ranks)
            non_preserved_bp_by_contig[c_idx_sw].extend(
                sw.non_preserved_ref_bp_ivs
            )
            if sw.unknown_ref_rank_spans:
                unknown_rank_spans_by_contig[c_idx_sw].extend(
                    sw.unknown_ref_rank_spans
                )
            if sw.unknown_ref_bp_ivs:
                unknown_del_bp_by_contig[c_idx_sw].extend(
                    sw.unknown_ref_bp_ivs
                )
            if sw.del_consensus_suspended:
                sw_bp_s = graph.ref_step_ranges[sw.anc_l][1]
                sw_bp_e = graph.ref_step_ranges[sw.anc_r][0]
                if sw_bp_e > sw_bp_s:
                    unknown_del_bp_by_contig[c_idx_sw].append(
                        (sw_bp_s, sw_bp_e)
                    )
            for c_obs in sw.unambiguous_cnvs:
                has_mh_cnv = (
                    sw.win_has_mh
                    if (
                        sw.is_single_full_tdev
                        and sw.anc_l + 1 == c_obs.r_lo
                        and sw.anc_r == c_obs.r_hi
                    )
                    else (sw.win_has_mh or ca_sw.lis_multi_hit)
                )
                _record_cnv_observation(
                    (c_obs.r_lo, c_obs.r_hi, c_obs.unit_tokens),
                    k_ref=c_obs.k_ref,
                    unit_bp=c_obs.unit_bp,
                    contig_idx=c_idx_sw,
                    hap_id=hap_sw,
                    k_alt=c_obs.k_alt,
                    has_mh=has_mh_cnv,
                    passes_threshold=c_obs.is_sv_cnv,
                )
            for sub_obs in sw.subthreshold_cnvs:
                _record_cnv_observation(
                    (sub_obs.r_lo, sub_obs.r_hi, sub_obs.unit_tokens),
                    k_ref=sub_obs.k_ref,
                    unit_bp=sub_obs.unit_bp,
                    contig_idx=c_idx_sw,
                    hap_id=hap_sw,
                    k_alt=sub_obs.k_alt,
                    has_mh=(sw.win_has_mh or ca_sw.lis_multi_hit),
                    passes_threshold=False,
                )
            for amb_k in sw.ambiguous_cnv_loci:
                contig_ambig_cnv_loci[c_idx_sw].add(amb_k)
            for d_s, d_e in sw.unambiguous_dels:
                r_lo_d, r_hi_d = _enclosing_ref_step_span(
                    sw.anc_l + 1, max(sw.anc_l + 1, sw.anc_r), d_s, d_e
                )
                _record_del_observation(
                    d_s,
                    d_e,
                    r_lo_d - 1,
                    r_hi_d,
                    c_idx_sw,
                    hap_sw,
                    sw.win_has_mh or ca_sw.lis_multi_hit,
                )

    # 6c. Terminal normal groups G(a, b): DUP_TRA, CNV, DEL, and INS
    # Precompute per-contig sorted disqualifying terminal sub-deviation spans for §5.2 INS genotyping
    # (REVIEW_AUDIT_REPORT.md §4.1: evaluate each sub-deviation individually without cross-interval
    # summation across anchors, exempting sub-deviations matched to rep0 within < min_sv_len).
    disqualifying_spans_by_contig: dict[int, list[tuple[int, int]]] = (
        collections.defaultdict(list)
    )
    for pair_d in sorted_group_pairs:
        ta, tb = pair_d
        sub_guard = group_guard_by_pair[pair_d]
        sub_ref_span_bp = (
            graph.ref_step_ranges[tb][0] - graph.ref_step_ranges[ta][1]
        )
        for ca_d, tdev_d in terminal_devs_by_pair[pair_d]:
            ckey_d = ca_d.contig_idx
            if (
                ckey_d in sub_guard.contig_had_masked_repeat
                or ckey_d in sub_guard.contig_had_subtracted_homolog
            ):
                disqualifying_spans_by_contig[ckey_d].append((ta, tb))
            elif ckey_d in sub_guard.rep0_backbone_matched_contigs:
                continue
            elif ckey_d in sub_guard.contig_had_kept_candidate:
                disqualifying_spans_by_contig[ckey_d].append((ta, tb))
            else:
                br_bp_d = _branch_steps_bp(tdev_d.branch_steps, graph)
                if (
                    sub_ref_span_bp >= config.min_sv_len
                    or br_bp_d >= config.min_sv_len
                ):
                    disqualifying_spans_by_contig[ckey_d].append((ta, tb))

    disqualifying_starts_by_contig: dict[int, list[int]] = {}
    for c_idx, spans_c in disqualifying_spans_by_contig.items():
        spans_c.sort()
        disqualifying_starts_by_contig[c_idx] = [sp[0] for sp in spans_c]

    def _contig_has_disqualifying_subdev(
        contig_idx: int,
        r_a: int,
        r_b: int,
    ) -> bool:
        spans_c = disqualifying_spans_by_contig.get(contig_idx)
        if not spans_c:
            return False
        starts_c = disqualifying_starts_by_contig[contig_idx]
        pos = bisect.bisect_left(starts_c, r_a)
        n_ent = len(spans_c)
        while pos < n_ent:
            ta_i, tb_i = spans_c[pos]
            if ta_i >= r_b:
                break
            if tb_i <= r_b:
                return True
            pos += 1
        return False

    def _contig_has_unknown_rank_overlap(
        c_idx_u: int,
        r_a: int,
        r_b: int,
    ) -> bool:
        spans_u = unknown_rank_spans_by_contig.get(c_idx_u)
        if not spans_u:
            return False
        if r_a + 1 == r_b:
            return any(
                (u_lo < r_b < u_hi) or (u_lo == u_hi == r_b)
                for u_lo, u_hi in spans_u
            )
        return any(
            max(u_lo, r_a + 1) < min(u_hi, r_b)
            or (u_lo == u_hi and r_a + 1 <= u_lo <= r_b)
            for u_lo, u_hi in spans_u
        )

    guard_unres_indices_by_pair: dict[tuple[int, int], list[int]] = (
        collections.defaultdict(list)
    )
    use_lazy_ref_slice = isinstance(ref_steps, LazyStepTuple)
    n_stage6_pairs = len(sorted_group_pairs)
    t_stage6 = time.monotonic()
    last_stage6_log = t_stage6
    for p_idx_6, pair in enumerate(sorted_group_pairs, start=1):
        if n_stage6_pairs >= 1000 and (p_idx_6 & 255) == 0:
            now_6 = time.monotonic()
            if now_6 - last_stage6_log >= 10.0:
                log_progress(
                    f"  Calling events & genotyping: {p_idx_6:,}/{n_stage6_pairs:,} "
                    f"({100.0 * p_idx_6 / n_stage6_pairs:.1f}%, {now_6 - t_stage6:.1f}s)"
                )
                last_stage6_log = now_6
        rank_a, rank_b = pair
        devs_at_pair = terminal_devs_by_pair[pair]
        guard_res = group_guard_by_pair[pair]
        sol = group_solutions.get(pair)
        ref_s_open = graph.ref_step_ranges[rank_a][1]
        ref_e_open = graph.ref_step_ranges[rank_b][0]
        b_slice_steps: Sequence[Step] = (
            ref_steps[rank_a + 1 : rank_b]
            if use_lazy_ref_slice
            else tuple(ref_steps[rank_a + 1 : rank_b])
        )

        for u_rec in guard_res.unresolved_records:
            guard_unres_indices_by_pair[pair].append(len(unresolved_records))
            unresolved_records.append(u_rec)
        for j_entry in guard_res.json_log_entries:
            json_log_entries.append(j_entry)

        # (i) DUP_TRA check
        dup_tra_entries: list[tuple[_ContigAnalysis, DeviationSegment]] = []
        a_start, a_end = graph.ref_step_ranges[rank_a]
        for ca, dev in devs_at_pair:
            is_dt = False
            if (
                isinstance(dev.branch_steps, LazyStepTuple)
                and graph._nid_to_ref_rank is not None
                and graph._ref_cum_offsets is not None
            ):
                br_nids_dt = np.abs(dev.branch_steps._codes)
                r_rank_len_dt = int(graph._nid_to_ref_rank.shape[0])
                r_ancs = (
                    np.where(
                        br_nids_dt < r_rank_len_dt,
                        graph._nid_to_ref_rank[
                            np.minimum(br_nids_dt, max(0, r_rank_len_dt - 1))
                        ],
                        -1,
                    )
                    if r_rank_len_dt > 0
                    else np.full(br_nids_dt.shape, -1, dtype=np.int32)
                )
                out_mask = (r_ancs >= 0) & ((r_ancs < rank_a) | (r_ancs > rank_b))
                if bool(np.any(out_mask)):
                    cand_r = r_ancs[out_mask]
                    r_starts_dt = graph._ref_cum_offsets[cand_r]
                    r_ends_dt = graph._ref_cum_offsets[cand_r + 1]
                    dists = np.where(
                        cand_r > rank_a, r_starts_dt - a_end, a_start - r_ends_dt
                    )
                    if bool(np.any(dists > config.max_jump)):
                        is_dt = True
            else:
                for st in dev.branch_steps:
                    if _is_full_step(st) and st.node_id in graph.unique_ref_step_by_node:
                        r_anc = graph.unique_ref_step_by_node[st.node_id]
                        if r_anc < rank_a or r_anc > rank_b:
                            r_s, r_e = graph.ref_step_ranges[r_anc]
                            dist = (r_s - a_end) if r_anc > rank_a else (a_start - r_e)
                            if dist > config.max_jump:
                                is_dt = True
                                break
            if is_dt:
                dup_tra_entries.append((ca, dev))

        if dup_tra_entries:
            dt_contig_ids = {ca.contig_idx for ca, _ in dup_tra_entries}
            dt_calls: dict[str, list[str]] = collections.defaultdict(list)
            for hap_id, ca_list in contigs_by_hap.items():
                for ca in ca_list:
                    if ca.contig_idx in dt_contig_ids:
                        dt_calls[hap_id].append("1")
                    elif _contig_covers_anchor_pair(ca, rank_a, rank_b):
                        dt_calls[hap_id].append("0")
                    else:
                        dt_calls[hap_id].append(".")
            dt_gt, dt_src_hap, n_car, n_cal = _resolve_binary_event_allele_stats(
                dt_calls,
                [ca.raw_fragment.hap_id for ca, _ in dup_tra_entries],
            )
            has_mh = any(bool(dev.multi_hit_nodes) for _, dev in dup_tra_entries)
            mh_tag = ",multi_hit=1" if has_mh else ""
            dt_ev = SVEvent(
                chrom=graph.ref_chrom,
                pan_start=0,
                pan_end=0,
                event_id="",
                event_type="DUP_TRA",
                ref_start=ref_s_open,
                ref_end=ref_e_open,
                anchors=f"{rank_a}..{rank_b}",
                alleles_str=f"1:len={ref_e_open - ref_s_open},src={dt_src_hap},n={n_car}{mh_tag}",
                n_carrier=n_car,
                n_called=n_cal,
                region_id=".",
                genotypes=dt_gt,
                pieces=(),
            )
            pending_events.append(
                _PendingNormalEvent(
                    locus_start=ref_s_open,
                    locus_end=ref_e_open,
                    event=dt_ev,
                )
            )

        # (ii) INS event & InsertionSlotBlock when G(a, b) has >= 1 non-backbone representative
        if sol is not None and sol.non_backbone_reps:
            ins_ref_pos = graph.ref_step_ranges[rank_b][0]

            cands_by_contig: dict[int, list[ExtractedCandidate]] = (
                collections.defaultdict(list)
            )
            for kc in guard_res.kept_candidates:
                cands_by_contig[kc.contig_idx].append(kc)

            SignatureType = tuple[
                tuple[int, ...],
                tuple[tuple[Any, tuple[int, ...]], ...],
            ]
            contig_sig_by_hap: dict[
                str, list[SignatureType | Literal["0", "."]]
            ] = collections.defaultdict(list)
            sig_reconstructed_len: dict[SignatureType, int] = {}
            sig_exemplar_hap: dict[SignatureType, str] = {}
            sig_has_partial: dict[SignatureType, bool] = {}
            sig_has_rep_res: dict[SignatureType, bool] = {}
            sig_has_mh: dict[SignatureType, bool] = {}
            sig_cand_ids: dict[SignatureType, set[str]] = collections.defaultdict(set)

            for hap_id, ca_list in contigs_by_hap.items():
                for ca in ca_list:
                    ckey = ca.contig_idx
                    c_list = sorted(
                        cands_by_contig.get(ckey, ()),
                        key=lambda x: x.source_order,
                    )
                    if c_list:
                        top_reps: list[int] = []
                        kept_top_cids: list[str] = []
                        nested_all: list[tuple[Any, tuple[int, ...]]] = []
                        total_rec_len = 0
                        had_subtracted_rep = False
                        for kc in c_list:
                            r_idx = sol.cand_to_rep_idx.get(kc.candidate_id, 0)
                            if r_idx > 0:
                                kc_rec_len = sol.cand_to_reconstructed_len.get(
                                    kc.candidate_id,
                                    sol.non_backbone_reps[r_idx - 1].length_bp_no_n,
                                )
                                if config.dedup_mode != "off" and kc_rec_len <= 0:
                                    had_subtracted_rep = True
                                    continue
                                top_reps.append(r_idx)
                                kept_top_cids.append(kc.candidate_id)
                                nested_all.extend(
                                    sol.cand_to_nested_sig.get(kc.candidate_id, ())
                                )
                                total_rec_len += kc_rec_len
                            elif r_idx == -1:
                                had_subtracted_rep = True
                        if top_reps:
                            sig_val: SignatureType = (
                                tuple(top_reps),
                                tuple(nested_all),
                            )
                            contig_sig_by_hap[hap_id].append(sig_val)
                            if config.dedup_mode != "off":
                                prev_rec = sig_reconstructed_len.get(sig_val)
                                if prev_rec is None or total_rec_len < prev_rec:
                                    sig_reconstructed_len[sig_val] = total_rec_len
                            else:
                                sig_reconstructed_len.setdefault(sig_val, total_rec_len)
                            if (
                                sig_val not in sig_exemplar_hap
                                or hap_id < sig_exemplar_hap[sig_val]
                            ):
                                sig_exemplar_hap[sig_val] = hap_id
                            if (
                                ckey in guard_res.contig_had_masked_repeat
                                or ckey in guard_res.contig_had_subtracted_homolog
                                or had_subtracted_rep
                            ):
                                sig_has_partial[sig_val] = True
                            sig_cand_ids[sig_val].update(kept_top_cids)
                            for kc in c_list:
                                f_part, f_rep, f_mh = sol.cand_to_flags.get(
                                    kc.candidate_id,
                                    (
                                        kc.partial_content,
                                        kc.repeat_residual,
                                        kc.multi_hit,
                                    ),
                                )
                                if kc.partial_content or f_part:
                                    sig_has_partial[sig_val] = True
                                if kc.repeat_residual or f_rep:
                                    sig_has_rep_res[sig_val] = True
                                if kc.multi_hit or f_mh:
                                    sig_has_mh[sig_val] = True
                        elif (
                            ckey in guard_res.contig_had_masked_repeat
                            or ckey in guard_res.contig_had_subtracted_homolog
                            or had_subtracted_rep
                            or _contig_has_unknown_rank_overlap(ckey, rank_a, rank_b)
                        ):
                            contig_sig_by_hap[hap_id].append(".")
                        elif _contig_covers_anchor_pair(ca, rank_a, rank_b):
                            contig_sig_by_hap[hap_id].append(
                                "0"
                                if ckey in guard_res.rep0_backbone_matched_contigs
                                else "."
                            )
                        else:
                            contig_sig_by_hap[hap_id].append(".")
                    elif (
                        ckey in guard_res.contig_had_masked_repeat
                        or ckey in guard_res.contig_had_subtracted_homolog
                        or _contig_has_unknown_rank_overlap(ckey, rank_a, rank_b)
                    ):
                        contig_sig_by_hap[hap_id].append(".")
                    elif _contig_covers_anchor_pair(
                        ca, rank_a, rank_b
                    ) and not _contig_has_disqualifying_subdev(
                        ca.contig_idx, rank_a, rank_b
                    ):
                        contig_sig_by_hap[hap_id].append("0")
                    else:
                        contig_sig_by_hap[hap_id].append(".")

            hap_resolved_sig: dict[str, SignatureType | Literal["0", "."]] = {
                ref_hap_id: "0"
            }
            sig_carrier_haps: dict[SignatureType, list[str]] = collections.defaultdict(
                list
            )
            for hap_id in graph.all_haplotypes:
                if hap_id == ref_hap_id:
                    continue
                raw_calls = [
                    c for c in contig_sig_by_hap.get(hap_id, ()) if c != "."
                ]
                if not raw_calls:
                    hap_resolved_sig[hap_id] = "."
                elif len(set(raw_calls)) == 1:
                    chosen = raw_calls[0]
                    hap_resolved_sig[hap_id] = chosen
                    if chosen != "0":
                        sig_carrier_haps[chosen].append(hap_id)  # type: ignore[index]
                else:
                    hap_resolved_sig[hap_id] = "."

            all_observed_sigs = set(sig_reconstructed_len.keys())
            ordered_sigs = sorted(
                all_observed_sigs,
                key=lambda s: (
                    -len(sig_carrier_haps.get(s, ())),
                    s[0],
                    tuple((_nested_key_sort_key(k), v) for k, v in s[1]),
                ),
            )
            sig_to_allele_idx = {
                s: idx_a for idx_a, s in enumerate(ordered_sigs, start=1)
            }

            ins_genotypes: dict[str, str] = {}
            for hap_id in graph.all_haplotypes:
                res_val = hap_resolved_sig.get(hap_id, ".")
                if res_val in ("0", "."):
                    ins_genotypes[hap_id] = str(res_val)
                else:
                    ins_genotypes[hap_id] = str(sig_to_allele_idx[res_val])  # type: ignore[index]

            allele_entries: list[str] = []
            for s in ordered_sigs:
                a_idx = sig_to_allele_idx[s]
                a_len = sig_reconstructed_len[s]
                c_haps = sorted(sig_carrier_haps.get(s, ()))
                ex_h = c_haps[0] if c_haps else sig_exemplar_hap[s]
                n_h = len(c_haps)
                tags = ""
                if sig_has_partial.get(s, False):
                    tags += ",partial_content=1"
                if sig_has_rep_res.get(s, False):
                    tags += ",repeat_residual=1"
                if sig_has_mh.get(s, False):
                    tags += ",multi_hit=1"
                allele_entries.append(
                    f"{a_idx}:len={a_len},src={ex_h},n={n_h}{tags}"
                )

            slot_reps_pieces: list[tuple[Piece, ...]] = []
            flat_group_pieces: list[Piece] = []
            piece_seq_counter = 1

            for rep in sol.non_backbone_reps:
                rep_alleles = [
                    sig_to_allele_idx[s]
                    for s in ordered_sigs
                    if rep.rep_idx in s[0]
                ]
                if not rep_alleles:
                    rep_alleles = [1]

                updated_rep_pieces: list[Piece] = []
                for p_i, p in enumerate(rep.pieces):
                    p_cands = (
                        rep.piece_cand_ids[p_i]
                        if p_i < len(rep.piece_cand_ids)
                        else frozenset()
                    )
                    matching_alleles = sorted(
                        {
                            sig_to_allele_idx[s]
                            for s in ordered_sigs
                            if rep.rep_idx in s[0]
                            and (not p_cands or bool(p_cands & sig_cand_ids.get(s, set())))
                        }
                    )
                    if not matching_alleles:
                        matching_alleles = sorted(set(rep_alleles))
                    alleles_tup = tuple(matching_alleles)
                    up_p = replace(
                        p,
                        allele_idx=alleles_tup[0],
                        piece_idx=piece_seq_counter,
                        alleles=alleles_tup,
                    )
                    piece_seq_counter += 1
                    updated_rep_pieces.append(up_p)
                    flat_group_pieces.append(up_p)

                slot_reps_pieces.append(tuple(updated_rep_pieces))

            n_car = sum(
                1 for g in ins_genotypes.values() if g not in ("0", ".")
            )
            n_cal = sum(1 for g in ins_genotypes.values() if g != ".")

            ins_ev = SVEvent(
                chrom=graph.ref_chrom,
                pan_start=0,
                pan_end=0,
                event_id="",
                event_type="INS",
                ref_start=ins_ref_pos,
                ref_end=ins_ref_pos,
                anchors=f"{rank_a}..{rank_b}",
                alleles_str=";".join(allele_entries),
                n_carrier=n_car,
                n_called=n_cal,
                region_id=".",
                genotypes=ins_genotypes,
                pieces=tuple(flat_group_pieces),
            )
            slot_blk = InsertionSlotBlock(
                right_anchor_ref_step=rank_b,
                is_centromere_island=False,
                group_span=rank_b - rank_a,
                left_anchor_ref_step=rank_a,
                event_id="",
                representatives=tuple(slot_reps_pieces),
                trailing_spacer=False,
            )
            pending_events.append(
                _PendingNormalEvent(
                    locus_start=ref_s_open,
                    locus_end=ref_e_open,
                    event=ins_ev,
                    slot_block=slot_blk,
                    guard_pair=pair,
                )
            )

    # 6d. Unified chromosome-wide canonical tandem CNV and DEL resolution
    sorted_cov_cache: dict[int, list[int]] = {}

    def _nearest_flanking_covered_ranks(
        ca_item: _ContigAnalysis,
        want_l: int,
        want_r: int,
    ) -> tuple[int, int] | None:
        cov = ca_item.covered_ranks
        if want_l in cov and want_r in cov:
            return want_l, want_r
        if isinstance(cov, CompactRankSet):
            if not cov or cov._min_val > want_l or cov._max_val < want_r:
                return None
            mask = cov._mask
            n_m = int(mask.shape[0])
            cur_l = min(want_l, n_m - 1)
            while cur_l >= 0 and not bool(mask[cur_l]):
                cur_l -= 1
            if cur_l < 0:
                return None
            cur_r = max(0, want_r)
            while cur_r < n_m and not bool(mask[cur_r]):
                cur_r += 1
            if cur_r >= n_m:
                return None
            return cur_l, cur_r
        s_cov = sorted_cov_cache.get(ca_item.contig_idx)
        if s_cov is None:
            s_cov = sorted(cov)
            sorted_cov_cache[ca_item.contig_idx] = s_cov
        if not s_cov or s_cov[0] > want_l or s_cov[-1] < want_r:
            return None
        idx_l = bisect.bisect_right(s_cov, want_l) - 1
        idx_r = bisect.bisect_left(s_cov, want_r)
        if idx_l < 0 or idx_r >= len(s_cov):
            return None
        return s_cov[idx_l], s_cov[idx_r]

    for (cnv_r_lo, cnv_r_hi, target_u), locus in sorted(aggregated_cnv_loci.items()):
        if not locus.has_threshold_obs:
            continue
        k_ref = locus.k_ref
        unit_bp = locus.unit_bp
        outer_a = cnv_r_lo - 1
        outer_b = cnv_r_hi
        c_ref_s = graph.ref_step_ranges[cnv_r_lo][0]
        c_ref_e = graph.ref_step_ranges[cnv_r_hi - 1][1]
        unit_nids_here = {nid for nid, _ in target_u}
        cnv_key_here = (cnv_r_lo, cnv_r_hi, target_u)
        cnv_calls: dict[str, list[str]] = collections.defaultdict(list)
        for hap_id, ca_list in contigs_by_hap.items():
            for ca in ca_list:
                if cnv_key_here in contig_ambig_cnv_loci.get(
                    ca.contig_idx, ()
                ):
                    cnv_calls[hap_id].append(".")
                    continue
                obs_ks = locus.contig_k_obs.get(ca.contig_idx)
                if obs_ks:
                    if len(obs_ks) == 1:
                        cnv_calls[hap_id].append(str(next(iter(obs_ks))))
                    else:
                        cnv_calls[hap_id].append(".")
                    continue
                if any(
                    max(u_lo, cnv_r_lo) < min(u_hi, cnv_r_hi)
                    or (u_lo == u_hi and cnv_r_lo < u_lo < cnv_r_hi)
                    for u_lo, u_hi in unknown_rank_spans_by_contig.get(
                        ca.contig_idx, ()
                    )
                ):
                    cnv_calls[hap_id].append(".")
                    continue
                if (
                    cnv_r_lo,
                    cnv_r_hi,
                    target_u,
                    k_ref,
                ) in contig_eq_cnv_spans.get(ca.contig_idx, ()):
                    cnv_calls[hap_id].append(str(k_ref))
                    continue

                flanks = _nearest_flanking_covered_ranks(ca, outer_a, outer_b)
                if (
                    flanks is None
                    or not _contig_covers_anchor_pair(ca, flanks[0], flanks[1])
                    or any(
                        max(cnv_r_lo, n_lo) <= min(cnv_r_hi - 1, n_hi)
                        and not (n_lo <= flanks[0] and flanks[1] <= n_hi)
                        for n_lo, n_hi in ca.normalized_inv_rank_spans
                    )
                ):
                    cnv_calls[hap_id].append(".")
                    continue

                ov_conflict = any(
                    cnv_r_lo < r_m < cnv_r_hi
                    for r_m in contig_micro_ins_ranks.get(
                        ca.contig_idx, ()
                    )
                )
                if not ov_conflict:
                    for sw_c in solved_windows_by_contig.get(
                        ca.contig_idx, ()
                    ):
                        sw_r_lo = sw_c.anc_l + 1
                        sw_r_hi = sw_c.anc_r
                        if max(sw_r_lo, cnv_r_lo) < min(
                            sw_r_hi, cnv_r_hi
                        ) or (
                            sw_r_lo == sw_r_hi
                            and cnv_r_lo < sw_r_lo < cnv_r_hi
                        ):
                            if any(
                                cnv_r_lo < r_ins < cnv_r_hi
                                for r_ins in sw_c.internal_ins_ranks
                            ) or not unit_nids_here.isdisjoint(
                                sw_c.unmatched_ins_node_ids
                            ):
                                ov_conflict = True
                                break
                win_matched_set = matched_win_ranks_by_contig.get(
                    ca.contig_idx, set()
                )
                if not ov_conflict and all(
                    (r in ca.covered_ranks or r in win_matched_set)
                    for r in range(cnv_r_lo, cnv_r_hi)
                ):
                    cnv_calls[hap_id].append(str(k_ref))
                else:
                    cnv_calls[hap_id].append(".")
        cnv_gt = _resolve_haplotype_genotypes(
            graph.all_haplotypes, ref_hap_id, str(k_ref), cnv_calls
        )
        mh_tag = ",multi_hit=1" if locus.has_multi_hit else ""
        unit_str = ",".join(f"{nid}{o}" for nid, o in target_u)
        alleles_str_cnv, n_car, n_cal = _build_cnv_alleles_str(
            cnv_gt=cnv_gt,
            k_ref=k_ref,
            unit_bp=unit_bp,
            unit_str=unit_str,
            evidence_k_hap_pairs=locus.evidence_k_hap_pairs,
            mh_tag=mh_tag,
        )
        cnv_ev = SVEvent(
            chrom=graph.ref_chrom,
            pan_start=0,
            pan_end=0,
            event_id="",
            event_type="CNV",
            ref_start=c_ref_s,
            ref_end=c_ref_e,
            anchors=f"{outer_a}..{outer_b}",
            alleles_str=alleles_str_cnv,
            n_carrier=n_car,
            n_called=n_cal,
            region_id=".",
            genotypes=cnv_gt,
            pieces=(),
        )
        pending_events.append(
            _PendingNormalEvent(
                locus_start=c_ref_s,
                locus_end=c_ref_e,
                event=cnv_ev,
            )
        )

    # (6d-2) Unified chromosome-wide DEL event emission & genotyping
    # (runs after all CNV contractions from both DAG and fallback backends have been
    # recorded into `non_preserved_bp_by_contig`). This union includes losses
    # from all optimal projections; incomplete fallback marks the whole window.
    for (d_ref_s, d_ref_e), d_loc in sorted(aggregated_del_loci.items()):
        d_len = d_ref_e - d_ref_s
        want_da = max(0, d_loc.anc_lo)
        want_db = min(n_ref - 1, d_loc.anc_hi)
        del_calls: dict[str, list[str]] = collections.defaultdict(list)
        for hap_id, ca_list in contigs_by_hap.items():
            for ca in ca_list:
                if ca.contig_idx in d_loc.carrier_contigs:
                    del_calls[hap_id].append("1")
                elif any(
                    max(d_ref_s, ns0) < min(d_ref_e, ne0)
                    for ns0, ne0 in non_preserved_bp_by_contig.get(
                        ca.contig_idx, ()
                    )
                ) or any(
                    max(d_ref_s, us0) < min(d_ref_e, ue0)
                    for us0, ue0 in unknown_del_bp_by_contig.get(
                        ca.contig_idx, ()
                    )
                ):
                    del_calls[hap_id].append(".")
                else:
                    fl_d = _nearest_flanking_covered_ranks(ca, want_da, want_db)
                    if fl_d is not None and _contig_covers_anchor_pair(
                        ca, fl_d[0], fl_d[1]
                    ):
                        del_calls[hap_id].append("0")
                    else:
                        del_calls[hap_id].append(".")
        del_gt, del_src_hap, n_car_d, n_cal_d = (
            _resolve_binary_event_allele_stats(
                del_calls,
                d_loc.evidence_haps,
            )
        )
        mh_tag_d = ",multi_hit=1" if d_loc.has_multi_hit else ""
        del_ev = SVEvent(
            chrom=graph.ref_chrom,
            pan_start=0,
            pan_end=0,
            event_id="",
            event_type="DEL",
            ref_start=d_ref_s,
            ref_end=d_ref_e,
            anchors=f"{d_loc.anc_lo}..{d_loc.anc_hi}",
            alleles_str=f"1:len={d_len},src={del_src_hap},n={n_car_d}{mh_tag_d}",
            n_carrier=n_car_d,
            n_called=n_cal_d,
            region_id=".",
            genotypes=del_gt,
            pieces=(),
        )
        pending_events.append(
            _PendingNormalEvent(
                locus_start=d_ref_s,
                locus_end=d_ref_e,
                event=del_ev,
            )
        )

    # 7. Group co-located/overlapping normal events into shared `region_id`s and assign `event_id`s
    pending_events.sort(
        key=lambda pe: (
            pe.locus_start,
            pe.locus_end,
            pe.event.ref_start,
            pe.event.ref_end,
            pe.event.event_type,
            pe.event.anchors,
        )
    )

    reg_counter = 1
    cur_reg_end = -1
    cur_reg_id = ""
    type_counters: dict[str, int] = collections.defaultdict(int)

    normal_sv_events: list[SVEvent] = []
    slot_blocks_by_step: dict[int, list[InsertionSlotBlock]] = collections.defaultdict(
        list
    )
    for c_blk in cen_out.island_slot_blocks:
        slot_blocks_by_step[c_blk.right_anchor_ref_step].append(c_blk)

    for pe in pending_events:
        if not cur_reg_id or pe.locus_start > cur_reg_end:
            cur_reg_id = f"{graph.ref_chrom}_REG_{reg_counter}"
            reg_counter += 1
            cur_reg_end = pe.locus_end
        else:
            cur_reg_end = max(cur_reg_end, pe.locus_end)

        ev_type = pe.event.event_type
        type_counters[ev_type] += 1
        ev_id = f"{graph.ref_chrom}_{ev_type}_{type_counters[ev_type]}"

        final_ev = replace(
            pe.event,
            event_id=ev_id,
            region_id=cur_reg_id,
        )
        normal_sv_events.append(final_ev)

        if pe.slot_block is not None:
            upd_blk = replace(
                pe.slot_block,
                event_id=ev_id,
            )
            slot_blocks_by_step[upd_blk.right_anchor_ref_step].append(upd_blk)

        for idx_u in pe.chain_unres_indices:
            unresolved_records[idx_u] = replace(
                unresolved_records[idx_u],
                region_id=cur_reg_id,
                event_id=ev_id,
            )

        if pe.guard_pair is not None:
            for idx_u in guard_unres_indices_by_pair.get(pe.guard_pair, ()):
                unresolved_records[idx_u] = replace(
                    unresolved_records[idx_u],
                    region_id=cur_reg_id,
                    event_id=ev_id,
                )
            g_res = group_guard_by_pair[pe.guard_pair]
            for j_entry in g_res.json_log_entries:
                j_entry["region_id"] = cur_reg_id
                if j_entry.get("final_reason") == "ACCEPTED_CANDIDATE":
                    j_entry["representative_event_id"] = ev_id

    all_sv_events_unsorted: list[SVEvent] = (
        list(cen_out.island_sv_events) + normal_sv_events
    )

    pan_seq, step_offsets, backfilled_events, inserts_rows = assemble_pan_and_offsets(
        graph=graph,
        slot_blocks_by_step=slot_blocks_by_step,
        sv_events=all_sv_events_unsorted,
        spacer_n=config.spacer_n,
    )

    sorted_sv_events = tuple(
        sorted(
            backfilled_events,
            key=lambda ev: (
                ev.ref_start,
                ev.ref_end,
                0 if ev.event_type == "CEN_ISLAND" else 1,
                ev.pan_start,
                ev.pan_end,
                ev.event_id,
            ),
        )
    )

    summary_metrics: dict[str, Any] = {
        **cen_out.summary_metrics,
        "chrom": graph.ref_chrom,
        "ref_path": graph.ref_fragment.src_path,
        "ref_hap": graph.ref_fragment.hap_id,
        "gfa_path": str(graph.gfa_path),
        "gfa_sha256": graph.gfa_sha256,
        "ref_len": len(graph.ref_seq),
        "pan_len": len(pan_seq),
        "haplotype_count": len(graph.all_haplotypes),
        "sv_total_count": len(sorted_sv_events),
        "ins_count": sum(1 for e in sorted_sv_events if e.event_type == "INS"),
        "del_count": sum(1 for e in sorted_sv_events if e.event_type == "DEL"),
        "cnv_count": sum(1 for e in sorted_sv_events if e.event_type == "CNV"),
        "inv_count": sum(
            1
            for e in sorted_sv_events
            if e.event_type in ("INV", "INV_DISPLACED", "INV_EDGE", "INV_CONFLICT")
        ),
        "dup_tra_count": sum(1 for e in sorted_sv_events if e.event_type == "DUP_TRA"),
        "large_jump_count": sum(
            1 for e in sorted_sv_events if e.event_type == "LARGE_JUMP"
        ),
        "cen_island_count": sum(
            1 for e in sorted_sv_events if e.event_type == "CEN_ISLAND"
        ),
        "insert_piece_count": len(inserts_rows),
        "unresolved_count": len(unresolved_records),
        "repeat_window_size": REPEAT_WINDOW_SIZE,
        "repeat_window_step": REPEAT_WINDOW_STEP,
        "repeat_kmer_size": REPEAT_KMER_SIZE,
        "repeat_singleton_threshold": REPEAT_SINGLETON_THRESHOLD,
        "repeat_valid_pos_ratio": REPEAT_VALID_POS_RATIO,
        "repeat_min_seq_len": REPEAT_MIN_SEQ_LEN,
        "ref_sub_block_size": REF_SUB_BLOCK_SIZE,
        "ref_sub_min_aligned_ratio": REF_SUB_MIN_ALIGNED_RATIO,
        "ref_sub_min_identity": REF_SUB_MIN_IDENTITY,
        "dedup_mode": config.dedup_mode,
        "dedup_id": config.dedup_id,
        "dedup_ref_masked_bp": dedup_ref_masked_bp,
        "dedup_pan_masked_bp": dedup_pan_masked_bp,
        "dedup_short_residual_bp": dedup_short_residual_bp,
        "dedup_dropped_groups": dedup_dropped_groups,
    }

    log_progress(
        f"  Linearization complete ({time.monotonic() - t_pipe:.2f}s): "
        f"pan_len={len(pan_seq):,} bp (+{len(pan_seq) - len(graph.ref_seq):,} bp), "
        f"events={len(sorted_sv_events):,}, pieces={len(inserts_rows):,}, "
        f"unresolved={len(unresolved_records):,}"
    )

    return ChromosomeBuildResult(
        chrom=graph.ref_chrom,
        pan_seq=pan_seq,
        step_offsets=step_offsets,
        sv_events=sorted_sv_events,
        all_haplotypes=graph.all_haplotypes,
        inserts_rows=inserts_rows,
        unresolved_records=tuple(unresolved_records),
        centromere_rows=tuple(centromere_rows),
        lifted_gff_lines=(),
        summary_metrics=summary_metrics,
        log_lines=tuple(log_lines),
        json_log_entries=tuple(json_log_entries),
        gfa_path=str(graph.gfa_path),
        gfa_sha256=graph.gfa_sha256,
        ref_fa_path=str(config.ref_fa),
    )


solve_chromosome = run_chromosome_pipeline
