"""Independent Two-Path Local SV Alignment Shadow Solver & <=8-Step Exhaustive Oracle (Step 1).

Formal Event-Selection & Ambiguity Specification
================================================
Given a competition window `W` between orthologous forward-chain outer anchors
`(anc_l, anc_r)` with reference step slice `B[0..m)` (global ranks `[r0, r0+m)`)
and normalized branch step slice `Q[0..n)`:

1. **Single-Consumption Monotonic Partition**:
   Every valid explanation is a monotonic path from `(0, 0)` to `(m, n)` built
   from non-overlapping transitions consuming each step of `B` and `Q` at most once:
   - `STEP_MATCH(i, j)`: exact directed graph-token `(node_id, orient)` 1-to-1 match.
   - `TANDEM_CNV(i1..i2, j1..j2, U, k_ref, k_alt)`: in-phase contiguous tandem
     array transition where `B[i1:i2] = R^k_ref` and `Q[j1:j2] = R^k_alt` share
     exact primitive directed unit `R` (`U = canonical_rotation(R)`), with
     `max(k_ref, k_alt) >= 2` and `k_ref != k_alt`.
   - `INV_STEP_MATCH(i, j)`: opposite-orientation same-node 1-to-1 match.
   - `HOMOLOG_BLOCK(i1..i2, j1..j2)`: boundary-tight cross-node sequence-homologous
     block validated by `covered_ref_intervals_from_branch`.
   - `DEL(i)` and `INS(j)` in canonical gap order (`DEL*` before `INS*`, forbidding
     `INS -> DEL` commuting duplicates).

2. **Lexicographic Integer-Tuple Objective (Graph-Path Tandem Priority)**:
   Paths maximize the 6-tuple:
     `(g_both, m_1to1, inv_both, hom_both, cnv_span, neg_blocks)`
   where:
   - `g_both`: total reference + branch bases explained by exact directed graph
     tokens (`STEP_MATCH`: `2*L`; `TANDEM_CNV`: `(k_ref + k_alt) * unit_bp`).
     This strictly prioritizes graph-path-supported tandem expansions/contractions
     over cross-node sequence homology (`hom_both`), even when an adjacent deleted
     node `D` has `seq(D) == seq(U)`.
   - `m_1to1`: 1-to-1 retained graph-token bases (`STEP_MATCH`: `L`; `TANDEM_CNV`:
     `min(k_ref, k_alt) * unit_bp`), preventing spurious contraction+re-insertion.
   - `inv_both`: opposite-orientation same-node bases (`2*L`).
   - `hom_both`: cross-node homologous bases (`2 * cov_bp`), eliminating false DELs
     on non-tandem equal-sequence replacements (`L D U R -> L X U R`).
   - `cnv_span`: total bases inside `TANDEM_CNV` transitions, coalescing full
     maximal arrays rather than peeling off terminal `STEP_MATCH` steps.
   - `neg_blocks`: parsimony penalty (`-1` per opened DEL run, INS run, CNV, or
     homologous/residual block).

3. **Event-Level (Not Path-Level) Ambiguity**:
   Let `P*` be the set of all paths achieving the optimal score `Score*`.
   - A CNV observation `(r_lo, r_hi, U) -> k` is **unambiguous** iff **every**
     `P in P*` assigns the exact same copy number `k` to `(r_lo, r_hi, U)` (even
     when `|P*| > 1` due to equivalent breakpoint ties elsewhere in the window).
   - If `P1, P2 in P*` disagree on presence or copy number at `(r_lo, r_hi, U)`,
     that locus is recorded in `ambiguous_cnv_loci` (genotype `.`).
   - A DEL interval `[ref_s, ref_e)` (`>= min_sv_len`) is **unambiguous** iff
     it appears in **every** `P in P*`; intervals appearing in a proper subset
     of `P*` set `has_del_ambiguity = True` and are recorded in
     `ambiguous_del_alternatives`.
"""

from __future__ import annotations

import bisect
import collections
from dataclasses import dataclass, field, replace
import math
import time
from typing import TYPE_CHECKING, Any, Literal, Mapping, Sequence

import numpy as np

from panflat.centromere import (
    delimit_centromere_regions,
    partition_fragments_by_centromere,
    process_centromere_regions,
)
from panflat.gfa_io import revcomp, spell_steps
from panflat.models import (
    BuildConfig,
    ChromosomeBuildResult,
    CompactNodeStore,
    CompactRankSet,
    DeviationSegment,
    GFAGraph,
    LazyProjectedAnchorSequence,
    LazyStepTuple,
    PathFragment,
    Step,
)
from panflat.normalizer import (
    canonical_rotation,
    compute_raw_visit_counts,
    compute_weighted_lis,
    extract_deviations,
    normalize_inversions_top_level,
    project_steps_onto_backbone,
)
from panflat.repeat_guard import (
    complement_intervals,
    covered_ref_intervals_from_branch,
    merge_intervals,
    subtract_intervals,
)
from panflat.tandem_runs import primitive_runs

if TYPE_CHECKING:
    from panflat.linearizer import SubproblemStateKey, _ContigAnalysis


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


def _unit_bp_len(
    unit_tokens: Sequence[tuple[str, str]], nodes: Mapping[str, str]
) -> int:
    if isinstance(nodes, CompactNodeStore):
        return sum(nodes.node_len(nid) for nid, _ in unit_tokens)
    return sum(len(nodes[nid]) for nid, _ in unit_tokens)


ScoreTuple = tuple[int, int, int, int, int, int]
CNVLocusKey = tuple[int, int, tuple[tuple[str, str], ...]]

_ZERO_SCORE: ScoreTuple = (0, 0, 0, 0, 0, 0)
_NEG_INF_SCORE: ScoreTuple = (-10**18, -10**18, -10**18, -10**18, -10**18, -10**18)


def _add_score(a: ScoreTuple, b: ScoreTuple) -> ScoreTuple:
    return (
        a[0] + b[0],
        a[1] + b[1],
        a[2] + b[2],
        a[3] + b[3],
        a[4] + b[4],
        a[5] + b[5],
    )


@dataclass(frozen=True, slots=True)
class ShadowSolverConfig:
    min_sv_len: int = 50
    cluster_id: float = 0.95
    cluster_win_id: float = 0.70
    exhaustive_max_steps: int = 8
    dag_max_steps_per_side: int = 128
    dag_max_state_cells: int = 4225
    dag_max_edges: int = 25_000
    max_homolog_align_calls: int = 1024
    max_homolog_pair_checks: int = 300_000
    max_homolog_index_bytes: int = 2_097_152
    max_enumerated_optimal_paths: int = 64
    verify_small_windows_with_oracle: bool = True


def _guaranteed_exact_seed_len(min_match_floor: int, cluster_id: float) -> int:
    """
    Exact necessary seed length `min_{M >= m0} ceil(M / (E_max(M) + 1))` guaranteed to
    appear as an exact contiguous match inside any interval accepted by
    `covered_ref_intervals_from_branch` at `min_match_floor = m0` and `cluster_id = c`.

    Note that `ceil(M / (floor(((1-c)/c)*M) + 1))` is NOT monotone at `M = m0`:
    e.g. at `m0 = 19, c = 0.96`, `M = 19` allows `0` edits (`19`-mer), whereas
    `M = 24` (`24/25 = 0.96`) allows `1` edit (`ceil(24 / 2) = 12`-mer). Taking
    `min(r(m0), r(M_{e0+1}))` achieves the exact global minimum over all `M >= m0`.
    """
    if min_match_floor <= 0 or cluster_id <= 0.5:
        return 0
    if cluster_id >= 1.0 - 1e-9:
        return min_match_floor
    alpha = (1.0 - cluster_id + 1e-9) / (cluster_id - 1e-9)
    e0 = int(alpha * min_match_floor)
    r0 = (min_match_floor + e0) // (e0 + 1)
    m1 = max(min_match_floor, int(math.ceil((e0 + 1) / alpha - 1e-12)))
    r1 = (m1 + e0 + 1) // (e0 + 2)
    return min(r0, r1)


_BLOOM_BYTES = 32_768  # 262,144 bits (2^18)
_CHUNK_KMERS = 1_024
_MIX1 = np.uint64(0x9E3779B97F4A7C15)
_MIX2 = np.uint64(0xBF58476D1CE4E5B9)
_MIX3 = np.uint64(0x94D049BB133111EB)
_MIX_BKT = np.uint64(0xD6E8FEB86659FD93)


def _rolling_kmer_hashes_u64(seq_up: str, k: int) -> np.ndarray:
    """Compute vectorized 64-bit polynomial hashes for `len(seq_up) - k + 1` k-mers with in-place accumulators."""
    n_s = len(seq_up)
    if k <= 0 or n_s < k:
        return np.empty(0, dtype=np.uint64)
    raw_u8 = np.frombuffer(seq_up.encode("ascii"), dtype=np.uint8)
    n_km = n_s - k + 1
    acc = np.empty(n_km, dtype=np.uint64)
    acc[:] = raw_u8[:n_km]
    tmp = np.empty(n_km, dtype=np.uint64)
    mul = np.uint64(1315423911)
    with np.errstate(over="ignore"):
        for off in range(1, k):
            np.multiply(acc, mul, out=acc)
            tmp[:] = raw_u8[off : n_km + off]
            np.add(acc, tmp, out=acc)
    return acc


def _populate_chunked_3hash_bloom(seq_up: str, k: int) -> np.ndarray:
    """Stream k-mers into a fixed 32 KiB (262,144-bit) 3-hash Bloom filter."""
    bloom = np.zeros(_BLOOM_BYTES, dtype=np.uint8)
    n_km = len(seq_up) - k + 1
    if k <= 0 or n_km <= 0:
        return bloom
    sh_46 = np.uint64(46)
    sh_3 = np.uint64(3)
    m_7 = np.uint64(7)
    one_u8 = np.uint8(1)
    with np.errstate(over="ignore"):
        for c_st in range(0, n_km, _CHUNK_KMERS):
            c_en = min(n_km, c_st + _CHUNK_KMERS)
            h = _rolling_kmer_hashes_u64(seq_up[c_st : c_en + k - 1], k)
            for mx in (_MIX1, _MIX2, _MIX3):
                b_idx = (h * mx) >> sh_46
                np.bitwise_or.at(
                    bloom,
                    (b_idx >> sh_3).astype(np.intp),
                    one_u8 << (b_idx & m_7).astype(np.uint8),
                )
    return bloom


def _sequences_share_kmer_chunked(seq_a: str, seq_b: str, k: int) -> bool:
    """Constant-memory (~64 KiB) zero-FN check whether `seq_a` and `seq_b` share any k-mer."""
    n_a = len(seq_a) - k + 1
    n_b = len(seq_b) - k + 1
    if k <= 0 or n_a <= 0 or n_b <= 0:
        return False
    if len(seq_a) > len(seq_b):
        seq_a, seq_b = seq_b, seq_a
        n_a, n_b = n_b, n_a
    bloom_a = _populate_chunked_3hash_bloom(seq_a, k)
    sh_46 = np.uint64(46)
    sh_3 = np.uint64(3)
    m_7 = np.uint64(7)
    one_u8 = np.uint8(1)
    with np.errstate(over="ignore"):
        for c_st in range(0, n_b, _CHUNK_KMERS):
            c_en = min(n_b, c_st + _CHUNK_KMERS)
            h = _rolling_kmer_hashes_u64(seq_b[c_st : c_en + k - 1], k)
            b1 = (h * _MIX1) >> sh_46
            ok = (
                bloom_a[(b1 >> sh_3).astype(np.intp)]
                & (one_u8 << (b1 & m_7).astype(np.uint8))
            ) != 0
            if not bool(np.any(ok)):
                continue
            b2 = (h * _MIX2) >> sh_46
            ok &= (
                bloom_a[(b2 >> sh_3).astype(np.intp)]
                & (one_u8 << (b2 & m_7).astype(np.uint8))
            ) != 0
            if not bool(np.any(ok)):
                continue
            b3 = (h * _MIX3) >> sh_46
            ok &= (
                bloom_a[(b3 >> sh_3).astype(np.intp)]
                & (one_u8 << (b3 & m_7).astype(np.uint8))
            ) != 0
            if bool(np.any(ok)):
                return True
    return False


def _estimate_homolog_index_peak_bytes(
    len_b: int, len_q: int, m_steps: int, n_steps: int
) -> int:
    """
    Calibrated conservative upper bound on peak Python allocations during fixed-width
    chunked Bloom k-mer index construction (two 32 KiB Bloom tables + 1,024-element
    chunk buffers + 256-bit slice matrices + concatenated sequence buffers).
    """
    fixed_bloom_and_chunk = 2 * _BLOOM_BYTES + 196_608
    slice_mats = 64 * ((m_steps + 1) ** 2 + (n_steps + 1) ** 2)
    seq_buffers = 2 * (len_b + len_q)
    return fixed_bloom_and_chunk + slice_mats + seq_buffers


@dataclass(frozen=True, slots=True)
class WindowProblem:
    ref_steps: tuple[Step, ...]
    branch_steps: tuple[Step, ...]
    nodes: Mapping[str, str]
    ref_rank_offset: int = 0
    ref_bp_offset: int = 0


@dataclass(frozen=True, slots=True)
class WindowCNVObservation:
    r_lo: int
    r_hi: int
    unit_tokens: tuple[tuple[str, str], ...]
    unit_bp: int
    k_ref: int
    k_alt: int
    is_sv_cnv: bool


@dataclass(frozen=True, slots=True)
class _TransitionEdge:
    kind: Literal[
        "STEP_MATCH",
        "INV_STEP_MATCH",
        "TANDEM_CNV",
        "HOMOLOG_BLOCK",
        "DEL",
        "INS",
    ]
    i1: int
    i2: int
    j1: int
    j2: int
    base_score: ScoreTuple
    unit_tokens: tuple[tuple[str, str], ...] = ()
    unit_bp: int = 0
    k_ref: int = 0
    k_alt: int = 0
    rot_shift: int = 0
    is_sv_cnv: bool = False
    hom_residual_dels_abs: tuple[tuple[int, int], ...] = ()
    hom_cov_bp: int = 0


@dataclass(frozen=True, slots=True)
class WindowSolveResult:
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


def _step_seq(st: Step, nodes: Mapping[str, str]) -> str:
    raw = nodes[st.node_id]
    if st.orient == "-":
        raw = revcomp(raw)
    if st.is_partial:
        s0 = 0 if st.slice_start is None else st.slice_start
        s1 = len(raw) if st.slice_end is None else st.slice_end
        return raw[s0:s1]
    return raw


def _cum_bp_for_steps(
    steps: Sequence[Step], nodes: Mapping[str, str]
) -> tuple[list[int], list[int]]:
    lens = [_step_bp_len(st, nodes) for st in steps]
    cum = [0] * (len(steps) + 1)
    for idx, ln in enumerate(lens):
        cum[idx + 1] = cum[idx] + ln
    return lens, cum


def _verify_path_core(
    prob: WindowProblem,
    path: Sequence[_TransitionEdge],
    *,
    allow_compressed_steps: bool,
) -> tuple[bool, bool]:
    """
    Independently verify:
      1. Single-consumption exact partition of `B[0..m)` and `Q[0..n)`.
      2. Step/sequence replay from `B[0..m)` via `path` reproduces `Q[0..n)` base-for-base.
    """
    m = len(prob.ref_steps)
    n = len(prob.branch_steps)
    used_b = [0] * m
    used_q = [0] * n
    cur_i = 0
    cur_j = 0
    replayed_seqs: list[str] = []

    for e in path:
        if e.i1 != cur_i or e.j1 != cur_j:
            return False, False
        if not (0 <= e.i1 <= e.i2 <= m and 0 <= e.j1 <= e.j2 <= n):
            return False, False
        if e.i1 == e.i2 and e.j1 == e.j2:
            return False, False
        for ii in range(e.i1, e.i2):
            used_b[ii] += 1
        for jj in range(e.j1, e.j2):
            used_q[jj] += 1

        if e.kind == "STEP_MATCH":
            span = e.i2 - e.i1
            if span <= 0 or (e.j2 - e.j1) != span:
                return True, False
            if not allow_compressed_steps and span != 1:
                return True, False
            for off in range(span):
                sb = prob.ref_steps[e.i1 + off]
                sq = prob.branch_steps[e.j1 + off]
                if (not _is_full_step(sb)) or (not _is_full_step(sq)):
                    return True, False
                if (sb.node_id, sb.orient) != (sq.node_id, sq.orient):
                    return True, False
                replayed_seqs.append(_step_seq(sb, prob.nodes).upper())
        elif e.kind == "INV_STEP_MATCH":
            if (e.i2 - e.i1 != 1) or (e.j2 - e.j1 != 1):
                return True, False
            sb = prob.ref_steps[e.i1]
            sq = prob.branch_steps[e.j1]
            if sb.node_id != sq.node_id or sb.orient == sq.orient:
                return True, False
            replayed_seqs.append(revcomp(_step_seq(sb, prob.nodes)).upper())
        elif e.kind == "TANDEM_CNV":
            p_len = len(e.unit_tokens)
            if p_len == 0 or (e.i2 - e.i1) != e.k_ref * p_len:
                return True, False
            if (e.j2 - e.j1) != e.k_alt * p_len:
                return True, False
            ref_unit_slice = prob.ref_steps[e.i1 : e.i1 + p_len]
            r_sh = e.rot_shift % p_len
            rot_slice = (
                ref_unit_slice[r_sh:] + ref_unit_slice[:r_sh]
                if r_sh
                else ref_unit_slice
            )
            unit_seq = "".join(
                _step_seq(st, prob.nodes).upper() for st in rot_slice
            )
            replayed_seqs.append(unit_seq * e.k_alt)
        elif e.kind == "DEL":
            pass
        elif e.kind == "INS":
            for jj in range(e.j1, e.j2):
                replayed_seqs.append(
                    _step_seq(prob.branch_steps[jj], prob.nodes).upper()
                )
        elif e.kind == "HOMOLOG_BLOCK":
            for jj in range(e.j1, e.j2):
                replayed_seqs.append(
                    _step_seq(prob.branch_steps[jj], prob.nodes).upper()
                )

        cur_i = e.i2
        cur_j = e.j2

    single_ok = (
        cur_i == m
        and cur_j == n
        and all(c == 1 for c in used_b)
        and all(c == 1 for c in used_q)
    )
    target_q_seq = "".join(
        _step_seq(st, prob.nodes).upper() for st in prob.branch_steps
    )
    replay_ok = "".join(replayed_seqs) == target_q_seq
    return single_ok, replay_ok


def _verify_path_single_consumption_and_replay(
    prob: WindowProblem,
    path: Sequence[_TransitionEdge],
) -> tuple[bool, bool]:
    return _verify_path_core(prob, path, allow_compressed_steps=False)


def _verify_compressed_path(
    prob: WindowProblem,
    path: Sequence[_TransitionEdge],
) -> tuple[bool, bool]:
    return _verify_path_core(prob, path, allow_compressed_steps=True)


def _project_path_observables_core(
    prob: WindowProblem,
    path: Sequence[_TransitionEdge],
    ref_cum: Sequence[int],
    cfg: ShadowSolverConfig,
    *,
    allow_compressed_steps: bool,
    q_cum: Sequence[int] | None = None,
    b_full_up: str | None = None,
    q_full_up: str | None = None,
) -> tuple[
    dict[CNVLocusKey, WindowCNVObservation],
    tuple[tuple[int, int], ...],
    set[tuple[int, int, tuple[tuple[str, str], ...], int]],
    tuple[tuple[int, int], ...],
    set[int],
    set[int],
    set[str],
]:
    """Extract CNV observations, merged DEL intervals >= min_sv_len, equal-copy spans, and locus preservation sets from one path."""
    min_sv_len = cfg.min_sv_len
    r0 = prob.ref_rank_offset
    bp0 = prob.ref_bp_offset
    cnv_map: dict[CNVLocusKey, WindowCNVObservation] = {}
    raw_del_rel_ivs: list[tuple[int, int]] = []
    sv_loss_abs_ivs: list[tuple[int, int]] = []
    ins_q_rel_ivs: list[tuple[int, int]] = []
    if q_cum is None:
        _, q_cum = _cum_bp_for_steps(prob.branch_steps, prob.nodes)

    step_runs: list[tuple[int, int, int]] = []
    matched_ranks: set[int] = set()
    ins_ranks: set[int] = set()
    unmatched_q_nids: set[str] = set()
    for e in path:
        if e.kind == "TANDEM_CNV":
            key: CNVLocusKey = (r0 + e.i1, r0 + e.i2, e.unit_tokens)
            cnv_map[key] = WindowCNVObservation(
                r_lo=r0 + e.i1,
                r_hi=r0 + e.i2,
                unit_tokens=e.unit_tokens,
                unit_bp=e.unit_bp,
                k_ref=e.k_ref,
                k_alt=e.k_alt,
                is_sv_cnv=e.is_sv_cnv,
            )
            if e.is_sv_cnv and e.k_alt < e.k_ref:
                sv_loss_abs_ivs.append((bp0 + ref_cum[e.i1], bp0 + ref_cum[e.i2]))
        elif e.kind == "DEL":
            rs = ref_cum[e.i1]
            re = ref_cum[e.i2]
            if re > rs:
                raw_del_rel_ivs.append((rs, re))
        elif e.kind == "HOMOLOG_BLOCK":
            for hds, hde in e.hom_residual_dels_abs:
                if hde > hds:
                    raw_del_rel_ivs.append((hds - bp0, hde - bp0))
        elif e.kind == "INV_STEP_MATCH":
            inv_s = bp0 + ref_cum[e.i1]
            inv_e = bp0 + ref_cum[e.i2]
            if (inv_e - inv_s) >= min_sv_len:
                sv_loss_abs_ivs.append((inv_s, inv_e))
        elif e.kind == "STEP_MATCH":
            span = e.i2 - e.i1
            if step_runs and step_runs[-1][0] + step_runs[-1][2] == e.i1 and step_runs[-1][1] + step_runs[-1][2] == e.j1:
                prev_i, prev_j, prev_len = step_runs[-1]
                step_runs[-1] = (prev_i, prev_j, prev_len + span)
            else:
                step_runs.append((e.i1, e.j1, span))
            matched_ranks.update(range(r0 + e.i1, r0 + e.i2))
        elif e.kind == "INS":
            ins_ranks.add(r0 + e.i1)
            for jj in range(e.j1, e.j2):
                unmatched_q_nids.add(prob.branch_steps[jj].node_id)
            qs = q_cum[e.j1]
            qe = q_cum[e.j2]
            if qe > qs:
                ins_q_rel_ivs.append((qs, qe))

    merged_del_rel = merge_intervals(raw_del_rel_ivs) if raw_del_rel_ivs else []

    has_matched_transition = any(
        e.kind not in ("DEL", "INS") for e in path
    )
    has_partial_step = any(
        not _is_full_step(st) for st in prob.ref_steps
    ) or any(not _is_full_step(st) for st in prob.branch_steps)

    # 1-to-1 unconsumed-residual transposition guard: only leftover DEL ref bases
    # and leftover INS branch bases (never bases consumed by STEP_MATCH / TANDEM_CNV /
    # INV_STEP_MATCH / HOMOLOG_BLOCK) can cancel transposed equal-sequence blocks.
    if (
        merged_del_rel
        and ins_q_rel_ivs
        and (has_matched_transition or has_partial_step)
        and any((re - rs) >= min_sv_len for rs, re in merged_del_rel)
    ):
        total_b_bp = ref_cum[-1]
        total_q_bp = q_cum[-1]
        merged_ins_q = merge_intervals(ins_q_rel_ivs)
        if b_full_up is None:
            b_full_up = "".join(
                _step_seq(st, prob.nodes).upper() for st in prob.ref_steps
            )
        if q_full_up is None:
            q_full_up = "".join(
                _step_seq(st, prob.nodes).upper() for st in prob.branch_steps
            )
        free_b_concat = "".join(b_full_up[rs:re] for rs, re in merged_del_rel)
        free_q_concat = "".join(q_full_up[qs:qe] for qs, qe in merged_ins_q)
        min_fl = min(
            19, min_sv_len, total_b_bp, len(free_b_concat), len(free_q_concat)
        )
        can_match_tr = len(free_b_concat) >= min(19, total_b_bp) and len(
            free_q_concat
        ) >= min(19, total_b_bp)
        if (
            can_match_tr
            and min_fl >= 6
            and cfg.cluster_id > 0.5
            and _estimate_homolog_index_peak_bytes(
                len(free_b_concat), len(free_q_concat), 1, 1
            )
            <= cfg.max_homolog_index_bytes
        ):
            kp = _guaranteed_exact_seed_len(min_fl, cfg.cluster_id)
            if kp >= 6:
                if not _sequences_share_kmer_chunked(
                    free_b_concat, free_q_concat, kp
                ):
                    can_match_tr = False
        if can_match_tr:
            r_locked = complement_intervals(total_b_bp, merged_del_rel)
            q_locked = complement_intervals(total_q_bp, merged_ins_q)
            tr_cov = covered_ref_intervals_from_branch(
                branch_seq_up=q_full_up,
                backbone_seq_up=b_full_up,
                min_sv_len=min_sv_len,
                cluster_id=cfg.cluster_id,
                cluster_win_id=cfg.cluster_win_id,
                r_used_init=r_locked,
                q_used_init=q_locked,
            )
            if tr_cov:
                merged_del_rel = subtract_intervals(merged_del_rel, tr_cov)

    merged_dels = tuple(
        (bp0 + rs, bp0 + re)
        for rs, re in merged_del_rel
        if (re - rs) >= min_sv_len
    )
    sv_loss_abs_ivs.extend(merged_dels)
    non_preserved_abs = (
        tuple(merge_intervals(sv_loss_abs_ivs)) if sv_loss_abs_ivs else ()
    )

    # Record contiguous STEP_MATCH runs so active multi-sample CNV loci can read k = k_ref
    eq_spans: set[tuple[int, int, tuple[tuple[str, str], ...], int]] = set()
    for i_s, _j_s, run_len in step_runs:
        if (not allow_compressed_steps) or run_len <= 32:
            for off_a in range(run_len):
                for off_b in range(off_a, run_len):
                    span_l = off_b - off_a + 1
                    toks = tuple(
                        (prob.ref_steps[ii].node_id, prob.ref_steps[ii].orient)
                        for ii in range(i_s + off_a, i_s + off_a + span_l)
                    )
                    for p_try in range(1, span_l + 1):
                        if span_l % p_try == 0 and toks == toks[:p_try] * (
                            span_l // p_try
                        ):
                            u_can = canonical_rotation(toks[:p_try])
                            if not any(nid in unmatched_q_nids for nid, _ in u_can):
                                eq_spans.add(
                                    (
                                        r0 + i_s + off_a,
                                        r0 + i_s + off_a + span_l,
                                        u_can,
                                        span_l // p_try,
                                    )
                                )
                            break
        else:
            run_toks = tuple(
                (prob.ref_steps[ii].node_id, prob.ref_steps[ii].orient)
                for ii in range(i_s, i_s + run_len)
            )
            for st_r, en_r, p_r in primitive_runs(run_toks):
                if (en_r - st_r) % p_r == 0:
                    u_can = canonical_rotation(run_toks[st_r : st_r + p_r])
                    if not any(nid in unmatched_q_nids for nid, _ in u_can):
                        eq_spans.add(
                            (
                                r0 + i_s + st_r,
                                r0 + i_s + en_r,
                                u_can,
                                (en_r - st_r) // p_r,
                            )
                        )
            # Also record whole-run primitive period when run itself is exact periodic or aperiodic
            pi_r = [0] * run_len
            k_r = 0
            for idx_r in range(1, run_len):
                tk_r = run_toks[idx_r]
                while k_r > 0 and tk_r != run_toks[k_r]:
                    k_r = pi_r[k_r - 1]
                if tk_r == run_toks[k_r]:
                    k_r += 1
                pi_r[idx_r] = k_r
            p_full = run_len - pi_r[run_len - 1]
            if p_full < run_len and run_len % p_full == 0:
                u_can = canonical_rotation(run_toks[:p_full])
                k_full = run_len // p_full
            else:
                u_can = canonical_rotation(run_toks)
                k_full = 1
            if not any(nid in unmatched_q_nids for nid, _ in u_can):
                eq_spans.add((r0 + i_s, r0 + i_s + run_len, u_can, k_full))

    return (
        cnv_map,
        merged_dels,
        eq_spans,
        non_preserved_abs,
        matched_ranks,
        ins_ranks,
        unmatched_q_nids,
    )


def _project_single_path_observables(
    prob: WindowProblem,
    path: Sequence[_TransitionEdge],
    ref_cum: Sequence[int],
    cfg: ShadowSolverConfig,
) -> tuple[
    dict[CNVLocusKey, WindowCNVObservation],
    tuple[tuple[int, int], ...],
    set[tuple[int, int, tuple[tuple[str, str], ...], int]],
    tuple[tuple[int, int], ...],
    set[int],
    set[int],
    set[str],
]:
    return _project_path_observables_core(
        prob, path, ref_cum, cfg, allow_compressed_steps=False
    )


def _project_compressed_path_observables(
    prob: WindowProblem,
    path: Sequence[_TransitionEdge],
    ref_cum: Sequence[int],
    cfg: ShadowSolverConfig,
    *,
    q_cum: Sequence[int] | None = None,
    b_full_up: str | None = None,
    q_full_up: str | None = None,
) -> tuple[
    dict[CNVLocusKey, WindowCNVObservation],
    tuple[tuple[int, int], ...],
    set[tuple[int, int, tuple[tuple[str, str], ...], int]],
    tuple[tuple[int, int], ...],
    set[int],
    set[int],
    set[str],
]:
    return _project_path_observables_core(
        prob,
        path,
        ref_cum,
        cfg,
        allow_compressed_steps=True,
        q_cum=q_cum,
        b_full_up=b_full_up,
        q_full_up=q_full_up,
    )


def _aggregate_path_projections_core(
    prob: WindowProblem,
    opt_score: ScoreTuple,
    opt_paths: Sequence[Sequence[_TransitionEdge]],
    ref_cum: Sequence[int],
    cfg: ShadowSolverConfig,
    n_candidate_edges: int,
    homolog_align_ms: float,
    solve_ms: float,
    *,
    allow_compressed_steps: bool,
) -> WindowSolveResult:
    n_opt = len(opt_paths)
    assert n_opt >= 1

    all_single_ok = True
    all_replay_ok = True
    per_path_cnvs: list[dict[CNVLocusKey, WindowCNVObservation]] = []
    per_path_dels: list[tuple[tuple[int, int], ...]] = []
    per_path_eq: list[set[tuple[int, int, tuple[tuple[str, str], ...], int]]] = []
    all_non_preserved: list[tuple[int, int]] = []
    per_path_matched_ranks: list[set[int]] = []
    union_ins_ranks: set[int] = set()
    union_unmatched_q_nids: set[str] = set()

    _, q_cum = _cum_bp_for_steps(prob.branch_steps, prob.nodes)
    b_full_up = (
        "".join(_step_seq(st, prob.nodes).upper() for st in prob.ref_steps)
        if allow_compressed_steps
        else None
    )
    q_full_up = (
        "".join(_step_seq(st, prob.nodes).upper() for st in prob.branch_steps)
        if allow_compressed_steps
        else None
    )

    all_cnv_keys: set[CNVLocusKey] = set()
    for p in opt_paths:
        s_ok, r_ok = _verify_path_core(
            prob, p, allow_compressed_steps=allow_compressed_steps
        )
        if not s_ok:
            all_single_ok = False
        if not r_ok:
            all_replay_ok = False
        (
            c_map,
            d_tup,
            eq_set,
            np_tup,
            m_ranks,
            i_ranks,
            unm_nids,
        ) = _project_path_observables_core(
            prob,
            p,
            ref_cum,
            cfg,
            allow_compressed_steps=allow_compressed_steps,
            q_cum=q_cum,
            b_full_up=b_full_up,
            q_full_up=q_full_up,
        )
        per_path_cnvs.append(c_map)
        per_path_dels.append(d_tup)
        per_path_eq.append(eq_set)
        all_non_preserved.extend(np_tup)
        per_path_matched_ranks.append(m_ranks)
        union_ins_ranks.update(i_ranks)
        union_unmatched_q_nids.update(unm_nids)
        all_cnv_keys.update(c_map.keys())

    unambiguous_cnvs: list[WindowCNVObservation] = []
    subthreshold_cnvs: list[WindowCNVObservation] = []
    ambiguous_cnv_loci: list[CNVLocusKey] = []
    for key in sorted(all_cnv_keys):
        obs_first = per_path_cnvs[0].get(key)
        if obs_first is not None and all(
            (key in cm and cm[key].k_alt == obs_first.k_alt)
            for cm in per_path_cnvs[1:]
        ):
            if obs_first.is_sv_cnv:
                unambiguous_cnvs.append(obs_first)
            else:
                subthreshold_cnvs.append(obs_first)
        else:
            # Mark locus ambiguous whenever paths disagree on copy number at this locus
            ambiguous_cnv_loci.append(key)

    del_sets = [set(d_tup) for d_tup in per_path_dels]
    common_dels = sorted(set.intersection(*del_sets))
    union_dels = set.union(*del_sets)
    has_del_amb = len(common_dels) != len(union_dels)
    alt_dels = (
        tuple(sorted(set(per_path_dels))) if has_del_amb else ()
    )

    common_eq = sorted(set.intersection(*per_path_eq)) if per_path_eq else []
    common_matched_ranks = (
        tuple(sorted(set.intersection(*per_path_matched_ranks)))
        if per_path_matched_ranks
        else ()
    )
    merged_non_pres = (
        tuple(merge_intervals(all_non_preserved))
        if all_non_preserved
        else ()
    )

    return WindowSolveResult(
        optimal_score=opt_score,
        n_optimal_paths=n_opt,
        unambiguous_cnvs=tuple(unambiguous_cnvs),
        ambiguous_cnv_loci=tuple(ambiguous_cnv_loci),
        unambiguous_dels=tuple(common_dels),
        has_del_ambiguity=has_del_amb,
        ambiguous_del_alternatives=alt_dels,
        equal_copy_spans=tuple(common_eq),
        replay_verified=all_replay_ok,
        single_consumption_verified=all_single_ok,
        n_candidate_edges=n_candidate_edges,
        homolog_align_ms=homolog_align_ms,
        solve_ms=solve_ms,
        subthreshold_cnvs=tuple(subthreshold_cnvs),
        non_preserved_ref_bp_ivs=merged_non_pres,
        matched_1to1_ranks=common_matched_ranks,
        internal_ins_ranks=tuple(sorted(union_ins_ranks)),
        unmatched_ins_node_ids=tuple(sorted(union_unmatched_q_nids)),
    )


def _aggregate_optimal_path_projections(
    prob: WindowProblem,
    opt_score: ScoreTuple,
    opt_paths: Sequence[Sequence[_TransitionEdge]],
    ref_cum: Sequence[int],
    cfg: ShadowSolverConfig,
    n_candidate_edges: int,
    homolog_align_ms: float,
    solve_ms: float,
) -> WindowSolveResult:
    return _aggregate_path_projections_core(
        prob=prob,
        opt_score=opt_score,
        opt_paths=opt_paths,
        ref_cum=ref_cum,
        cfg=cfg,
        n_candidate_edges=n_candidate_edges,
        homolog_align_ms=homolog_align_ms,
        solve_ms=solve_ms,
        allow_compressed_steps=False,
    )


def _aggregate_compressed_path_projections(
    prob: WindowProblem,
    opt_score: ScoreTuple,
    opt_paths: Sequence[Sequence[_TransitionEdge]],
    ref_cum: Sequence[int],
    cfg: ShadowSolverConfig,
    n_candidate_edges: int = 0,
    homolog_align_ms: float = 0.0,
    solve_ms: float = 0.0,
) -> WindowSolveResult:
    return _aggregate_path_projections_core(
        prob=prob,
        opt_score=opt_score,
        opt_paths=opt_paths,
        ref_cum=ref_cum,
        cfg=cfg,
        n_candidate_edges=n_candidate_edges,
        homolog_align_ms=homolog_align_ms,
        solve_ms=solve_ms,
        allow_compressed_steps=True,
    )


def _compute_homolog_blocks_exhaustive(
    prob: WindowProblem,
    ref_lens: Sequence[int],
    ref_cum: Sequence[int],
    cfg: ShadowSolverConfig,
) -> tuple[list[_TransitionEdge], float]:
    """
    Zero-shortcut Tier A brute-force homologous block enumerator (`m, n <= 8`):
    evaluates all `(0 <= i1 < i2 <= m) x (0 <= j1 < j2 <= n)` pairs directly via
    `covered_ref_intervals_from_branch` with no step-count cap and no k-mer filter.
    """
    t0 = time.perf_counter()
    m = len(prob.ref_steps)
    n = len(prob.branch_steps)
    if m == 0 or n == 0:
        return [], 0.0
    bp0 = prob.ref_bp_offset
    b_step_seqs = [_step_seq(st, prob.nodes).upper() for st in prob.ref_steps]
    q_step_seqs = [
        _step_seq(st, prob.nodes).upper() for st in prob.branch_steps
    ]
    cov_cache: dict[
        tuple[int, int, int, int], tuple[list[tuple[int, int]], int]
    ] = {}
    seq_cov_cache: dict[tuple[str, str], tuple[list[tuple[int, int]], int]] = {}
    aligner_cache_by_b: dict[str, list[Any]] = {}

    def _eval_ex(
        i1: int, i2: int, j1: int, j2: int
    ) -> tuple[list[tuple[int, int]], int]:
        ck = (i1, i2, j1, j2)
        cached = cov_cache.get(ck)
        if cached is not None:
            return cached
        b_nids = {prob.ref_steps[ii].node_id for ii in range(i1, i2)}
        if any(prob.branch_steps[jj].node_id in b_nids for jj in range(j1, j2)):
            res: tuple[list[tuple[int, int]], int] = ([], 0)
            cov_cache[ck] = res
            return res
        b_seq = "".join(b_step_seqs[i1:i2])
        q_seq = "".join(q_step_seqs[j1:j2])
        if not b_seq or not q_seq:
            res = ([], 0)
            cov_cache[ck] = res
            return res
        if b_seq == q_seq:
            res = ([(0, len(b_seq))], len(b_seq))
            cov_cache[ck] = res
            return res
        seq_ck = (b_seq, q_seq)
        seq_res = seq_cov_cache.get(seq_ck)
        if seq_res is not None:
            cov_cache[ck] = seq_res
            return seq_res
        ac = aligner_cache_by_b.setdefault(b_seq, [None, None])
        ivs = covered_ref_intervals_from_branch(
            branch_seq_up=q_seq,
            backbone_seq_up=b_seq,
            min_sv_len=cfg.min_sv_len,
            cluster_id=cfg.cluster_id,
            cluster_win_id=cfg.cluster_win_id,
            aligner_cache=ac,
        )
        cbp = sum(e - s for s, e in ivs)
        res = (ivs, cbp)
        seq_cov_cache[seq_ck] = res
        cov_cache[ck] = res
        return res

    min_hom_bp = min(19, ref_cum[m])
    edges: list[_TransitionEdge] = []
    for i1 in range(m):
        for i2 in range(i1 + 1, m + 1):
            b_total = ref_cum[i2] - ref_cum[i1]
            if b_total < min_hom_bp:
                continue
            first_b_len = ref_lens[i1]
            last_b_start = b_total - ref_lens[i2 - 1]
            for j1 in range(n):
                for j2 in range(j1 + 1, n + 1):
                    ivs, cbp = _eval_ex(i1, i2, j1, j2)
                    if cbp < min_hom_bp:
                        continue
                    if not any(min(e, first_b_len) > s for s, e in ivs):
                        continue
                    if not any(e > max(s, last_b_start) for s, e in ivs):
                        continue
                    if j2 - j1 > 1:
                        _, cbp_no_first = _eval_ex(i1, i2, j1 + 1, j2)
                        if cbp_no_first >= cbp:
                            continue
                        _, cbp_no_last = _eval_ex(i1, i2, j1, j2 - 1)
                        if cbp_no_last >= cbp:
                            continue
                    rem_rel = subtract_intervals([(0, b_total)], ivs)
                    rem_abs = tuple(
                        (bp0 + ref_cum[i1] + rs, bp0 + ref_cum[i1] + re)
                        for rs, re in rem_rel
                        if re > rs
                    )
                    n_pen = 1 + len(rem_abs)
                    edges.append(
                        _TransitionEdge(
                            kind="HOMOLOG_BLOCK",
                            i1=i1,
                            i2=i2,
                            j1=j1,
                            j2=j2,
                            base_score=(0, 0, 0, 2 * cbp, 0, -n_pen),
                            hom_residual_dels_abs=rem_abs,
                            hom_cov_bp=cbp,
                        )
                    )
    return edges, (time.perf_counter() - t0) * 1000.0


def _compute_homolog_blocks(
    prob: WindowProblem,
    ref_lens: Sequence[int],
    ref_cum: Sequence[int],
    cfg: ShadowSolverConfig,
    *,
    min_hom_bp_override: int | None = None,
) -> tuple[list[_TransitionEdge], float, str | None]:
    """
    Enumerate boundary-tight cross-node sequence-homologous block transitions across
    arbitrary step spans `(0 <= i1 < i2 <= m) x (0 <= j1 < j2 <= n)` (including
    arbitrary multi-node re-segmentations such as 5-to-1 / 1-to-5 / k-to-l), using
    exact O(1) disjoint-node bitmasks, exact slice equality, and zero-FN shared-kmer
    bitmasks, returning an atomic window fallback reason if alignment budget is exceeded.
    """
    t0 = time.perf_counter()
    m = len(prob.ref_steps)
    n = len(prob.branch_steps)
    if m == 0 or n == 0:
        return [], 0.0, None
    bp0 = prob.ref_bp_offset
    min_hom_bp = (
        min_hom_bp_override
        if min_hom_bp_override is not None
        else min(19, ref_cum[m])
    )
    if min_hom_bp <= 0 or ref_cum[m] < min_hom_bp:
        return [], 0.0, None

    b_full = "".join(_step_seq(st, prob.nodes).upper() for st in prob.ref_steps)
    q_full = "".join(_step_seq(st, prob.nodes).upper() for st in prob.branch_steps)
    if not b_full or not q_full:
        return [], 0.0, None

    _, q_cum = _cum_bp_for_steps(prob.branch_steps, prob.nodes)

    # 1. Precompute per-step node_id bitmasks for O(1) disjoint-ID pruning
    nid_to_bit: dict[str, int] = {}
    b_step_bits = [0] * m
    for ii, st_b in enumerate(prob.ref_steps):
        bt = nid_to_bit.get(st_b.node_id)
        if bt is None:
            bt = 1 << len(nid_to_bit)
            nid_to_bit[st_b.node_id] = bt
        b_step_bits[ii] = bt
    q_step_bits = [0] * n
    for jj, st_q in enumerate(prob.branch_steps):
        bt = nid_to_bit.get(st_q.node_id)
        if bt is None:
            bt = 1 << len(nid_to_bit)
            nid_to_bit[st_q.node_id] = bt
        q_step_bits[jj] = bt

    b_nid_mat = [[0] * (m + 1) for _ in range(m)]
    for i1 in range(m):
        cm = 0
        for i2 in range(i1 + 1, m + 1):
            cm |= b_step_bits[i2 - 1]
            b_nid_mat[i1][i2] = cm

    q_nid_mat = [[0] * (n + 1) for _ in range(n)]
    for j1 in range(n):
        cm = 0
        for j2 in range(j1 + 1, n + 1):
            cm |= q_step_bits[j2 - 1]
            q_nid_mat[j1][j2] = cm

    # Count disjoint candidate pairs that are not already equal-length identical slices.
    # When `max_homolog_align_calls == 0` or total non-identical candidate pairs <= 4
    # (e.g. 1x1 / 2x1 windows), skip index construction completely so zero auxiliary
    # k-mer memory is allocated before budget checks.
    n_nonident_pairs = 0
    nonident_stop = max(4, min(16, cfg.max_homolog_align_calls))
    for i1 in range(m):
        for i2 in range(i1 + 1, m + 1):
            bs0_p, be0_p = ref_cum[i1], ref_cum[i2]
            b_len_p = be0_p - bs0_p
            if b_len_p < min_hom_bp:
                continue
            b_nm_p = b_nid_mat[i1][i2]
            for j1 in range(n):
                if (b_nm_p & q_step_bits[j1]) != 0:
                    continue
                for j2 in range(j1 + 1, n + 1):
                    if (b_nm_p & q_step_bits[j2 - 1]) != 0:
                        break
                    qs0_p, qe0_p = q_cum[j1], q_cum[j2]
                    q_len_p = qe0_p - qs0_p
                    if q_len_p < min_hom_bp:
                        continue
                    if (
                        b_len_p == q_len_p
                        and b_full[bs0_p:be0_p] == q_full[qs0_p:qe0_p]
                    ):
                        continue
                    n_nonident_pairs += 1
                    if n_nonident_pairs > nonident_stop:
                        break
                if n_nonident_pairs > nonident_stop:
                    break
            if n_nonident_pairs > nonident_stop:
                break
        if n_nonident_pairs > nonident_stop:
            break

    # 2. Precompute fixed-width 256-bit shared pigeonhole k-mer Bloom signatures per slice
    use_kmer_mask = False
    b_kbit: list[list[int]] = []
    q_kbit: list[list[int]] = []
    if (
        n_nonident_pairs > 4
        and cfg.max_homolog_align_calls > 0
        and min_hom_bp >= 6
        and cfg.cluster_id > 0.5
    ):
        k_pigeon = _guaranteed_exact_seed_len(min_hom_bp, cfg.cluster_id)
        if k_pigeon >= 6 and len(b_full) >= k_pigeon and len(q_full) >= k_pigeon:
            est_index_bytes = _estimate_homolog_index_peak_bytes(
                len(b_full), len(q_full), m, n
            )
            if est_index_bytes > cfg.max_homolog_index_bytes:
                if n_nonident_pairs > min(16, cfg.max_homolog_align_calls):
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    return (
                        [],
                        dt_ms,
                        f"homolog_index_mem_limit({est_index_bytes}>{cfg.max_homolog_index_bytes})",
                    )
            else:
                q_bloom = _populate_chunked_3hash_bloom(q_full, k_pigeon)
                b_bloom = _populate_chunked_3hash_bloom(b_full, k_pigeon)

                def _build_chunked_fixed256_slice_masks(
                    seq_full: str,
                    other_bloom: np.ndarray,
                    cum_seq: Sequence[int],
                    n_steps_side: int,
                ) -> tuple[list[list[int]], bool]:
                    out_mat = [
                        [0] * (n_steps_side + 1) for _ in range(n_steps_side)
                    ]
                    n_km_s = len(seq_full) - k_pigeon + 1
                    if n_km_s <= 0:
                        return out_mat, False
                    cum_arr = np.asarray(cum_seq, dtype=np.int64)
                    stride_e = n_steps_side + 1
                    sh_46 = np.uint64(46)
                    sh_56 = np.uint64(56)
                    sh_3 = np.uint64(3)
                    m_7 = np.uint64(7)
                    m_255 = np.uint64(255)
                    one_u8 = np.uint8(1)
                    any_hit = False

                    with np.errstate(over="ignore"):
                        for c_st in range(0, n_km_s, _CHUNK_KMERS):
                            c_en = min(n_km_s, c_st + _CHUNK_KMERS)
                            h = _rolling_kmer_hashes_u64(
                                seq_full[c_st : c_en + k_pigeon - 1], k_pigeon
                            )
                            b1 = (h * _MIX1) >> sh_46
                            ok = (
                                other_bloom[(b1 >> sh_3).astype(np.intp)]
                                & (one_u8 << (b1 & m_7).astype(np.uint8))
                            ) != 0
                            if not bool(np.any(ok)):
                                continue
                            b2 = (h * _MIX2) >> sh_46
                            ok &= (
                                other_bloom[(b2 >> sh_3).astype(np.intp)]
                                & (one_u8 << (b2 & m_7).astype(np.uint8))
                            ) != 0
                            if not bool(np.any(ok)):
                                continue
                            b3 = (h * _MIX3) >> sh_46
                            ok &= (
                                other_bloom[(b3 >> sh_3).astype(np.intp)]
                                & (one_u8 << (b3 & m_7).astype(np.uint8))
                            ) != 0
                            hit_rel = np.flatnonzero(ok)
                            if hit_rel.size == 0:
                                continue
                            any_hit = True
                            hit_pos = hit_rel + c_st
                            bkts = (
                                ((h[hit_rel] * _MIX_BKT) >> sh_56) & m_255
                            ).astype(np.int64)
                            s_starts = (
                                np.searchsorted(cum_arr, hit_pos, side="right")
                                - 1
                            )
                            s_ends = np.searchsorted(
                                cum_arr, hit_pos + k_pigeon, side="left"
                            )
                            packed = (
                                (s_starts * stride_e + s_ends) * 256 + bkts
                            )
                            packed.sort()
                            uniq_mask = np.empty(packed.size, dtype=np.bool_)
                            uniq_mask[0] = True
                            if packed.size > 1:
                                uniq_mask[1:] = packed[1:] != packed[:-1]
                            for code_val in packed[uniq_mask].tolist():
                                bkt = int(code_val & 255)
                                se_val = int(code_val >> 8)
                                s_st = se_val // stride_e
                                s_en = se_val % stride_e
                                if 0 <= s_st < s_en <= n_steps_side:
                                    out_mat[s_st][s_en] |= 1 << bkt

                    if not any_hit:
                        return out_mat, False
                    for span_len in range(2, n_steps_side + 1):
                        for s1 in range(n_steps_side - span_len + 1):
                            s2 = s1 + span_len
                            out_mat[s1][s2] |= (
                                out_mat[s1][s2 - 1] | out_mat[s1 + 1][s2]
                            )
                    return out_mat, True

                b_kbit, b_any = _build_chunked_fixed256_slice_masks(
                    b_full, q_bloom, ref_cum, m
                )
                if not b_any:
                    return [], (time.perf_counter() - t0) * 1000.0, None
                q_kbit, q_any = _build_chunked_fixed256_slice_masks(
                    q_full, b_bloom, q_cum, n
                )
                if not q_any:
                    return [], (time.perf_counter() - t0) * 1000.0, None
                use_kmer_mask = True
                del b_bloom, q_bloom

    aligner_cache_by_b: dict[str, list[Any]] = {}
    seq_cov_cache: dict[tuple[str, str], tuple[list[tuple[int, int]], int]] = {}
    cov_cache: dict[tuple[int, int, int, int], tuple[list[tuple[int, int]], int]] = {}
    align_calls = 0
    budget_exceeded = False

    def _eval_cov(
        i1: int, i2: int, j1: int, j2: int
    ) -> tuple[list[tuple[int, int]], int]:
        nonlocal align_calls, budget_exceeded
        ck = (i1, i2, j1, j2)
        cached = cov_cache.get(ck)
        if cached is not None:
            return cached
        if (b_nid_mat[i1][i2] & q_nid_mat[j1][j2]) != 0:
            res: tuple[list[tuple[int, int]], int] = ([], 0)
            cov_cache[ck] = res
            return res
        bs0, be0 = ref_cum[i1], ref_cum[i2]
        qs0, qe0 = q_cum[j1], q_cum[j2]
        b_len = be0 - bs0
        q_len = qe0 - qs0
        if b_len <= 0 or q_len <= 0:
            res = ([], 0)
            cov_cache[ck] = res
            return res
        if b_len == q_len and b_full[bs0:be0] == q_full[qs0:qe0]:
            res = ([(0, b_len)], b_len)
            cov_cache[ck] = res
            return res
        if use_kmer_mask and b_len >= min_hom_bp:
            if q_len < min_hom_bp:
                # Short query < min_hom_bp cannot reach min_match_floor = min_hom_bp exact matches
                res = ([], 0)
                cov_cache[ck] = res
                return res
            if (b_kbit[i1][i2] & q_kbit[j1][j2]) == 0:
                res = ([], 0)
                cov_cache[ck] = res
                return res

        b_seq = b_full[bs0:be0]
        q_seq = q_full[qs0:qe0]
        seq_ck = (b_seq, q_seq)
        seq_cached = seq_cov_cache.get(seq_ck)
        if seq_cached is not None:
            cov_cache[ck] = seq_cached
            return seq_cached

        align_calls += 1
        if align_calls > cfg.max_homolog_align_calls:
            budget_exceeded = True
            return ([], 0)

        ac = aligner_cache_by_b.setdefault(b_seq, [None, None])
        ivs = covered_ref_intervals_from_branch(
            branch_seq_up=q_seq,
            backbone_seq_up=b_seq,
            min_sv_len=cfg.min_sv_len,
            cluster_id=cfg.cluster_id,
            cluster_win_id=cfg.cluster_win_id,
            aligner_cache=ac,
        )
        cbp = sum(e - s for s, e in ivs)
        res = (ivs, cbp)
        seq_cov_cache[seq_ck] = res
        cov_cache[ck] = res
        return res

    cand_pairs: list[tuple[int, int, int, int]] = []
    seen_nonident_seqs: set[tuple[str, str]] = set()
    pair_checks = 0
    for i1 in range(m):
        for i2 in range(i1 + 1, m + 1):
            bs0, be0 = ref_cum[i1], ref_cum[i2]
            b_total = be0 - bs0
            if b_total < min_hom_bp:
                continue
            b_nm = b_nid_mat[i1][i2]
            b_kb = b_kbit[i1][i2] if use_kmer_mask else -1
            if use_kmer_mask and b_kb == 0:
                continue
            b_seq = b_full[bs0:be0]
            for j1 in range(n):
                if (b_nm & q_step_bits[j1]) != 0:
                    continue
                for j2 in range(j1 + 1, n + 1):
                    if (b_nm & q_step_bits[j2 - 1]) != 0:
                        break
                    qs0, qe0 = q_cum[j1], q_cum[j2]
                    q_total = qe0 - qs0
                    if q_total < min_hom_bp:
                        continue
                    if use_kmer_mask and (b_kb & q_kbit[j1][j2]) == 0:
                        continue
                    pair_checks += 1
                    if pair_checks > cfg.max_homolog_pair_checks:
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                        return (
                            [],
                            dt_ms,
                            f"homolog_pair_limit({pair_checks}>{cfg.max_homolog_pair_checks})",
                        )
                    if b_total != q_total or b_seq != q_full[qs0:qe0]:
                        seen_nonident_seqs.add((b_seq, q_full[qs0:qe0]))
                        if len(seen_nonident_seqs) > cfg.max_homolog_align_calls:
                            dt_ms = (time.perf_counter() - t0) * 1000.0
                            return (
                                [],
                                dt_ms,
                                f"homolog_align_limit({len(seen_nonident_seqs)}>{cfg.max_homolog_align_calls})",
                            )
                    cand_pairs.append((i1, i2, j1, j2))

    edges: list[_TransitionEdge] = []
    for i1, i2, j1, j2 in cand_pairs:
        b_total = ref_cum[i2] - ref_cum[i1]
        first_b_len = ref_lens[i1]
        last_b_start = b_total - ref_lens[i2 - 1]
        ivs, cbp = _eval_cov(i1, i2, j1, j2)
        if budget_exceeded:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return (
                [],
                dt_ms,
                f"homolog_align_limit({align_calls}>{cfg.max_homolog_align_calls})",
            )
        if cbp < min_hom_bp:
            continue
        # Ref boundary tightness: first and last ref step in block must both have > 0 covered bp
        if not any(min(e, first_b_len) > s for s, e in ivs):
            continue
        if not any(e > max(s, last_b_start) for s, e in ivs):
            continue
        # Branch boundary tightness: dropping j1 or j2-1 must strictly reduce covered bp
        if j2 - j1 > 1:
            _, cbp_no_first = _eval_cov(i1, i2, j1 + 1, j2)
            if budget_exceeded:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                return (
                    [],
                    dt_ms,
                    f"homolog_align_limit({align_calls}>{cfg.max_homolog_align_calls})",
                )
            if cbp_no_first >= cbp:
                continue
            _, cbp_no_last = _eval_cov(i1, i2, j1, j2 - 1)
            if budget_exceeded:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                return (
                    [],
                    dt_ms,
                    f"homolog_align_limit({align_calls}>{cfg.max_homolog_align_calls})",
                )
            if cbp_no_last >= cbp:
                continue
        rem_rel = subtract_intervals([(0, b_total)], ivs)
        rem_abs = tuple(
            (bp0 + ref_cum[i1] + rs, bp0 + ref_cum[i1] + re)
            for rs, re in rem_rel
            if re > rs
        )
        n_pen = 1 + len(rem_abs)
        edges.append(
            _TransitionEdge(
                kind="HOMOLOG_BLOCK",
                i1=i1,
                i2=i2,
                j1=j1,
                j2=j2,
                base_score=(0, 0, 0, 2 * cbp, 0, -n_pen),
                hom_residual_dels_abs=rem_abs,
                hom_cov_bp=cbp,
            )
        )

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return edges, dt_ms, None


# ============================================================================
# Tier A: Truly Independent <= 8-Step Brute-Force Exhaustive Oracle
# ============================================================================


def _find_rotation_shift(
    raw_b: tuple[tuple[str, str], ...],
    raw_q: tuple[tuple[str, str], ...],
) -> int:
    """Return `shift` in `0..len(raw_b)-1` such that `raw_q == raw_b[shift:] + raw_b[:shift]`, or `-1`."""
    p = len(raw_b)
    if p != len(raw_q) or p == 0:
        return -1
    if raw_b == raw_q:
        return 0
    for s in range(1, p):
        if raw_b[s:] + raw_b[:s] == raw_q:
            return s
    return -1


def _is_maximal_and_unorphaned_tandem_pair(
    ref_steps: Sequence[Step],
    br_steps: Sequence[Step],
    i1: int,
    i2: int,
    raw_b: tuple[tuple[str, str], ...],
    j1: int,
    j2: int,
    raw_q: tuple[tuple[str, str], ...],
) -> bool:
    """
    Verify:
    1. Reference-locus whole-unit period maximality of `B[i1:i2]` wrt `raw_b`
       (a reference tandem array locus `[r_lo+i1, r_lo+i2)` always spans the
       maximal contiguous repeat run on `B`, whereas `Q` may concatenate
       copies belonging to an adjacent separate `B` locus as in `U A U -> U U U`).
    2. No orphaned split copy of `unit_nids` on `Q` on a side where `B` has 0
       remaining copies of `unit_nids` (preventing interrupted/inverted splits
       such as `U -> U X U U` or `R+ R+ -> R+ X R-` from being miscalled as
       tandem CNVs).
    """
    _ = raw_q
    p = len(raw_b)
    m = len(ref_steps)
    n = len(br_steps)
    if i1 >= p and all(_is_full_step(ref_steps[ii]) for ii in range(i1 - p, i1)):
        if tuple((ref_steps[ii].node_id, ref_steps[ii].orient) for ii in range(i1 - p, i1)) == raw_b:
            return False
    if i2 + p <= m and all(_is_full_step(ref_steps[ii]) for ii in range(i2, i2 + p)):
        if tuple((ref_steps[ii].node_id, ref_steps[ii].orient) for ii in range(i2, i2 + p)) == raw_b:
            return False

    unit_nids = {nid for nid, _ in raw_b}
    b_has_left = any(ref_steps[ii].node_id in unit_nids for ii in range(0, i1))
    q_has_left = any(br_steps[jj].node_id in unit_nids for jj in range(0, j1))
    if not b_has_left and q_has_left:
        return False
    b_has_right = any(ref_steps[ii].node_id in unit_nids for ii in range(i2, m))
    q_has_right = any(br_steps[jj].node_id in unit_nids for jj in range(j2, n))
    if not b_has_right and q_has_right:
        return False
    return True


def _brute_force_primitive_period(
    steps: Sequence[Step],
) -> tuple[tuple[tuple[str, str], ...], tuple[tuple[str, str], ...], int] | None:
    """
    Zero-KMP brute-force minimal period detector for Tier A verification.
    Returns `(raw_unit_tokens, canonical_unit_tokens, copy_count)` or `None`.
    """
    length = len(steps)
    if length == 0 or any(not _is_full_step(st) for st in steps):
        return None
    toks = tuple((st.node_id, st.orient) for st in steps)
    for p in range(1, length + 1):
        if length % p == 0:
            raw_u = toks[:p]
            k = length // p
            if raw_u * k == toks:
                can_u = min(raw_u[r:] + raw_u[:r] for r in range(p))
                return raw_u, can_u, k
    return None


def solve_window_exhaustive_oracle(
    prob: WindowProblem,
    config: ShadowSolverConfig | None = None,
) -> WindowSolveResult:
    """
    Tier A (`<= 8` steps per side) completely independent brute-force reference
    oracle: enumerates all valid unit intervals and monotonic path partitions
    via recursive backtracking without KMP or DP pruning.
    """
    cfg = config or ShadowSolverConfig()
    t_start = time.perf_counter()
    m = len(prob.ref_steps)
    n = len(prob.branch_steps)
    if m > cfg.exhaustive_max_steps or n > cfg.exhaustive_max_steps:
        raise ValueError(
            f"Exhaustive oracle restricted to <= {cfg.exhaustive_max_steps} steps, got ({m}, {n})"
        )

    ref_lens, ref_cum = _cum_bp_for_steps(prob.ref_steps, prob.nodes)
    edges_from: dict[tuple[int, int], list[_TransitionEdge]] = (
        collections.defaultdict(list)
    )
    total_edges = 0

    # 1. Single-step DEL, INS, STEP_MATCH, INV_STEP_MATCH
    for i in range(m):
        for j in range(n + 1):
            edges_from[(i, j)].append(
                _TransitionEdge("DEL", i, i + 1, j, j, _ZERO_SCORE)
            )
            total_edges += 1
    for i in range(m + 1):
        for j in range(n):
            edges_from[(i, j)].append(
                _TransitionEdge("INS", i, i, j, j + 1, _ZERO_SCORE)
            )
            total_edges += 1
    for i in range(m):
        sb = prob.ref_steps[i]
        if not _is_full_step(sb):
            continue
        lb = ref_lens[i]
        for j in range(n):
            sq = prob.branch_steps[j]
            if not _is_full_step(sq) or sb.node_id != sq.node_id:
                continue
            if sb.orient == sq.orient:
                edges_from[(i, j)].append(
                    _TransitionEdge(
                        "STEP_MATCH",
                        i,
                        i + 1,
                        j,
                        j + 1,
                        (2 * lb, lb, 0, 0, 0, 0),
                    )
                )
            else:
                edges_from[(i, j)].append(
                    _TransitionEdge(
                        "INV_STEP_MATCH",
                        i,
                        i + 1,
                        j,
                        j + 1,
                        (0, 0, 2 * lb, 0, 0, 0),
                    )
                )
            total_edges += 1

    # 2. Brute-force all periodic sub-intervals (i1..i2) x (j1..j2)
    for i1 in range(m):
        for i2 in range(i1 + 1, m + 1):
            pb = _brute_force_primitive_period(prob.ref_steps[i1:i2])
            if pb is None:
                continue
            raw_b, can_b, k_ref = pb
            u_bp = _unit_bp_len(can_b, prob.nodes)
            for j1 in range(n):
                for j2 in range(j1 + 1, n + 1):
                    pq = _brute_force_primitive_period(prob.branch_steps[j1:j2])
                    if pq is None:
                        continue
                    raw_q, can_q, k_alt = pq
                    if can_b != can_q or k_ref == k_alt or max(k_ref, k_alt) < 2:
                        continue
                    if min(k_ref, k_alt) == 1 and raw_b != raw_q:
                        continue
                    if not _is_maximal_and_unorphaned_tandem_pair(
                        prob.ref_steps,
                        prob.branch_steps,
                        i1,
                        i2,
                        raw_b,
                        j1,
                        j2,
                        raw_q,
                    ):
                        continue
                    r_shift = _find_rotation_shift(raw_b, raw_q)
                    if r_shift < 0:
                        continue
                    tot_u_bp = (k_ref + k_alt) * u_bp
                    m_bp = min(k_ref, k_alt) * u_bp
                    is_sv = abs(k_alt - k_ref) * u_bp >= cfg.min_sv_len
                    edges_from[(i1, j1)].append(
                        _TransitionEdge(
                            kind="TANDEM_CNV",
                            i1=i1,
                            i2=i2,
                            j1=j1,
                            j2=j2,
                            base_score=(tot_u_bp, m_bp, 0, 0, tot_u_bp, -1),
                            unit_tokens=can_b,
                            unit_bp=u_bp,
                            k_ref=k_ref,
                            k_alt=k_alt,
                            rot_shift=r_shift,
                            is_sv_cnv=is_sv,
                        )
                    )
                    total_edges += 1

    # 3. Homologous blocks (zero-shortcut exhaustive enumerator)
    hom_edges, hom_ms = _compute_homolog_blocks_exhaustive(
        prob, ref_lens, ref_cum, cfg
    )
    for he in hom_edges:
        edges_from[(he.i1, he.j1)].append(he)
        total_edges += 1

    # 4. Exhaustive DFS over all canonical paths
    best_score: ScoreTuple = _NEG_INF_SCORE
    best_paths: list[tuple[_TransitionEdge, ...]] = []
    cur_path: list[_TransitionEdge] = []

    def _dfs(i: int, j: int, mode: int, acc_score: ScoreTuple) -> None:
        nonlocal best_score, best_paths
        if i == m and j == n:
            if acc_score > best_score:
                best_score = acc_score
                best_paths = [tuple(cur_path)]
            elif acc_score == best_score:
                best_paths.append(tuple(cur_path))
            return

        for e in edges_from.get((i, j), ()):
            if e.kind == "DEL":
                if mode == 2:
                    continue  # Canonical gap order forbids INS -> DEL
                pen = (0, 0, 0, 0, 0, -1) if mode == 0 else _ZERO_SCORE
                next_mode = 1
                step_sc = pen
            elif e.kind == "INS":
                pen = (0, 0, 0, 0, 0, -1) if mode != 2 else _ZERO_SCORE
                next_mode = 2
                step_sc = pen
            else:
                next_mode = 0
                step_sc = e.base_score
            cur_path.append(e)
            _dfs(e.i2, e.j2, next_mode, _add_score(acc_score, step_sc))
            cur_path.pop()

    _dfs(0, 0, 0, _ZERO_SCORE)
    solve_ms = (time.perf_counter() - t_start) * 1000.0
    return _aggregate_optimal_path_projections(
        prob=prob,
        opt_score=best_score,
        opt_paths=best_paths,
        ref_cum=ref_cum,
        cfg=cfg,
        n_candidate_edges=total_edges,
        homolog_align_ms=hom_ms,
        solve_ms=solve_ms,
    )


# ============================================================================
# Tier B: Fast Incremental-KMP + 3-Mode Forward-Backward Optimal DAG Solver
# ============================================================================


def _enumerate_periodic_subintervals_kmp(
    steps: Sequence[Step],
) -> dict[
    tuple[tuple[str, str], ...],
    list[tuple[int, int, int, tuple[tuple[str, str], ...]]],
]:
    """
    Enumerate primitive periods of all full-step sub-intervals `steps[s:e]` in
    `O(L^2)` total time via incremental KMP prefix tables from each start `s`,
    grouping `(s, e, copy_count, raw_unit)` by canonical unit `canonical_rotation(raw_unit)`.
    """
    n_st = len(steps)
    is_full = [_is_full_step(st) for st in steps]
    toks = [(st.node_id, st.orient) for st in steps]
    by_can_unit: dict[
        tuple[tuple[str, str], ...],
        list[tuple[int, int, int, tuple[tuple[str, str], ...]]],
    ] = collections.defaultdict(list)
    can_cache: dict[
        tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]
    ] = {}

    for s in range(n_st):
        if not is_full[s]:
            continue
        max_len = 0
        while s + max_len < n_st and is_full[s + max_len]:
            max_len += 1
        pi = [0] * max_len
        u1 = (toks[s],)
        by_can_unit[u1].append((s, s + 1, 1, u1))
        k = 0
        for off in range(1, max_len):
            tk = toks[s + off]
            while k > 0 and tk != toks[s + k]:
                k = pi[k - 1]
            if tk == toks[s + k]:
                k += 1
            pi[off] = k
            cur_len = off + 1
            p = cur_len - k
            if p < cur_len and cur_len % p == 0:
                raw_u = tuple(toks[s : s + p])
                copies = cur_len // p
            else:
                raw_u = tuple(toks[s : s + cur_len])
                copies = 1
            can_u = can_cache.get(raw_u)
            if can_u is None:
                can_u = canonical_rotation(raw_u)
                can_cache[raw_u] = can_u
            by_can_unit[can_u].append((s, s + cur_len, copies, raw_u))
    return by_can_unit


def solve_window_dag(
    prob: WindowProblem,
    config: ShadowSolverConfig | None = None,
) -> WindowSolveResult:
    """
    Tier B production-candidate local DAG solver:
    1. Enforces atomic window step/cell/edge budgets.
    2. Indexes periodic sub-intervals in O(m^2 + n^2) via incremental KMP and
       joins matching in-phase tandem arrays `R_B == R_Q`.
    3. Solves 3-mode canonical-gap DAG via forward + backward DP, extracts the
       exact optimal sub-DAG `G*`, and computes event-level ambiguity in
       polynomial time via exact path counting (plus direct path projection when
       `N_opt <= 64` for multi-edge merged DEL runs).
    """
    res, _ = _solve_window_dag_raw(prob, config)
    return res


def _solve_window_dag_raw(
    prob: WindowProblem,
    config: ShadowSolverConfig | None = None,
    *,
    min_hom_bp_override: int | None = None,
) -> tuple[WindowSolveResult, tuple[tuple[_TransitionEdge, ...], ...] | None]:
    """Solve `prob` via 3-mode DAG and also return enumerated optimal paths when complete."""
    cfg = config or ShadowSolverConfig()
    t_start = time.perf_counter()
    m = len(prob.ref_steps)
    n = len(prob.branch_steps)

    if m > cfg.dag_max_steps_per_side or n > cfg.dag_max_steps_per_side:
        return (
            WindowSolveResult(
                optimal_score=_ZERO_SCORE,
                n_optimal_paths=0,
                unambiguous_cnvs=(),
                ambiguous_cnv_loci=(),
                unambiguous_dels=(),
                has_del_ambiguity=False,
                ambiguous_del_alternatives=(),
                equal_copy_spans=(),
                replay_verified=False,
                single_consumption_verified=False,
                n_candidate_edges=0,
                homolog_align_ms=0.0,
                solve_ms=(time.perf_counter() - t_start) * 1000.0,
                fallback_reason=f"step_limit({m}x{n}>{cfg.dag_max_steps_per_side})",
            ),
            None,
        )
    if (m + 1) * (n + 1) > cfg.dag_max_state_cells:
        return (
            WindowSolveResult(
                optimal_score=_ZERO_SCORE,
                n_optimal_paths=0,
                unambiguous_cnvs=(),
                ambiguous_cnv_loci=(),
                unambiguous_dels=(),
                has_del_ambiguity=False,
                ambiguous_del_alternatives=(),
                equal_copy_spans=(),
                replay_verified=False,
                single_consumption_verified=False,
                n_candidate_edges=0,
                homolog_align_ms=0.0,
                solve_ms=(time.perf_counter() - t_start) * 1000.0,
                fallback_reason=f"cell_limit({(m + 1) * (n + 1)}>{cfg.dag_max_state_cells})",
            ),
            None,
        )

    ref_lens, ref_cum = _cum_bp_for_steps(prob.ref_steps, prob.nodes)
    cell_edges: list[list[_TransitionEdge]] = [
        [] for _ in range((m + 1) * (n + 1))
    ]
    n_cols = n + 1
    total_edges = 0

    def _add_e(e: _TransitionEdge) -> None:
        nonlocal total_edges
        cell_edges[e.i1 * n_cols + e.j1].append(e)
        total_edges += 1

    # 1. DEL & INS edges
    for i in range(m):
        for j in range(n + 1):
            _add_e(_TransitionEdge("DEL", i, i + 1, j, j, _ZERO_SCORE))
    for i in range(m + 1):
        for j in range(n):
            _add_e(_TransitionEdge("INS", i, i, j, j + 1, _ZERO_SCORE))

    # 2. Fast node-indexed STEP_MATCH & INV_STEP_MATCH edges
    q_by_nid: dict[str, list[tuple[int, str]]] = collections.defaultdict(list)
    for j, sq in enumerate(prob.branch_steps):
        if _is_full_step(sq):
            q_by_nid[sq.node_id].append((j, sq.orient))
    for i, sb in enumerate(prob.ref_steps):
        if not _is_full_step(sb):
            continue
        lb = ref_lens[i]
        for j, q_ori in q_by_nid.get(sb.node_id, ()):
            if sb.orient == q_ori:
                _add_e(
                    _TransitionEdge(
                        "STEP_MATCH",
                        i,
                        i + 1,
                        j,
                        j + 1,
                        (2 * lb, lb, 0, 0, 0, 0),
                    )
                )
            else:
                _add_e(
                    _TransitionEdge(
                        "INV_STEP_MATCH",
                        i,
                        i + 1,
                        j,
                        j + 1,
                        (0, 0, 2 * lb, 0, 0, 0),
                    )
                )

    # 3. Incremental-KMP periodic sub-interval join for TANDEM_CNV edges
    b_periods = _enumerate_periodic_subintervals_kmp(prob.ref_steps)
    q_periods = _enumerate_periodic_subintervals_kmp(prob.branch_steps)
    b_is_full = [_is_full_step(st) for st in prob.ref_steps]
    b_tok_list = [(st.node_id, st.orient) for st in prob.ref_steps]
    for can_u, b_occ_list in b_periods.items():
        q_occ_list = q_periods.get(can_u)
        if not q_occ_list:
            continue
        u_bp = _unit_bp_len(can_u, prob.nodes)
        unit_nids = {nid for nid, _ in can_u}
        p_u = len(can_u)
        first_b_u = m
        last_b_u = -1
        for ii, st_bi in enumerate(prob.ref_steps):
            if st_bi.node_id in unit_nids:
                if ii < first_b_u:
                    first_b_u = ii
                last_b_u = ii
        first_q_u = n
        last_q_u = -1
        for jj, st_qj in enumerate(prob.branch_steps):
            if st_qj.node_id in unit_nids:
                if jj < first_q_u:
                    first_q_u = jj
                last_q_u = jj

        for i1, i2, k_ref, raw_b in b_occ_list:
            if (
                i1 >= p_u
                and all(b_is_full[ii] for ii in range(i1 - p_u, i1))
                and tuple(b_tok_list[i1 - p_u : i1]) == raw_b
            ):
                continue
            if (
                i2 + p_u <= m
                and all(b_is_full[ii] for ii in range(i2, i2 + p_u))
                and tuple(b_tok_list[i2 : i2 + p_u]) == raw_b
            ):
                continue
            b_has_left = first_b_u < i1
            b_has_right = last_b_u >= i2
            for j1, j2, k_alt, raw_q in q_occ_list:
                if k_ref == k_alt or max(k_ref, k_alt) < 2:
                    continue
                if min(k_ref, k_alt) == 1 and raw_b != raw_q:
                    continue
                if not b_has_left and first_q_u < j1:
                    continue
                if not b_has_right and last_q_u >= j2:
                    continue
                r_shift = _find_rotation_shift(raw_b, raw_q)
                if r_shift < 0:
                    continue
                tot_u_bp = (k_ref + k_alt) * u_bp
                m_bp = min(k_ref, k_alt) * u_bp
                is_sv = abs(k_alt - k_ref) * u_bp >= cfg.min_sv_len
                _add_e(
                    _TransitionEdge(
                        kind="TANDEM_CNV",
                        i1=i1,
                        i2=i2,
                        j1=j1,
                        j2=j2,
                        base_score=(tot_u_bp, m_bp, 0, 0, tot_u_bp, -1),
                        unit_tokens=can_u,
                        unit_bp=u_bp,
                        k_ref=k_ref,
                        k_alt=k_alt,
                        rot_shift=r_shift,
                        is_sv_cnv=is_sv,
                    )
                )
                if total_edges > cfg.dag_max_edges:
                    return (
                        WindowSolveResult(
                            optimal_score=_ZERO_SCORE,
                            n_optimal_paths=0,
                            unambiguous_cnvs=(),
                            ambiguous_cnv_loci=(),
                            unambiguous_dels=(),
                            has_del_ambiguity=False,
                            ambiguous_del_alternatives=(),
                            equal_copy_spans=(),
                            replay_verified=False,
                            single_consumption_verified=False,
                            n_candidate_edges=total_edges,
                            homolog_align_ms=0.0,
                            solve_ms=(time.perf_counter() - t_start) * 1000.0,
                            fallback_reason=f"edge_limit(>{cfg.dag_max_edges})",
                        ),
                        None,
                    )

    # 4. Homologous block edges
    hom_edges, hom_ms, hom_fb = _compute_homolog_blocks(
        prob, ref_lens, ref_cum, cfg, min_hom_bp_override=min_hom_bp_override
    )
    if hom_fb is not None:
        return (
            WindowSolveResult(
                optimal_score=_ZERO_SCORE,
                n_optimal_paths=0,
                unambiguous_cnvs=(),
                ambiguous_cnv_loci=(),
                unambiguous_dels=(),
                has_del_ambiguity=False,
                ambiguous_del_alternatives=(),
                equal_copy_spans=(),
                replay_verified=False,
                single_consumption_verified=False,
                n_candidate_edges=total_edges,
                homolog_align_ms=hom_ms,
                solve_ms=(time.perf_counter() - t_start) * 1000.0,
                fallback_reason=hom_fb,
            ),
            None,
        )
    for he in hom_edges:
        _add_e(he)

    if total_edges > cfg.dag_max_edges:
        return (
            WindowSolveResult(
                optimal_score=_ZERO_SCORE,
                n_optimal_paths=0,
                unambiguous_cnvs=(),
                ambiguous_cnv_loci=(),
                unambiguous_dels=(),
                has_del_ambiguity=False,
                ambiguous_del_alternatives=(),
                equal_copy_spans=(),
                replay_verified=False,
                single_consumption_verified=False,
                n_candidate_edges=total_edges,
                homolog_align_ms=hom_ms,
                solve_ms=(time.perf_counter() - t_start) * 1000.0,
                fallback_reason=f"edge_limit({total_edges}>{cfg.dag_max_edges})",
            ),
            None,
        )

    # 5. Forward + Backward DP on 3-mode state space: vid = (i * (n+1) + j) * 3 + mode
    n_states = (m + 1) * (n + 1) * 3
    fwd: list[ScoreTuple] = [_NEG_INF_SCORE] * n_states
    fwd[0] = _ZERO_SCORE  # (0, 0, mode=0)

    def _mode_transition(
        mode: int, e: _TransitionEdge
    ) -> tuple[int, ScoreTuple] | None:
        if e.kind == "DEL":
            if mode == 2:
                return None
            sc = (0, 0, 0, 0, 0, -1) if mode == 0 else _ZERO_SCORE
            return 1, sc
        if e.kind == "INS":
            sc = (0, 0, 0, 0, 0, -1) if mode != 2 else _ZERO_SCORE
            return 2, sc
        return 0, e.base_score

    for i in range(m + 1):
        for j in range(n + 1):
            c_idx = i * n_cols + j
            e_list = cell_edges[c_idx]
            if not e_list:
                continue
            for mode in (0, 1, 2):
                u_id = c_idx * 3 + mode
                u_sc = fwd[u_id]
                if u_sc == _NEG_INF_SCORE:
                    continue
                for e in e_list:
                    mt = _mode_transition(mode, e)
                    if mt is None:
                        continue
                    next_mode, step_sc = mt
                    v_id = (e.i2 * n_cols + e.j2) * 3 + next_mode
                    cand_sc = _add_score(u_sc, step_sc)
                    if cand_sc > fwd[v_id]:
                        fwd[v_id] = cand_sc

    end_base = (m * n_cols + n) * 3
    opt_score = max(fwd[end_base], fwd[end_base + 1], fwd[end_base + 2])

    bwd: list[ScoreTuple] = [_NEG_INF_SCORE] * n_states
    for end_m in (0, 1, 2):
        if fwd[end_base + end_m] == opt_score:
            bwd[end_base + end_m] = _ZERO_SCORE

    for i in range(m, -1, -1):
        for j in range(n, -1, -1):
            c_idx = i * n_cols + j
            e_list = cell_edges[c_idx]
            if not e_list:
                continue
            for mode in (0, 1, 2):
                u_id = c_idx * 3 + mode
                if fwd[u_id] == _NEG_INF_SCORE:
                    continue
                best_b = bwd[u_id]
                for e in e_list:
                    mt = _mode_transition(mode, e)
                    if mt is None:
                        continue
                    next_mode, step_sc = mt
                    v_id = (e.i2 * n_cols + e.j2) * 3 + next_mode
                    if bwd[v_id] == _NEG_INF_SCORE:
                        continue
                    cand_b = _add_score(step_sc, bwd[v_id])
                    if cand_b > best_b:
                        best_b = cand_b
                bwd[u_id] = best_b

    # 6. Build Optimal Sub-DAG G* & count exact optimal paths
    opt_adj: dict[int, list[tuple[int, _TransitionEdge]]] = (
        collections.defaultdict(list)
    )
    ways_in = [0] * n_states
    ways_in[0] = 1
    for i in range(m + 1):
        for j in range(n + 1):
            c_idx = i * n_cols + j
            e_list = cell_edges[c_idx]
            for mode in (0, 1, 2):
                u_id = c_idx * 3 + mode
                if ways_in[u_id] == 0 or fwd[u_id] == _NEG_INF_SCORE:
                    continue
                for e in e_list:
                    mt = _mode_transition(mode, e)
                    if mt is None:
                        continue
                    next_mode, step_sc = mt
                    v_id = (e.i2 * n_cols + e.j2) * 3 + next_mode
                    if (
                        bwd[v_id] != _NEG_INF_SCORE
                        and _add_score(_add_score(fwd[u_id], step_sc), bwd[v_id])
                        == opt_score
                    ):
                        opt_adj[u_id].append((v_id, e))
                        ways_in[v_id] += ways_in[u_id]

    n_opt_paths = (
        ways_in[end_base] + ways_in[end_base + 1] + ways_in[end_base + 2]
    )
    assert n_opt_paths >= 1

    # Exact full-interval event projection across all optimal paths; if optimal-path
    # multiplicity exceeds `cfg.max_enumerated_optimal_paths`, return an atomic window
    # fallback rather than approximating DEL consensus by intersecting deleted steps
    # (which could fabricate an unsupported sub-interval DEL `[b, c)` from `[a, c)` vs `[b, d)`).
    if n_opt_paths > cfg.max_enumerated_optimal_paths:
        return (
            WindowSolveResult(
                optimal_score=opt_score,
                n_optimal_paths=n_opt_paths,
                unambiguous_cnvs=(),
                ambiguous_cnv_loci=(),
                unambiguous_dels=(),
                has_del_ambiguity=False,
                ambiguous_del_alternatives=(),
                equal_copy_spans=(),
                replay_verified=False,
                single_consumption_verified=False,
                n_candidate_edges=total_edges,
                homolog_align_ms=hom_ms,
                solve_ms=(time.perf_counter() - t_start) * 1000.0,
                fallback_reason=f"opt_path_limit({n_opt_paths}>{cfg.max_enumerated_optimal_paths})",
            ),
            None,
        )

    opt_paths: list[tuple[_TransitionEdge, ...]] = []
    stk_p: list[_TransitionEdge] = []

    def _collect_opt(u_id: int) -> None:
        if u_id in (end_base, end_base + 1, end_base + 2) and fwd[u_id] == opt_score:
            opt_paths.append(tuple(stk_p))
            return
        for v_id, edge_o in opt_adj.get(u_id, ()):
            stk_p.append(edge_o)
            _collect_opt(v_id)
            stk_p.pop()

    _collect_opt(0)
    solve_ms = (time.perf_counter() - t_start) * 1000.0
    res = _aggregate_optimal_path_projections(
        prob=prob,
        opt_score=opt_score,
        opt_paths=opt_paths,
        ref_cum=ref_cum,
        cfg=cfg,
        n_candidate_edges=total_edges,
        homolog_align_ms=hom_ms,
        solve_ms=solve_ms,
    )
    return res, tuple(opt_paths)


# ============================================================================
# Atomic Evidence-Competition Window Builder & Corpus Shadow Comparator
# ============================================================================


@dataclass(frozen=True, slots=True)
class CompetitionWindow:
    contig_idx: int
    hap_id: str
    src_path: str
    anc_l: int
    anc_r: int
    r_lo: int
    r_hi: int
    b_lo: int
    b_hi: int
    ref_steps: tuple[Step, ...]
    branch_steps: tuple[Step, ...]
    source_tdev_pairs: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class ShadowCNVEventSummary:
    r_lo: int
    r_hi: int
    ref_start: int
    ref_end: int
    unit_tokens: tuple[tuple[str, str], ...]
    k_ref: int
    genotypes: dict[str, str]


@dataclass(frozen=True, slots=True)
class ShadowDELEventSummary:
    ref_start: int
    ref_end: int
    genotypes: dict[str, str]


@dataclass(frozen=True, slots=True)
class ShadowEventDiff:
    kind: Literal["CNV", "DEL"]
    locus: tuple[int, int]
    unit_str: str
    category: str
    prod_summary: Any
    shadow_summary: Any


@dataclass(frozen=True, slots=True)
class WindowTelemetry:
    chrom: str
    hap_id: str
    anc_l: int
    anc_r: int
    ref_steps_len: int
    branch_steps_len: int
    n_candidate_edges: int
    n_optimal_paths: int
    homolog_align_ms: float
    solve_ms: float
    fallback_reason: str | None
    replay_verified: bool
    single_consumption_verified: bool
    oracle_checked: bool


@dataclass(frozen=True, slots=True)
class ShadowComparisonReport:
    chrom: str
    total_contigs: int
    total_windows: int
    solved_windows: int
    oracle_verified_windows: int
    fallback_windows: int
    events_in_fallback_windows: int
    all_replays_verified: bool
    all_single_consumption_verified: bool
    shadow_cnv_events: tuple[ShadowCNVEventSummary, ...]
    shadow_del_events: tuple[ShadowDELEventSummary, ...]
    cnv_diffs: tuple[ShadowEventDiff, ...]
    del_diffs: tuple[ShadowEventDiff, ...]
    window_telemetries: tuple[WindowTelemetry, ...]


def _extract_contig_windows_for_shadow(
    frag_idx: int,
    frag: PathFragment,
    graph: GFAGraph,
    config: BuildConfig,
    top_state_key: SubproblemStateKey,
) -> tuple[_ContigAnalysis, list[CompetitionWindow]]:
    """
    Run read-only Stage 4 normalization/LIS on `frag` and coalesce touching
    terminal deviations & boundary-absorbed main_chain anchors into atomic
    evidence-competition windows.
    """
    from panflat.linearizer import (
        _contig_covers_anchor_pair,
        _ContigAnalysis,
        _ContigFragMeta,
        _shares_canonical_tandem_unit,
        reanchor_deviation,
    )

    ref_steps = graph.ref_fragment.steps
    n_ref = len(ref_steps)
    inv_res = normalize_inversions_top_level(frag, graph, config)
    norm_frag = inv_res.normalized_fragment
    n_frag = len(norm_frag.steps)

    proj_anchors = project_steps_onto_backbone(norm_frag, graph)
    main_chain, lis_mh = compute_weighted_lis(proj_anchors)

    cov_ranks: set[int] = set()
    if isinstance(main_chain, LazyProjectedAnchorSequence):
        mc_r_list = main_chain.rank_in_b.tolist()
        mc_b_list = main_chain.branch_step_idx.tolist()
    else:
        mc_r_list = [anc.rank_in_b for anc in main_chain]
        mc_b_list = [anc.branch_step_idx for anc in main_chain]
    cov_ranks.update(mc_r_list)

    unnorm_ranges = inv_res.unnormalized_branch_ranges

    def _ov_unnorm(bs: int, be: int) -> bool:
        for us, ue in unnorm_ranges:
            if bs == be:
                if us <= bs <= ue:
                    return True
            elif max(bs, us) < min(be, ue):
                return True
        return False

    use_lazy_both = isinstance(norm_frag.steps, LazyStepTuple) and isinstance(
        ref_steps, LazyStepTuple
    )
    for k in range(len(mc_r_list) - 1):
        b_s = mc_b_list[k] + 1
        b_e = mc_b_list[k + 1]
        r_s = mc_r_list[k] + 1
        r_e = mc_r_list[k + 1]
        if b_e - b_s == r_e - r_s and not _ov_unnorm(b_s, b_e):
            eq_stretch = (
                bool(
                    np.array_equal(
                        norm_frag.steps._codes[b_s:b_e],  # type: ignore[union-attr]
                        ref_steps._codes[r_s:r_e],  # type: ignore[union-attr]
                    )
                )
                if use_lazy_both
                else tuple(norm_frag.steps[b_s:b_e])
                == tuple(ref_steps[r_s:r_e])
            )
            if eq_stretch:
                cov_ranks.update(range(mc_r_list[k], r_e + 1))

    unnorm_rank_spans: list[tuple[int, int]] = []
    unnorm_gap_spans: list[tuple[int, int]] = []
    norm_inv_rank_spans: list[tuple[int, int]] = []
    for ch in inv_res.chains:
        if not ch.normalized:
            unnorm_rank_spans.append((ch.rmin, ch.rmax))
        else:
            norm_inv_rank_spans.append((ch.rmin, ch.rmax))
    for k_u in range(len(mc_b_list) - 1):
        bs_u = mc_b_list[k_u] + 1
        be_u = mc_b_list[k_u + 1]
        if any(max(bs_u, us) < min(be_u, ue) for us, ue in unnorm_ranges):
            r_lo_u = mc_r_list[k_u]
            r_hi_u = mc_r_list[k_u + 1]
            if r_lo_u + 1 <= r_hi_u - 1:
                unnorm_rank_spans.append((r_lo_u + 1, r_hi_u - 1))
            else:
                unnorm_gap_spans.append((r_lo_u, r_hi_u))

    analysis = _ContigAnalysis(
        raw_fragment=_ContigFragMeta(hap_id=frag.hap_id, src_path=frag.src_path),
        lis_multi_hit=lis_mh,
        covered_ranks=cov_ranks,
        unnormalized_rank_spans=sorted(set(unnorm_rank_spans)),
        large_jump_rank_spans=[],
        node_visit_counts=compute_raw_visit_counts(norm_frag.steps),
        has_main_chain=bool(mc_r_list),
        contig_idx=frag_idx,
        normalized_inv_rank_spans=norm_inv_rank_spans,
        unnormalized_gap_spans=unnorm_gap_spans,
    )

    raw_devs = extract_deviations(
        fragment=norm_frag,
        main_chain=main_chain,
        backbone_steps=ref_steps,
        is_top_level=True,
        lo=0,
        hi=n_ref,
        unnormalized_branch_ranges=unnorm_ranges,
        all_projected_anchors=proj_anchors,
    )

    tdevs: list[tuple[int, int, DeviationSegment]] = []
    for dev in raw_devs:
        if dev.is_unanchored_start or dev.is_unanchored_end:
            continue
        ra = int(dev.left_anchor_rank)
        rb = int(dev.right_anchor_rank)
        span_bp = graph.ref_step_ranges[rb][0] - graph.ref_step_ranges[ra][1]
        if span_bp > config.max_jump:
            analysis.large_jump_rank_spans.append((ra, rb))
            continue
        if (
            ra + 1 < rb
            and bool(dev.branch_steps)
            and not _shares_canonical_tandem_unit(
                ref_steps[ra + 1 : rb], dev.branch_steps
            )
        ):
            sub_devs = reanchor_deviation(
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
            sub_devs = [dev]

        for sdev in sub_devs:
            ta = int(sdev.left_anchor_rank)
            tb = int(sdev.right_anchor_rank)
            t_bp = graph.ref_step_ranges[tb][0] - graph.ref_step_ranges[ta][1]
            if t_bp > config.max_jump:
                analysis.large_jump_rank_spans.append((ta, tb))
                continue
            tdevs.append((ta, tb, sdev))

    if not tdevs:
        return analysis, []

    tdevs.sort(key=lambda x: (x[0], x[1]))

    # Build rank -> frag_idx lookup for covered anchors
    rank_to_b: dict[int, int] = dict(zip(mc_r_list, mc_b_list))
    for ta, tb, td in tdevs:
        if 0 < td.branch_start_idx <= n_frag:
            rank_to_b.setdefault(ta, td.branch_start_idx - 1)
        if 0 <= td.branch_end_idx < n_frag:
            rank_to_b.setdefault(tb, td.branch_end_idx)
    sorted_known_r = sorted(rank_to_b.keys())

    def _frag_idx_of_rank(r: int) -> int:
        if r not in analysis.covered_ranks:
            return -1
        if r in rank_to_b:
            return rank_to_b[r]
        pos = bisect.bisect_left(sorted_known_r, r)
        if 0 < pos < len(sorted_known_r):
            rp = sorted_known_r[pos - 1]
            cb = rank_to_b[rp] + (r - rp)
            if 0 <= cb < n_frag and norm_frag.steps[cb].token == ref_steps[r].token:
                return cb
        return -1

    def _inv_boundary_between(anc_l_cand: int, r_lo_cand: int, r_hi_cand: int, anc_r_cand: int) -> bool:
        return any(
            max(r_lo_cand, n_lo) <= min(r_hi_cand - 1, n_hi)
            and not (n_lo <= anc_l_cand and anc_r_cand <= n_hi)
            for n_lo, n_hi in analysis.normalized_inv_rank_spans
        )

    # Start each atomic window from one tdev: [anc_l, anc_r, b_lo, b_hi, pairs]
    # where ref slice is ref_steps[anc_l + 1 : anc_r] and branch slice is norm_frag.steps[b_lo : b_hi]
    win_list: list[list[Any]] = [
        [ta, tb, td.branch_start_idx, td.branch_end_idx, [(ta, tb)]]
        for ta, tb, td in tdevs
    ]

    # Fixed-point coalescing & boundary-anchor relaxation
    changed = True
    while changed:
        changed = False
        idx_w = 0
        while idx_w < len(win_list):
            anc_l_w, anc_r_w, b_lo_w, b_hi_w, pairs_w = win_list[idx_w]
            q_nids = {
                norm_frag.steps[jj].node_id for jj in range(b_lo_w, b_hi_w)
            }

            # Try expanding left across anchor `anc_l_w` if `ref_steps[anc_l_w].node_id` is in `q_nids`
            if anc_l_w >= 1 and ref_steps[anc_l_w].node_id in q_nids:
                if idx_w > 0 and win_list[idx_w - 1][1] == anc_l_w:
                    prev_w = win_list[idx_w - 1]
                    new_l = prev_w[0]
                    new_blo = prev_w[2]
                    if (
                        _contig_covers_anchor_pair(analysis, new_l, anc_r_w)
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
                            prev_w[4] + pairs_w,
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
                            pairs_w,
                        ]
                        changed = True
                        continue

            # Try expanding right across anchor `anc_r_w` if `ref_steps[anc_r_w].node_id` is in `q_nids`
            if anc_r_w <= n_ref - 2 and ref_steps[anc_r_w].node_id in q_nids:
                if idx_w + 1 < len(win_list) and win_list[idx_w + 1][0] == anc_r_w:
                    next_w = win_list[idx_w + 1]
                    new_r = next_w[1]
                    new_bhi = next_w[3]
                    if (
                        _contig_covers_anchor_pair(analysis, anc_l_w, new_r)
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
                            pairs_w + next_w[4],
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
                            pairs_w,
                        ]
                        changed = True
                        continue

            idx_w += 1

    out_windows: list[CompetitionWindow] = []
    for anc_l_w, anc_r_w, b_lo_w, b_hi_w, pairs_w in win_list:
        r_lo_w = anc_l_w + 1
        r_hi_w = anc_r_w
        r_slice = tuple(ref_steps[r_lo_w:r_hi_w])
        b_slice = tuple(norm_frag.steps[b_lo_w:b_hi_w])
        if not r_slice and not b_slice:
            continue
        out_windows.append(
            CompetitionWindow(
                contig_idx=frag_idx,
                hap_id=frag.hap_id,
                src_path=frag.src_path,
                anc_l=anc_l_w,
                anc_r=anc_r_w,
                r_lo=r_lo_w,
                r_hi=r_hi_w,
                b_lo=b_lo_w,
                b_hi=b_hi_w,
                ref_steps=r_slice,
                branch_steps=b_slice,
                source_tdev_pairs=tuple(pairs_w),
            )
        )
    return analysis, out_windows


def run_shadow_comparison_on_graph(
    graph: GFAGraph,
    config: BuildConfig,
    *,
    prod_result: ChromosomeBuildResult | None = None,
    solver_config: ShadowSolverConfig | None = None,
) -> ShadowComparisonReport:
    """
    Execute the independent Step 1 Shadow Solver across all normal fragments of
    `graph` without altering `prod_result`, verify small windows against the
    exhaustive brute-force oracle, aggregate multi-sample CNV & DEL calls, and
    classify any differences against production Stage 6c/6d.
    """
    from panflat.linearizer import (
        SubproblemStateKey,
        _contig_covers_anchor_pair,
        _resolve_haplotype_genotypes,
        make_provenance_key,
        orient_contig_top_level,
        run_chromosome_pipeline,
    )

    prod = (
        prod_result
        if prod_result is not None
        else run_chromosome_pipeline(graph, config)
    )
    scfg = solver_config or ShadowSolverConfig(
        min_sv_len=config.min_sv_len,
        cluster_id=config.cluster_id,
        cluster_win_id=config.cluster_win_id,
    )

    raw_regions, _ = delimit_centromere_regions(graph, config)
    regions = [
        replace(
            reg,
            region_id=(
                reg.region_id
                if reg.region_id.startswith(f"{graph.ref_chrom}_")
                else f"{graph.ref_chrom}_{reg.region_id}"
            ),
        )
        for reg in raw_regions
    ]
    alt_sorted = sorted(
        graph.alt_fragments,
        key=lambda f: (f.hap_id, f.src_path, f.base_offset),
    )
    oriented = [orient_contig_top_level(f, graph) for f in alt_sorted]
    partition = partition_fragments_by_centromere(
        oriented, regions, graph, config
    )
    _ = process_centromere_regions(partition, graph, config)
    normal_frags = sorted(
        partition.normal_fragments,
        key=lambda f: (
            f.hap_id,
            f.src_path,
            f.provenance[0].src_start if f.provenance else f.base_offset,
            f.provenance[-1].src_end if f.provenance else f.base_offset,
        ),
    )

    n_ref = len(graph.ref_fragment.steps)
    ref_hap_id = graph.ref_fragment.hap_id
    top_state_key = SubproblemStateKey(
        b_id=(("REF", 0, n_ref, "+"),),
        lo=0,
        hi=n_ref,
        has_logical_start=False,
        has_logical_end=False,
        m_key=tuple(
            make_provenance_key(f.provenance)
            for f in normal_frags
            if f.provenance
        ),
    )

    analyses: list[_ContigAnalysis] = []
    contigs_by_hap: dict[str, list[_ContigAnalysis]] = collections.defaultdict(
        list
    )
    windows_by_contig: dict[int, list[CompetitionWindow]] = (
        collections.defaultdict(list)
    )
    solved_by_win_key: dict[tuple[int, int, int], WindowSolveResult] = {}
    telemetries: list[WindowTelemetry] = []

    total_windows = 0
    solved_windows = 0
    oracle_verified_windows = 0
    fallback_windows = 0
    all_replays_ok = True
    all_single_ok = True

    active_cnv_meta: dict[CNVLocusKey, tuple[int, int]] = {}  # (k_ref, unit_bp)
    contig_cnv_obs: dict[tuple[int, CNVLocusKey], set[int | Literal["."]]] = (
        collections.defaultdict(set)
    )
    contig_eq_spans: dict[
        int, set[tuple[int, int, tuple[tuple[str, str], ...], int]]
    ] = collections.defaultdict(set)
    del_carriers_by_iv: dict[tuple[int, int], set[int]] = (
        collections.defaultdict(set)
    )
    del_outer_anchors_by_iv: dict[tuple[int, int], list[tuple[int, int]]] = (
        collections.defaultdict(list)
    )
    non_preserved_bp_by_contig: dict[int, list[tuple[int, int]]] = (
        collections.defaultdict(list)
    )
    matched_win_ranks_by_contig: dict[int, set[int]] = collections.defaultdict(
        set
    )
    fallback_ref_spans_by_contig: dict[int, list[tuple[int, int]]] = (
        collections.defaultdict(list)
    )
    fallback_ref_spans: list[tuple[int, int]] = []

    for f_idx, frag in enumerate(normal_frags):
        ca, c_wins = _extract_contig_windows_for_shadow(
            f_idx, frag, graph, config, top_state_key
        )
        analyses.append(ca)
        contigs_by_hap[frag.hap_id].append(ca)
        windows_by_contig[f_idx] = c_wins
        for n_lo_inv, n_hi_inv in ca.normalized_inv_rank_spans:
            inv_s_bp = graph.ref_step_ranges[n_lo_inv][0]
            inv_e_bp = graph.ref_step_ranges[n_hi_inv][1]
            if (inv_e_bp - inv_s_bp) >= config.min_sv_len:
                non_preserved_bp_by_contig[f_idx].append((inv_s_bp, inv_e_bp))

        for w in c_wins:
            total_windows += 1
            ref_bp_off = graph.ref_step_ranges[w.anc_l][1]
            prob = WindowProblem(
                ref_steps=w.ref_steps,
                branch_steps=w.branch_steps,
                nodes=graph.nodes,
                ref_rank_offset=w.r_lo,
                ref_bp_offset=ref_bp_off,
            )
            res = solve_window_dag(prob, scfg)
            oracle_checked = False
            if res.fallback_reason is not None:
                fallback_windows += 1
                fb_s = graph.ref_step_ranges[w.anc_l][1]
                fb_e = graph.ref_step_ranges[w.anc_r][0]
                fallback_ref_spans.append((fb_s, fb_e))
                fallback_ref_spans_by_contig[f_idx].append((fb_s, fb_e))
            else:
                solved_windows += 1
                if not res.replay_verified:
                    all_replays_ok = False
                if not res.single_consumption_verified:
                    all_single_ok = False
                if (
                    scfg.verify_small_windows_with_oracle
                    and len(w.ref_steps) <= scfg.exhaustive_max_steps
                    and len(w.branch_steps) <= scfg.exhaustive_max_steps
                ):
                    ex_res = solve_window_exhaustive_oracle(prob, scfg)
                    assert res.optimal_score == ex_res.optimal_score
                    assert res.unambiguous_cnvs == ex_res.unambiguous_cnvs
                    assert res.ambiguous_cnv_loci == ex_res.ambiguous_cnv_loci
                    assert res.unambiguous_dels == ex_res.unambiguous_dels
                    assert res.has_del_ambiguity == ex_res.has_del_ambiguity
                    oracle_checked = True
                    oracle_verified_windows += 1

                solved_by_win_key[(f_idx, w.anc_l, w.anc_r)] = res
                contig_eq_spans[f_idx].update(res.equal_copy_spans)
                non_preserved_bp_by_contig[f_idx].extend(
                    res.non_preserved_ref_bp_ivs
                )
                matched_win_ranks_by_contig[f_idx].update(
                    res.matched_1to1_ranks
                )

                for c_obs in res.unambiguous_cnvs:
                    ckey: CNVLocusKey = (
                        c_obs.r_lo,
                        c_obs.r_hi,
                        c_obs.unit_tokens,
                    )
                    contig_cnv_obs[(f_idx, ckey)].add(c_obs.k_alt)
                    if c_obs.is_sv_cnv:
                        active_cnv_meta[ckey] = (c_obs.k_ref, c_obs.unit_bp)
                for sub_obs in res.subthreshold_cnvs:
                    sub_key: CNVLocusKey = (
                        sub_obs.r_lo,
                        sub_obs.r_hi,
                        sub_obs.unit_tokens,
                    )
                    contig_cnv_obs[(f_idx, sub_key)].add(sub_obs.k_alt)
                for amb_key in res.ambiguous_cnv_loci:
                    contig_cnv_obs[(f_idx, amb_key)].add(".")

                for ds, de in res.unambiguous_dels:
                    del_carriers_by_iv[(ds, de)].add(f_idx)
                    del_outer_anchors_by_iv[(ds, de)].append((w.anc_l, w.anc_r))

            telemetries.append(
                WindowTelemetry(
                    chrom=graph.ref_chrom,
                    hap_id=frag.hap_id,
                    anc_l=w.anc_l,
                    anc_r=w.anc_r,
                    ref_steps_len=len(w.ref_steps),
                    branch_steps_len=len(w.branch_steps),
                    n_candidate_edges=res.n_candidate_edges,
                    n_optimal_paths=res.n_optimal_paths,
                    homolog_align_ms=res.homolog_align_ms,
                    solve_ms=res.solve_ms,
                    fallback_reason=res.fallback_reason,
                    replay_verified=res.replay_verified,
                    single_consumption_verified=res.single_consumption_verified,
                    oracle_checked=oracle_checked,
                )
            )

    # Count production DEL/CNV events overlapping fallback windows
    events_in_fb = 0
    if fallback_ref_spans:
        for pev in prod.sv_events:
            if pev.event_type in ("CNV", "DEL"):
                if any(
                    max(pev.ref_start, fs) < min(pev.ref_end, fe)
                    or (pev.ref_start == fs and pev.ref_end == fe)
                    for fs, fe in fallback_ref_spans
                ):
                    events_in_fb += 1

    sorted_cov_cache_sh: dict[int, list[int]] = {}

    def _nearest_flanks(
        ca_i: _ContigAnalysis, want_l: int, want_r: int
    ) -> tuple[int, int] | None:
        cov = ca_i.covered_ranks
        if want_l in cov and want_r in cov:
            return want_l, want_r
        if isinstance(cov, CompactRankSet):
            if not cov or cov._min_val > want_l or cov._max_val < want_r:
                return None
            mask = cov._mask
            nm = int(mask.shape[0])
            cl = min(want_l, nm - 1)
            while cl >= 0 and not bool(mask[cl]):
                cl -= 1
            if cl < 0:
                return None
            cr = max(0, want_r)
            while cr < nm and not bool(mask[cr]):
                cr += 1
            if cr >= nm:
                return None
            return cl, cr
        s_cov = sorted_cov_cache_sh.get(ca_i.contig_idx)
        if s_cov is None:
            s_cov = sorted(cov)
            sorted_cov_cache_sh[ca_i.contig_idx] = s_cov
        if not s_cov or s_cov[0] > want_l or s_cov[-1] < want_r:
            return None
        il = bisect.bisect_right(s_cov, want_l) - 1
        ir = bisect.bisect_left(s_cov, want_r)
        if il < 0 or ir >= len(s_cov):
            return None
        return s_cov[il], s_cov[ir]

    # Resolve multi-sample shadow CNV events
    shadow_cnvs: list[ShadowCNVEventSummary] = []
    for ckey in sorted(active_cnv_meta.keys()):
        r_lo_c, r_hi_c, u_toks_c = ckey
        k_ref_c, _ = active_cnv_meta[ckey]
        outer_a = r_lo_c - 1
        outer_b = r_hi_c
        calls_by_hap: dict[str, list[str]] = collections.defaultdict(list)
        for hap_id, ca_list in contigs_by_hap.items():
            for ca in ca_list:
                obs_set = contig_cnv_obs.get((ca.contig_idx, ckey))
                if obs_set:
                    if "." not in obs_set and len(obs_set) == 1:
                        calls_by_hap[hap_id].append(str(next(iter(obs_set))))
                    else:
                        calls_by_hap[hap_id].append(".")
                    continue
                if (
                    r_lo_c,
                    r_hi_c,
                    u_toks_c,
                    k_ref_c,
                ) in contig_eq_spans.get(ca.contig_idx, ()):
                    calls_by_hap[hap_id].append(str(k_ref_c))
                    continue

                # Check if any competition window on this contig overlapped [r_lo_c, r_hi_c)
                c_wins = windows_by_contig.get(ca.contig_idx, ())
                ov_wins = [
                    w
                    for w in c_wins
                    if max(w.r_lo, r_lo_c) < min(w.r_hi, r_hi_c)
                    or (w.r_lo == w.r_hi and r_lo_c < w.r_lo < r_hi_c)
                ]
                unit_nids_c = {nid for nid, _ in u_toks_c}
                ov_conflict = False
                for ow in ov_wins:
                    ores = solved_by_win_key.get(
                        (ca.contig_idx, ow.anc_l, ow.anc_r)
                    )
                    if ores is None:
                        ov_conflict = True
                        break
                    if any(
                        r_lo_c < r_ins < r_hi_c
                        for r_ins in ores.internal_ins_ranks
                    ):
                        ov_conflict = True
                        break
                    if not unit_nids_c.isdisjoint(ores.unmatched_ins_node_ids):
                        ov_conflict = True
                        break
                if ov_conflict:
                    calls_by_hap[hap_id].append(".")
                    continue

                fl = _nearest_flanks(ca, outer_a, outer_b)
                win_matched_set = matched_win_ranks_by_contig.get(
                    ca.contig_idx, set()
                )
                if (
                    fl is not None
                    and all(
                        (r in ca.covered_ranks or r in win_matched_set)
                        for r in range(r_lo_c, r_hi_c)
                    )
                    and _contig_covers_anchor_pair(ca, fl[0], fl[1])
                    and not any(
                        max(r_lo_c, n_lo) <= min(r_hi_c - 1, n_hi)
                        and not (n_lo <= fl[0] and fl[1] <= n_hi)
                        for n_lo, n_hi in ca.normalized_inv_rank_spans
                    )
                ):
                    calls_by_hap[hap_id].append(str(k_ref_c))
                else:
                    calls_by_hap[hap_id].append(".")

        gt_c = _resolve_haplotype_genotypes(
            graph.all_haplotypes, ref_hap_id, str(k_ref_c), calls_by_hap
        )
        shadow_cnvs.append(
            ShadowCNVEventSummary(
                r_lo=r_lo_c,
                r_hi=r_hi_c,
                ref_start=graph.ref_step_ranges[r_lo_c][0],
                ref_end=graph.ref_step_ranges[r_hi_c - 1][1],
                unit_tokens=u_toks_c,
                k_ref=k_ref_c,
                genotypes=gt_c,
            )
        )

    ref_step_ends = [rng[1] for rng in graph.ref_step_ranges]
    ref_step_starts = [rng[0] for rng in graph.ref_step_ranges]

    # The non-preserved union covers all optimal projections. Unsolved windows
    # remain guarded separately by fallback_ref_spans_by_contig.
    # Resolve multi-sample shadow DEL events
    shadow_dels: list[ShadowDELEventSummary] = []
    for (ds, de), carrier_cids in sorted(del_carriers_by_iv.items()):
        d_lo = min(
            max(0, bisect.bisect_right(ref_step_ends, ds)),
            max(0, n_ref - 1),
        )
        d_hi = max(
            d_lo + 1,
            min(n_ref, bisect.bisect_left(ref_step_starts, de)),
        )
        want_da = max(0, d_lo - 1)
        want_db = min(n_ref - 1, d_hi)
        d_calls: dict[str, list[str]] = collections.defaultdict(list)
        for hap_id, ca_list in contigs_by_hap.items():
            for ca in ca_list:
                if ca.contig_idx in carrier_cids:
                    d_calls[hap_id].append("1")
                elif any(
                    max(ds, ns0) < min(de, ne0)
                    for ns0, ne0 in non_preserved_bp_by_contig.get(
                        ca.contig_idx, ()
                    )
                ) or any(
                    max(ds, fbs0) < min(de, fbe0)
                    for fbs0, fbe0 in fallback_ref_spans_by_contig.get(
                        ca.contig_idx, ()
                    )
                ):
                    d_calls[hap_id].append(".")
                else:
                    fl_d = _nearest_flanks(ca, want_da, want_db)
                    if fl_d is not None and _contig_covers_anchor_pair(
                        ca, fl_d[0], fl_d[1]
                    ):
                        d_calls[hap_id].append("0")
                    else:
                        d_calls[hap_id].append(".")
        gt_d = _resolve_haplotype_genotypes(
            graph.all_haplotypes, ref_hap_id, "0", d_calls
        )
        shadow_dels.append(
            ShadowDELEventSummary(ref_start=ds, ref_end=de, genotypes=gt_d)
        )

    # Compare against production CNV & DEL events (only when 0 fallback windows)
    prod_cnv_map: dict[tuple[int, int, str], dict[str, str]] = {}
    prod_del_list_map: dict[tuple[int, int], list[dict[str, str]]] = (
        collections.defaultdict(list)
    )
    for pev in prod.sv_events:
        if pev.event_type == "CNV":
            u_str = ""
            if "unit=" in pev.alleles_str and ",k_ref=" in pev.alleles_str:
                u_str = pev.alleles_str.split("unit=", 1)[1].split(
                    ",k_ref=", 1
                )[0]
            prod_cnv_map[(pev.ref_start, pev.ref_end, u_str)] = dict(
                pev.genotypes
            )
        elif pev.event_type == "DEL":
            prod_del_list_map[(pev.ref_start, pev.ref_end)].append(
                dict(pev.genotypes)
            )

    shad_cnv_map: dict[tuple[int, int, str], dict[str, str]] = {
        (
            sc.ref_start,
            sc.ref_end,
            ",".join(f"{nid}{o}" for nid, o in sc.unit_tokens),
        ): dict(sc.genotypes)
        for sc in shadow_cnvs
    }
    shad_del_map: dict[tuple[int, int], dict[str, str]] = {
        (sd.ref_start, sd.ref_end): dict(sd.genotypes) for sd in shadow_dels
    }

    cnv_diffs: list[ShadowEventDiff] = []
    del_diffs: list[ShadowEventDiff] = []
    if fallback_windows == 0:
        for c_k in sorted(set(prod_cnv_map.keys()) | set(shad_cnv_map.keys())):
            p_gt = prod_cnv_map.get(c_k)
            s_gt = shad_cnv_map.get(c_k)
            if p_gt != s_gt:
                cat = (
                    "shadow_only_subinterval_cnv"
                    if p_gt is None
                    else (
                        "prod_only_cnv"
                        if s_gt is None
                        else "cnv_genotype_diff"
                    )
                )
                cnv_diffs.append(
                    ShadowEventDiff(
                        kind="CNV",
                        locus=(c_k[0], c_k[1]),
                        unit_str=c_k[2],
                        category=cat,
                        prod_summary=p_gt,
                        shadow_summary=s_gt,
                    )
                )

        for d_k in sorted(
            set(prod_del_list_map.keys()) | set(shad_del_map.keys())
        ):
            p_dlist = prod_del_list_map.get(d_k)
            s_dgt = shad_del_map.get(d_k)
            if p_dlist is not None and len(p_dlist) > 1:
                del_diffs.append(
                    ShadowEventDiff(
                        kind="DEL",
                        locus=d_k,
                        unit_str="",
                        category="prod_duplicate_del_rows_merged",
                        prod_summary=p_dlist,
                        shadow_summary=s_dgt,
                    )
                )
            else:
                p_dgt = p_dlist[0] if p_dlist else None
                if p_dgt != s_dgt:
                    cat_d = (
                        "prod_del_reclassified_as_cnv_or_ambig"
                        if s_dgt is None
                        else (
                            "shadow_only_del"
                            if p_dgt is None
                            else "del_genotype_diff"
                        )
                    )
                    del_diffs.append(
                        ShadowEventDiff(
                            kind="DEL",
                            locus=d_k,
                            unit_str="",
                            category=cat_d,
                            prod_summary=p_dgt,
                            shadow_summary=s_dgt,
                        )
                    )

    return ShadowComparisonReport(
        chrom=graph.ref_chrom,
        total_contigs=len(normal_frags),
        total_windows=total_windows,
        solved_windows=solved_windows,
        oracle_verified_windows=oracle_verified_windows,
        fallback_windows=fallback_windows,
        events_in_fallback_windows=events_in_fb,
        all_replays_verified=all_replays_ok,
        all_single_consumption_verified=all_single_ok,
        shadow_cnv_events=tuple(shadow_cnvs),
        shadow_del_events=tuple(shadow_dels),
        cnv_diffs=tuple(cnv_diffs),
        del_diffs=tuple(del_diffs),
        window_telemetries=tuple(telemetries),
    )
