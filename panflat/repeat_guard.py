"""Shared repeat-guard, partial-node slicing, mappy 50bp reference subtraction, and 4-criterion similarity clustering primitives (§3.6.3, §3.6.6, §3.8.4-B, §3.8.4-C)."""

from __future__ import annotations

import bisect
import collections
import functools
import math
import re
from typing import Any, Literal, Mapping, Sequence

import edlib
import mappy
import numpy as np

from panflat.edlib_similarity import (
    EDLIB_MAX_LEN,
    _EDLIB_MIN_ALIGNED_CORE,
    _check_edlib_criterion1_unique,
    _coalesce_ops,
    _edlib_core_max_ed,
    _evaluate_edlib_similarity_branch,
    _has_distinct_edlib_del_split_copy,
    _has_distinct_edlib_indel_copy2,
    parse_edlib_cigar_to_ops,
)
from panflat.gfa_io import revcomp
from panflat.models import (
    InputContractError,
    LazyProvenanceTuple,
    Step,
    StepProvenance,
)

__all__ = [
    "EDLIB_MAX_LEN",
    "REF_SUB_BLOCK_SIZE",
    "REF_SUB_MIN_ALIGNED_RATIO",
    "REF_SUB_MIN_IDENTITY",
    "REPEAT_KMER_SIZE",
    "REPEAT_MIN_SEQ_LEN",
    "REPEAT_SINGLETON_THRESHOLD",
    "REPEAT_VALID_POS_RATIO",
    "REPEAT_WINDOW_SIZE",
    "REPEAT_WINDOW_STEP",
    "_check_similarity_merge_with_span",
    "_evaluate_mappy_hits_on_blocks",
    "_has_distinct_edlib_del_split_copy",
    "_make_short_mappy_aligner",
    "_repeat_mask_intervals_cached",
    "check_similarity_merge",
    "complement_intervals",
    "covered_ref_intervals_from_branch",
    "merge_contiguous_provenance",
    "merge_intervals",
    "parse_cs_to_query_ops",
    "parse_edlib_cigar_to_ops",
    "repeat_mask_intervals",
    "slice_candidate_by_intervals",
    "subtract_intervals",
    "subtract_reference_intervals_mappy",
]

# Fixed initial screening constants (§3.8.4-C item 8, reported in summary.tsv)
REPEAT_MIN_SEQ_LEN: int = 500
REPEAT_WINDOW_SIZE: int = 1000
REPEAT_WINDOW_STEP: int = 500
REPEAT_KMER_SIZE: int = 15
REPEAT_VALID_POS_RATIO: float = 0.90
REPEAT_SINGLETON_THRESHOLD: float = 0.30

REF_SUB_BLOCK_SIZE: int = 50
REF_SUB_MIN_ALIGNED_RATIO: float = 0.90
REF_SUB_MIN_IDENTITY: float = 0.85


_BASE_LUT = np.full(256, 4, dtype=np.uint8)
_BASE_LUT[ord("A")] = 0
_BASE_LUT[ord("a")] = 0
_BASE_LUT[ord("C")] = 1
_BASE_LUT[ord("c")] = 1
_BASE_LUT[ord("G")] = 2
_BASE_LUT[ord("g")] = 2
_BASE_LUT[ord("T")] = 3
_BASE_LUT[ord("t")] = 3

_CS_TOKEN_RE = re.compile(
    r":([0-9]+)|=([ACGTNacgtn]+)|\*([acgtn][acgtn])|\+([acgtn]+)|-([acgtn]+)|~[acgtn]{2}([0-9]+)[acgtn]{2}"
)

def merge_intervals(intervals: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """
    Sort and merge overlapping or adjacent half-open intervals `[start, end)`.
    Empty intervals (`start >= end`) are discarded.
    """
    valid = [(int(s), int(e)) for s, e in intervals if s < e]
    if not valid:
        return []
    valid.sort(key=lambda iv: (iv[0], iv[1]))
    merged: list[tuple[int, int]] = [valid[0]]
    for s, e in valid[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            if e > prev_e:
                merged[-1] = (prev_s, e)
        else:
            merged.append((s, e))
    return merged


def complement_intervals(
    total_len: int,
    masked_intervals: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    """
    Return maximal contiguous unmasked intervals in `[0, total_len)` after removing
    `masked_intervals`.
    """
    if total_len <= 0:
        return []
    clamped = [
        (max(0, s), min(total_len, e))
        for s, e in masked_intervals
        if max(0, s) < min(total_len, e)
    ]
    merged_mask = merge_intervals(clamped)
    if not merged_mask:
        return [(0, total_len)]
    unmasked: list[tuple[int, int]] = []
    cursor = 0
    for s, e in merged_mask:
        if cursor < s:
            unmasked.append((cursor, s))
        cursor = max(cursor, e)
    if cursor < total_len:
        unmasked.append((cursor, total_len))
    return unmasked


def subtract_intervals(
    base_intervals: Sequence[tuple[int, int]],
    remove_intervals: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    """
    Compute `(union of base_intervals) \\ (union of remove_intervals)` as sorted
    disjoint half-open intervals.
    """
    merged_base = merge_intervals(base_intervals)
    if not merged_base:
        return []
    merged_rem = merge_intervals(remove_intervals)
    if not merged_rem:
        return merged_base

    result: list[tuple[int, int]] = []
    for b_s, b_e in merged_base:
        cur_s = b_s
        for r_s, r_e in merged_rem:
            if r_e <= cur_s:
                continue
            if r_s >= b_e:
                break
            if r_s > cur_s:
                result.append((cur_s, min(b_e, r_s)))
            cur_s = max(cur_s, r_e)
            if cur_s >= b_e:
                break
        if cur_s < b_e:
            result.append((cur_s, b_e))
    return result


def merge_contiguous_provenance(
    provenance: Sequence[StepProvenance],
    sub_seq: str | None = None,
) -> list[tuple[StepProvenance, str]]:
    """
    Merge adjacent `StepProvenance` entries that belong to the same `(src_hap, src_path, src_strand)`
    and are contiguous on the original unflipped path (`prev.src_end == curr.src_start` for `+`,
    or `prev.src_start == curr.src_end` for `-`).
    """
    if isinstance(provenance, LazyProvenanceTuple):
        runs = provenance.merged_runs()
        if not runs:
            return []
        seq_str = sub_seq if sub_seq is not None else ""
        total_prov_len = runs[-1][2]
        has_seq = len(seq_str) == total_prov_len
        if has_seq:
            return [(prov, seq_str[s_bp:e_bp]) for prov, s_bp, e_bp in runs]
        return [(prov, "") for prov, _, _ in runs]

    if not provenance:
        return []
    seq_str = sub_seq if sub_seq is not None else ""
    total_prov_len = sum(p.length for p in provenance)
    has_seq = len(seq_str) == total_prov_len

    merged: list[tuple[StepProvenance, str]] = []
    offset = 0
    for prov in provenance:
        plen = prov.length
        p_seq = seq_str[offset : offset + plen] if has_seq else ""
        offset += plen
        if not merged:
            merged.append((prov, p_seq))
            continue
        prev_prov, prev_seq = merged[-1]
        if (
            prev_prov.src_hap == prov.src_hap
            and prev_prov.src_path == prov.src_path
            and prev_prov.src_strand == prov.src_strand
        ):
            if prev_prov.src_strand == "+" and prev_prov.src_end == prov.src_start:
                merged[-1] = (
                    StepProvenance(
                        src_hap=prev_prov.src_hap,
                        src_path=prev_prov.src_path,
                        src_start=prev_prov.src_start,
                        src_end=prov.src_end,
                        src_strand="+",
                    ),
                    prev_seq + p_seq,
                )
                continue
            if prev_prov.src_strand == "-" and prev_prov.src_start == prov.src_end:
                merged[-1] = (
                    StepProvenance(
                        src_hap=prev_prov.src_hap,
                        src_path=prev_prov.src_path,
                        src_start=prov.src_start,
                        src_end=prev_prov.src_end,
                        src_strand="-",
                    ),
                    prev_seq + p_seq,
                )
                continue
        merged.append((prov, p_seq))
    return merged


_RC5_LUT = np.array(
    [
        ((3 - ((x >> 8) & 3)) << 0)
        | ((3 - ((x >> 6) & 3)) << 2)
        | ((3 - ((x >> 4) & 3)) << 4)
        | ((3 - ((x >> 2) & 3)) << 6)
        | ((3 - (x & 3)) << 8)
        for x in range(1024)
    ],
    dtype=np.uint32,
)
_REPEAT_CACHE_MAX_SEQ_LEN: int = 200_000


def _compute_repeat_mask_immutable(
    seq: str,
) -> tuple[
    tuple[tuple[int, int], ...],
    tuple[tuple[int, int, int, int, int, int, float | None, str], ...],
]:
    seq_len = len(seq)
    if seq_len <= REPEAT_WINDOW_SIZE:
        window_bounds: list[tuple[int, int]] = [(0, seq_len)]
    else:
        starts = sorted(
            set(range(0, seq_len - REPEAT_WINDOW_SIZE + 1, REPEAT_WINDOW_STEP))
            | {seq_len - REPEAT_WINDOW_SIZE}
        )
        window_bounds = [(s, s + REPEAT_WINDOW_SIZE) for s in starts]

    # Vectorized 30-bit canonical 15-mer encoding via three 5-mer blocks
    arr = np.frombuffer(seq.encode("ascii", errors="replace"), dtype=np.uint8)
    codes = _BASE_LUT[arr]

    invalid_prefix = np.zeros(seq_len + 1, dtype=np.int32)
    np.cumsum(codes > 3, out=invalid_prefix[1:])
    valid_mask = (
        invalid_prefix[REPEAT_KMER_SIZE:] - invalid_prefix[:-REPEAT_KMER_SIZE]
    ) == 0

    safe = np.where(codes <= 3, codes, 0).astype(np.uint32)
    s5 = (
        (safe[:-4] << np.uint32(8))
        | (safe[1:-3] << np.uint32(6))
        | (safe[2:-2] << np.uint32(4))
        | (safe[3:-1] << np.uint32(2))
        | safe[4:]
    )
    fwd = (
        (s5[:-10] << np.uint32(20))
        | (s5[5:-5] << np.uint32(10))
        | s5[10:]
    )
    r5 = _RC5_LUT[s5]
    rev = (
        (r5[10:] << np.uint32(20))
        | (r5[5:-5] << np.uint32(10))
        | r5[:-10]
    )
    canon = np.minimum(fwd, rev, out=fwd)

    diag_tuples: list[
        tuple[int, int, int, int, int, int, float | None, str]
    ] = []
    for w_s, w_e in window_bounds:
        total_pos = (w_e - w_s) - (REPEAT_KMER_SIZE - 1)
        w_valid = valid_mask[w_s : w_s + total_pos]
        valid_pos = int(w_valid.sum())

        # Strictly < 90% valid 15-mer positions -> "unknown"
        if valid_pos * 10 < total_pos * 9:
            state: Literal["low", "non-low", "unknown"] = "unknown"
            singleton_count = 0
            unique_keys = 0
            singleton_ratio: float | None = None
        else:
            w_canon = canon[w_s : w_s + total_pos]
            if valid_pos < total_pos:
                w_canon = w_canon[w_valid]
            if valid_pos == 1:
                unique_keys = 1
                singleton_count = 1
            else:
                w_sorted = np.sort(w_canon)
                diff = w_sorted[1:] != w_sorted[:-1]
                unique_keys = int(np.count_nonzero(diff)) + 1
                left_ok = np.empty(valid_pos, dtype=bool)
                left_ok[0] = True
                left_ok[1:] = diff
                right_ok = np.empty(valid_pos, dtype=bool)
                right_ok[:-1] = diff
                right_ok[-1] = True
                singleton_count = int(np.count_nonzero(left_ok & right_ok))
            singleton_ratio = singleton_count / valid_pos
            # Strictly < 0.30 -> "low", >= 0.30 -> "non-low"
            if singleton_count * 10 < valid_pos * 3:
                state = "low"
            else:
                state = "non-low"

        diag_tuples.append(
            (
                w_s,
                w_e,
                total_pos,
                valid_pos,
                unique_keys,
                singleton_count,
                singleton_ratio,
                state,
            )
        )

    # Mask interval construction
    if len(diag_tuples) == 1:
        # Short-block exception (500 <= L <= 1000)
        if diag_tuples[0][7] == "low":
            masked_intervals: list[tuple[int, int]] = [(0, seq_len)]
        else:
            masked_intervals = []
    else:
        raw_masked: list[tuple[int, int]] = []
        current_run: list[tuple[int, int]] = []
        for w_diag in diag_tuples:
            if w_diag[7] == "low":
                current_run.append((w_diag[0], w_diag[1]))
            else:
                if len(current_run) >= 2:
                    raw_masked.append((current_run[0][0], current_run[-1][1]))
                current_run = []
        if len(current_run) >= 2:
            raw_masked.append((current_run[0][0], current_run[-1][1]))
        masked_intervals = merge_intervals(raw_masked)

    return tuple(masked_intervals), tuple(diag_tuples)


@functools.lru_cache(maxsize=32)
def _repeat_mask_intervals_cached(
    seq: str,
) -> tuple[
    tuple[tuple[int, int], ...],
    tuple[tuple[int, int, int, int, int, int, float | None, str], ...],
]:
    return _compute_repeat_mask_immutable(seq)


def repeat_mask_intervals(
    seq: str,
) -> tuple[list[tuple[int, int]], list[dict[str, Any]]]:
    """
    Shared local repeat masking function (§3.8.4-C & §3.6.6).

    - Only evaluates sequences of length >= 500 bp (`L < 500` returns `([], [])`).
    - For `500 <= L <= 1000`, evaluates a single full window `[0, L)`.
    - For `L > 1000`, evaluates 1000 bp windows at 500 bp steps plus a right-aligned
      tail window `[L - 1000, L)`, deduplicated by window start and sorted ascending.
    - In each window, computes canonical 15-mer keys `min(kmer, revcomp(kmer))` across
      pure ACGT 15-mers. If valid 15-mer positions < 90% of `W - 14`, window state is
      `"unknown"`. Otherwise `singleton_ratio = singletons / valid_positions`;
      strictly `< 0.30` is `"low"`, `>= 0.30` is `"non-low"`.
    - For `L > 1000`, at least 2 adjacent `"low"` windows (`"unknown"` breaks runs)
      form a masked interval equal to their union.
    - Short-block exception: for `500 <= L <= 1000` (single window), if the single
      window is `"low"`, masks `[0, L)`.
    """
    seq_len = len(seq)
    if seq_len < REPEAT_MIN_SEQ_LEN:
        return [], []
    if seq_len <= _REPEAT_CACHE_MAX_SEQ_LEN:
        masked_tup, diag_tup = _repeat_mask_intervals_cached(seq)
    else:
        masked_tup, diag_tup = _compute_repeat_mask_immutable(seq)

    window_diagnostics: list[dict[str, Any]] = [
        {
            "start": w_s,
            "end": w_e,
            "total_positions": total_pos,
            "valid_positions": valid_pos,
            "unique_keys": unique_keys,
            "singleton_count": singleton_count,
            "singleton_ratio": singleton_ratio,
            "state": state,
        }
        for (
            w_s,
            w_e,
            total_pos,
            valid_pos,
            unique_keys,
            singleton_count,
            singleton_ratio,
            state,
        ) in diag_tup
    ]
    return list(masked_tup), window_diagnostics


def slice_candidate_by_intervals(
    steps: Sequence[Step],
    provenance: Sequence[StepProvenance],
    nodes: Mapping[str, str],
    keep_intervals: Sequence[tuple[int, int]],
    mask_intervals: Sequence[tuple[int, int]],
) -> tuple[
    list[tuple[int, int, tuple[Step, ...], tuple[StepProvenance, ...], str]],
    list[tuple[int, int, tuple[StepProvenance, ...], str]],
]:
    """
    Slice a candidate walk (`steps` + `provenance`) at base-coordinate intervals
    `keep_intervals` and `mask_intervals` (§3.6.6 & §3.8.4).

    When an interval boundary falls inside a GFA node, creates a partial-node `Step`
    (`is_partial=True`, `slice_start`, `slice_end`) and computes exact 0-based
    `StepProvenance` coordinates respecting both `step.orient` and `prov.src_strand`.
    """
    if len(steps) != len(provenance):
        raise InputContractError(
            f"steps length ({len(steps)}) != provenance length ({len(provenance)})"
        )

    step_records: list[tuple[int, int, Step, StepProvenance, str, int]] = []
    cand_offset = 0
    for st, prov in zip(steps, provenance):
        if st.node_id not in nodes:
            raise InputContractError(f"Unknown node ID '{st.node_id}' in candidate walk")
        raw_seq = nodes[st.node_id]
        full_node_len = len(raw_seq)
        oriented_seq = raw_seq if st.orient == "+" else revcomp(raw_seq)
        s_start = st.slice_start
        s_end = full_node_len if st.slice_end is None else st.slice_end
        if s_start < 0 or s_end > full_node_len or s_start >= s_end:
            raise InputContractError(
                f"Invalid step slice [{s_start}, {s_end}) on node '{st.node_id}' "
                f"of length {full_node_len}"
            )
        step_seq = oriented_seq[s_start:s_end]
        step_len = len(step_seq)
        if prov.length != step_len:
            raise InputContractError(
                f"Provenance length ({prov.length}) != step length ({step_len}) "
                f"for node '{st.node_id}'"
            )
        step_records.append(
            (cand_offset, cand_offset + step_len, st, prov, step_seq, full_node_len)
        )
        cand_offset += step_len

    total_cand_len = cand_offset

    def _slice_single_interval(
        iv_start: int,
        iv_end: int,
    ) -> tuple[tuple[Step, ...], tuple[StepProvenance, ...], str]:
        if iv_start < 0 or iv_end > total_cand_len or iv_start >= iv_end:
            raise InputContractError(
                f"Slice interval [{iv_start}, {iv_end}) out of bounds for "
                f"candidate of length {total_cand_len}"
            )
        out_steps: list[Step] = []
        out_provs: list[StepProvenance] = []
        seq_parts: list[str] = []

        for st_start, st_end, st, prov, step_seq, full_node_len in step_records:
            if st_end <= iv_start:
                continue
            if st_start >= iv_end:
                break
            ov_start = max(iv_start, st_start)
            ov_end = min(iv_end, st_end)
            rel_s = ov_start - st_start
            rel_e = ov_end - st_start

            sliced_step = st.subslice(rel_s, rel_e, full_node_len)
            sliced_prov = prov.subslice(rel_s, rel_e)
            out_steps.append(sliced_step)
            out_provs.append(sliced_prov)
            seq_parts.append(step_seq[rel_s:rel_e])

        return tuple(out_steps), tuple(out_provs), "".join(seq_parts)

    kept_result: list[
        tuple[int, int, tuple[Step, ...], tuple[StepProvenance, ...], str]
    ] = []
    for s, e in keep_intervals:
        if s >= e:
            continue
        st_tuple, pr_tuple, sub_seq = _slice_single_interval(s, e)
        kept_result.append((s, e, st_tuple, pr_tuple, sub_seq))

    masked_result: list[tuple[int, int, tuple[StepProvenance, ...], str]] = []
    for s, e in mask_intervals:
        if s >= e:
            continue
        _, pr_tuple, sub_seq = _slice_single_interval(s, e)
        masked_result.append((s, e, pr_tuple, sub_seq))

    return kept_result, masked_result


def parse_cs_to_query_ops(
    cs_str: str,
    strand: int,
) -> list[tuple[str, int]]:
    """
    Parse a `mappy` `cs` string into coalesced `(op_type, length)` operations
    ordered along forward query coordinates `[hit.q_st, hit.q_en)`.

    `op_type` is one of `'M'`, `'X'`, `'I'`, `'D'`.
    When `strand == -1`, `mappy` emits `cs` in reverse-complement query order
    (`q_en` down to `q_st`), so reversing the token list restores ascending
    forward query order (`q_st` to `q_en`).
    """
    raw_ops: list[tuple[str, int]] = []
    for m in _CS_TOKEN_RE.finditer(cs_str):
        if m.group(1) is not None:
            raw_ops.append(("M", int(m.group(1))))
        elif m.group(2) is not None:
            raw_ops.append(("M", len(m.group(2))))
        elif m.group(3) is not None:
            raw_ops.append(("X", 1))
        elif m.group(4) is not None:
            raw_ops.append(("I", len(m.group(4))))
        elif m.group(5) is not None:
            raw_ops.append(("D", len(m.group(5))))
        elif m.group(6) is not None:
            raw_ops.append(("D", int(m.group(6))))
    if strand == -1:
        raw_ops.reverse()
    return _coalesce_ops(raw_ops)


def _partition_bridged_hit_ops(
    ops: Sequence[tuple[str, int]],
    q_start: int,
    r_st: int,
    r_en: int,
    strand: int,
    t_starts: Sequence[int],
    t_ends: Sequence[int],
) -> dict[int, list[tuple[int, int, int, str, int]]]:
    """
    Partition query-ordered alignment `ops` of a hit bridging concatenated target pieces
    `[t_starts[k], t_ends[k])` into per-piece `(q_pos, r_lo, r_hi, op, sub_len)` runs,
    discarding separator gaps. For `strand == -1`, reference intervals are emitted in
    forward target coordinates `[r_pos - step, r_pos)`.
    """
    piece_runs: dict[int, list[tuple[int, int, int, str, int]]] = (
        collections.defaultdict(list)
    )
    n_t = len(t_starts)
    q_cur = q_start
    r_cur = r_st if strand == 1 else r_en

    for op, length in ops:
        if op == "I":
            k_i = bisect.bisect_right(t_starts, r_cur) - 1
            if k_i >= 0 and t_starts[k_i] < r_cur < t_ends[k_i]:
                piece_runs[k_i].append((q_cur, r_cur, r_cur, "I", length))
            q_cur += length
        elif op in ("M", "X", "D"):
            rem = length
            r_pos = r_cur
            q_pos = q_cur
            if strand == 1:
                r_lim = r_cur + length
                while rem > 0:
                    k_p = bisect.bisect_right(t_starts, r_pos) - 1
                    if k_p >= 0 and r_pos < t_ends[k_p]:
                        step = min(rem, t_ends[k_p] - r_pos)
                        piece_runs[k_p].append((q_pos, r_pos, r_pos + step, op, step))
                        r_pos += step
                        if op != "D":
                            q_pos += step
                        rem -= step
                    else:
                        next_k = k_p + 1
                        if next_k >= n_t or t_starts[next_k] >= r_lim:
                            r_pos += rem
                            if op != "D":
                                q_pos += rem
                            rem = 0
                        else:
                            gap_step = t_starts[next_k] - r_pos
                            r_pos += gap_step
                            if op != "D":
                                q_pos += gap_step
                            rem -= gap_step
            else:
                r_low = r_cur - length
                while rem > 0:
                    k_p = bisect.bisect_right(t_starts, r_pos - 1) - 1
                    if k_p >= 0 and r_pos - 1 < t_ends[k_p]:
                        step = min(rem, r_pos - t_starts[k_p])
                        piece_runs[k_p].append((q_pos, r_pos - step, r_pos, op, step))
                        r_pos -= step
                        if op != "D":
                            q_pos += step
                        rem -= step
                    else:
                        if k_p < 0 or t_ends[k_p] <= r_low:
                            r_pos -= rem
                            if op != "D":
                                q_pos += rem
                            rem = 0
                        else:
                            gap_step = r_pos - t_ends[k_p]
                            r_pos -= gap_step
                            if op != "D":
                                q_pos += gap_step
                            rem -= gap_step
            r_cur = r_pos
            q_cur = q_pos

    cleaned: dict[int, list[tuple[int, int, int, str, int]]] = {}
    for k_p, runs_k in piece_runs.items():
        lo = 0
        hi = len(runs_k)
        while lo < hi and runs_k[lo][3] == "D":
            lo += 1
        while hi > lo and runs_k[hi - 1][3] == "D":
            hi -= 1
        if lo < hi:
            cleaned[k_p] = runs_k[lo:hi]
    return cleaned


def _accumulate_block_op(
    q_pos: int,
    op: str,
    length: int,
    q_len: int,
    num_blocks: int,
    block_m: list[int],
    block_x: list[int],
    block_i: list[int],
    block_d: list[int],
) -> None:
    if op in ("M", "X", "I"):
        q_next = q_pos + length
        start_blk = max(0, q_pos // REF_SUB_BLOCK_SIZE)
        end_blk = min(num_blocks - 1, (q_next - 1) // REF_SUB_BLOCK_SIZE)
        for k in range(start_blk, end_blk + 1):
            b_s = k * REF_SUB_BLOCK_SIZE
            b_e = min((k + 1) * REF_SUB_BLOCK_SIZE, q_len)
            ov = min(q_next, b_e) - max(q_pos, b_s)
            if ov > 0:
                if op == "M":
                    block_m[k] += ov
                elif op == "X":
                    block_x[k] += ov
                else:
                    block_i[k] += ov
    elif op == "D":
        # Assign D to the block of its right-hand query base, or last block if at query end
        k = min(max(0, q_pos // REF_SUB_BLOCK_SIZE), num_blocks - 1)
        block_d[k] += length


def _finalize_hit_block_counts(
    block_m: Sequence[int],
    block_x: Sequence[int],
    block_i: Sequence[int],
    block_d: Sequence[int],
    protected_ins: Sequence[tuple[int, int]],
    cov_spans: Sequence[tuple[int, int]],
    q_len: int,
    num_blocks: int,
    min_identity: float,
    hit_masked_intervals: list[tuple[int, int]],
    hit_aligned_intervals: list[tuple[int, int]],
    min_sv_len: int = 50,
    smooth_homolog_blocks: bool = False,
) -> None:
    hit_qualifying_blocks: list[tuple[int, int]] = []
    hit_aligned_blocks: list[tuple[int, int]] = []

    if not smooth_homolog_blocks:
        for k in range(num_blocks):
            b_s = k * REF_SUB_BLOCK_SIZE
            b_e = min((k + 1) * REF_SUB_BLOCK_SIZE, q_len)
            l_k = b_e - b_s
            m_cnt = block_m[k]
            x_cnt = block_x[k]
            i_cnt = block_i[k]
            d_cnt = block_d[k]
            denom = m_cnt + x_cnt + i_cnt + d_cnt

            # Rule (i): blocks >=90% spanned by (M + X + I) are marked already aligned;
            # protected_ins is subtracted below so >=min_sv_len insertions remain re-mappable
            # for embedded ectopic homologs without dragging adjacent flanks into short_aligner.
            if (m_cnt + x_cnt + i_cnt) * 10 >= 9 * l_k:
                hit_aligned_blocks.append((b_s, b_e))
            elif protected_ins and any(
                b_s <= pe and ps <= b_e for ps, pe in protected_ins
            ):
                # Rule (ii-clean): even when mid-block soft-clipping leaves (M+X+I) < 90%
                # inside a block touching a protected_ins boundary (closed endpoint), mark
                # this hit's covered flank bases in that block as aligned so zero adjacent
                # flank bases leak into unaligned alongside protected_ins.
                for cs_i, ce_i in cov_spans:
                    ov_s = max(b_s, cs_i)
                    ov_e = min(b_e, ce_i)
                    if ov_e > ov_s:
                        hit_aligned_blocks.append((ov_s, ov_e))

            # Masking Criterion (§3.8.4-B — unchanged):
            # Condition 1: (M + X) / L_k >= 0.90
            if (m_cnt + x_cnt) * 10 >= 9 * l_k:
                # Condition 2: M / (M + X + I + D) >= min_identity
                if denom > 0 and (m_cnt + 1e-12) >= min_identity * denom:
                    hit_qualifying_blocks.append((b_s, b_e))
    else:
        merged_prot = merge_intervals(protected_ins) if protected_ins else []
        is_cov = [False] * num_blocks
        direct_ok = [False] * num_blocks
        denoms = [0] * num_blocks
        rem_bounds: list[tuple[int, int] | None] = [None] * num_blocks

        for k in range(num_blocks):
            b_s = k * REF_SUB_BLOCK_SIZE
            b_e = min((k + 1) * REF_SUB_BLOCK_SIZE, q_len)
            l_k = b_e - b_s
            m_cnt = block_m[k]
            x_cnt = block_x[k]
            i_cnt = block_i[k]
            d_cnt = block_d[k]
            aln_q = m_cnt + x_cnt + i_cnt
            is_terminal_frac = (
                k == num_blocks - 1
                and k > 0
                and l_k < REF_SUB_BLOCK_SIZE
                and is_cov[k - 1]
            )
            if aln_q == 0 and d_cnt == 0 and not merged_prot and not is_terminal_frac:
                continue

            prot_ov = 0
            if merged_prot:
                for ps, pe in merged_prot:
                    if pe <= b_s:
                        continue
                    if ps >= b_e:
                        break
                    prot_ov += min(b_e, pe) - max(b_s, ps)
            eff_l_k = l_k - prot_ov
            denom_k = aln_q + d_cnt
            denoms[k] = denom_k

            cov_pass = eff_l_k > 0 and aln_q * 10 >= 9 * eff_l_k
            if not cov_pass and is_terminal_frac and prot_ov == 0 and eff_l_k > 0:
                rb_prev_t = rem_bounds[k - 1]
                if rb_prev_t is not None and rb_prev_t[1] == b_s:
                    prev_l = rb_prev_t[1] - rb_prev_t[0]
                    prev_aln = block_m[k - 1] + block_x[k - 1] + block_i[k - 1]
                    if (prev_aln + aln_q) * 10 >= 9 * (prev_l + eff_l_k):
                        cov_pass = True

            if cov_pass:
                hit_aligned_blocks.append((b_s, b_e))
                is_cov[k] = True
                if prot_ov == 0:
                    rem_bounds[k] = (b_s, b_e)
                else:
                    rem_k = subtract_intervals([(b_s, b_e)], merged_prot)
                    if len(rem_k) == 1:
                        rem_bounds[k] = rem_k[0]
                if denom_k > 0 and (m_cnt + 1e-12) >= min_identity * denom_k:
                    direct_ok[k] = True
                elif denom_k == 0 and is_terminal_frac and direct_ok[k - 1]:
                    direct_ok[k] = True
            elif merged_prot and any(
                b_s <= pe and ps <= b_e for ps, pe in merged_prot
            ):
                for cs_i, ce_i in cov_spans:
                    ov_s = max(b_s, cs_i)
                    ov_e = min(b_e, ce_i)
                    if ov_e > ov_s:
                        hit_aligned_blocks.append((ov_s, ov_e))

        # Partition covered blocks into maximal contiguous runs without crossing protected_ins
        qual = list(direct_ok)
        k_cur = 0
        floor_id = max(0.70, min_identity - 0.15)
        sub_floor_id = max(0.75, min_identity - 0.10)
        while k_cur < num_blocks:
            rb_cur = rem_bounds[k_cur]
            if not is_cov[k_cur] or rb_cur is None:
                k_cur += 1
                continue
            r_lo = k_cur
            while k_cur + 1 < num_blocks and is_cov[k_cur + 1]:
                rb_prev = rem_bounds[k_cur]
                rb_next = rem_bounds[k_cur + 1]
                boundary = (k_cur + 1) * REF_SUB_BLOCK_SIZE
                if (
                    rb_prev is None
                    or rb_next is None
                    or rb_prev[1] != boundary
                    or rb_next[0] != boundary
                ):
                    break
                k_cur += 1
            r_hi = k_cur
            run_len = r_hi - r_lo + 1
            if run_len >= 2:
                win_w = min(6, run_len)
                pm = [0] * (run_len + 1)
                pd = [0] * (run_len + 1)
                for j in range(run_len):
                    pm[j + 1] = pm[j] + block_m[r_lo + j]
                    pd[j + 1] = pd[j] + denoms[r_lo + j]
                n_wins = run_len - win_w + 1
                w_ok = [False] * n_wins
                for w in range(n_wins):
                    w_den = pd[w + win_w] - pd[w]
                    if w_den > 0 and (pm[w + win_w] - pm[w] + 1e-12) >= min_identity * w_den:
                        w_ok[w] = True
                if any(w_ok):
                    for j in range(run_len):
                        idx_k = r_lo + j
                        if qual[idx_k]:
                            continue
                        w_start = max(0, j - win_w + 1)
                        w_end = min(j, n_wins - 1)
                        if not any(w_ok[w] for w in range(w_start, w_end + 1)):
                            continue
                        m_k = block_m[idx_k]
                        x_k = block_x[idx_k]
                        id_k = block_i[idx_k] + block_d[idx_k]
                        den_k = denoms[idx_k]
                        local_ok = (
                            (den_k > 0 and (m_k + 1e-12) >= floor_id * den_k)
                            or (
                                (m_k + x_k) > 0
                                and id_k < min_sv_len
                                and (m_k + 1e-12) >= sub_floor_id * (m_k + x_k)
                            )
                            or (
                                den_k == 0
                                and idx_k == num_blocks - 1
                                and idx_k > r_lo
                                and qual[idx_k - 1]
                            )
                        )
                        if local_ok:
                            qual[idx_k] = True

                    # Guard against bridging wide >= 200 bp tracts below min_identity
                    j_scan = 0
                    while j_scan < run_len:
                        if qual[r_lo + j_scan] and not direct_ok[r_lo + j_scan]:
                            d_s = j_scan
                            while (
                                j_scan < run_len
                                and qual[r_lo + j_scan]
                                and not direct_ok[r_lo + j_scan]
                            ):
                                j_scan += 1
                            d_e = j_scan
                            rb_s = rem_bounds[r_lo + d_s]
                            rb_e = rem_bounds[r_lo + d_e - 1]
                            if (
                                rb_s is not None
                                and rb_e is not None
                                and (rb_e[1] - rb_s[0]) >= 200
                            ):
                                for j_rev in range(d_s, d_e):
                                    qual[r_lo + j_rev] = False
                        else:
                            j_scan += 1
            k_cur += 1

        for k in range(num_blocks):
            if qual[k]:
                b_s = k * REF_SUB_BLOCK_SIZE
                b_e = min((k + 1) * REF_SUB_BLOCK_SIZE, q_len)
                hit_qualifying_blocks.append((b_s, b_e))

    if hit_qualifying_blocks:
        hit_masked = subtract_intervals(hit_qualifying_blocks, protected_ins)
        hit_masked_intervals.extend(hit_masked)
    if hit_aligned_blocks:
        hit_aligned = subtract_intervals(hit_aligned_blocks, protected_ins)
        hit_aligned_intervals.extend(hit_aligned)


def _evaluate_mappy_hits_on_blocks(
    hits: Sequence[Any],
    query_offset: int,
    q_len: int,
    num_blocks: int,
    min_sv_len: int,
    min_identity: float = REF_SUB_MIN_IDENTITY,
    t_starts: Sequence[int] | None = None,
    t_ends: Sequence[int] | None = None,
    smooth_homolog_blocks: bool = False,
    protected_ins_out: list[tuple[int, int]] | None = None,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """
    Evaluate `mappy` hits on the global 50 bp block grid `[50*k, min(50*(k+1), q_len))`.
    When `t_starts` and `t_ends` are supplied (concatenated target pieces separated by
    `'N' * 200`), any hit bridging across piece boundaries is split per target piece so
    separator gaps are discarded and adjacent target pieces are evaluated independently.
    Returns `(hit_masked_intervals, hit_aligned_intervals)`.
    """
    hit_masked_intervals: list[tuple[int, int]] = []
    hit_aligned_intervals: list[tuple[int, int]] = []
    check_targets = t_starts is not None and t_ends is not None

    for hit in hits:
        if not getattr(hit, "cs", None):
            continue
        ops = parse_cs_to_query_ops(hit.cs, hit.strand)

        use_direct = True
        if check_targets:
            assert t_starts is not None and t_ends is not None
            pos_t = bisect.bisect_right(t_starts, int(hit.r_st)) - 1
            if pos_t < 0 or int(hit.r_en) > t_ends[pos_t]:
                use_direct = False

        if use_direct:
            block_m = [0] * num_blocks
            block_x = [0] * num_blocks
            block_i = [0] * num_blocks
            block_d = [0] * num_blocks
            protected_ins: list[tuple[int, int]] = []

            q_st_abs = query_offset + int(hit.q_st)
            q_en_abs = query_offset + int(hit.q_en)
            q_pos = q_st_abs
            for op, length in ops:
                if op == "I" and length >= min_sv_len:
                    protected_ins.append((q_pos, q_pos + length))
                    if smooth_homolog_blocks:
                        q_pos += length
                        continue
                elif (
                    smooth_homolog_blocks
                    and op == "D"
                    and length >= min_sv_len
                    and (q_pos - q_st_abs) >= min_sv_len
                    and (q_en_abs - q_pos) >= min_sv_len
                ):
                    continue
                _accumulate_block_op(
                    q_pos,
                    op,
                    length,
                    q_len,
                    num_blocks,
                    block_m,
                    block_x,
                    block_i,
                    block_d,
                )
                if op in ("M", "X", "I"):
                    q_pos += length

            if protected_ins and protected_ins_out is not None:
                protected_ins_out.extend(protected_ins)

            _finalize_hit_block_counts(
                block_m=block_m,
                block_x=block_x,
                block_i=block_i,
                block_d=block_d,
                protected_ins=protected_ins,
                cov_spans=((q_st_abs, q_pos),) if protected_ins else (),
                q_len=q_len,
                num_blocks=num_blocks,
                min_identity=min_identity,
                hit_masked_intervals=hit_masked_intervals,
                hit_aligned_intervals=hit_aligned_intervals,
                min_sv_len=min_sv_len,
                smooth_homolog_blocks=smooth_homolog_blocks,
            )
        else:
            # Bridged hit across concatenated target pieces: partition ops strictly by
            # target piece [t_starts[k], t_ends[k]), discarding separator gaps.
            assert t_starts is not None and t_ends is not None
            piece_runs = _partition_bridged_hit_ops(
                ops=ops,
                q_start=query_offset + int(hit.q_st),
                r_st=int(hit.r_st),
                r_en=int(hit.r_en),
                strand=int(hit.strand),
                t_starts=t_starts,
                t_ends=t_ends,
            )

            for k_piece in sorted(piece_runs):
                block_m = [0] * num_blocks
                block_x = [0] * num_blocks
                block_i = [0] * num_blocks
                block_d = [0] * num_blocks
                protected_ins = []
                runs_k = piece_runs[k_piece]
                tot_q_k = (
                    sum(
                        sub_len
                        for _qp, _rlo, _rhi, op, sub_len in runs_k
                        if op in ("M", "X", "I")
                    )
                    if smooth_homolog_blocks
                    else 0
                )
                seen_q_k = 0
                for q_p, _r_lo, _r_hi, op, sub_len in runs_k:
                    if op == "I" and sub_len >= min_sv_len:
                        protected_ins.append((q_p, q_p + sub_len))
                        if smooth_homolog_blocks:
                            seen_q_k += sub_len
                            continue
                    elif (
                        smooth_homolog_blocks
                        and op == "D"
                        and sub_len >= min_sv_len
                        and seen_q_k >= min_sv_len
                        and (tot_q_k - seen_q_k) >= min_sv_len
                    ):
                        continue
                    _accumulate_block_op(
                        q_p,
                        op,
                        sub_len,
                        q_len,
                        num_blocks,
                        block_m,
                        block_x,
                        block_i,
                        block_d,
                    )
                    if op in ("M", "X", "I"):
                        seen_q_k += sub_len
                if protected_ins and protected_ins_out is not None:
                    protected_ins_out.extend(protected_ins)
                cov_k: Sequence[tuple[int, int]] = (
                    [
                        (q_p, q_p + sub_len)
                        for q_p, _r_lo, _r_hi, op, sub_len in runs_k
                        if op in ("M", "X", "I")
                    ]
                    if protected_ins
                    else ()
                )
                _finalize_hit_block_counts(
                    block_m=block_m,
                    block_x=block_x,
                    block_i=block_i,
                    block_d=block_d,
                    protected_ins=protected_ins,
                    cov_spans=cov_k,
                    q_len=q_len,
                    num_blocks=num_blocks,
                    min_identity=min_identity,
                    hit_masked_intervals=hit_masked_intervals,
                    hit_aligned_intervals=hit_aligned_intervals,
                    min_sv_len=min_sv_len,
                    smooth_homolog_blocks=smooth_homolog_blocks,
                )

    return hit_masked_intervals, hit_aligned_intervals


def _filter_shadowed_short_hits(
    main_hits: Sequence[Any],
    short_hits: Sequence[Any],
) -> list[Any]:
    """Drop short-aligner hits strictly contained in a wider hit on the same `(ctg, strand)`."""
    if not short_hits:
        return []
    kept: list[Any] = []
    for sh in short_hits:
        s_ctg = getattr(sh, "ctg", None)
        s_str = int(sh.strand)
        s_qs, s_qe = int(sh.q_st), int(sh.q_en)
        s_rs, s_re = int(sh.r_st), int(sh.r_en)
        s_qspan = s_qe - s_qs
        shadowed = False
        for is_main, group in ((True, main_hits), (False, short_hits)):
            for ah in group:
                if ah is sh:
                    continue
                if getattr(ah, "ctg", None) != s_ctg or int(ah.strand) != s_str:
                    continue
                a_qs, a_qe = int(ah.q_st), int(ah.q_en)
                a_rs, a_re = int(ah.r_st), int(ah.r_en)
                if (
                    a_qs <= s_qs
                    and s_qe <= a_qe
                    and a_rs <= s_rs
                    and s_re <= a_re
                    and (is_main or (a_qe - a_qs) > s_qspan)
                ):
                    shadowed = True
                    break
            if shadowed:
                break
        if not shadowed:
            kept.append(sh)
    return kept


_LARGE_QUERY_WINDOW_THRESHOLD: int = 32_000
_LARGE_QUERY_WINDOW_LEN: int = 24_000
_LARGE_QUERY_WINDOW_STEP: int = 20_000
_LARGE_QUERY_WINDOW_MARGIN: int = 1_000


def subtract_reference_intervals_mappy(
    query_seq: str,
    ref_region_seq: str = "",
    min_sv_len: int = 50,
    aligner: Any | None = None,
    buf: Any | None = None,
    min_identity: float = REF_SUB_MIN_IDENTITY,
    short_aligner: Any | None = None,
    short_buf: Any | None = None,
    t_starts: Sequence[int] | None = None,
    t_ends: Sequence[int] | None = None,
    collect_short_slices: list[tuple[int, int]] | None = None,
    smooth_homolog_blocks: bool = False,
    protected_ins_out: list[tuple[int, int]] | None = None,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]], int]:
    """
    Reference / homologous interval subtraction using `mappy` (`preset='asm20'`, `cs=True`) (§3.8.4-B).

    - Evaluates fixed non-overlapping 50 bp query blocks (`[0, 50), [50, 100), ...`,
      final tail block evaluated at actual length `L_k`).
    - Both forward (`+`) and reverse (`-`) hits are mapped to forward query coordinates.
    - Deletions (`D`) are assigned to the 50 bp block of the query base immediately to
      their right, or to the last block if located at the end of the query.
    - Any contiguous query insertion (`I`) with `length >= min_sv_len` within a hit is
      protected from being masked by that hit.
    - When `smooth_homolog_blocks=False` (default, e.g. §3.8.4-B centromere Step B), a
      block `k` is masked iff `(M + X) / L_k >= 0.90` and `M / (M + X + I + D) >= min_identity`.
    - When `smooth_homolog_blocks=True` (`--dedup-mode {ref,pan}`), collinear windows absorb
      `< min_sv_len` micro-indels and local `< 200 bp` SNP dips within `<= 300 bp` spans
      satisfying `min_identity`, and queries `> 32 kb` execute in overlapping 50 bp-aligned
      windows for guaranteed `O(L)` runtime on repetitive pericentromeric arrays.
    - Returns `(masked_intervals, unmasked_intervals, reference_like_bp)`.
    """
    q_len = len(query_seq)
    if q_len == 0:
        return [], [], 0
    if aligner is None and short_aligner is None and not ref_region_seq:
        return [], [(0, q_len)], 0

    q_upper = query_seq.upper()
    if aligner is None and ref_region_seq:
        aligner = mappy.Aligner(seq=ref_region_seq.upper(), preset="asm20")

    if smooth_homolog_blocks and q_len > _LARGE_QUERY_WINDOW_THRESHOLD:
        win_masked_all: list[tuple[int, int]] = []
        win_prot_all: list[tuple[int, int]] = []
        w_s = 0
        while w_s < q_len:
            w_e = min(q_len, w_s + _LARGE_QUERY_WINDOW_LEN)
            if q_len - w_e < (_LARGE_QUERY_WINDOW_LEN - _LARGE_QUERY_WINDOW_STEP):
                w_e = q_len
            w_short: list[tuple[int, int]] | None = (
                [] if collect_short_slices is not None else None
            )
            w_prot: list[tuple[int, int]] | None = (
                [] if protected_ins_out is not None else None
            )
            w_m, _, _ = subtract_reference_intervals_mappy(
                query_seq=q_upper[w_s:w_e],
                ref_region_seq="",
                min_sv_len=min_sv_len,
                aligner=aligner,
                buf=buf,
                min_identity=min_identity,
                short_aligner=short_aligner,
                short_buf=short_buf,
                t_starts=t_starts,
                t_ends=t_ends,
                collect_short_slices=w_short,
                smooth_homolog_blocks=True,
                protected_ins_out=w_prot,
            )
            core_s = 0 if w_s == 0 else w_s + _LARGE_QUERY_WINDOW_MARGIN
            core_e = q_len if w_e == q_len else w_e - _LARGE_QUERY_WINDOW_MARGIN
            for ms, me in w_m:
                cs = max(core_s, w_s + ms)
                ce = min(core_e, w_s + me)
                if cs < ce:
                    win_masked_all.append((cs, ce))
            if w_short and collect_short_slices is not None:
                for ss, se in w_short:
                    collect_short_slices.append((w_s + ss, w_s + se))
            if w_prot and protected_ins_out is not None:
                for ps, pe in w_prot:
                    abs_ps, abs_pe = w_s + ps, w_s + pe
                    if max(core_s, abs_ps) < min(core_e, abs_pe):
                        win_prot_all.append((abs_ps, abs_pe))
            if w_e == q_len:
                break
            w_s += _LARGE_QUERY_WINDOW_STEP

        if win_prot_all and protected_ins_out is not None:
            protected_ins_out.extend(merge_intervals(win_prot_all))
        masked_intervals = merge_intervals(win_masked_all)
        unmasked_intervals = complement_intervals(q_len, masked_intervals)
        reference_like_bp = sum(e - s for s, e in masked_intervals)
        return masked_intervals, unmasked_intervals, reference_like_bp

    num_blocks = (q_len + REF_SUB_BLOCK_SIZE - 1) // REF_SUB_BLOCK_SIZE
    raw_prot_ins: list[tuple[int, int]] | None = (
        [] if protected_ins_out is not None else None
    )

    def _map_and_evaluate_slice(
        sub_seq: str,
        query_offset: int,
    ) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        main_hits: list[Any] = []
        if aligner is not None:
            main_hits = list(
                aligner.map(sub_seq, buf=buf, cs=True)
                if buf is not None
                else aligner.map(sub_seq, cs=True)
            )
        short_hits: list[Any] = []
        if short_aligner is not None and len(sub_seq) <= 500:
            if collect_short_slices is not None:
                collect_short_slices.append((query_offset, query_offset + len(sub_seq)))
            saln = short_aligner() if callable(short_aligner) else short_aligner
            if saln is not None:
                short_hits = list(
                    saln.map(sub_seq, buf=short_buf, cs=True)
                    if short_buf is not None
                    else saln.map(sub_seq, cs=True)
                )
        if not main_hits and not short_hits:
            return [], []
        kept_short = _filter_shadowed_short_hits(main_hits, short_hits)
        combined_hits = main_hits + kept_short if main_hits else kept_short
        sub_len = len(sub_seq)
        if smooth_homolog_blocks and (query_offset > 0 or sub_len < q_len):
            sub_blocks = (sub_len + REF_SUB_BLOCK_SIZE - 1) // REF_SUB_BLOCK_SIZE
            sub_prot: list[tuple[int, int]] | None = (
                [] if raw_prot_ins is not None else None
            )
            loc_m, loc_a = _evaluate_mappy_hits_on_blocks(
                hits=combined_hits,
                query_offset=0,
                q_len=sub_len,
                num_blocks=sub_blocks,
                min_sv_len=min_sv_len,
                min_identity=min_identity,
                t_starts=t_starts,
                t_ends=t_ends,
                smooth_homolog_blocks=True,
                protected_ins_out=sub_prot,
            )
            if sub_prot and raw_prot_ins is not None:
                for ps, pe in sub_prot:
                    raw_prot_ins.append((query_offset + ps, query_offset + pe))
            return (
                [(query_offset + a, query_offset + b) for a, b in loc_m],
                [(query_offset + a, query_offset + b) for a, b in loc_a],
            )
        return _evaluate_mappy_hits_on_blocks(
            hits=combined_hits,
            query_offset=query_offset,
            q_len=q_len,
            num_blocks=num_blocks,
            min_sv_len=min_sv_len,
            min_identity=min_identity,
            t_starts=t_starts,
            t_ends=t_ends,
            smooth_homolog_blocks=smooth_homolog_blocks,
            protected_ins_out=raw_prot_ins,
        )

    all_hit_masked, all_hit_aligned = _map_and_evaluate_slice(q_upper, 0)
    masked_intervals = merge_intervals(all_hit_masked)
    aligned_intervals = merge_intervals(all_hit_aligned)

    # When one or more large query insertions (e.g. >= 600 bp in C8) separate homologous
    # flanks, minimap2's RMQ chainer may chain flanks across the insertions and clip
    # downstream flanks at zdrop during DP. Iteratively re-mapping only the unaligned
    # sub-intervals (without rounding outward across already-aligned flank bases adjacent
    # to protected_ins boundaries) discovers clipped flanks while preserving protected_ins
    # and blocks already aligned and rejected due to < min_identity.
    seen_slices: set[tuple[int, int]] = {(0, q_len)}
    remap_rounds = 0
    while aligned_intervals:
        if smooth_homolog_blocks and remap_rounds >= 8:
            break
        remap_rounds += 1
        unaligned = complement_intervals(q_len, aligned_intervals)
        for u_s, u_e in unaligned:
            if (
                u_e - u_s >= REF_SUB_BLOCK_SIZE
                and (u_s, u_e) not in seen_slices
            ):
                seen_slices.add((u_s, u_e))
                extra_masked, extra_aligned = _map_and_evaluate_slice(
                    q_upper[u_s:u_e], u_s
                )
                if extra_masked:
                    all_hit_masked.extend(
                        (max(a, u_s), min(b, u_e))
                        for a, b in extra_masked
                        if min(b, u_e) > max(a, u_s)
                    )
                if extra_aligned:
                    all_hit_aligned.extend(
                        (max(a, u_s), min(b, u_e))
                        for a, b in extra_aligned
                        if min(b, u_e) > max(a, u_s)
                    )
        prev_aligned = aligned_intervals
        masked_intervals = merge_intervals(all_hit_masked)
        aligned_intervals = merge_intervals(all_hit_aligned)
        if aligned_intervals == prev_aligned:
            break

    if raw_prot_ins and protected_ins_out is not None:
        protected_ins_out.extend(
            subtract_intervals(merge_intervals(raw_prot_ins), masked_intervals)
        )
    unmasked_intervals = complement_intervals(q_len, masked_intervals)
    reference_like_bp = sum(e - s for s, e in masked_intervals)
    return masked_intervals, unmasked_intervals, reference_like_bp


def _make_short_mappy_aligner(seq_r: str) -> Any:
    """Construct sensitive short-seed mappy aligner (`k=11, w=3`) for long targets."""
    return mappy.Aligner(
        seq=seq_r,
        k=11,
        w=3,
        min_cnt=2,
        min_chain_score=15,
        best_n=10,
    )


def _has_competing_short_hit(
    s: str,
    r: str,
    cand_ts: int,
    cand_te: int,
    best_mlen: int,
    min_sv_len: int,
    short_aligner: Any | None = None,
    raw_hits: Sequence[Any] | None = None,
) -> bool:
    """
    Return True iff short query `s` (`len(s) <= EDLIB_MAX_LEN < len(r)`) has any
    competing exact or near-match secondary or reverse-complement hit outside `[cand_ts, cand_te)`.
    """
    first_ex = r.find(s)
    if (first_ex != -1 and r.find(s, first_ex + 1) != -1) or (revcomp(s) in r):
        return True

    if raw_hits is None:
        sa = (
            short_aligner()
            if callable(short_aligner)
            else (
                short_aligner
                if short_aligner is not None
                else _make_short_mappy_aligner(r)
            )
        )
        raw_hits = [h for h in sa.map(s, cs=True) if getattr(h, "cs", None)]

    min_aligned_core = min(_EDLIB_MIN_ALIGNED_CORE, len(s))
    comp_floor = max(
        min_aligned_core,
        min(
            int(0.6 * best_mlen),
            max(min_aligned_core, best_mlen - max(0, min_sv_len - 1)),
        ),
    )
    cand_span = max(1, cand_te - cand_ts)
    for h in raw_hits:
        h_mlen = int(h.mlen)
        if int(h.strand) == -1:
            if h_mlen >= comp_floor:
                return True
        elif int(h.strand) == 1:
            h_ts = int(h.r_st)
            h_te = int(h.r_en)
            ov = max(0, min(cand_te, h_te) - max(cand_ts, h_ts))
            min_span = min(cand_span, max(1, h_te - h_ts))
            is_distinct = (
                (max(cand_ts, h_ts) >= min(cand_te, h_te))
                or (ov < 0.5 * min_span)
                or (abs(h_ts - cand_ts) >= min_sv_len)
            )
            if is_distinct and h_mlen >= comp_floor:
                return True
    return False


_EDLIB_SCAN_CHUNK: int = 65_536


def _find_short_query_edlib_candidate(
    s: str,
    r: str,
    min_sv_len: int,
    cluster_id: float,
) -> tuple[int, int] | None:
    """
    Locate the best forward-strand alignment locus `(cand_ts, cand_te)` for a
    short query `len(s) <= EDLIB_MAX_LEN` in an arbitrarily long target `r`
    via overlapping `edlib` HW chunk scans within the exact Stage 0 zero-FN
    edit-distance bound. Used when exact `str.find` and short-kmer `mappy`
    seeds both miss a valid match (e.g. a 40 bp query with a single mismatch).
    """
    len_s = len(s)
    len_r = len(r)
    if len_s <= 0 or len_r <= 0:
        return None

    max_x_bound = int(math.floor(max(0.0, 1.0 - cluster_id) * len_s + 1e-9))
    max_possible_fwd_ed = max_x_bound + 2 * max(0, min_sv_len - 1)

    overlap = max(256, int(1.3 * len_s) + 2 * max(0, min_sv_len) + 128)
    chunk_size = max(_EDLIB_SCAN_CHUNK, overlap * 2)
    step = chunk_size - overlap

    best_ed: int | None = None
    best_ts = 0
    best_te = 0
    c_s = 0
    while c_s < len_r:
        c_e = min(len_r, c_s + chunk_size)
        cur_k = (
            max_possible_fwd_ed
            if best_ed is None
            else min(max_possible_fwd_ed, best_ed)
        )
        res = edlib.align(
            s,
            r[c_s:c_e],
            mode="HW",
            task="locations",
            k=cur_k,
        )
        ed = int(res.get("editDistance", -1))
        if 0 <= ed <= cur_k:
            for loc_s, loc_e_incl in res.get("locations") or ():
                if loc_s is None or loc_e_incl is None:
                    continue
                ts = c_s + int(loc_s)
                te = c_s + int(loc_e_incl) + 1
                if 0 <= ts < te <= len_r and (
                    best_ed is None
                    or ed < best_ed
                    or (ed == best_ed and (ts, te) < (best_ts, best_te))
                ):
                    best_ed = ed
                    best_ts = ts
                    best_te = te
        if c_e >= len_r:
            break
        c_s += step

    if best_ed is None:
        return None
    return best_ts, best_te


def _check_edlib_criterion1_unique_chunked(
    s: str,
    r: str,
    min_sv_len: int,
    min_aligned_core: int,
    ops: Sequence[tuple[str, int]],
    q_start: int,
    q_end: int,
    t_start: int,
    t_end: int,
    m_total: int,
    core_ed: int,
    raw_fwd_ed: int,
    span_trimmed: bool,
) -> bool:
    """
    Evaluate Criterion 1 uniqueness when `len(s) <= EDLIB_MAX_LEN` and
    `len(r) > _EDLIB_SCAN_CHUNK` without a length-cutoff discontinuity:
    runs full `_check_edlib_criterion1_unique` on the local window around
    `[t_start, t_end)`, plus overlapping chunked `edlib` HW distance scans on
    any strictly disjoint prefix/suffix target regions beyond `loc_pad`.
    """
    len_s = len(s)
    len_r = len(r)
    q_span = q_end - q_start
    t_span = t_end - t_start
    overlap = max(
        256,
        int(1.3 * max(len_s, t_span)) + 2 * max(0, min_sv_len) + 128,
    )
    loc_pad = max(4096, overlap + max(0, min_sv_len) + 128)
    loc_s = max(0, t_start - loc_pad)
    loc_e = min(len_r, t_end + loc_pad)

    seen_6d_chains: set[tuple[bool, int, int]] = set()
    seen_6e_candidates: set[tuple[str, int, int]] = set()

    if not _check_edlib_criterion1_unique(
        s=s,
        r=r[loc_s:loc_e],
        min_sv_len=min_sv_len,
        min_aligned_core=min_aligned_core,
        ops=ops,
        q_start=q_start,
        q_end=q_end,
        t_start=t_start - loc_s,
        t_end=t_end - loc_s,
        m_total=m_total,
        core_ed=core_ed,
        raw_fwd_ed=raw_fwd_ed,
        raw_locations=[(t_start - loc_s, t_end - loc_s - 1)],
        span_extended=False,
        span_trimmed=span_trimmed,
        global_offset=loc_s,
        seen_6d_chains=seen_6d_chains,
        seen_6e_candidates=seen_6e_candidates,
    ):
        return False

    q_core = s[q_start:q_end]
    rc_q_core = revcomp(q_core)
    t_core = r[t_start:t_end]
    q_k = _edlib_core_max_ed(q_span)
    t_k = _edlib_core_max_ed(t_span)

    probe_k_map: dict[str, int] = {}
    for probe, k_lim in (
        (t_core, t_k),
        (q_core, q_k),
        (rc_q_core, q_k),
        (revcomp(t_core), t_k),
    ):
        if probe and k_lim >= 0:
            prev_k = probe_k_map.get(probe, -1)
            if k_lim > prev_k:
                probe_k_map[probe] = k_lim
    if not probe_k_map:
        return True
    probes = [(probe, len(probe), k_lim) for probe, k_lim in probe_k_map.items()]

    regions: list[tuple[int, int]] = []
    if loc_s > 0:
        # Strictly left of [t_start, t_end) since loc_s + overlap <= t_start - min_sv_len - 128
        regions.append((0, loc_s + overlap))
    if loc_e < len_r:
        # Strictly right of [t_start, t_end) since loc_e - overlap >= t_end + min_sv_len + 128
        regions.append((loc_e - overlap, len_r))

    chunk_size = max(_EDLIB_SCAN_CHUNK, overlap * 2)
    step = chunk_size - overlap
    for reg_s, reg_e in regions:
        c_s = reg_s
        while c_s < reg_e:
            c_e = min(reg_e, c_s + chunk_size)
            chunk = r[c_s:c_e]
            chunk_len = c_e - c_s
            for probe, p_len, p_k in probes:
                if chunk_len < max(1, p_len - p_k):
                    continue
                ed = int(
                    edlib.align(
                        probe,
                        chunk,
                        mode="HW",
                        task="distance",
                        k=p_k,
                    ).get("editDistance", -1)
                )
                if 0 <= ed <= p_k:
                    return False
            if _has_distinct_edlib_del_split_copy(
                q_core=q_core,
                target=chunk,
                ops=ops,
                t_start=t_start,
                t_end=t_end,
                min_sv_len=min_sv_len,
                min_aligned_core=min_aligned_core,
                rc_q_core=rc_q_core,
                disjoint_target=True,
                global_offset=c_s,
                seen_chains=seen_6d_chains,
            ):
                return False
            if _has_distinct_edlib_indel_copy2(
                q_core=q_core,
                rc_q_core=rc_q_core,
                target=chunk,
                t_start=0,
                t_end=0,
                min_sv_len=min_sv_len,
                min_aligned_core=min_aligned_core,
                disjoint_target=True,
                global_offset=c_s,
                seen_candidates=seen_6e_candidates,
            ):
                return False
            if c_e >= reg_e:
                break
            c_s += step

    return True


def _evaluate_short_query_long_target(
    s: str,
    r: str,
    min_sv_len: int,
    cluster_id: float,
    short_aligner: Any | None = None,
) -> tuple[bool, list[tuple[str, int]], int, int, int, int, int]:
    """
    Fallback when `len(s) <= EDLIB_MAX_LEN < len(r)` and `asm20` returns 0 hits:
    use exact multi-copy/RC ambiguity rejection + short-seed `mappy` (`k=11, w=3`)
    / bounded `edlib` locus localization + bounded local `edlib` similarity
    verification (§3.6.3).
    """
    len_s = len(s)
    len_r = len(r)
    p1 = r.find(s)
    if p1 != -1 and r.find(s, p1 + 1) != -1:
        return False, [], 0, 0, 0, 0, 0
    if revcomp(s) in r:
        return False, [], 0, 0, 0, 0, 0

    sa = (
        short_aligner()
        if callable(short_aligner)
        else (short_aligner if short_aligner is not None else _make_short_mappy_aligner(r))
    )
    raw_hits = [h for h in sa.map(s, cs=True) if getattr(h, "cs", None)]
    fwd_hits = [h for h in raw_hits if int(h.strand) == 1]
    rev_hits = [h for h in raw_hits if int(h.strand) == -1]

    min_aligned_core = min(_EDLIB_MIN_ALIGNED_CORE, len_s)
    if not fwd_hits:
        if any(int(h.mlen) >= min_aligned_core for h in rev_hits):
            return False, [], 0, 0, 0, 0, 0
        if p1 != -1:
            cand_ts, cand_te = p1, p1 + len_s
        else:
            cand_span = _find_short_query_edlib_candidate(
                s=s,
                r=r,
                min_sv_len=min_sv_len,
                cluster_id=cluster_id,
            )
            if cand_span is None:
                return False, [], 0, 0, 0, 0, 0
            cand_ts, cand_te = cand_span
    else:
        best_fwd = max(
            fwd_hits,
            key=lambda h: (int(h.mlen), -(int(h.r_en) - int(h.r_st))),
        )
        best_mlen = int(best_fwd.mlen)
        cand_ts = int(best_fwd.r_st)
        cand_te = int(best_fwd.r_en)
        if _has_competing_short_hit(
            s=s,
            r=r,
            cand_ts=cand_ts,
            cand_te=cand_te,
            best_mlen=best_mlen,
            min_sv_len=min_sv_len,
            short_aligner=sa,
            raw_hits=raw_hits,
        ):
            return False, [], 0, 0, 0, 0, 0
        if p1 != -1 and not (cand_ts <= p1 < cand_te):
            return False, [], 0, 0, 0, 0, 0

    pad = min_sv_len + 64
    win_s = max(0, cand_ts - pad)
    win_e = min(len_r, cand_te + pad)
    ok_w, ops, q_start, q_end, t_s_loc, t_e_loc, del_bp_internal = (
        _evaluate_edlib_similarity_branch(
            s=s,
            r=r[win_s:win_e],
            min_sv_len=min_sv_len,
            cluster_id=cluster_id,
        )
    )
    if not ok_w:
        return False, [], 0, 0, 0, 0, 0
    return (
        True,
        ops,
        q_start,
        q_end,
        win_s + t_s_loc,
        win_s + t_e_loc,
        del_bp_internal,
    )


def _check_similarity_merge_with_span(
    seq_s: str,
    seq_r: str,
    min_sv_len: int = 50,
    cluster_id: float = 0.95,
    cluster_win_id: float = 0.70,
    aligner: Any | None = None,
    cluster_cov: float | None = None,
    short_aligner: Any | None = None,
) -> tuple[bool, int, int, int]:
    """
    Evaluate the 4-criterion similarity clustering check (§3.6.3) and return
    `(merged, t_start, t_end, del_bp_internal)` on `seq_r` so callers (e.g. Case A
    `rep0` backbone genotyping) can reuse exact target alignment coordinates without
    running a second alignment.
    """
    if not seq_s or not seq_r:
        return False, 0, 0, 0

    s = seq_s.upper()
    r = seq_r.upper()
    len_s = len(s)
    len_r = len(r)

    if s == r:
        return True, 0, len_r, 0

    # Fast bound check for Criterion 3: len_s - len_r <= unaligned_ends(S) + internal_ins_bp(S)
    if min_sv_len <= 0 or (len_s - len_r >= min_sv_len):
        return False, 0, 0, 0

    is_edlib_branch = len_s <= EDLIB_MAX_LEN and len_r <= EDLIB_MAX_LEN
    if is_edlib_branch:
        ok_edlib, ops, q_start, q_end, t_start, t_end, del_bp_internal = (
            _evaluate_edlib_similarity_branch(
                s=s,
                r=r,
                min_sv_len=min_sv_len,
                cluster_id=cluster_id,
            )
        )
        if not ok_edlib:
            return False, 0, 0, 0
    else:
        if aligner is None:
            aligner = mappy.Aligner(seq=r, preset="asm20")
        hits = list(aligner.map(s, cs=True))
        if len(hits) == 0:
            if len_s <= EDLIB_MAX_LEN < len_r:
                ok_sq, ops, q_start, q_end, t_start, t_end, del_bp_internal = (
                    _evaluate_short_query_long_target(
                        s=s,
                        r=r,
                        min_sv_len=min_sv_len,
                        cluster_id=cluster_id,
                        short_aligner=short_aligner,
                    )
                )
                if not ok_sq:
                    return False, 0, 0, 0
            else:
                return False, 0, 0, 0
        else:
            # Criterion 1: must have a single forward-strand alignment
            if len(hits) != 1:
                return False, 0, 0, 0
            hit = hits[0]
            if (
                hit.strand != 1
                or not getattr(hit, "is_primary", True)
                or not getattr(hit, "cs", None)
            ):
                return False, 0, 0, 0
            t_start = int(hit.r_st)
            t_end = int(hit.r_en)
            q_start = int(hit.q_st)
            q_end = int(hit.q_en)
            ops = parse_cs_to_query_ops(hit.cs, strand=1)

            # Criterion 1d: Reject split-alignment internal SV-scale deletions ('D')
            del_bp_internal = 0
            for op, length in ops:
                if op == "D":
                    if length >= min_sv_len:
                        return False, 0, 0, 0
                    del_bp_internal += length
            if del_bp_internal >= min_sv_len:
                return False, 0, 0, 0

            # Criterion 2: Gap-compressed identity ID_gc >= cluster_id
            m_total = sum(length for op, length in ops if op == "M")
            x_total = sum(length for op, length in ops if op == "X")
            gap_open_i = sum(1 for op, _ in ops if op == "I")
            gap_open_d = sum(1 for op, _ in ops if op == "D")
            denom_gc = m_total + x_total + gap_open_i + gap_open_d
            if denom_gc <= 0:
                return False, 0, 0, 0
            id_gc = m_total / denom_gc
            if id_gc + 1e-12 < cluster_id:
                return False, 0, 0, 0

            # Criterion 3: unaligned_ends(S) + internal_ins_bp(S) < min_sv_len
            unaligned_ends_s = q_start + (len_s - q_end)
            ins_bp_s = sum(length for op, length in ops if op == "I")
            if unaligned_ends_s + ins_bp_s >= min_sv_len:
                return False, 0, 0, 0

    if cluster_cov is not None:
        m_plus_x = sum(length for op, length in ops if op in ("M", "X"))
        if (m_plus_x / len_s) + 1e-12 < cluster_cov:
            return False, 0, 0, 0

    # Criterion 4: Local sliding window protection along S
    if not _passes_local_window_id(
        ops=ops,
        len_s=len_s,
        q_start=q_start,
        q_end=q_end,
        min_sv_len=min_sv_len,
        cluster_win_id=cluster_win_id,
    ):
        return False, 0, 0, 0

    if len_s <= EDLIB_MAX_LEN < len_r:
        m_tot_c1 = sum(length for op, length in ops if op == "M")
        if _has_competing_short_hit(
            s=s,
            r=r,
            cand_ts=t_start,
            cand_te=t_end,
            best_mlen=m_tot_c1,
            min_sv_len=min_sv_len,
            short_aligner=short_aligner,
        ):
            return False, 0, 0, 0
        core_ed = sum(length for op, length in ops if op in ("X", "I", "D"))
        raw_fwd_ed = core_ed + q_start + (len_s - q_end)
        span_trimmed = q_start > 0 or q_end < len_s
        min_aligned_core = min(_EDLIB_MIN_ALIGNED_CORE, len_s)
        if len_r <= _EDLIB_SCAN_CHUNK:
            ok_c1 = _check_edlib_criterion1_unique(
                s=s,
                r=r,
                min_sv_len=min_sv_len,
                min_aligned_core=min_aligned_core,
                ops=ops,
                q_start=q_start,
                q_end=q_end,
                t_start=t_start,
                t_end=t_end,
                m_total=m_tot_c1,
                core_ed=core_ed,
                raw_fwd_ed=raw_fwd_ed,
                raw_locations=[(t_start, t_end - 1)],
                span_extended=False,
                span_trimmed=span_trimmed,
            )
        else:
            ok_c1 = _check_edlib_criterion1_unique_chunked(
                s=s,
                r=r,
                min_sv_len=min_sv_len,
                min_aligned_core=min_aligned_core,
                ops=ops,
                q_start=q_start,
                q_end=q_end,
                t_start=t_start,
                t_end=t_end,
                m_total=m_tot_c1,
                core_ed=core_ed,
                raw_fwd_ed=raw_fwd_ed,
                span_trimmed=span_trimmed,
            )
        if not ok_c1:
            return False, 0, 0, 0

    return True, t_start, t_end, del_bp_internal


def _passes_local_window_id(
    ops: Sequence[tuple[str, int]],
    len_s: int,
    q_start: int,
    q_end: int,
    min_sv_len: int,
    cluster_win_id: float,
) -> bool:
    """Criterion 4: Local sliding window identity check along query coordinates (§3.6.3)."""
    win_len = min(len_s, min_sv_len)
    if win_len <= 0:
        return False

    match_arr = np.zeros(len_s, dtype=np.int32)
    mis_arr = np.zeros(len_s, dtype=np.int32)
    ins_arr = np.zeros(len_s, dtype=np.int32)
    ins_open_arr = np.zeros(len_s, dtype=np.int32)
    del_bp_arr = np.zeros(len_s, dtype=np.int32)
    del_open_arr = np.zeros(len_s, dtype=np.int32)

    if q_start > 0:
        ins_arr[:q_start] = 1
        ins_open_arr[q_start - 1] += 1
    if q_end < len_s:
        ins_arr[q_end:] = 1
        ins_open_arr[q_end] += 1

    q_pos = q_start
    for op, length in ops:
        if op == "M":
            match_arr[q_pos : q_pos + length] = 1
            q_pos += length
        elif op == "X":
            mis_arr[q_pos : q_pos + length] = 1
            q_pos += length
        elif op == "I":
            ins_arr[q_pos : q_pos + length] = 1
            ins_open_arr[q_pos] += 1
            q_pos += length
        elif op == "D":
            target_q = min(max(0, q_pos), len_s - 1)
            del_bp_arr[target_q] += length
            del_open_arr[target_q] += 1

    match_csum = np.zeros(len_s + 1, dtype=np.int32)
    mis_csum = np.zeros(len_s + 1, dtype=np.int32)
    ins_csum = np.zeros(len_s + 1, dtype=np.int32)
    ins_open_csum = np.zeros(len_s + 1, dtype=np.int32)
    del_bp_csum = np.zeros(len_s + 1, dtype=np.int32)
    del_open_csum = np.zeros(len_s + 1, dtype=np.int32)

    np.cumsum(match_arr, out=match_csum[1:])
    np.cumsum(mis_arr, out=mis_csum[1:])
    np.cumsum(ins_arr, out=ins_csum[1:])
    np.cumsum(ins_open_arr, out=ins_open_csum[1:])
    np.cumsum(del_bp_arr, out=del_bp_csum[1:])
    np.cumsum(del_open_arr, out=del_open_csum[1:])

    win_m = match_csum[win_len:] - match_csum[:-win_len]
    win_x = mis_csum[win_len:] - mis_csum[:-win_len]
    win_i = ins_csum[win_len:] - ins_csum[:-win_len]
    win_i_open = ins_open_csum[win_len:] - ins_open_csum[:-win_len]
    win_d_bp = del_bp_csum[win_len:] - del_bp_csum[:-win_len]
    win_d_open = del_open_csum[win_len:] - del_open_csum[:-win_len]

    # Pure small insertions/deletions (win_x == 0) and T5-style scattered SNPs
    # (single gap with win_x < 4, or 0-SNP multi-insertions) remain governed by
    # Criterion 3 (< min_sv_len). Compensating indel substitutions (I+D), dense
    # multi-deletion clusters (win_d_open >= 4), and symmetric asymmetric
    # substitution blocks (insertion- or deletion-direction with win_x >= 4, or
    # >= 2 gaps + >= 3 mismatches, exceeding (1 - cluster_win_id)*win_len)
    # are penalized against `win_len + win_d_bp`.
    asym_sub_limit = (1.0 - cluster_win_id) * win_len + 1e-12
    is_compensating_indel_sub = (
        ((win_i > 0) & (win_d_bp > 0))
        | (win_d_open >= 4)
        | (
            (win_i > 0)
            & ((win_x >= 4) | ((win_x >= 3) & (win_i_open >= 2)))
            & ((win_i + win_x) > asym_sub_limit)
        )
        | (
            (win_d_bp > 0)
            & ((win_x >= 4) | ((win_x >= 3) & (win_d_open >= 2)))
            & ((win_d_bp + win_x) > asym_sub_limit)
        )
    )
    win_aligned_cols = np.where(
        is_compensating_indel_sub,
        win_len + win_d_bp,
        np.maximum(1, win_m + win_x + win_d_open),
    )

    return not bool(np.any(win_m + 1e-12 < cluster_win_id * win_aligned_cols))


def _extract_high_id_target_intervals_from_ops(
    ops: Sequence[tuple[str, int]],
    q_st: int,
    r_st: int,
    min_match_floor: int,
    min_sv_len: int,
    cluster_id: float,
    cluster_win_id: float,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """
    Extract forward target intervals (and their aligned query intervals) covered at
    high identity from `ops` starting at `(q_st, r_st)`. Splits at any SV-scale gap
    (`I` or `D` >= `min_sv_len`) and validates each contiguous sub-segment via Criteria
    2 & 4, falling back to 50 bp target-block filtering when a segment chains a
    conserved flank with a divergent replacement.
    """
    segments: list[tuple[int, int, int, int, list[tuple[str, int]]]] = []
    cur_q_s = q_st
    cur_r_s = r_st
    cur_q = q_st
    cur_r = r_st
    cur_ops: list[tuple[str, int]] = []
    for op, length in ops:
        if length <= 0:
            continue
        if op in ("I", "D") and length >= min_sv_len:
            while cur_ops and cur_ops[-1][0] in ("I", "D"):
                t_op, t_len = cur_ops.pop()
                if t_op == "I":
                    cur_q -= t_len
                else:
                    cur_r -= t_len
            if cur_ops and cur_r > cur_r_s and cur_q > cur_q_s:
                segments.append((cur_q_s, cur_q, cur_r_s, cur_r, cur_ops))
            if op == "I":
                cur_q += length
            else:
                cur_r += length
            cur_q_s = cur_q
            cur_r_s = cur_r
            cur_ops = []
        elif not cur_ops and op in ("I", "D"):
            if op == "I":
                cur_q += length
            else:
                cur_r += length
            cur_q_s = cur_q
            cur_r_s = cur_r
        else:
            cur_ops.append((op, length))
            if op in ("M", "X", "I"):
                cur_q += length
            if op in ("M", "X", "D"):
                cur_r += length

    while cur_ops and cur_ops[-1][0] in ("I", "D"):
        t_op, t_len = cur_ops.pop()
        if t_op == "I":
            cur_q -= t_len
        else:
            cur_r -= t_len
    if cur_ops and cur_r > cur_r_s and cur_q > cur_q_s:
        segments.append((cur_q_s, cur_q, cur_r_s, cur_r, cur_ops))

    covered_t: list[tuple[int, int]] = []
    covered_q: list[tuple[int, int]] = []
    for seg_qs, seg_qe, seg_rs, seg_re, seg_ops in segments:
        m_tot = 0
        x_tot = 0
        gap_i = 0
        gap_d = 0
        seg_q_len = seg_qe - seg_qs
        for op, length in seg_ops:
            if op == "M":
                m_tot += length
            elif op == "X":
                x_tot += length
            elif op == "I":
                gap_i += 1
            elif op == "D":
                gap_d += 1
        if m_tot < min_match_floor or seg_q_len <= 0:
            continue
        denom_gc = m_tot + x_tot + gap_i + gap_d
        if (
            denom_gc > 0
            and (m_tot / denom_gc) + 1e-12 >= cluster_id
            and _passes_local_window_id(
                ops=seg_ops,
                len_s=seg_q_len,
                q_start=0,
                q_end=seg_q_len,
                min_sv_len=min_sv_len,
                cluster_win_id=cluster_win_id,
            )
        ):
            covered_t.append((seg_rs, seg_re))
            covered_q.append((seg_qs, seg_qe))
            continue

        # Fallback: evaluate non-overlapping 50 bp target blocks along [seg_rs, seg_re)
        seg_len = seg_re - seg_rs
        n_blk = (seg_len + REF_SUB_BLOCK_SIZE - 1) // REF_SUB_BLOCK_SIZE
        bm = [0] * n_blk
        bx = [0] * n_blk
        bi = [0] * n_blk
        bd = [0] * n_blk
        blk_qs = [seg_qe] * n_blk
        blk_qe = [seg_qs] * n_blk
        q_pos = seg_qs
        r_pos = seg_rs
        for op, length in seg_ops:
            if op in ("M", "X", "D"):
                rem = length
                while rem > 0:
                    rel_r = r_pos - seg_rs
                    k_b = min(max(0, rel_r // REF_SUB_BLOCK_SIZE), n_blk - 1)
                    b_abs_e = min(seg_rs + (k_b + 1) * REF_SUB_BLOCK_SIZE, seg_re)
                    step = min(rem, max(1, b_abs_e - r_pos))
                    if op == "M":
                        bm[k_b] += step
                    elif op == "X":
                        bx[k_b] += step
                    else:
                        bd[k_b] += step
                    if op != "D":
                        if q_pos < blk_qs[k_b]:
                            blk_qs[k_b] = q_pos
                        if q_pos + step > blk_qe[k_b]:
                            blk_qe[k_b] = q_pos + step
                        q_pos += step
                    r_pos += step
                    rem -= step
            elif op == "I":
                rel_r = min(max(0, r_pos - seg_rs), seg_len - 1)
                k_b = rel_r // REF_SUB_BLOCK_SIZE
                bi[k_b] += length
                if q_pos < blk_qs[k_b]:
                    blk_qs[k_b] = q_pos
                if q_pos + length > blk_qe[k_b]:
                    blk_qe[k_b] = q_pos + length
                q_pos += length

        blk_ok = [False] * n_blk
        for k_b in range(n_blk):
            b_s = seg_rs + k_b * REF_SUB_BLOCK_SIZE
            b_e = min(seg_rs + (k_b + 1) * REF_SUB_BLOCK_SIZE, seg_re)
            l_k = b_e - b_s
            m_k = bm[k_b]
            x_k = bx[k_b]
            i_k = bi[k_b]
            d_k = bd[k_b]
            den_k = m_k + x_k + i_k + d_k
            is_tail_ok = (k_b == n_blk - 1 and k_b > 0 and blk_ok[k_b - 1])
            if (
                den_k > 0
                and (m_k >= min_match_floor or is_tail_ok)
                and (m_k + x_k) * 10 >= 9 * l_k
                and (m_k + 1e-12) >= cluster_id * den_k
            ):
                blk_ok[k_b] = True
                covered_t.append((b_s, b_e))
                if blk_qs[k_b] < blk_qe[k_b]:
                    covered_q.append((blk_qs[k_b], blk_qe[k_b]))

    return merge_intervals(covered_t), merge_intervals(covered_q)


def _clip_ops_to_unused(
    ops: Sequence[tuple[str, int]],
    q_st: int,
    r_st: int,
    q_used: Sequence[tuple[int, int]],
    r_used: Sequence[tuple[int, int]],
) -> list[tuple[int, int, int, int, list[tuple[str, int]]]]:
    """
    Split `ops` (covering query `[q_st, ...)` and forward target `[r_st, ...)`)
    into maximal contiguous `(sub_q_s, sub_q_e, sub_r_s, sub_r_e, sub_ops)` chunks
    disjoint from `q_used` and `r_used`.
    """
    if not q_used and not r_used:
        q_cur = q_st
        r_cur = r_st
        for op, length in ops:
            if op in ("M", "X", "I"):
                q_cur += length
            if op in ("M", "X", "D"):
                r_cur += length
        return [(q_st, q_cur, r_st, r_cur, list(ops))]

    def _next_overlap_boundary(
        pos: int, end_pos: int, used: Sequence[tuple[int, int]]
    ) -> tuple[bool, int]:
        for us, ue in used:
            if ue <= pos:
                continue
            if us <= pos < ue:
                return True, min(end_pos, ue)
            return False, min(end_pos, us)
        return False, end_pos

    chunks: list[tuple[int, int, int, int, list[tuple[str, int]]]] = []
    cur_qs = q_st
    cur_rs = r_st
    cur_ops: list[tuple[str, int]] = []
    q_pos = q_st
    r_pos = r_st

    def _flush() -> None:
        nonlocal cur_ops, cur_qs, cur_rs
        if cur_ops and q_pos > cur_qs and r_pos > cur_rs:
            chunks.append((cur_qs, q_pos, cur_rs, r_pos, cur_ops))
        cur_ops = []
        cur_qs = q_pos
        cur_rs = r_pos

    for op, length in ops:
        if length <= 0:
            continue
        if op in ("M", "X"):
            rem = length
            while rem > 0:
                q_in, q_lim = _next_overlap_boundary(q_pos, q_pos + rem, q_used)
                r_in, r_lim = _next_overlap_boundary(r_pos, r_pos + rem, r_used)
                step = min(q_lim - q_pos, r_lim - r_pos)
                if step <= 0:
                    step = 1
                if q_in or r_in:
                    _flush()
                    q_pos += step
                    r_pos += step
                    cur_qs = q_pos
                    cur_rs = r_pos
                else:
                    if not cur_ops:
                        cur_qs = q_pos
                        cur_rs = r_pos
                    cur_ops.append((op, step))
                    q_pos += step
                    r_pos += step
                rem -= step
        elif op == "I":
            rem = length
            while rem > 0:
                q_in, q_lim = _next_overlap_boundary(q_pos, q_pos + rem, q_used)
                r_in, _ = _next_overlap_boundary(r_pos, r_pos + 1, r_used)
                step = q_lim - q_pos
                if step <= 0:
                    step = 1
                if q_in or r_in:
                    _flush()
                    q_pos += step
                    cur_qs = q_pos
                    cur_rs = r_pos
                else:
                    if not cur_ops:
                        cur_qs = q_pos
                        cur_rs = r_pos
                    cur_ops.append(("I", step))
                    q_pos += step
                rem -= step
        elif op == "D":
            rem = length
            while rem > 0:
                q_in, _ = _next_overlap_boundary(q_pos, q_pos + 1, q_used)
                r_in, r_lim = _next_overlap_boundary(r_pos, r_pos + rem, r_used)
                step = r_lim - r_pos
                if step <= 0:
                    step = 1
                if q_in or r_in:
                    _flush()
                    r_pos += step
                    cur_qs = q_pos
                    cur_rs = r_pos
                else:
                    if not cur_ops:
                        cur_qs = q_pos
                        cur_rs = r_pos
                    cur_ops.append(("D", step))
                    r_pos += step
                rem -= step
    _flush()
    return chunks


def _covered_ref_and_query_intervals_1to1(
    branch_seq_up: str,
    backbone_seq_up: str,
    min_sv_len: int = 50,
    cluster_id: float = 0.95,
    cluster_win_id: float = 0.70,
    aligner_cache: list[Any] | None = None,
) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """
    Compute sorted merged 0-based forward `(target_intervals, query_intervals)`
    genuinely covered (1-to-1, non-overlapping across copies) between `branch_seq_up`
    and `backbone_seq_up`.
    """
    len_q = len(branch_seq_up)
    len_b = len(backbone_seq_up)
    if len_q == 0 or len_b == 0:
        return [], []
    if branch_seq_up == backbone_seq_up:
        return [(0, len_b)], [(0, len_q)]

    if aligner_cache is None:
        aligner_cache = [None, None]
    if aligner_cache[0] is None and (len_q > EDLIB_MAX_LEN or len_b > EDLIB_MAX_LEN):
        aligner_cache[0] = mappy.Aligner(seq=backbone_seq_up, preset="asm20", best_n=10)

    def _get_cov_short_aligner() -> Any:
        if aligner_cache[1] is None:
            aligner_cache[1] = _make_short_mappy_aligner(backbone_seq_up)
        return aligner_cache[1]

    merged_ok, ts_full, te_full, _ = _check_similarity_merge_with_span(
        seq_s=branch_seq_up,
        seq_r=backbone_seq_up,
        min_sv_len=min_sv_len,
        cluster_id=cluster_id,
        cluster_win_id=cluster_win_id,
        aligner=aligner_cache[0],
        cluster_cov=None,
        short_aligner=_get_cov_short_aligner,
    )
    if merged_ok:
        return [(ts_full, te_full)], [(0, len_q)]

    if aligner_cache[0] is None:
        aligner_cache[0] = mappy.Aligner(seq=backbone_seq_up, preset="asm20", best_n=10)
    b_asm20 = aligner_cache[0]
    asm20_fwd = [
        h
        for h in b_asm20.map(branch_seq_up, cs=True)
        if int(h.strand) == 1 and getattr(h, "cs", None)
    ]

    need_short = len_q <= 20_000 or not asm20_fwd
    short_fwd: list[Any] = []
    if need_short:
        if aligner_cache[1] is None:
            aligner_cache[1] = _make_short_mappy_aligner(backbone_seq_up)
        b_short = aligner_cache[1]
        short_raw = [
            h
            for h in b_short.map(branch_seq_up, cs=True)
            if int(h.strand) == 1 and getattr(h, "cs", None)
        ]
        short_fwd = _filter_shadowed_short_hits(asm20_fwd, short_raw)

    all_fwd_hits = asm20_fwd + short_fwd
    min_match_floor = min(_EDLIB_MIN_ALIGNED_CORE, len_b)

    covered_ivs: list[tuple[int, int]] = []
    q_used: list[tuple[int, int]] = []
    r_used: list[tuple[int, int]] = []

    if all_fwd_hits:
        all_fwd_hits.sort(
            key=lambda h: (
                -int(h.mlen),
                -(int(h.r_en) - int(h.r_st)),
                int(h.q_st),
                int(h.r_st),
            )
        )
        for hit in all_fwd_hits:
            ops = parse_cs_to_query_ops(hit.cs, strand=1)
            chunks = _clip_ops_to_unused(
                ops, int(hit.q_st), int(hit.r_st), q_used, r_used
            )
            for c_qs, c_qe, c_rs, c_re, c_ops in chunks:
                c_cov, q_cov = _extract_high_id_target_intervals_from_ops(
                    ops=c_ops,
                    q_st=c_qs,
                    r_st=c_rs,
                    min_match_floor=min_match_floor,
                    min_sv_len=min_sv_len,
                    cluster_id=cluster_id,
                    cluster_win_id=cluster_win_id,
                )
                if c_cov:
                    covered_ivs.extend(c_cov)
                    r_used = merge_intervals(r_used + c_cov)
                    q_used = merge_intervals(q_used + q_cov)
        return merge_intervals(covered_ivs), merge_intervals(q_used)

    if len_q <= EDLIB_MAX_LEN and len_b <= EDLIB_MAX_LEN:
        res_ed = edlib.align(branch_seq_up, backbone_seq_up, mode="HW", task="path")
        cigar_ed = res_ed.get("cigar")
        locs_ed = res_ed.get("locations") or []
        if cigar_ed and locs_ed:
            t_s_ed, t_e_incl = locs_ed[0]
            t_e_ed = t_e_incl + 1
            if 0 <= t_s_ed < t_e_ed <= len_b:
                ops_ed = parse_edlib_cigar_to_ops(
                    cigar_ed,
                    seq_s=branch_seq_up,
                    seq_r=backbone_seq_up[t_s_ed:t_e_ed],
                )
                cov_t_ed, cov_q_ed = _extract_high_id_target_intervals_from_ops(
                    ops=ops_ed,
                    q_st=0,
                    r_st=t_s_ed,
                    min_match_floor=min_match_floor,
                    min_sv_len=min_sv_len,
                    cluster_id=cluster_id,
                    cluster_win_id=cluster_win_id,
                )
                return cov_t_ed, cov_q_ed

    return [], []


def covered_ref_intervals_from_branch(
    branch_seq_up: str,
    backbone_seq_up: str,
    min_sv_len: int = 50,
    cluster_id: float = 0.95,
    cluster_win_id: float = 0.70,
    aligner_cache: list[Any] | None = None,
    r_used_init: Sequence[tuple[int, int]] = (),
    q_used_init: Sequence[tuple[int, int]] = (),
) -> list[tuple[int, int]]:
    """
    Compute sorted merged 0-based forward intervals on `backbone_seq_up` that are
    genuinely covered (1-to-1, non-overlapping across copies and respecting any
    pre-reserved `r_used_init` / `q_used_init` intervals) by `branch_seq_up`.

    Used by DEL calling to suppress false deletions on equal/homologous sequences
    with distinct node IDs while preserving real `>= min_sv_len` deletions on
    partially matching branches, shared-node/repeat contractions, and 1-copy vs 2-copy contractions.
    """
    len_q = len(branch_seq_up)
    len_b = len(backbone_seq_up)
    if len_q == 0 or len_b == 0:
        return []

    if not r_used_init and not q_used_init:
        return _covered_ref_and_query_intervals_1to1(
            branch_seq_up=branch_seq_up,
            backbone_seq_up=backbone_seq_up,
            min_sv_len=min_sv_len,
            cluster_id=cluster_id,
            cluster_win_id=cluster_win_id,
            aligner_cache=aligner_cache,
        )[0]

    q_free = complement_intervals(len_q, q_used_init)
    r_free = complement_intervals(len_b, r_used_init)
    if not q_free or not r_free:
        return []

    if len(q_free) * len(r_free) <= 64:
        r_rem_by_idx: list[list[tuple[int, int]]] = [[(rs, re)] for rs, re in r_free]
        total_r_cov: list[tuple[int, int]] = []
        for qs, qe in q_free:
            q_rem_list: list[tuple[int, int]] = [(qs, qe)]
            for r_idx in range(len(r_free)):
                if not q_rem_list or not r_rem_by_idx[r_idx]:
                    continue
                changed = True
                while changed and q_rem_list and r_rem_by_idx[r_idx]:
                    changed = False
                    for c_qs, c_qe in list(q_rem_list):
                        if c_qe <= c_qs:
                            continue
                        found_hit = False
                        for c_rs, c_re in list(r_rem_by_idx[r_idx]):
                            if c_re <= c_rs:
                                continue
                            sub_t, sub_q = _covered_ref_and_query_intervals_1to1(
                                branch_seq_up=branch_seq_up[c_qs:c_qe],
                                backbone_seq_up=backbone_seq_up[c_rs:c_re],
                                min_sv_len=min_sv_len,
                                cluster_id=cluster_id,
                                cluster_win_id=cluster_win_id,
                                aligner_cache=None,
                            )
                            if sub_t:
                                shifted_t = [
                                    (c_rs + ts, c_rs + te) for ts, te in sub_t
                                ]
                                shifted_q = [
                                    (c_qs + qs_i, c_qs + qe_i)
                                    for qs_i, qe_i in sub_q
                                ]
                                total_r_cov.extend(shifted_t)
                                r_rem_by_idx[r_idx] = subtract_intervals(
                                    r_rem_by_idx[r_idx], shifted_t
                                )
                                if shifted_q:
                                    q_rem_list = subtract_intervals(
                                        q_rem_list, shifted_q
                                    )
                                changed = True
                                found_hit = True
                                break
                        if found_hit:
                            break
        return merge_intervals(total_r_cov)

    sep_len = max(min_sv_len, 64)
    sep_seq = "N" * sep_len
    j_parts: list[str] = []
    j_blocks: list[tuple[int, int, int]] = []
    j_sep_ivs: list[tuple[int, int]] = []
    j_cur = 0
    for idx_rf, (rs, re) in enumerate(r_free):
        if idx_rf > 0:
            j_parts.append(sep_seq)
            j_sep_ivs.append((j_cur, j_cur + sep_len))
            j_cur += sep_len
        j_len = re - rs
        j_parts.append(backbone_seq_up[rs:re])
        j_blocks.append((j_cur, j_cur + j_len, rs))
        j_cur += j_len
    r_joined = "".join(j_parts)
    r_used_j: list[tuple[int, int]] = list(j_sep_ivs)
    b_j_asm20 = mappy.Aligner(seq=r_joined, preset="asm20", best_n=10)
    b_j_short: Any | None = None
    total_r_cov_many: list[tuple[int, int]] = []
    min_match_floor = min(_EDLIB_MIN_ALIGNED_CORE, len(r_joined))
    j_block_starts = [blk[0] for blk in j_blocks]

    def _map_joined_iv_to_orig(j_s_cov: int, j_e_cov: int) -> None:
        b_pos = max(0, bisect.bisect_right(j_block_starts, j_s_cov) - 1)
        while b_pos < len(j_blocks):
            blk_s, blk_e, orig_rs = j_blocks[b_pos]
            if blk_s >= j_e_cov:
                break
            ov_s = max(blk_s, j_s_cov)
            ov_e = min(blk_e, j_e_cov)
            if ov_s < ov_e:
                total_r_cov_many.append(
                    (orig_rs + (ov_s - blk_s), orig_rs + (ov_e - blk_s))
                )
            b_pos += 1

    for qs, qe in q_free:
        q_sub = branch_seq_up[qs:qe]
        if not q_sub:
            continue
        a_fwd = [
            h
            for h in b_j_asm20.map(q_sub, cs=True)
            if int(h.strand) == 1 and getattr(h, "cs", None)
        ]
        s_fwd: list[Any] = []
        if len(q_sub) <= 20_000 or not a_fwd:
            if b_j_short is None:
                b_j_short = _make_short_mappy_aligner(r_joined)
            s_raw = [
                h
                for h in b_j_short.map(q_sub, cs=True)
                if int(h.strand) == 1 and getattr(h, "cs", None)
            ]
            s_fwd = _filter_shadowed_short_hits(a_fwd, s_raw)
        hits_sub = a_fwd + s_fwd
        if not hits_sub:
            continue
        hits_sub.sort(
            key=lambda h: (
                -int(h.mlen),
                -(int(h.r_en) - int(h.r_st)),
                int(h.q_st),
                int(h.r_st),
            )
        )
        q_used_sub: list[tuple[int, int]] = []
        for hit in hits_sub:
            ops_h = parse_cs_to_query_ops(hit.cs, strand=1)
            chunks = _clip_ops_to_unused(
                ops_h, int(hit.q_st), int(hit.r_st), q_used_sub, r_used_j
            )
            for c_qs, c_qe, c_rs, c_re, c_ops in chunks:
                c_cov, q_cov = _extract_high_id_target_intervals_from_ops(
                    ops=c_ops,
                    q_st=c_qs,
                    r_st=c_rs,
                    min_match_floor=min_match_floor,
                    min_sv_len=min_sv_len,
                    cluster_id=cluster_id,
                    cluster_win_id=cluster_win_id,
                )
                if c_cov:
                    for js, je in c_cov:
                        _map_joined_iv_to_orig(js, je)
                    r_used_j = merge_intervals(r_used_j + c_cov)
                    q_used_sub = merge_intervals(q_used_sub + q_cov)

    return merge_intervals(total_r_cov_many)


def check_similarity_merge(
    seq_s: str,
    seq_r: str,
    min_sv_len: int = 50,
    cluster_id: float = 0.95,
    cluster_win_id: float = 0.70,
    aligner: Any | None = None,
    cluster_cov: float | None = None,
    short_aligner: Any | None = None,
) -> bool:
    """
    4-criterion similarity clustering check (§3.6.3) testing whether candidate `seq_s`
    can be merged into representative `seq_r`:

    1. Unique single forward-strand alignment (`strand == +1`, no tied/secondary
       forward hits, no competitive/distinct reverse-complement hits, and no internal
       SV-scale split-alignment deletion `>= min_sv_len`).
    2. Gap-compressed identity `ID_gc = M / (M + X + gap_open_I + gap_open_D) >= cluster_id`.
    3. `unaligned_ends(S) + internal_ins_bp(S) < min_sv_len`.
    4. Sliding window protection: for every window of length `min(len(S), min_sv_len)`
       sliding along `S`, `matched_columns / aligned_columns >= cluster_win_id`.

    Boundary between Criterion 3 and Criterion 4:
    - Pure small insertions (`1 .. min_sv_len - 1` bp, e.g., `200=30I200=`, `225=49I225=`,
      without compensating `D` or dense mismatches) are governed by Criterion 3
      (`unaligned_ends + internal_ins_bp < min_sv_len`) and intentionally excluded from
      the Criterion 4 window denominator so `16–49 bp` pure small insertions are absorbed
      as required by §0 / §3.6.3 / T5 / T13.
    - Compensating indel substitutions (`win_i > 0` with `win_d_bp > 0`), dense multi-deletion
      clusters (`win_d_open >= 4`), and symmetric insertion/deletion asymmetric substitution
      blocks (`win_i > 0` or `win_d_bp > 0` with dense mismatches exceeding
      `(1 - cluster_win_id) * win_len`) are evaluated against the full window denominator
      `win_len + win_d_bp`.

    Uses `edlib` (`mode='HW'`, `task='path'`) with Criterion 1 multi-hit/revcomp/split-deletion
    guards, local `asm20` two-piece affine edit-cluster normalization, and affine terminal
    soft-clipping when both sequences are `<= 1000 bp`, and `mappy` (`preset='asm20'`, `cs=True`)
    when either sequence is `> 1000 bp`.
    """
    return _check_similarity_merge_with_span(
        seq_s=seq_s,
        seq_r=seq_r,
        min_sv_len=min_sv_len,
        cluster_id=cluster_id,
        cluster_win_id=cluster_win_id,
        aligner=aligner,
        cluster_cov=cluster_cov,
        short_aligner=short_aligner,
    )[0]
