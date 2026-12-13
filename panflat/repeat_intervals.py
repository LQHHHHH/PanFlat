"""Phase 1 & Phase 2 shadow repeat-interval measurement & population aggregation (§3, §4, §5, §6)."""

from __future__ import annotations

import bisect
import collections
import collections.abc
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import heapq
import math
from pathlib import Path
from typing import AbstractSet, Any, Callable, Iterator, Literal, Mapping, Sequence

import numpy as np

from panflat.centromere import delimit_centromere_regions
from panflat.gfa_io import revcomp, spell_steps
from panflat.models import (
    BuildConfig,
    CompactNodeStore,
    GFAGraph,
    LazyProjectedAnchorSequence,
    LazyProvenanceTuple,
    LazyStepTuple,
    PathFragment,
    ProjectedAnchor,
    Step,
    StepProvenance,
    is_compact_nid_str,
)
from panflat.normalizer import (
    _get_lazy_backbone_anchor_arrays,
    _is_full_step,
    _step_boundary_contiguous,
    build_backbone_anchor_map,
    canonical_rotation,
    compute_weighted_lis,
    extract_deviations,
    normalize_inversions_top_level,
    orient_contig_top_level,
    project_steps_onto_backbone,
)
from panflat.tandem_runs import primitive_runs

REPEAT_INTERVAL_COLUMNS: tuple[str, ...] = (
    "region_id", "parent_region_id", "chrom", "ref_start", "ref_end",
    "left_anchor", "right_anchor", "hap", "ref_bp", "path_bp", "delta_bp",
    "span_status", "unit_status", "exact_cn_status", "structure_status",
    "reason", "source_event_ids",
)
REPEAT_UNIT_COUNT_COLUMNS: tuple[str, ...] = (
    "region_id", "hap", "unit_id", "unit_orient", "exact_unit_copies",
    "mutated_unit_copies", "has_internal_snp", "unassigned_bp", "interrupted",
)
REASON_CODES: frozenset[str] = frozenset(
    {"not_spanned", "anchor_missing", "structural_conflict", "optimal_tie", "budget_exhausted"}
)


@dataclass(frozen=True, slots=True)
class RepeatIntervalRecord:
    """Per-haplotype measurement of a repeat/SV interval bounded by deterministic outer anchors (§4.6)."""

    region_id: str
    parent_region_id: str
    chrom: str
    ref_start: int
    ref_end: int
    left_anchor: str
    right_anchor: str
    hap: str
    ref_bp: int
    path_bp: int | None
    delta_bp: int | None
    span_status: str
    unit_status: str
    exact_cn_status: str
    structure_status: str
    reason: str
    source_event_ids: str

    def to_tsv_fields(self) -> list[str]:
        return [
            self.region_id, self.parent_region_id, self.chrom, str(self.ref_start),
            str(self.ref_end), self.left_anchor, self.right_anchor, self.hap, str(self.ref_bp),
            "." if self.path_bp is None else str(self.path_bp),
            "." if self.delta_bp is None else str(self.delta_bp),
            self.span_status, self.unit_status, self.exact_cn_status,
            self.structure_status, self.reason, self.source_event_ids,
        ]

    def to_tsv_line(self) -> str:
        return "\t".join(self.to_tsv_fields())


@dataclass(frozen=True, slots=True)
class RepeatUnitCountRecord:
    """Per-haplotype, per-directed-unit copy & variant breakdown inside a repeat interval (§4.6)."""

    region_id: str
    hap: str
    unit_id: str
    unit_orient: str
    exact_unit_copies: int | None
    mutated_unit_copies: int | None
    has_internal_snp: bool
    unassigned_bp: int | None
    interrupted: bool

    def to_tsv_fields(self) -> list[str]:
        return [
            self.region_id, self.hap, self.unit_id, self.unit_orient,
            "." if self.exact_unit_copies is None else str(self.exact_unit_copies),
            "." if self.mutated_unit_copies is None else str(self.mutated_unit_copies),
            "true" if self.has_internal_snp else "false",
            "." if self.unassigned_bp is None else str(self.unassigned_bp),
            "true" if self.interrupted else "false",
        ]

    def to_tsv_line(self) -> str:
        return "\t".join(self.to_tsv_fields())


@dataclass(frozen=True, slots=True)
class CandidateIntervalSeed:
    """Optional external candidate interval seed (e.g., unresolved solver window sunk to interval layer)."""

    r_lo: int
    r_hi: int
    source_kind: str = "unresolved_window"
    cand_id: str = ""
    hap_id: str = ""
    unit_tokens: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class DiscoveryCandidate:
    """Raw interval candidate collected before population anchoring and non-transitive grouping (§4.2)."""

    cand_id: str
    source_kind: Literal["repeat_candidate", "raw_deviation", "unresolved_window"]
    chrom: str
    r_lo: int
    r_hi: int
    ref_start: int
    ref_end: int
    hap_id: str
    unit_tokens: tuple[tuple[str, str], ...] = ()
    protected_nids: frozenset[str] = frozenset()
    is_zero_width_ins: bool = False


@dataclass(frozen=True, slots=True)
class AnchorPairDiagnostic:
    """Diagnostics for a chosen outer anchor pair (core child or bounded parent) (§4.1)."""

    left_rank: int | None
    right_rank: int | None
    left_anchor: str
    right_anchor: str
    left_anchor_bp: int
    right_anchor_bp: int
    ref_start: int
    ref_end: int
    ref_bp: int
    core_support_count: int
    total_haps: int
    in_centromere: bool


@dataclass(frozen=True, slots=True)
class BreakpointSegment:
    """Elementary segment or zero-width INS point in the chromosome breakpoint index (§4.3)."""

    chrom: str
    seg_idx: int
    start: int
    end: int
    is_point: bool
    candidate_ids: tuple[str, ...]
    region_ids: tuple[str, ...]


@dataclass(frozen=True)
class PopulationBreakpointIndex:
    """Sorted chromosome breakpoints with many-to-many candidate/region coverage mapping (§4.3)."""

    chrom: str
    breakpoints: tuple[int, ...]
    segments: tuple[BreakpointSegment, ...]
    candidate_to_segments: dict[str, tuple[int, ...]]
    region_to_segments: dict[str, tuple[int, ...]]


@dataclass(frozen=True, slots=True)
class RepeatRegionSummary:
    """Region-level summary tying together core/parent intervals, canonical keys, and call counts."""

    region_id: str
    parent_region_id: str
    role: Literal["core", "parent", "unanchored"]
    canonical_key: tuple[Any, ...]
    chrom: str
    ref_start: int
    ref_end: int
    left_anchor: str
    right_anchor: str
    anchor_diag: AnchorPairDiagnostic
    source_event_ids: tuple[str, ...]
    n_measurable_haps: int
    n_exact_cn_haps: int
    in_centromere: bool


@dataclass(frozen=True)
class RepeatIntervalAnalysisResult:
    """Complete shadow repeat-interval & unit-count output bundle for one chromosome."""

    chrom: str
    intervals: tuple[RepeatIntervalRecord, ...]
    unit_counts: tuple[RepeatUnitCountRecord, ...]
    regions: tuple[RepeatRegionSummary, ...]
    breakpoint_index: PopulationBreakpointIndex
    discovery_candidates: tuple[DiscoveryCandidate, ...]


class _LazyRefAnchorMap(collections.abc.Mapping[str, tuple[int, str]]):
    """Compact Mapping[str, (rank_in_b, b_orient)] backed by NumPy arrays."""

    __slots__ = ("nid_to_rank", "nid_to_sign", "_max_nid", "_count")

    def __init__(self, nid_to_rank: np.ndarray, nid_to_sign: np.ndarray) -> None:
        self.nid_to_rank, self.nid_to_sign = nid_to_rank, nid_to_sign
        self._max_nid = int(nid_to_rank.shape[0]) - 1
        self._count = int(np.count_nonzero(nid_to_rank >= 0))

    def ranks_of_codes(self, codes: np.ndarray) -> np.ndarray:
        arr_len = self._max_nid + 1
        if arr_len <= 0:
            return np.full(codes.shape[0], -1, dtype=np.int32)
        nids = np.abs(codes)
        in_b = nids < arr_len
        return np.where(in_b, self.nid_to_rank[np.where(in_b, nids, 0)], -1)

    def __contains__(self, key: object) -> bool:
        return is_compact_nid_str(key, self._max_nid) and int(self.nid_to_rank[int(key)]) >= 0  # type: ignore[arg-type]

    def __getitem__(self, key: str) -> tuple[int, str]:
        if is_compact_nid_str(key, self._max_nid):
            r = int(self.nid_to_rank[int(key)])
            if r >= 0:
                return (r, "+" if int(self.nid_to_sign[int(key)]) > 0 else "-")
        raise KeyError(key)

    def __len__(self) -> int:
        return self._count

    def __iter__(self) -> Iterator[str]:
        return (str(nid) for nid in np.flatnonzero(self.nid_to_rank >= 0).tolist())


class _LazyRankLookup:
    """O(1)-bounded lookup `get(rank_in_b) -> branch_step_idx` over sorted anchor arrays."""

    __slots__ = ("_n", "_max_r", "_mv_r", "_mv_b", "_blk")

    def __init__(self, ranks: np.ndarray, b_idxs: np.ndarray) -> None:
        r_c = np.ascontiguousarray(ranks, dtype=np.int32)
        b_c = np.ascontiguousarray(b_idxs, dtype=np.int32)
        self._n = int(r_c.shape[0])
        self._max_r = int(r_c[-1]) if self._n > 0 else -1
        self._mv_r = memoryview(r_c) if self._n > 0 else None
        self._mv_b = memoryview(b_c) if self._n > 0 else None
        self._blk = np.searchsorted(r_c, np.arange(0, self._max_r + 1025, 1024)).tolist() if self._n > 1024 else None

    def get(self, key: int) -> int | None:
        if self._n == 0 or key < 0 or key > self._max_r or self._mv_r is None or self._mv_b is None:
            return None
        if self._blk is not None:
            ib = key >> 10
            pos = bisect.bisect_left(self._mv_r, key, lo=self._blk[ib], hi=self._blk[ib + 1])
        else:
            pos = bisect.bisect_left(self._mv_r, key)
        return self._mv_b[pos] if (pos < self._n and self._mv_r[pos] == key) else None


class _CompactOccMap(collections.abc.Mapping[str, int]):
    """Memory-compact Mapping[str, int] of node visit counts using packed bits + sorted multi-visit arrays."""

    __slots__ = ("_bits", "_max_nid", "_multi_nids", "_multi_counts", "_total", "_mv_bits", "_mv_mn", "_mv_mc", "_n_m")

    def __init__(
        self, bits: np.ndarray, max_nid: int, multi_nids: np.ndarray, multi_counts: np.ndarray, total: int
    ) -> None:
        mn_c = np.ascontiguousarray(multi_nids, dtype=np.int32)
        mc_c = np.ascontiguousarray(multi_counts, dtype=np.int32)
        self._bits = np.ascontiguousarray(bits, dtype=np.uint8)
        self._max_nid, self._multi_nids, self._multi_counts, self._total = max_nid, mn_c, mc_c, total
        self._mv_bits = memoryview(self._bits)
        self._n_m = int(mn_c.shape[0])
        self._mv_mn = memoryview(mn_c) if self._n_m > 0 else None
        self._mv_mc = memoryview(mc_c) if self._n_m > 0 else None

    @classmethod
    def from_nids(cls, nids: np.ndarray, max_nid: int) -> _CompactOccMap:
        """Construct a `_CompactOccMap` directly from 1D positive integer node IDs."""
        u_nids, cnts = np.unique(nids, return_counts=True)
        bool_arr = np.zeros(max_nid + 1, dtype=bool)
        bool_arr[u_nids] = True
        multi_m = cnts >= 2
        return cls(np.packbits(bool_arr), max_nid, u_nids[multi_m].astype(np.int32), cnts[multi_m].astype(np.int32), int(u_nids.shape[0]))

    def get_int(self, nid: int) -> int:
        if nid < 1 or nid > self._max_nid or not ((self._mv_bits[nid >> 3] >> (7 - (nid & 7))) & 1):
            return 0
        if self._n_m > 0 and self._mv_mn is not None and self._mv_mc is not None:
            pos = bisect.bisect_left(self._mv_mn, nid)
            if pos < self._n_m and self._mv_mn[pos] == nid:
                return self._mv_mc[pos]
        return 1

    def get(self, key: str, default: Any = 0) -> Any:
        if is_compact_nid_str(key, self._max_nid):
            c = self.get_int(int(key))
            return c if c > 0 else default
        return default

    def __getitem__(self, key: str) -> int:
        if is_compact_nid_str(key, self._max_nid):
            c = self.get_int(int(key))
            if c > 0:
                return c
        raise KeyError(key)

    def __len__(self) -> int:
        return self._total

    def __iter__(self) -> Iterator[str]:
        return (str(nid) for nid in np.flatnonzero(np.unpackbits(self._bits, count=self._max_nid + 1)).tolist())


@dataclass
class _HapFragmentInfo:
    raw_frag: PathFragment
    norm_frag: PathFragment
    oriented_prov: Any
    unnorm_branch_ranges: tuple[tuple[int, int], ...]
    inv_chains: tuple[Any, ...]
    proj_anchors: Sequence[ProjectedAnchor]
    main_chain: Sequence[ProjectedAnchor]
    main_rank_to_b: Any
    raw_node_occ: Mapping[str, int]
    min_proj_rank: int
    max_proj_rank: int
    cum_n_steps: np.ndarray | None = None
    inv_split_points: tuple[int, ...] | None = None
    inv_merged_starts: tuple[int, ...] = ()
    inv_merged_ends: tuple[int, ...] = ()
    is_ref: bool = False


@dataclass
class _ResolvedLocusPlan:
    role: Literal["core", "parent", "unanchored"]
    chrom: str
    r_lo: int
    r_hi: int
    anc_l: int | None
    anc_r: int | None
    ref_start: int
    ref_end: int
    anchor_diag: AnchorPairDiagnostic
    hap_evals: dict[str, tuple[str, str, _HapFragmentInfo | None, int | None, int | None]]
    source_cands: list[DiscoveryCandidate] = field(default_factory=list)
    units_seed: list[tuple[tuple[str, str], ...]] = field(default_factory=list)
    parent_key: tuple[int, int] | None = None
    budget_exhausted_haps: set[str] = field(default_factory=set)
    region_id: str = ""
    parent_region_id: str = "."


@dataclass(frozen=True, slots=True)
class _UnitCountResult:
    unit_id: str
    unit_orient: str
    exact_copies: int
    mutated_copies: int
    has_internal_snp: bool


@dataclass(frozen=True, slots=True)
class _PreparedMatchUnit:
    unit: tuple[tuple[str, str], ...]
    p: int
    unit_bp: int
    max_hd: int
    rot_specs: tuple[tuple[tuple[Any, ...], str], ...]
    rot_key_set: frozenset[tuple[Any, ...]]
    key_set: frozenset[Any]
    pigeon_chunks: tuple[tuple[int, int, Mapping[str, tuple[int, ...]]], ...] | None


@dataclass(slots=True)
class _AnchorSearchCtx:
    graph: GFAGraph
    ref_anchor_map: Mapping[str, tuple[int, str]]
    eff_haps: tuple[str, ...]
    haps_frags: tuple[Sequence[_HapFragmentInfo], ...]
    frags_by_hap: Mapping[str, Sequence[_HapFragmentInfo]]
    node_occ_by_hap: Mapping[str, Mapping[str, int]]
    cen_ranges: Sequence[tuple[int, int]]
    max_interval_bp: int
    core_anchor_min_frac: float
    rank_cache: dict[int, tuple[tuple[bool, int, int | None, bool] | None, ...]]
    ref_idx: int
    has_ref: bool


def format_repeat_intervals_tsv(records: Sequence[RepeatIntervalRecord]) -> str:
    """Format `RepeatIntervalRecord` rows as a TSV string with header (§4.6)."""
    return "\n".join(["\t".join(REPEAT_INTERVAL_COLUMNS), *(r.to_tsv_line() for r in records)]) + "\n"


def format_repeat_unit_counts_tsv(records: Sequence[RepeatUnitCountRecord]) -> str:
    """Format `RepeatUnitCountRecord` rows as a TSV string with header (§4.6)."""
    return "\n".join(["\t".join(REPEAT_UNIT_COUNT_COLUMNS), *(r.to_tsv_line() for r in records)]) + "\n"


def write_repeat_interval_tsvs(result: RepeatIntervalAnalysisResult, out_prefix: str | Path) -> dict[str, str]:
    """Atomically write `{out_prefix}.repeat_intervals.tsv` and `{out_prefix}.repeat_unit_counts.tsv`."""
    prefix = Path(out_prefix)
    if prefix.parent and str(prefix.parent) != "":
        prefix.parent.mkdir(parents=True, exist_ok=True)
    p = str(prefix)
    iv_path, uc_path = Path(f"{p}.repeat_intervals.tsv"), Path(f"{p}.repeat_unit_counts.tsv")
    for path, content in ((iv_path, format_repeat_intervals_tsv(result.intervals)), (uc_path, format_repeat_unit_counts_tsv(result.unit_counts))):
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(path)
    return {"repeat_intervals_tsv": str(iv_path), "repeat_unit_counts_tsv": str(uc_path)}


def _split_tsv_body(text: str, expected_cols: tuple[str, ...], label: str) -> list[list[str]]:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []
    header = lines[0].split("\t")
    if tuple(header) != expected_cols:
        raise ValueError(f"Unexpected {label} header: {header}")
    return [ln.split("\t") for ln in lines[1:]]


def parse_repeat_intervals_tsv(text: str) -> list[RepeatIntervalRecord]:
    """Parse a `repeat_intervals.tsv` payload back into `RepeatIntervalRecord` instances."""
    return [
        RepeatIntervalRecord(
            f[0], f[1], f[2], int(f[3]), int(f[4]), f[5], f[6], f[7], int(f[8]),
            None if f[9] == "." else int(f[9]), None if f[10] == "." else int(f[10]),
            f[11], f[12], f[13], f[14], f[15], f[16],
        )
        for f in _split_tsv_body(text, REPEAT_INTERVAL_COLUMNS, "repeat intervals")
    ]


def parse_repeat_unit_counts_tsv(text: str) -> list[RepeatUnitCountRecord]:
    """Parse a `repeat_unit_counts.tsv` payload back into `RepeatUnitCountRecord` instances."""
    return [
        RepeatUnitCountRecord(
            f[0], f[1], f[2], f[3],
            None if f[4] == "." else int(f[4]), None if f[5] == "." else int(f[5]),
            f[6].lower() in ("true", "1", "yes"),
            None if f[7] == "." else int(f[7]),
            f[8].lower() in ("true", "1", "yes"),
        )
        for f in _split_tsv_body(text, REPEAT_UNIT_COUNT_COLUMNS, "repeat unit counts")
    ]


def _can_use_codes(
    paths: Sequence[Sequence[Step]], nodes: Mapping[str, str], units: Sequence[tuple[tuple[str, str], ...]] = ()
) -> bool:
    return (
        isinstance(nodes, CompactNodeStore) and not nodes._extra
        and all(isinstance(p, LazyStepTuple) for p in paths)
        and all(is_compact_nid_str(nid, nodes._max_nid) for u in units for nid, _ in u)
    )


def _steps_bp(steps: Sequence[Step], nodes: Mapping[str, str]) -> int:
    if isinstance(steps, LazyStepTuple) and isinstance(nodes, CompactNodeStore) and not nodes._extra:
        codes = steps._codes
        return 0 if int(codes.shape[0]) == 0 else int(nodes._node_lens[np.abs(codes)].sum(dtype=np.int64))
    return sum(st.step_len(nodes) for st in steps)


def _step_seq_upper(step: Step, nodes: Mapping[str, str]) -> str:
    raw = revcomp(nodes[step.node_id]) if step.orient == "-" else nodes[step.node_id]
    if step.is_partial:
        raw = raw[step.slice_start : (len(raw) if step.slice_end is None else step.slice_end)]
    return raw.upper()


def _codes_to_tokens(codes: np.ndarray) -> tuple[tuple[str, str], ...]:
    return tuple((str(abs(c)), "+" if c > 0 else "-") for c in codes.tolist())


def _slice_unit_and_nids(
    steps: Sequence[Step], start: int, end: int, period: int
) -> tuple[tuple[tuple[str, str], ...], frozenset[str]]:
    if isinstance(steps, LazyStepTuple):
        codes = steps._codes
        return canonical_rotation(_codes_to_tokens(codes[start : start + period])), frozenset(
            str(int(n)) for n in np.unique(np.abs(codes[start:end])).tolist()
        )
    return canonical_rotation(tuple(st.token for st in steps[start : start + period])), frozenset(
        st.node_id for st in steps[start:end]
    )


def _ref_bounds(ranges: Sequence[tuple[int, int]], cum_off: Any, r: int) -> tuple[int, int]:
    return (int(cum_off[r]), int(cum_off[r + 1])) if cum_off is not None else ranges[r]


def _ranges_overlap(s: int, e: int, ranges: Sequence[tuple[int, int]]) -> bool:
    return any((rs <= s <= re) if s == e else (max(s, rs) < min(e, re)) for rs, re in ranges)


def _build_graph_n_mask(graph: GFAGraph) -> np.ndarray | None:
    nodes = graph.nodes
    if not isinstance(nodes, CompactNodeStore) or nodes._extra:
        return None
    buf = np.frombuffer(nodes._seq_bytes, dtype=np.uint8)
    n_pos = np.flatnonzero((buf == 78) | (buf == 110))
    if int(n_pos.shape[0]) == 0:
        return np.empty(0, dtype=bool)
    mask = np.zeros(nodes._max_nid + 1, dtype=bool)
    mask[np.searchsorted(nodes._offsets[1:-1], n_pos, side="right").astype(np.int32)] = True
    return mask


def _build_frag_n_prefix(steps: Sequence[Step], n_mask: np.ndarray | None) -> np.ndarray | None:
    if n_mask is None or not isinstance(steps, LazyStepTuple):
        return None
    if int(n_mask.shape[0]) == 0:
        return np.empty(0, dtype=np.int32)
    codes = steps._codes
    n = int(codes.shape[0])
    cum = np.zeros(n + 1, dtype=np.int32)
    if n > 0:
        nids, mlen = np.abs(codes), int(n_mask.shape[0])
        np.cumsum((nids < mlen) & n_mask[np.minimum(nids, mlen - 1)], dtype=np.int32, out=cum[1:])
    return cum


def _extract_inv_split_points(prov: Sequence[StepProvenance]) -> tuple[int, ...] | None:
    if not isinstance(prov, LazyProvenanceTuple):
        return None
    if not prov._inv_intervals:
        return ()
    n = len(prov)
    return tuple(sorted({
        rel for iv_s, iv_e in prov._inv_intervals
        for rel in (iv_s - prov._slice_start, iv_e - prov._slice_start) if 0 < rel <= n
    }))


def _build_merged_inv_bounds(
    inv_chains: Sequence[Any], unnorm_branch_ranges: Sequence[tuple[int, int]]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    ivs = [(ch.branch_start_idx, ch.branch_end_idx) for ch in inv_chains if ch.branch_start_idx <= ch.branch_end_idx]
    ivs.extend((us, ue - 1) for us, ue in unnorm_branch_ranges if us < ue)
    if not ivs:
        return (), ()
    ivs.sort()
    ms, me = [ivs[0][0]], [ivs[0][1]]
    for s, e in ivs[1:]:
        if s <= me[-1] + 1:
            me[-1] = max(me[-1], e)
        else:
            ms.append(s)
            me.append(e)
    return tuple(ms), tuple(me)


def _canonicalize_unit(unit_tokens: Sequence[tuple[str, str]]) -> tuple[tuple[tuple[str, str], ...], Literal["+", "-"]]:
    fwd = canonical_rotation(unit_tokens)
    rev = canonical_rotation(tuple((nid, "-" if ori == "+" else "+") for nid, ori in reversed(unit_tokens)))
    return (fwd, "+") if fwd <= rev else (rev, "-")


def _occ_from_nids(nids: np.ndarray, max_compact_nid: int) -> Mapping[str, int]:
    if max_compact_nid > 0 and (int(nids.shape[0]) == 0 or int(nids.max()) <= max_compact_nid):
        return _CompactOccMap.from_nids(nids, max_compact_nid)
    u_nids, cnts = np.unique(nids, return_counts=True)
    return collections.Counter({str(int(n)): int(c) for n, c in zip(u_nids.tolist(), cnts.tolist())})


def _count_fragment_nodes(steps: Sequence[Step], max_compact_nid: int = 0) -> Mapping[str, int]:
    if isinstance(steps, LazyStepTuple) and len(steps) > 10_000:
        return _occ_from_nids(np.abs(steps._codes), max_compact_nid)
    return collections.Counter(st.node_id for st in steps)


def _merge_hap_node_occ(frags: Sequence[_HapFragmentInfo], max_compact_nid: int) -> Mapping[str, int]:
    if len(frags) == 1:
        return frags[0].raw_node_occ
    if max_compact_nid > 0 and frags and all(isinstance(fi.raw_frag.steps, LazyStepTuple) for fi in frags) and sum(len(fi.raw_frag.steps) for fi in frags) > 10_000:
        return _occ_from_nids(np.concatenate([np.abs(fi.raw_frag.steps._codes) for fi in frags]), max_compact_nid)
    total_cnt: collections.Counter[str] = collections.Counter()
    for info in frags:
        total_cnt.update(info.raw_node_occ)
    return total_cnt


def _build_ref_fragment_info(
    graph: GFAGraph, ref_anchor_map: Mapping[str, tuple[int, str]], n_mask: np.ndarray | None
) -> _HapFragmentInfo:
    ref_frag, ref_steps = graph.ref_fragment, graph.ref_fragment.steps
    n_ref, max_nid = len(ref_steps), graph.nodes._max_nid if isinstance(graph.nodes, CompactNodeStore) else 0
    if isinstance(ref_anchor_map, _LazyRefAnchorMap) and _can_use_codes((ref_steps,), graph.nodes):
        r_codes = ref_steps._codes
        uniq_idx = np.flatnonzero(ref_anchor_map.ranks_of_codes(r_codes) >= 0).astype(np.int32)
        main_chain: Any = LazyProjectedAnchorSequence(
            uniq_idx, uniq_idx, np.ones(int(uniq_idx.shape[0]), dtype=np.int8),
            graph.nodes._node_lens[np.abs(r_codes[uniq_idx])], ref_steps, ref_frag.provenance,
        )
    else:
        main_chain = [
            ProjectedAnchor(i, i, "+", st.node_id, st.step_len(graph.nodes), st, ref_frag.provenance[i])
            for i, st in enumerate(ref_steps) if _is_full_step(st) and st.node_id in ref_anchor_map
        ]
    return _HapFragmentInfo(
        ref_frag, ref_frag, ref_frag.provenance, (), (), main_chain, main_chain, {},
        _count_fragment_nodes(ref_steps, max_nid), 0 if n_ref > 0 else 10**9, (n_ref - 1) if n_ref > 0 else -1,
        _build_frag_n_prefix(ref_steps, n_mask), _extract_inv_split_points(ref_frag.provenance), is_ref=True,
    )


def _analyze_single_fragment(
    frag: PathFragment, graph: GFAGraph, config: BuildConfig,
    precomputed_anchor_map: Mapping[str, tuple[int, str]], n_mask: np.ndarray | None,
) -> _HapFragmentInfo:
    oriented = orient_contig_top_level(frag, graph)
    inv_res = normalize_inversions_top_level(oriented, graph, config)
    norm_frag = inv_res.normalized_fragment
    proj = project_steps_onto_backbone(
        norm_frag.steps, norm_frag.provenance, graph.ref_fragment.steps,
        graph.nodes, precomputed_anchor_map=precomputed_anchor_map,
    )
    main_chain, _ = compute_weighted_lis(proj)
    main_rank_to_b: Any = (
        _LazyRankLookup(main_chain.rank_in_b, main_chain.branch_step_idx)
        if isinstance(main_chain, LazyProjectedAnchorSequence)
        else {anc.rank_in_b: anc.branch_step_idx for anc in main_chain}
    )
    if isinstance(proj, LazyProjectedAnchorSequence):
        min_r, max_r = (int(proj.rank_in_b.min()), int(proj.rank_in_b.max())) if int(proj.rank_in_b.shape[0]) > 0 else (10**9, -1)
    else:
        all_proj = [anc.rank_in_b for anc in proj]
        min_r, max_r = (min(all_proj), max(all_proj)) if all_proj else (10**9, -1)
    max_nid = graph.nodes._max_nid if isinstance(graph.nodes, CompactNodeStore) else 0
    inv_ms, inv_me = _build_merged_inv_bounds(inv_res.chains, inv_res.unnormalized_branch_ranges)
    return _HapFragmentInfo(
        frag, norm_frag, oriented.provenance, inv_res.unnormalized_branch_ranges, inv_res.chains,
        proj, main_chain, main_rank_to_b, _count_fragment_nodes(frag.steps, max_nid), min_r, max_r,
        _build_frag_n_prefix(norm_frag.steps, n_mask), _extract_inv_split_points(oriented.provenance), inv_ms, inv_me,
    )


def _build_hap_index(
    graph: GFAGraph, config: BuildConfig, threads: int
) -> tuple[Mapping[str, tuple[int, str]], dict[str, list[_HapFragmentInfo]], dict[str, Mapping[str, int]]]:
    ref_steps = graph.ref_fragment.steps
    if _can_use_codes((ref_steps,), graph.nodes) and (len(ref_steps) == 0 or int(np.abs(ref_steps._codes).max()) <= graph.nodes._max_nid):
        nid_to_rank, nid_to_sign = _get_lazy_backbone_anchor_arrays(ref_steps, graph.nodes._max_nid)
        ref_anchor_map: Mapping[str, tuple[int, str]] = _LazyRefAnchorMap(nid_to_rank, nid_to_sign)
        max_nid = graph.nodes._max_nid
    else:
        ref_anchor_map, max_nid = build_backbone_anchor_map(ref_steps), 0

    n_mask = _build_graph_n_mask(graph)
    ref_info = _build_ref_fragment_info(graph, ref_anchor_map, n_mask)
    alt_sorted = sorted(graph.alt_fragments, key=lambda f: (f.hap_id, f.src_path, f.base_offset))
    if threads > 1 and len(alt_sorted) >= 2:
        with ThreadPoolExecutor(max_workers=min(threads, len(alt_sorted))) as pool:
            alt_infos = list(pool.map(lambda f: _analyze_single_fragment(f, graph, config, ref_anchor_map, n_mask), alt_sorted))
    else:
        alt_infos = [_analyze_single_fragment(f, graph, config, ref_anchor_map, n_mask) for f in alt_sorted]

    frags_by_hap: dict[str, list[_HapFragmentInfo]] = collections.defaultdict(list)
    frags_by_hap[graph.ref_fragment.hap_id].append(ref_info)
    for info in alt_infos:
        frags_by_hap[info.raw_frag.hap_id].append(info)
    node_occ_by_hap = {h: _merge_hap_node_occ(frags_by_hap.get(h, ()), max_nid) for h in sorted(graph.all_haplotypes)}
    return ref_anchor_map, frags_by_hap, node_occ_by_hap


def _resolve_centromere_ranges(
    graph: GFAGraph, config: BuildConfig, explicit_ranges: Sequence[tuple[int, int]]
) -> list[tuple[int, int]]:
    ranges = [(int(s), int(e)) for s, e in explicit_ranges if s < e]
    if config.effective_centromere_mode != "off" and config.centromere_bed is not None:
        cen_regs, _ = delimit_centromere_regions(graph, config)
        ranges.extend((reg.ref_start, reg.ref_end) for reg in cen_regs if reg.ref_start < reg.ref_end)
    return sorted(set(ranges))


def _anchor_pos_in_inv(b_pos: int, frag_info: _HapFragmentInfo) -> bool:
    starts = frag_info.inv_merged_starts
    if not starts:
        return False
    idx = bisect.bisect_right(starts, b_pos) - 1
    return idx >= 0 and b_pos <= frag_info.inv_merged_ends[idx]


def _has_internal_discontinuity(frag_info: _HapFragmentInfo, b_l: int, b_r: int) -> bool:
    pts = frag_info.inv_split_points
    if pts is not None:
        return bool(pts) and bisect.bisect_right(pts, b_l) < bisect.bisect_right(pts, b_r)
    return any(not _step_boundary_contiguous(frag_info.oriented_prov, idx) for idx in range(b_l + 1, b_r + 1))


def _has_frag_assembly_gap(
    frag_info: _HapFragmentInfo, steps: Sequence[Step], b_l: int, b_r: int, nodes: Mapping[str, str]
) -> bool:
    cum = frag_info.cum_n_steps
    if cum is not None:
        return int(cum.shape[0]) > 0 and int(cum[b_r + 1]) - int(cum[b_l]) > 0
    return any("N" in _step_seq_upper(st, nodes) for st in steps[b_l : b_r + 1])


def _find_anchor_candidates(
    r_lo: int, r_hi: int, ctx: _AnchorSearchCtx, protected_nids: AbstractSet[str]
) -> tuple[list[int], list[int], bool]:
    ref_steps = ctx.graph.ref_fragment.steps
    n_ref, ranges, cum_off = len(ref_steps), ctx.graph.ref_step_ranges, ctx.graph._ref_cum_offsets
    inner_start_bp = _ref_bounds(ranges, cum_off, r_lo)[0] if r_lo < n_ref else len(ctx.graph.ref_seq)
    inner_end_bp = _ref_bounds(ranges, cum_off, r_hi - 1)[1] if (r_hi > r_lo and r_hi <= n_ref) else inner_start_bp
    use_lazy = isinstance(ref_steps, LazyStepTuple) and isinstance(ctx.ref_anchor_map, _LazyRefAnchorMap)
    if use_lazy:
        ref_codes = ref_steps._codes
        nid_to_rank, max_nid = ctx.ref_anchor_map.nid_to_rank, ctx.ref_anchor_map._max_nid  # type: ignore[attr-defined]
        prot_ints = {int(x) for x in protected_nids if is_compact_nid_str(x)}

    left_cands: list[int] = []
    right_cands: list[int] = []
    has_wider = False
    for is_left, indices, target in ((True, range(r_lo - 1, -1, -1), left_cands), (False, range(r_hi, n_ref), right_cands)):
        for r in indices:
            if use_lazy:
                nid = abs(int(ref_codes[r]))
                if nid > max_nid or int(nid_to_rank[nid]) < 0 or nid in prot_ints:
                    continue
            else:
                st = ref_steps[r]
                if not _is_full_step(st) or st.node_id not in ctx.ref_anchor_map or st.node_id in protected_nids:
                    continue
            rs_bp, re_bp = _ref_bounds(ranges, cum_off, r)
            if ctx.cen_ranges and _ranges_overlap(rs_bp, re_bp, ctx.cen_ranges):
                continue
            if (inner_end_bp - re_bp if is_left else rs_bp - inner_start_bp) > ctx.max_interval_bp:
                has_wider = True
                break
            target.append(r)
            if len(target) >= 64:
                break
    return left_cands, right_cands, has_wider


def _resolve_single_anchor_hap(
    r: int, hap: str, ref_hap: str, nid_int: int, nid_str: str, ctx: _AnchorSearchCtx
) -> tuple[bool, int, int | None, bool] | None:
    hap_frags = ctx.frags_by_hap.get(hap, ())
    if not hap_frags or hap == ref_hap:
        return None
    occ_map = ctx.node_occ_by_hap.get(hap, {})
    occ = occ_map.get_int(nid_int) if (isinstance(occ_map, _CompactOccMap) and nid_int > 0) else occ_map.get(nid_str or str(nid_int), 0)
    if occ != 1:
        return (False, -1, None, True)
    if len(hap_frags) == 1:
        fi_idx, fi = 0, hap_frags[0]
    else:
        key_s = nid_str or str(nid_int)
        fi_idx = next(
            (i for i, f in enumerate(hap_frags) if (f.raw_node_occ.get_int(nid_int) if (isinstance(f.raw_node_occ, _CompactOccMap) and nid_int > 0) else f.raw_node_occ.get(key_s, 0)) > 0),
            -1,
        )
        if fi_idx < 0:
            return (False, -1, None, True)
        fi = hap_frags[fi_idx]
    b_pos = fi.main_rank_to_b.get(r)
    return (True, fi_idx, b_pos, (b_pos is not None) and (not _anchor_pos_in_inv(b_pos, fi)))


def _resolve_rank_tuple(ctx: _AnchorSearchCtx, r: int) -> tuple[tuple[bool, int, int | None, bool] | None, ...]:
    cached = ctx.rank_cache.get(r)
    if cached is not None:
        return cached
    ref_steps, ref_hap = ctx.graph.ref_fragment.steps, ctx.graph.ref_fragment.hap_id
    nid_int, nid_str = (abs(int(ref_steps._codes[r])), "") if isinstance(ref_steps, LazyStepTuple) else (-1, ref_steps[r].node_id)
    res = tuple(_resolve_single_anchor_hap(r, hap, ref_hap, nid_int, nid_str, ctx) for hap in ctx.eff_haps)
    if len(ctx.rank_cache) >= 32_768:
        ctx.rank_cache.clear()
    ctx.rank_cache[r] = res
    return res


def _eval_pair_cached(
    ctx: _AnchorSearchCtx, r_l: int, r_r: int
) -> tuple[int, dict[str, tuple[str, str, _HapFragmentInfo | None, int | None, int | None]]]:
    l_tup, r_tup = _resolve_rank_tuple(ctx, r_l), _resolve_rank_tuple(ctx, r_r)
    ref_hap, ref_steps, nodes = ctx.graph.ref_fragment.hap_id, ctx.graph.ref_fragment.steps, ctx.graph.nodes
    evals: dict[str, tuple[str, str, _HapFragmentInfo | None, int | None, int | None]] = {}
    sup = 0
    for idx_h, hap in enumerate(ctx.eff_haps):
        hap_frags = ctx.haps_frags[idx_h]
        if not hap_frags:
            evals[hap] = ("not_spanned", "not_spanned", None, None, None)
            continue
        if hap == ref_hap:
            ref_info = hap_frags[0]
            ok = not _has_frag_assembly_gap(ref_info, ref_steps, r_l, r_r, nodes)
            evals[hap] = ("measurable", ".", ref_info, r_l, r_r) if ok else ("not_spanned", "not_spanned", None, None, None)
            sup += int(ok)
            continue
        lt, rt = l_tup[idx_h], r_tup[idx_h]
        assert lt is not None and rt is not None
        occ_l, fl_i, b_l, inv_l = lt
        occ_r, fr_i, b_r, inv_r = rt
        if not occ_l or not occ_r:
            evals[hap] = ("anchor_missing", "anchor_missing", None, None, None)
        elif fl_i != fr_i:
            evals[hap] = ("not_spanned", "not_spanned", None, None, None)
        else:
            fi = hap_frags[fl_i]
            multi_conf = len(hap_frags) > 1 and any(o is not fi and o.min_proj_rank <= r_r and o.max_proj_rank >= r_l for o in hap_frags)
            if multi_conf or b_l is None or b_r is None or b_l >= b_r or not inv_l or not inv_r:
                evals[hap] = ("structural_conflict", "structural_conflict", None, None, None)
            elif _has_internal_discontinuity(fi, b_l, b_r) or _has_frag_assembly_gap(fi, fi.norm_frag.steps, b_l, b_r, nodes):
                evals[hap] = ("not_spanned", "not_spanned", None, None, None)
            else:
                evals[hap] = ("measurable", ".", fi, b_l, b_r)
                sup += 1
    return sup, evals


def _make_anchor_diag(
    r_l: int | None, r_r: int | None, ref_s: int, ref_e: int, support_cnt: int, ctx: _AnchorSearchCtx
) -> AnchorPairDiagnostic:
    ref_steps, ranges = ctx.graph.ref_fragment.steps, ctx.graph.ref_step_ranges
    return AnchorPairDiagnostic(
        left_rank=r_l, right_rank=r_r,
        left_anchor=f"{r_l}:{ref_steps[r_l].node_id}{ref_steps[r_l].orient}" if r_l is not None else "VIRTUAL_START",
        right_anchor=f"{r_r}:{ref_steps[r_r].node_id}{ref_steps[r_r].orient}" if r_r is not None else "VIRTUAL_END",
        left_anchor_bp=(ranges[r_l][1] - ranges[r_l][0]) if r_l is not None else 0,
        right_anchor_bp=(ranges[r_r][1] - ranges[r_r][0]) if r_r is not None else 0,
        ref_start=ref_s, ref_end=ref_e, ref_bp=max(0, ref_e - ref_s),
        core_support_count=support_cnt, total_haps=len(ctx.eff_haps),
        in_centromere=_ranges_overlap(ref_s, ref_e, ctx.cen_ranges),
    )


def _rank_valid_mask(ctx: _AnchorSearchCtx, r: int, indices: Sequence[int] | None) -> int:
    if indices is None:
        tup = _resolve_rank_tuple(ctx, r)
        mask = (1 << ctx.ref_idx) if (ctx.has_ref and ctx.ref_idx >= 0) else 0
        for idx_h, t in enumerate(tup):
            if t is not None and t[0] and t[2] is not None and t[3]:
                mask |= 1 << idx_h
        return mask
    cached = ctx.rank_cache.get(r)
    ref_steps, ref_hap = ctx.graph.ref_fragment.steps, ctx.graph.ref_fragment.hap_id
    nid_int, nid_str = ((abs(int(ref_steps._codes[r])), "") if isinstance(ref_steps, LazyStepTuple) else (-1, ref_steps[r].node_id)) if cached is None else (-1, "")
    mask = 0
    for bit_i, idx_h in enumerate(indices):
        t = cached[idx_h] if cached is not None else _resolve_single_anchor_hap(r, ctx.eff_haps[idx_h], ref_hap, nid_int, nid_str, ctx)
        if t is not None and t[0] and t[2] is not None and t[3]:
            mask |= 1 << bit_i
    return mask


def _finish_core_pair_with_masks(
    ctx: _AnchorSearchCtx, left_cands: Sequence[int], right_cands: Sequence[int],
    l_ends: Sequence[int], r_starts: Sequence[int], stop_target: int,
    done_pairs: set[tuple[int, int]], evaluated: list[tuple[int, int, int, int, dict[str, Any]]],
) -> tuple[tuple[int, int, int, int, dict[str, Any]] | None, list[tuple[int, int, int, int, dict[str, Any]]]]:
    l_masks = [_rank_valid_mask(ctx, r, None) for r in left_cands]
    r_masks = [_rank_valid_mask(ctx, r, None) for r in right_cands]
    stop_cands: list[tuple[int, int, int]] = []
    rest_cands: list[tuple[int, int, int, int, int]] = []
    for i, r_l in enumerate(left_cands):
        lm = l_masks[i]
        if lm == 0:
            continue
        for j, r_r in enumerate(right_cands):
            r_bp = r_starts[j] - l_ends[i]
            if r_bp > ctx.max_interval_bp:
                break
            if (i, j) in done_pairs:
                continue
            ub = (lm & r_masks[j]).bit_count()
            if ub >= stop_target:
                stop_cands.append((r_bp, -r_l, r_r))
            elif ub > 0:
                rest_cands.append((-ub, r_bp, -r_l, r_r, ub))

    for r_bp, neg_l, r_r in sorted(stop_cands):
        sup, evals = _eval_pair_cached(ctx, -neg_l, r_r)
        if sup > 0:
            item = (r_bp, neg_l, r_r, sup, evals)
            evaluated.append(item)
            if sup >= stop_target:
                return item, evaluated

    best_item = max(evaluated, default=None, key=lambda x: (x[3], (-x[0], -x[1], -x[2])))
    best_sup = best_item[3] if best_item is not None else 0
    for _, r_bp, neg_l, r_r, ub in sorted(rest_cands):
        if best_item is not None and (ub < best_sup or (ub == best_sup and (r_bp, neg_l, r_r) >= best_item[:3])):
            break
        sup, evals = _eval_pair_cached(ctx, -neg_l, r_r)
        if sup > 0:
            item = (r_bp, neg_l, r_r, sup, evals)
            evaluated.append(item)
            if best_item is None or sup > best_sup or (sup == best_sup and item[:3] < best_item[:3]):
                best_sup, best_item = sup, item
    return best_item, evaluated


def _find_core_pair_masked(
    ctx: _AnchorSearchCtx, left_cands: Sequence[int], right_cands: Sequence[int],
    l_ends: Sequence[int], r_starts: Sequence[int],
) -> tuple[tuple[int, int, int, int, dict[str, Any]] | None, list[tuple[int, int, int, int, dict[str, Any]]]]:
    if not left_cands or not right_cands:
        return None, []
    n_l, n_r, n_haps = len(left_cands), len(right_cands), len(ctx.eff_haps)
    maj_target = int(math.floor(n_haps * ctx.core_anchor_min_frac)) + 1
    stop_target = max(2 if n_haps >= 2 else 1, maj_target)

    heap: list[tuple[int, int, int, int, int]] = []
    if r_starts[0] - l_ends[0] <= ctx.max_interval_bp:
        heap.append((r_starts[0] - l_ends[0], -left_cands[0], right_cands[0], 0, 0))
    evaluated: list[tuple[int, int, int, int, dict[str, Any]]] = []
    done_pairs: set[tuple[int, int]] = set()
    pops = 0
    while heap:
        r_bp, neg_l, r_r, i, j = heapq.heappop(heap)
        if j == 0 and i + 1 < n_l and r_starts[0] - l_ends[i + 1] <= ctx.max_interval_bp:
            heapq.heappush(heap, (r_starts[0] - l_ends[i + 1], -left_cands[i + 1], right_cands[0], i + 1, 0))
        if j + 1 < n_r and r_starts[j + 1] - l_ends[i] <= ctx.max_interval_bp:
            heapq.heappush(heap, (r_starts[j + 1] - l_ends[i], neg_l, right_cands[j + 1], i, j + 1))
        done_pairs.add((i, j))
        pops += 1
        sup, evals = _eval_pair_cached(ctx, -neg_l, r_r)
        if sup > 0:
            item = (r_bp, neg_l, r_r, sup, evals)
            evaluated.append(item)
            if sup >= stop_target:
                return item, evaluated
        if pops >= 8 and heap:
            return _finish_core_pair_with_masks(ctx, left_cands, right_cands, l_ends, r_starts, stop_target, done_pairs, evaluated)

    if not evaluated:
        return None, evaluated
    max_sup = max(x[3] for x in evaluated)
    core_min = min(max_sup, max(2 if max_sup >= 2 else 1, maj_target))
    return min((x for x in evaluated if x[3] >= core_min), key=lambda x: (x[0], x[1], x[2], -x[3])), evaluated


def _find_parent_pair_pruned(
    ctx: _AnchorSearchCtx, core_l: int, core_r: int,
    core_evals: Mapping[str, tuple[str, str, _HapFragmentInfo | None, int | None, int | None]],
    left_cands: Sequence[int], right_cands: Sequence[int],
    l_ends: Sequence[int], r_starts: Sequence[int], has_wider: bool,
) -> tuple[_ResolvedLocusPlan | None, dict[str, Any], set[str]]:
    broken_idx = [i for i, h in enumerate(ctx.eff_haps) if core_evals[h][0] in ("anchor_missing", "structural_conflict")]
    if not broken_idx:
        return None, dict(core_evals), set()

    broken_haps = {ctx.eff_haps[i] for i in broken_idx}
    perm_unspanned = sum(1 for i, h in enumerate(ctx.eff_haps) if core_evals[h][0] == "not_spanned" and len(ctx.haps_frags[i]) <= 1)
    max_possible_sup = len(ctx.eff_haps) - perm_unspanned
    enc_l = [(r_l, l_ends[i]) for i, r_l in enumerate(left_cands) if r_l <= core_l]
    enc_r = [(r_r, r_starts[j]) for j, r_r in enumerate(right_cands) if r_r >= core_r]
    l_masks = {r_l: _rank_valid_mask(ctx, r_l, broken_idx) for r_l, _ in enc_l}
    r_masks = {r_r: _rank_valid_mask(ctx, r_r, broken_idx) for r_r, _ in enc_r}

    cand_enc: list[tuple[int, int, int, int, int]] = []
    for r_l, l_end in enc_l:
        lm = l_masks[r_l]
        if lm == 0:
            continue
        for r_r, r_start in enc_r:
            if r_l == core_l and r_r == core_r:
                continue
            r_bp = r_start - l_end
            if r_bp > ctx.max_interval_bp:
                break
            ub_fix = (lm & r_masks[r_r]).bit_count()
            if ub_fix > 0:
                cand_enc.append((-ub_fix, r_bp, -r_l, r_r, ub_fix))

    best_p: tuple[int, int, int, int, int, int, int, dict[str, Any]] | None = None
    n_broken = len(broken_idx)
    for _, r_bp, neg_l, r_r, ub_fix in sorted(cand_enc):
        r_l = -neg_l
        if best_p is not None and (
            ub_fix < best_p[0]
            or (ub_fix == best_p[0] and best_p[1] >= max_possible_sup - (n_broken - ub_fix) and (-r_bp, r_l, -r_r) < (best_p[2], best_p[3], best_p[4]))
        ):
            break
        sup, evals = _eval_pair_cached(ctx, r_l, r_r)
        fixed = sum(1 for i in broken_idx if evals[ctx.eff_haps[i]][0] == "measurable")
        if fixed > 0:
            cand_score = (fixed, sup, -r_bp, r_l, -r_r, r_l, r_r, evals)
            if best_p is None or cand_score[:5] > best_p[:5]:
                best_p = cand_score

    updated_core, budget_haps, parent_plan = dict(core_evals), set(), None
    if best_p is not None:
        _, p_sup, _, _, _, p_l, p_r, p_evals = best_p
        p_s, p_e = ctx.graph.ref_step_ranges[p_l][1], ctx.graph.ref_step_ranges[p_r][0]
        parent_plan = _ResolvedLocusPlan(
            "parent", ctx.graph.ref_chrom, p_l + 1, p_r, p_l, p_r, p_s, p_e,
            _make_anchor_diag(p_l, p_r, p_s, p_e, p_sup, ctx), p_evals,
        )
        for h in broken_haps:
            if p_evals[h][0] == "measurable" and updated_core[h][0] == "structural_conflict":
                updated_core[h] = ("anchor_missing", "anchor_missing", None, None, None)
        if has_wider:
            budget_haps.update(h for h in broken_haps if p_evals[h][0] == "anchor_missing")
    elif has_wider:
        budget_haps.update(h for h, ev in core_evals.items() if ev[0] == "anchor_missing")

    for h in budget_haps:
        updated_core[h] = ("anchor_missing", "budget_exhausted", None, None, None)
    return parent_plan, updated_core, budget_haps


def _select_two_tier_anchors(
    r_lo: int, r_hi: int, protected_nids: AbstractSet[str], ctx: _AnchorSearchCtx
) -> tuple[_ResolvedLocusPlan, _ResolvedLocusPlan | None]:
    ranges, cum_off, n_ref = ctx.graph.ref_step_ranges, ctx.graph._ref_cum_offsets, len(ctx.graph.ref_fragment.steps)
    raw_ref_s = ranges[r_lo][0] if r_lo < n_ref else len(ctx.graph.ref_seq)
    raw_ref_e = ranges[r_hi - 1][1] if (r_hi > r_lo and r_hi <= n_ref) else raw_ref_s

    left_cands, right_cands, has_wider = _find_anchor_candidates(r_lo, r_hi, ctx, protected_nids)
    l_ends = [_ref_bounds(ranges, cum_off, r)[1] for r in left_cands]
    r_starts = [_ref_bounds(ranges, cum_off, r)[0] for r in right_cands]
    if not has_wider and l_ends and r_starts and (r_starts[-1] - l_ends[-1] > ctx.max_interval_bp):
        has_wider = True

    best_core, _ = _find_core_pair_masked(ctx, left_cands, right_cands, l_ends, r_starts)
    if best_core is None:
        reason = "budget_exhausted" if (has_wider or raw_ref_e - raw_ref_s > ctx.max_interval_bp) else "anchor_missing"
        return (
            _ResolvedLocusPlan(
                "unanchored", ctx.graph.ref_chrom, r_lo, r_hi, None, None, raw_ref_s, raw_ref_e,
                _make_anchor_diag(None, None, raw_ref_s, raw_ref_e, 0, ctx),
                {h: ("anchor_missing", reason, None, None, None) for h in ctx.eff_haps},
            ),
            None,
        )

    _, neg_l, core_r, core_sup, core_evals = best_core
    core_l = -neg_l
    core_s, core_e = ranges[core_l][1], ranges[core_r][0]
    parent_plan, updated_core, budget_haps = _find_parent_pair_pruned(
        ctx, core_l, core_r, core_evals, left_cands, right_cands, l_ends, r_starts, has_wider
    )
    pkey = (parent_plan.anc_l, parent_plan.anc_r) if parent_plan and parent_plan.anc_l is not None and parent_plan.anc_r is not None else None
    return (
        _ResolvedLocusPlan(
            "core", ctx.graph.ref_chrom, core_l + 1, core_r, core_l, core_r, core_s, core_e,
            _make_anchor_diag(core_l, core_r, core_s, core_e, core_sup, ctx), updated_core,
            parent_key=pkey, budget_exhausted_haps=budget_haps,
        ),
        parent_plan,
    )


def _extract_repeat_slices_codes(codes: np.ndarray) -> list[tuple[int, int]]:
    """Exact iterative unique-token barrier decomposition on signed int32 step codes."""
    stack, out = [(0, int(codes.shape[0]))], []
    while stack:
        s, e = stack.pop()
        if e - s < 2:
            continue
        _, inv, cnt = np.unique(codes[s:e], return_inverse=True, return_counts=True)
        if not bool(np.any(cnt >= 2)):
            continue
        rep_mask = cnt[inv] >= 2
        if bool(np.all(rep_mask)):
            out.append((s, e))
        else:
            padded = np.empty(int(rep_mask.shape[0]) + 2, dtype=bool)
            padded[0], padded[1:-1], padded[-1] = False, rep_mask, False
            edges = np.flatnonzero(padded[1:] != padded[:-1])
            for k in range(0, int(edges.shape[0]), 2):
                rs, re_i = int(edges[k]), int(edges[k + 1])
                if re_i - rs >= 2:
                    stack.append((s + rs, s + re_i))
    out.sort()
    return out


def _iter_runs_fast(steps: Sequence[Step]) -> Iterator[tuple[int, int, int]]:
    if isinstance(steps, LazyStepTuple):
        codes = steps._codes
        slices = [(0, int(codes.shape[0]))] if int(codes.shape[0]) <= 32 else _extract_repeat_slices_codes(codes)
        for s, e in slices:
            for rs_rel, re_rel, period in primitive_runs(codes[s:e].tolist()):
                if re_rel - rs_rel >= 2 * period:
                    yield s + rs_rel, s + re_rel, period
        return
    for rs, re_idx, period in primitive_runs([st.token if _is_full_step(st) else None for st in steps]):
        if re_idx - rs >= 2 * period:
            yield rs, re_idx, period


def _enclosing_ref_ranks(
    mc: Sequence[ProjectedAnchor], mc_b_list: list[int] | None, mc_r_list: list[int] | None, bs: int, be: int, n_ref: int
) -> tuple[int, int] | None:
    if isinstance(mc, LazyProjectedAnchorSequence):
        li, ri = int(np.searchsorted(mc.branch_step_idx, bs, side="left")) - 1, int(np.searchsorted(mc.branch_step_idx, be - 1, side="right"))
        if li < 0 or ri >= len(mc):
            return None
        ra, rb = int(mc.rank_in_b[li]), int(mc.rank_in_b[ri])
    else:
        assert mc_b_list is not None and mc_r_list is not None
        li, ri = bisect.bisect_left(mc_b_list, bs) - 1, bisect.bisect_right(mc_b_list, be - 1)
        if li < 0 or ri >= len(mc):
            return None
        ra, rb = mc_r_list[li], mc_r_list[ri]
    return (ra, rb) if (0 <= ra < rb < n_ref) else None


def _discover_repeat_candidates(
    graph: GFAGraph, frags_by_hap: Mapping[str, Sequence[_HapFragmentInfo]]
) -> list[DiscoveryCandidate]:
    candidates: list[DiscoveryCandidate] = []
    ref_steps, ranges, ref_hap = graph.ref_fragment.steps, graph.ref_step_ranges, graph.ref_fragment.hap_id
    n_ref, cnt = len(ref_steps), 0

    for rs, re_idx, period in _iter_runs_fast(ref_steps):
        unit, p_nids = _slice_unit_and_nids(ref_steps, rs, re_idx, period)
        cnt += 1
        candidates.append(DiscoveryCandidate(
            f"RPT_REF_{cnt}", "repeat_candidate", graph.ref_chrom, rs, re_idx,
            ranges[rs][0], ranges[re_idx - 1][1], ref_hap, unit, p_nids,
        ))

    for hap_id in sorted(frags_by_hap.keys()):
        if hap_id == ref_hap:
            continue
        for fi in frags_by_hap[hap_id]:
            mc = fi.main_chain
            if len(mc) < 2:
                continue
            b_steps = fi.norm_frag.steps
            mc_b = None if isinstance(mc, LazyProjectedAnchorSequence) else [a.branch_step_idx for a in mc]
            mc_r = None if isinstance(mc, LazyProjectedAnchorSequence) else [a.rank_in_b for a in mc]
            for bs, be, period in _iter_runs_fast(b_steps):
                bounds = _enclosing_ref_ranks(mc, mc_b, mc_r, bs, be, n_ref)
                if bounds is None:
                    continue
                ra, rb = bounds
                r_lo, r_hi = ra + 1, rb
                ref_s, ref_e = (ranges[r_lo][0], ranges[r_hi - 1][1]) if r_lo < r_hi else (ranges[rb][0], ranges[rb][0])
                unit, p_nids = _slice_unit_and_nids(b_steps, bs, be, period)
                cnt += 1
                candidates.append(DiscoveryCandidate(
                    f"RPT_ALT_{cnt}", "repeat_candidate", graph.ref_chrom, r_lo, r_hi,
                    ref_s, ref_e, hap_id, unit, p_nids, is_zero_width_ins=(r_lo == r_hi),
                ))
    return candidates


def _is_trivial_nonrepeat_micro_dev(
    ref_slice: Sequence[Step], br_slice: Sequence[Step], nodes: Mapping[str, str], min_sv_len: int,
    *, r_bp_val: int | None = None, b_bp_val: int | None = None,
) -> bool:
    r_bp = _steps_bp(ref_slice, nodes) if r_bp_val is None else r_bp_val
    b_bp = _steps_bp(br_slice, nodes) if b_bp_val is None else b_bp_val
    if r_bp >= min_sv_len or b_bp >= min_sv_len:
        return False
    if isinstance(ref_slice, LazyStepTuple) and isinstance(br_slice, LazyStepTuple):
        r_sub, b_sub = ref_slice._codes.tolist(), br_slice._codes.tolist()
        r_set, b_set = set(r_sub), set(b_sub)
        if len(r_set) == len(r_sub) and len(b_set) == len(b_sub) and not (r_set & b_set):
            return True
    if any(True for _ in primitive_runs([st.token if _is_full_step(st) else None for st in ref_slice])):
        return False
    if any(True for _ in primitive_runs([st.token if _is_full_step(st) else None for st in br_slice])):
        return False
    r_cnt = collections.Counter(st.token for st in ref_slice if _is_full_step(st))
    b_cnt = collections.Counter(st.token for st in br_slice if _is_full_step(st))
    return not (any(v >= 2 for v in r_cnt.values()) or any(v >= 2 for v in b_cnt.values()) or (r_cnt.keys() & b_cnt.keys()))


def _expand_dev_repeat_boundaries(
    ra: int, rb: int, br_steps: Sequence[Step], ref_steps: Sequence[Step]
) -> tuple[int, int, frozenset[str]]:
    prot: set[str] = set()
    n_ref = len(ref_steps)
    if isinstance(ref_steps, LazyStepTuple) and isinstance(br_steps, LazyStepTuple):
        ref_codes, br_nids = ref_steps._codes, set(np.abs(br_steps._codes).tolist())
        while ra > 0 and (nid := abs(int(ref_codes[ra]))) in br_nids:
            prot.add(str(nid))
            ra -= 1
        while rb < n_ref - 1 and (nid := abs(int(ref_codes[rb]))) in br_nids:
            prot.add(str(nid))
            rb += 1
        return ra, rb, frozenset(prot)
    br_nid_strs = {st.node_id for st in br_steps}
    while ra > 0 and ref_steps[ra].node_id in br_nid_strs:
        prot.add(ref_steps[ra].node_id)
        ra -= 1
    while rb < n_ref - 1 and ref_steps[rb].node_id in br_nid_strs:
        prot.add(ref_steps[rb].node_id)
        rb += 1
    return ra, rb, frozenset(prot)


def _append_dev_candidate(
    out: list[DiscoveryCandidate], hap_id: str, graph: GFAGraph, config: BuildConfig,
    max_interval_bp: int, r_lo: int, r_hi: int, ref_s: int, ref_e: int,
    br_steps: Sequence[Step], prot: frozenset[str], dev_idx: int, unr_idx: int, b_bp_val: int | None = None,
) -> tuple[int, int]:
    span_bp = ref_e - ref_s
    if span_bp > max_interval_bp or span_bp > config.max_jump:
        unr_idx += 1
        out.append(DiscoveryCandidate(
            f"UNRES_LJ_{unr_idx}", "unresolved_window", graph.ref_chrom, r_lo, r_hi, ref_s, ref_e, hap_id, protected_nids=prot
        ))
        return dev_idx, unr_idx
    if _is_trivial_nonrepeat_micro_dev(
        graph.ref_fragment.steps[r_lo:r_hi], br_steps, graph.nodes, config.min_sv_len, r_bp_val=span_bp, b_bp_val=b_bp_val
    ):
        return dev_idx, unr_idx
    dev_idx += 1
    out.append(DiscoveryCandidate(
        f"DEV_{dev_idx}", "raw_deviation", graph.ref_chrom, r_lo, r_hi, ref_s, ref_e, hap_id,
        protected_nids=prot, is_zero_width_ins=(r_lo == r_hi),
    ))
    return dev_idx, unr_idx


def _collect_lazy_gap_candidates(
    fi: _HapFragmentInfo, hap_id: str, graph: GFAGraph, config: BuildConfig,
    max_interval_bp: int, dev_idx: int, unr_idx: int,
) -> tuple[list[DiscoveryCandidate], int, int]:
    mc = fi.main_chain
    assert isinstance(mc, LazyProjectedAnchorSequence) and isinstance(fi.norm_frag.steps, LazyStepTuple)
    assert isinstance(graph.ref_fragment.steps, LazyStepTuple)
    assert graph._node_lens is not None and graph._ref_cum_offsets is not None and graph._nid_to_ref_rank is not None
    mc_b, mc_r = mc.branch_step_idx, mc.rank_in_b
    if int(mc_b.shape[0]) <= 1:
        return [], dev_idx, unr_idx
    f_codes, r_codes = fi.norm_frag.steps._codes, graph.ref_fragment.steps._codes
    f_nids, r_rank_len = np.abs(f_codes), int(graph._nid_to_ref_rank.shape[0])
    frag_cum_bp = np.zeros(int(f_codes.shape[0]) + 1, dtype=np.int64)
    np.cumsum(graph._node_lens[f_nids], dtype=np.int64, out=frag_cum_bp[1:])
    frag_cum_uniq = np.zeros(int(f_codes.shape[0]) + 1, dtype=np.int32)
    np.cumsum(((f_nids < r_rank_len) & (graph._nid_to_ref_rank[np.minimum(f_nids, max(0, r_rank_len - 1))] >= 0)), dtype=np.int32, out=frag_cum_uniq[1:])

    b_starts, b_ends, r_starts, r_ends = mc_b[:-1] + 1, mc_b[1:], mc_r[:-1] + 1, mc_r[1:]
    b_lens, r_lens = b_ends - b_starts, r_ends - r_starts
    diff_mask = (b_lens != r_lens) | (b_lens > 0)
    one_step = (b_lens == 1) & (r_lens == 1)
    if bool(np.any(one_step)):
        oi = np.flatnonzero(one_step)
        diff_mask[oi[f_codes[b_starts[oi]] == r_codes[r_starts[oi]]]] = False

    b_bp, r_bp = frag_cum_bp[b_ends] - frag_cum_bp[b_starts], graph._ref_cum_offsets[r_ends] - graph._ref_cum_offsets[r_starts]
    b_uniq = frag_cum_uniq[b_ends] - frag_cum_uniq[b_starts]
    min_sv = config.min_sv_len
    cand_mask = diff_mask & (
        (b_bp >= min_sv) | (r_bp >= min_sv) | (r_bp > max_interval_bp) | (r_bp > config.max_jump)
        | (b_uniq > 0) | (b_lens >= 2) | (r_lens >= 2)
    )
    out: list[DiscoveryCandidate] = []
    ref_cum, unnorm = graph._ref_cum_offsets, fi.unnorm_branch_ranges
    for k in np.flatnonzero(cand_mask).tolist():
        b_s, b_e, r_s, r_e = int(b_starts[k]), int(b_ends[k]), int(r_starts[k]), int(r_ends[k])
        if b_e - b_s == r_e - r_s > 1 and bool(np.array_equal(f_codes[b_s:b_e], r_codes[r_s:r_e])):
            continue
        if unnorm and _ranges_overlap(b_s, b_e, unnorm):
            continue
        ra, rb = int(mc_r[k]), int(mc_r[k + 1])
        br_slice = fi.norm_frag.steps[b_s:b_e]
        ra, rb, prot = _expand_dev_repeat_boundaries(ra, rb, br_slice, graph.ref_fragment.steps) if int(b_uniq[k]) > 0 else (ra, rb, frozenset())
        r_lo, r_hi = ra + 1, rb
        is_ins = r_lo == r_hi
        ref_s = int(ref_cum[rb]) if is_ins else int(ref_cum[r_lo])
        dev_idx, unr_idx = _append_dev_candidate(
            out, hap_id, graph, config, max_interval_bp, r_lo, r_hi, ref_s,
            ref_s if is_ins else int(ref_cum[r_hi]), br_slice, prot, dev_idx, unr_idx, b_bp_val=int(b_bp[k]),
        )
    return out, dev_idx, unr_idx


def _collect_frag_deviation_candidates(
    fi: _HapFragmentInfo, hap_id: str, graph: GFAGraph, config: BuildConfig,
    max_interval_bp: int, dev_idx: int, unr_idx: int,
) -> tuple[list[DiscoveryCandidate], int, int]:
    ref_steps, ranges = graph.ref_fragment.steps, graph.ref_step_ranges
    n_ref = len(ref_steps)
    out: list[DiscoveryCandidate] = []
    for ch in fi.inv_chains:
        if not ch.normalized:
            unr_idx += 1
            r_lo, r_hi = max(0, ch.rmin), min(n_ref, ch.rmax + 1)
            out.append(DiscoveryCandidate(
                f"UNRES_INV_{unr_idx}", "unresolved_window", graph.ref_chrom, r_lo, r_hi,
                ranges[r_lo][0], ranges[r_hi - 1][1], hap_id,
            ))

    if (
        isinstance(fi.main_chain, LazyProjectedAnchorSequence)
        and isinstance(fi.norm_frag.steps, LazyStepTuple)
        and isinstance(ref_steps, LazyStepTuple)
        and graph._node_lens is not None and graph._ref_cum_offsets is not None and graph._nid_to_ref_rank is not None
        and (int(fi.norm_frag.steps._codes.shape[0]) == 0 or int(np.abs(fi.norm_frag.steps._codes).max()) < int(graph._node_lens.shape[0]))
    ):
        gap_cands, dev_idx, unr_idx = _collect_lazy_gap_candidates(fi, hap_id, graph, config, max_interval_bp, dev_idx, unr_idx)
        out.extend(gap_cands)
        return out, dev_idx, unr_idx

    raw_devs = extract_deviations(
        fi.norm_frag, fi.main_chain, ref_steps, is_top_level=True, lo=0, hi=n_ref,
        unnormalized_branch_ranges=fi.unnorm_branch_ranges, all_projected_anchors=fi.proj_anchors,
    )
    for dev in raw_devs:
        if dev.is_unanchored_start or dev.is_unanchored_end:
            continue
        ra, rb, prot = _expand_dev_repeat_boundaries(int(dev.left_anchor_rank), int(dev.right_anchor_rank), dev.branch_steps, ref_steps)
        r_lo, r_hi = ra + 1, rb
        is_ins = r_lo == r_hi
        ref_s, ref_e = (ranges[rb][0], ranges[rb][0]) if is_ins else (ranges[r_lo][0], ranges[r_hi - 1][1])
        dev_idx, unr_idx = _append_dev_candidate(
            out, hap_id, graph, config, max_interval_bp, r_lo, r_hi, ref_s, ref_e, dev.branch_steps, prot, dev_idx, unr_idx
        )
    return out, dev_idx, unr_idx


def _discover_deviation_and_unresolved_candidates(
    graph: GFAGraph, frags_by_hap: Mapping[str, Sequence[_HapFragmentInfo]], config: BuildConfig,
    max_interval_bp: int, extra_intervals: Sequence[CandidateIntervalSeed],
) -> list[DiscoveryCandidate]:
    ranges, n_ref, ref_hap = graph.ref_step_ranges, len(graph.ref_fragment.steps), graph.ref_fragment.hap_id
    out: list[DiscoveryCandidate] = []
    dev_idx = unr_idx = 0
    for hap_id in sorted(frags_by_hap.keys()):
        if hap_id == ref_hap:
            continue
        for fi in frags_by_hap[hap_id]:
            sub, dev_idx, unr_idx = _collect_frag_deviation_candidates(fi, hap_id, graph, config, max_interval_bp, dev_idx, unr_idx)
            out.extend(sub)
    for s_idx, seed in enumerate(extra_intervals, start=1):
        r_lo = max(0, min(n_ref, seed.r_lo))
        r_hi = max(r_lo, min(n_ref, seed.r_hi))
        is_ins = r_lo == r_hi
        ref_s = ranges[r_lo][0] if r_lo < n_ref else len(graph.ref_seq)
        out.append(DiscoveryCandidate(
            seed.cand_id or f"SEED_{s_idx}", "unresolved_window", graph.ref_chrom, r_lo, r_hi,
            ref_s, ref_s if is_ins else ranges[r_hi - 1][1], seed.hap_id or ref_hap,
            seed.unit_tokens, is_zero_width_ins=is_ins,
        ))
    return out


def _finalize_locus_plans(
    core_by_key: Mapping[tuple[Any, ...], _ResolvedLocusPlan],
    parent_by_key: Mapping[tuple[int, int], _ResolvedLocusPlan],
    chrom: str,
) -> list[_ResolvedLocusPlan]:
    merged_plans: dict[tuple[Any, ...], _ResolvedLocusPlan] = dict(core_by_key)
    for pkey, pplan in parent_by_key.items():
        ckey: tuple[Any, ...] = ("CORE", pkey[0], pkey[1])
        if ckey in merged_plans:
            existing = merged_plans[ckey]
            seen_ids = {id(c) for c in existing.source_cands}
            for c in pplan.source_cands:
                if id(c) not in seen_ids:
                    seen_ids.add(id(c))
                    existing.source_cands.append(c)
            for u in pplan.units_seed:
                if u not in existing.units_seed:
                    existing.units_seed.append(u)
        else:
            merged_plans[("PARENT", pkey[0], pkey[1])] = pplan

    all_plans = sorted(
        merged_plans.values(),
        key=lambda pl: (
            pl.ref_start, pl.ref_end, 0 if pl.role == "core" else (1 if pl.role == "parent" else 2),
            pl.anc_l if pl.anc_l is not None else -1, pl.anc_r if pl.anc_r is not None else -1,
        ),
    )
    parent_id_by_key: dict[tuple[int, int], str] = {}
    core_idx = parent_idx = 0
    for pl in all_plans:
        if pl.role == "parent" and pl.anc_l is not None and pl.anc_r is not None:
            parent_idx += 1
            pl.region_id = f"{chrom}_RPT_P{parent_idx}"
            parent_id_by_key[(pl.anc_l, pl.anc_r)] = pl.region_id
        else:
            core_idx += 1
            pl.region_id = f"{chrom}_RPT_{core_idx}"
            if pl.anc_l is not None and pl.anc_r is not None:
                parent_id_by_key.setdefault((pl.anc_l, pl.anc_r), pl.region_id)
    for pl in all_plans:
        if pl.parent_key is not None and pl.parent_key in parent_id_by_key:
            pid = parent_id_by_key[pl.parent_key]
            pl.parent_region_id = pid if pid != pl.region_id else "."
    return all_plans


def _group_candidates_non_transitively(
    candidates: Sequence[DiscoveryCandidate], graph: GFAGraph, ref_anchor_map: Mapping[str, tuple[int, str]],
    frags_by_hap: Mapping[str, Sequence[_HapFragmentInfo]], node_occ_by_hap: Mapping[str, Mapping[str, int]],
    cen_ranges: Sequence[tuple[int, int]], max_interval_bp: int, core_anchor_min_frac: float,
) -> list[_ResolvedLocusPlan]:
    ref_hap = graph.ref_fragment.hap_id
    all_haps = tuple(sorted(graph.all_haplotypes, key=lambda h: (0 if h == ref_hap else 1, h)))
    haps_frags = tuple(frags_by_hap.get(h, ()) for h in all_haps)
    ref_idx = all_haps.index(ref_hap) if ref_hap in all_haps else -1
    ctx = _AnchorSearchCtx(
        graph, ref_anchor_map, all_haps, haps_frags, frags_by_hap, node_occ_by_hap, cen_ranges,
        max_interval_bp, core_anchor_min_frac, {}, ref_idx, bool(haps_frags[ref_idx]) if ref_idx >= 0 else False,
    )
    core_by_key: dict[tuple[Any, ...], _ResolvedLocusPlan] = {}
    parent_by_key: dict[tuple[int, int], _ResolvedLocusPlan] = {}
    protected_by_span: dict[tuple[int, int], set[str]] = collections.defaultdict(set)
    for cand in candidates:
        protected_by_span[(cand.r_lo, cand.r_hi)].update(cand.protected_nids)

    span_cache: dict[tuple[int, int], tuple[tuple[Any, ...], tuple[int, int] | None]] = {}
    for cand in candidates:
        span_key = (cand.r_lo, cand.r_hi)
        cached = span_cache.get(span_key)
        if cached is not None:
            gkey, pkey = cached
            targets = [core_by_key[gkey], *([parent_by_key[pkey]] if pkey is not None else ())]
        else:
            core_plan, parent_plan = _select_two_tier_anchors(cand.r_lo, cand.r_hi, protected_by_span[span_key], ctx)
            gkey = ("CORE", core_plan.anc_l, core_plan.anc_r) if (core_plan.anc_l is not None and core_plan.anc_r is not None) else ("UNANCH", cand.r_lo, cand.r_hi)
            pkey = (parent_plan.anc_l, parent_plan.anc_r) if (parent_plan is not None and parent_plan.anc_l is not None and parent_plan.anc_r is not None) else None
            span_cache[span_key] = (gkey, pkey)
            targets = [core_by_key.setdefault(gkey, core_plan)]
            if parent_plan is not None and pkey is not None:
                targets.append(parent_by_key.setdefault(pkey, parent_plan))
        for pl in targets:
            pl.source_cands.append(cand)
            if cand.unit_tokens and cand.unit_tokens not in pl.units_seed:
                pl.units_seed.append(cand.unit_tokens)
    return _finalize_locus_plans(core_by_key, parent_by_key, graph.ref_chrom)


def _hamming_within(seq_a: str, seq_b: str, max_diff: int) -> int | None:
    if len(seq_a) != len(seq_b):
        return None
    diff = 0
    for ca, cb in zip(seq_a, seq_b):
        if ca != cb:
            diff += 1
            if diff > max_diff:
                return None
    return diff


def _tokens_bp_cached(
    u: tuple[tuple[str, str], ...], nodes: Mapping[str, str], bp_cache: dict[tuple[tuple[str, str], ...], int]
) -> int:
    if u in bp_cache:
        return bp_cache[u]
    if isinstance(nodes, CompactNodeStore) and not nodes._extra and all(is_compact_nid_str(nid, nodes._max_nid) for nid, _ in u):
        bp = sum(int(nodes._node_lens[int(nid)]) for nid, _ in u)
    else:
        bp = _steps_bp([Step(nid, ori) for nid, ori in u], nodes)
    bp_cache[u] = bp
    return bp


def _spell_tokens_cached(toks: Sequence[tuple[str, str]], nodes: Mapping[str, str], cache: dict[tuple[str, str], str]) -> str:
    parts: list[str] = []
    for t in toks:
        s = cache.get(t)
        if s is None:
            s = _step_seq_upper(Step(t[0], t[1]), nodes)
            cache[t] = s
        parts.append(s)
    return "".join(parts)


def _are_equal_len_snp_variants(
    u_a: tuple[tuple[str, str], ...], u_b: tuple[tuple[str, str], ...], nodes: Mapping[str, str],
    bp_cache: dict[tuple[tuple[str, str], ...], int], tok_seq_cache: dict[tuple[str, str], str],
) -> bool:
    bp_a = _tokens_bp_cached(u_a, nodes, bp_cache)
    if bp_a != _tokens_bp_cached(u_b, nodes, bp_cache) or bp_a == 0:
        return False
    seq_a, max_d = _spell_tokens_cached(u_a, nodes, tok_seq_cache), (1 if bp_a < 20 else 2)
    if len(u_a) == 1 and len(u_b) == 1:
        hd = _hamming_within(seq_a, _spell_tokens_cached(u_b, nodes, tok_seq_cache), max_d)
        return hd is not None and hd > 0
    if len(u_a) > 1 and len(u_a) == len(u_b):
        for sh in range(len(u_b)):
            rot_b = tuple(u_b[sh:]) + tuple(u_b[:sh])
            if any(ta == tb for ta, tb in zip(u_a, rot_b)):
                hd = _hamming_within(seq_a, _spell_tokens_cached(rot_b, nodes, tok_seq_cache), max_d)
                if hd is not None and hd > 0:
                    return True
    return False


def _unique_steps_paths(all_paths: Sequence[Sequence[Step]]) -> list[Sequence[Step]]:
    seen_bytes: set[bytes] = set()
    seen_tuples: set[tuple[Step, ...]] = set()
    unique: list[Sequence[Step]] = []
    for p in all_paths:
        key: Any = p._codes.tobytes() if isinstance(p, LazyStepTuple) else tuple(p)
        seen = seen_bytes if isinstance(p, LazyStepTuple) else seen_tuples
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


def _unit_subsumed_by_composite_fast(
    sub_u: tuple[tuple[str, str], ...], comp_u: tuple[tuple[str, str], ...],
    path_reps: Sequence[tuple[tuple[Any, ...], frozenset[Any]]],
    code_key: Mapping[tuple[tuple[str, str], ...], tuple[int, ...]] | None,
    comp_rots_cache: dict[tuple[tuple[str, str], ...], set[tuple[Any, ...]]],
) -> bool:
    s_seq: tuple[Any, ...] = code_key[sub_u] if code_key is not None else sub_u
    c_seq: tuple[Any, ...] = code_key[comp_u] if code_key is not None else comp_u
    p_sub, p_comp = len(s_seq), len(c_seq)
    comp_rots = comp_rots_cache.get(comp_u)
    if comp_rots is None:
        comp_rots = {tuple(c_seq[r:] + c_seq[:r]) for r in range(p_comp)}
        if code_key is None:
            comp_rots.add(canonical_rotation(comp_u))
        comp_rots_cache[comp_u] = comp_rots
    sub_rots = {tuple(s_seq[r:] + s_seq[:r]) for r in range(p_sub)}
    comp_starts, sub_starts, sub_set = frozenset(rc[0] for rc in comp_rots), frozenset(rs[0] for rs in sub_rots), frozenset(s_seq)
    for seq_t, seq_set in path_reps:
        if not (sub_set & seq_set):
            continue
        n, i = len(seq_t), 0
        while i < n:
            st0 = seq_t[i]
            if st0 in comp_starts and i + p_comp <= n and seq_t[i : i + p_comp] in comp_rots:
                i += p_comp
            elif st0 in sub_starts and i + p_sub <= n and seq_t[i : i + p_sub] in sub_rots:
                return False
            else:
                i += 1
    return True


def _collect_locus_units(
    ref_inner: Sequence[Step], hap_inners: Sequence[Sequence[Step]],
    seed_units: Sequence[tuple[tuple[str, str], ...]], nodes: Mapping[str, str],
) -> list[tuple[tuple[str, str], ...]]:
    raw_units: list[tuple[tuple[str, str], ...]] = []
    seen_canon: set[tuple[tuple[str, str], ...]] = set()
    unique_paths = _unique_steps_paths([ref_inner, *hap_inners])
    cand_toks = list(seed_units)
    for path_steps in unique_paths:
        for s_i, _, per in _iter_runs_fast(path_steps):
            cand_toks.append(
                _codes_to_tokens(path_steps._codes[s_i : s_i + per])
                if isinstance(path_steps, LazyStepTuple)
                else tuple(st.token for st in path_steps[s_i : s_i + per])
            )
    for toks in cand_toks:
        if toks:
            canon, _ = _canonicalize_unit(toks)
            if canon not in seen_canon:
                seen_canon.add(canon)
                raw_units.append(canon)

    ref_set = set(_codes_to_tokens(np.unique(ref_inner._codes))) if isinstance(ref_inner, LazyStepTuple) else {st.token for st in ref_inner if _is_full_step(st)}
    bp_cache: dict[tuple[tuple[str, str], ...], int] = {}
    tok_seq_cache: dict[tuple[str, str], str] = {}
    raw_units.sort(key=lambda u: (0 if set(u).issubset(ref_set) else 1, -len(u), -_tokens_bp_cached(u, nodes, bp_cache), u))

    use_codes = _can_use_codes(unique_paths, nodes, raw_units)
    path_reps: list[tuple[tuple[Any, ...], frozenset[Any]]] | None = None
    unit_sets = {u: frozenset(u) for u in raw_units}
    code_key = {u: tuple(int(nid) if ori == "+" else -int(nid) for nid, ori in u) for u in raw_units} if use_codes else None
    comp_rots_cache: dict[tuple[tuple[str, str], ...], set[tuple[Any, ...]]] = {}

    kept: list[tuple[tuple[str, str], ...]] = []
    for u in raw_units:
        if any(_are_equal_len_snp_variants(k, u, nodes, bp_cache, tok_seq_cache) for k in kept):
            continue
        u_set = unit_sets[u]
        sub_skip = False
        for k in kept:
            if len(k) > len(u) and len(k) % len(u) != 0 and u_set.issubset(unit_sets[k]):
                if path_reps is None:
                    path_reps = [
                        (seq_t, frozenset(seq_t))
                        for seq_t in (
                            tuple(p._codes.tolist()) if (use_codes and isinstance(p, LazyStepTuple))
                            else (_codes_to_tokens(p._codes) if isinstance(p, LazyStepTuple) else tuple(st.token for st in p))
                            for p in unique_paths
                        )
                    ]
                if _unit_subsumed_by_composite_fast(u, k, path_reps, code_key, comp_rots_cache):
                    sub_skip = True
                    break
        if not sub_skip:
            kept.append(u)
    return kept


def _build_cum_bp_and_keys(inner_steps: Sequence[Step], nodes: Mapping[str, str], use_codes: bool) -> tuple[list[int], list[Any]]:
    n = len(inner_steps)
    if isinstance(inner_steps, LazyStepTuple) and isinstance(nodes, CompactNodeStore) and not nodes._extra:
        codes = inner_steps._codes
        cum_arr = np.zeros(n + 1, dtype=np.int64)
        if n > 0:
            np.cumsum(nodes._node_lens[np.abs(codes)], dtype=np.int64, out=cum_arr[1:])
        return cum_arr.tolist(), (codes.tolist() if use_codes else list(_codes_to_tokens(codes)))
    cum_bp = [0] * (n + 1)
    keys: list[Any] = []
    for idx_s, st in enumerate(inner_steps):
        cum_bp[idx_s + 1] = cum_bp[idx_s] + st.step_len(nodes)
        keys.append(st.token if _is_full_step(st) else None)
    return cum_bp, keys


def _prepare_match_unit(
    unit: tuple[tuple[str, str], ...], nodes: Mapping[str, str], use_codes: bool | None = None
) -> _PreparedMatchUnit:
    p = len(unit)
    tok_seqs = tuple(_step_seq_upper(Step(nid, ori), nodes) for nid, ori in unit)
    unit_bp = sum(len(s) for s in tok_seqs)
    max_hd = 1 if unit_bp < 20 else 2
    eff_codes = _can_use_codes((), nodes, (unit,)) if use_codes is None else use_codes
    base_keys: tuple[Any, ...] = tuple(int(nid) if ori == "+" else -int(nid) for nid, ori in unit) if eff_codes else unit
    rot_specs: list[tuple[tuple[Any, ...], str]] = []
    seen_rots: set[tuple[Any, ...]] = set()
    for r in range(p):
        rk = tuple(base_keys[r:] + base_keys[:r])
        if rk not in seen_rots:
            seen_rots.add(rk)
            rot_specs.append((rk, "".join(tok_seqs[r:] + tok_seqs[:r])))

    n_chunks = max_hd + 1
    pigeon_chunks = None
    if unit_bp >= n_chunks and rot_specs:
        bounds = ((0, unit_bp // 2), (unit_bp // 2, unit_bp)) if n_chunks == 2 else ((0, unit_bp // 3), (unit_bp // 3, (2 * unit_bp) // 3), ((2 * unit_bp) // 3, unit_bp))
        chunks: list[tuple[int, int, Mapping[str, tuple[int, ...]]]] = []
        for a, b in bounds:
            cmap: dict[str, list[int]] = {}
            for idx_r, (_, rseq) in enumerate(rot_specs):
                cmap.setdefault(rseq[a:b], []).append(idx_r)
            chunks.append((a, b, {k: tuple(v) for k, v in cmap.items()}))
        pigeon_chunks = tuple(chunks)

    return _PreparedMatchUnit(
        unit, p, unit_bp, max_hd, tuple(rot_specs),
        frozenset(rk for rk, _ in rot_specs), frozenset(base_keys), pigeon_chunks,
    )


def _match_mutated_unit(cand_seq: str, cand_keys: Sequence[Any], prep: _PreparedMatchUnit) -> bool:
    if any(k is None for k in cand_keys):
        return False
    if prep.pigeon_chunks is not None:
        cand_idxs: set[int] = set()
        for a, b, cmap in prep.pigeon_chunks:
            hits = cmap.get(cand_seq[a:b])
            if hits is not None:
                cand_idxs.update(hits)
        if not cand_idxs:
            return False
        idxs: Sequence[int] | range = sorted(cand_idxs)
    else:
        idxs = range(len(prep.rot_specs))
    p = prep.p
    for idx_r in idxs:
        rot_k, rot_seq = prep.rot_specs[idx_r]
        if p == 1 or (len(cand_keys) == p and any(ck == rk for ck, rk in zip(cand_keys, rot_k))):
            hd = _hamming_within(cand_seq, rot_seq, prep.max_hd)
            if hd is not None and hd > 0:
                return True
    return False


def _match_unit_on_steps(
    inner_steps: Sequence[Step], unit: tuple[tuple[str, str], ...], nodes: Mapping[str, str], occupied: list[bool],
    cum_bp_cache: list[int] | None = None, step_keys_cache: list[Any] | None = None,
    seq_cache: list[str] | None = None, prepared: _PreparedMatchUnit | None = None,
) -> tuple[int, int, int, int]:
    """Match exact & equal-bp SNP-mutated occurrences of `unit` on `inner_steps` without overlap."""
    prep = prepared if prepared is not None else _prepare_match_unit(unit, nodes)
    n, p, unit_bp = len(inner_steps), prep.p, prep.unit_bp
    if n == 0 or unit_bp <= 0 or (p > 1 and n < p):
        return 0, 0, 0, 0
    cum_bp, step_keys = (
        (cum_bp_cache, step_keys_cache)
        if (cum_bp_cache is not None and step_keys_cache is not None)
        else _build_cum_bp_and_keys(inner_steps, nodes, isinstance(next(iter(prep.key_set), None), int))
    )
    if cum_bp[-1] < unit_bp:
        return 0, 0, 0, 0

    eff_seq_cache = seq_cache if seq_cache is not None else []
    rot_key_set, key_set = prep.rot_key_set, prep.key_set
    exact_cnt = mut_cnt = assigned_bp = runs_count = i = 0
    in_run = False
    while i < n:
        if occupied[i] or step_keys[i] is None:
            in_run = False
            i += 1
            continue
        if i + p <= n and step_keys[i] in key_set and not any(occupied[i : i + p]) and tuple(step_keys[i : i + p]) in rot_key_set:
            occupied[i : i + p] = [True] * p
            exact_cnt += 1
            assigned_bp += unit_bp
            if not in_run:
                runs_count += 1
                in_run = True
            i += p
            continue

        if p > 1:
            j = i + p
            ok_span = j <= n and (cum_bp[j] - cum_bp[i] == unit_bp) and any(k in key_set for k in step_keys[i:j])
        elif cum_bp[i + 1] - cum_bp[i] > unit_bp:
            ok_span, j = False, i + 1
        else:
            target_bp = cum_bp[i] + unit_bp
            j = bisect.bisect_left(cum_bp, target_bp, lo=i + 1, hi=min(n + 1, i + unit_bp + 1))
            ok_span = j <= n and cum_bp[j] == target_bp

        if ok_span and not any(occupied[i:j]) and None not in step_keys[i:j]:
            if not eff_seq_cache:
                eff_seq_cache.append(spell_steps(inner_steps, nodes).upper())
            if _match_mutated_unit(eff_seq_cache[0][cum_bp[i] : cum_bp[j]], step_keys[i:j], prep):
                occupied[i:j] = [True] * (j - i)
                mut_cnt += 1
                assigned_bp += unit_bp
                in_run = False
                i = j
                continue
        in_run = False
        i += 1
    return exact_cnt, mut_cnt, assigned_bp, runs_count


def _prepare_region_units(
    units: Sequence[tuple[tuple[str, str], ...]], nodes: Mapping[str, str], use_codes: bool
) -> tuple[tuple[tuple[tuple[str, str], ...], str, str, _PreparedMatchUnit, _PreparedMatchUnit | None], ...]:
    out = []
    for unit in units:
        canon_u, base_ori = _canonicalize_unit(unit)
        rc_u = tuple((nid, "-" if ori == "+" else "+") for nid, ori in reversed(unit))
        out.append((
            unit, ",".join(f"{nid}{ori}" for nid, ori in canon_u), base_ori,
            _prepare_match_unit(unit, nodes, use_codes=use_codes),
            _prepare_match_unit(rc_u, nodes, use_codes=use_codes) if rc_u != unit else None,
        ))
    return tuple(out)


def _count_units_on_hap(
    hap_inner: Sequence[Step], units: Sequence[tuple[tuple[str, str], ...]], nodes: Mapping[str, str],
    prepared_units: Sequence[tuple[tuple[tuple[str, str], ...], str, str, _PreparedMatchUnit, _PreparedMatchUnit | None]] | None = None,
    use_codes: bool | None = None,
) -> tuple[list[_UnitCountResult], int, bool]:
    eff_codes = _can_use_codes((hap_inner,), nodes, units) if use_codes is None else use_codes
    occupied, results, total_assigned_bp, any_interrupted = [False] * len(hap_inner), [], 0, False
    cum_bp, step_keys = _build_cum_bp_and_keys(hap_inner, nodes, eff_codes)
    seq_cache: list[str] = []
    specs = prepared_units if prepared_units is not None else _prepare_region_units(units, nodes, eff_codes)

    for unit, uid, base_ori, pf, pr in specs:
        ex_f, mut_f, bp_f, runs_f = _match_unit_on_steps(hap_inner, unit, nodes, occupied, cum_bp, step_keys, seq_cache, pf)
        ex_r, mut_r, bp_r, runs_r = (
            _match_unit_on_steps(hap_inner, pr.unit, nodes, occupied, cum_bp, step_keys, seq_cache, pr)
            if pr is not None else (0, 0, 0, 0)
        )
        total_assigned_bp += bp_f + bp_r
        if (ex_f + mut_f > 0) or (ex_f == 0 and mut_f == 0 and ex_r + mut_r == 0):
            results.append(_UnitCountResult(uid, base_ori, ex_f, mut_f, mut_f > 0))
        if ex_r + mut_r > 0:
            results.append(_UnitCountResult(uid, "-" if base_ori == "+" else "+", ex_r, mut_r, mut_r > 0))
        if runs_f > 1 or runs_r > 1 or mut_f > 0 or mut_r > 0 or ((ex_f + mut_f > 0) and (ex_r + mut_r > 0)):
            any_interrupted = True

    unassigned_bp = max(0, cum_bp[-1] - total_assigned_bp)
    if unassigned_bp > 0 and any(r.exact_copies + r.mutated_copies > 0 for r in results):
        any_interrupted = True
    return results, unassigned_bp, any_interrupted


def _node_spans_steps(steps: Sequence[Step], allowed: Mapping[Any, Any] | None = None) -> dict[Any, tuple[int, int]]:
    spans: dict[Any, tuple[int, int]] = {}
    use_int = isinstance(steps, LazyStepTuple) and (allowed is None or isinstance(next(iter(allowed)), int))
    items: Any = enumerate(np.abs(steps._codes).tolist()) if use_int else ((idx, st.node_id) for idx, st in enumerate(steps) if _is_full_step(st))
    for idx, key in items:
        if allowed is None or key in allowed:
            spans[key] = (spans[key][0], idx) if key in spans else (idx, idx)
    return spans


def _has_frag_inv_conflict(fi: _HapFragmentInfo | None, b_l: int, b_r: int, anc_l: int, anc_r: int) -> bool:
    if fi is None:
        return False
    return any(
        max(anc_l + 1, ch.rmin) <= min(anc_r - 1, ch.rmax) or (b_l < ch.branch_start_idx and ch.branch_end_idx < b_r)
        for ch in fi.inv_chains
    ) or any(b_l < us and ue <= b_r for us, ue in fi.unnorm_branch_ranges)


def _steps_equal(a: Sequence[Step], b: Sequence[Step]) -> bool:
    if isinstance(a, LazyStepTuple) and isinstance(b, LazyStepTuple):
        return bool(np.array_equal(a._codes, b._codes))
    return len(a) == len(b) and tuple(a) == tuple(b)


def _detect_order_crossing_or_rearrangement(
    ref_inner: Sequence[Step], hap_inner: Sequence[Step], fi: _HapFragmentInfo | None,
    b_l: int, b_r: int, anc_l: int, anc_r: int, ref_anchor_map: Mapping[str, tuple[int, str]],
    ref_spans: dict[Any, tuple[int, int]] | None = None, skip_inv_check: bool = False,
) -> bool:
    if not skip_inv_check and _has_frag_inv_conflict(fi, b_l, b_r, anc_l, anc_r):
        return True
    if _steps_equal(ref_inner, hap_inner):
        return False

    if isinstance(hap_inner, LazyStepTuple) and isinstance(ref_anchor_map, _LazyRefAnchorMap):
        h_codes = hap_inner._codes
        nh = int(h_codes.shape[0])
        if nh > 0:
            if nh <= 128:
                n2r, max_nid_r = ref_anchor_map.nid_to_rank, ref_anchor_map._max_nid
                for c in h_codes.tolist():
                    nid = c if c > 0 else -c
                    if nid <= max_nid_r and 0 <= int(n2r[nid]) and (int(n2r[nid]) <= anc_l or int(n2r[nid]) >= anc_r):
                        return True
            else:
                ranks = ref_anchor_map.ranks_of_codes(h_codes)
                if bool(np.any((ranks >= 0) & ((ranks <= anc_l) | (ranks >= anc_r)))):
                    return True
    else:
        for st in hap_inner:
            if _is_full_step(st) and st.node_id in ref_anchor_map:
                r_pos, _ = ref_anchor_map[st.node_id]
                if r_pos <= anc_l or r_pos >= anc_r:
                    return True

    if len(ref_inner) < 2 or len(hap_inner) < 2:
        return False
    r_sp = ref_spans if ref_spans is not None else _node_spans_steps(ref_inner)
    if len(r_sp) < 2:
        return False
    eff_r_sp: Mapping[Any, tuple[int, int]] = (
        {str(k): v for k, v in r_sp.items()} if (isinstance(next(iter(r_sp)), int) and not isinstance(hap_inner, LazyStepTuple)) else r_sp
    )
    h_sub = _node_spans_steps(hap_inner, eff_r_sp)
    if len(h_sub) < 2:
        return False
    pts_lo = sorted((eff_r_sp[k][0], hh) for k, (_, hh) in h_sub.items())
    pts_hi = sorted((eff_r_sp[k][1], hl) for k, (hl, _) in h_sub.items())
    max_ha_lo, hi_ptr, n_sh = -1, 0, len(pts_lo)
    for rb_lo, hb_hi in pts_lo:
        while hi_ptr < n_sh and pts_hi[hi_ptr][0] < rb_lo:
            max_ha_lo = max(max_ha_lo, pts_hi[hi_ptr][1])
            hi_ptr += 1
        if hb_hi < max_ha_lo:
            return True
    return False


def _has_optimal_tie(
    ref_counts: Sequence[_UnitCountResult], hap_counts: Sequence[_UnitCountResult],
    ref_unassigned: int, hap_unassigned: int, ref_interrupted: bool, hap_interrupted: bool,
    ref_inner: Sequence[Step], hap_inner: Sequence[Step],
) -> bool:
    if len(ref_counts) == 1 and len(hap_counts) == 1:
        rc, hc = ref_counts[0], hap_counts[0]
        if (rc.unit_id, rc.unit_orient) == (hc.unit_id, hc.unit_orient):
            if not ref_interrupted and ref_unassigned == 0 and hap_interrupted and hap_unassigned > 0 and hc.exact_copies < rc.exact_copies:
                return True
            if ref_interrupted and ref_unassigned > 0 and hc.exact_copies != rc.exact_copies:
                return True
    if not _steps_equal(ref_inner, hap_inner) and len(ref_counts) > 1 and (ref_interrupted or hap_interrupted):
        return any(
            (rc.unit_id, rc.unit_orient) == (hc.unit_id, hc.unit_orient) and hc.exact_copies != rc.exact_copies
            for rc in ref_counts for hc in hap_counts
        )
    return False


def _has_opposite_unit_orientation(ref_counts: Sequence[_UnitCountResult], hap_counts: Sequence[_UnitCountResult]) -> bool:
    ref_oris: dict[str, set[str]] = collections.defaultdict(set)
    for rc in ref_counts:
        if rc.exact_copies + rc.mutated_copies > 0:
            ref_oris[rc.unit_id].add(rc.unit_orient)
    hap_oris: dict[str, set[str]] = collections.defaultdict(set)
    for hc in hap_counts:
        if hc.exact_copies + hc.mutated_copies > 0:
            hap_oris[hc.unit_id].add(hc.unit_orient)
            if hc.unit_id in ref_oris and hc.unit_orient not in ref_oris[hc.unit_id]:
                return True
    return any(len(oris) > 1 for oris in hap_oris.values())


def _classify_measurable_hap(
    ref_inner: Sequence[Step], hap_inner: Sequence[Step], ref_counts: Sequence[_UnitCountResult],
    hap_counts: Sequence[_UnitCountResult], ref_unassigned: int, hap_unassigned: int,
    ref_interrupted: bool, hap_interrupted: bool, rearranged: bool, has_units: bool,
) -> tuple[str, str, str, str]:
    is_exact_ref = _steps_equal(hap_inner, ref_inner)
    has_snp = any(c.has_internal_snp for c in hap_counts)
    has_opp_ori = _has_opposite_unit_orientation(ref_counts, hap_counts)

    if not has_units:
        struct = "reference" if is_exact_ref else ("rearranged" if rearranged else "indel")
        return ("unknown", "unknown", struct, "structural_conflict" if rearranged else ".")

    u_status = "exact" if (hap_unassigned == 0 and not hap_interrupted and not has_snp and not has_opp_ori) else "partial"
    if rearranged or has_opp_ori:
        return (u_status, "unknown", "rearranged", "structural_conflict")
    if _has_optimal_tie(ref_counts, hap_counts, ref_unassigned, hap_unassigned, ref_interrupted, hap_interrupted, ref_inner, hap_inner):
        return (u_status, "unknown", "interrupted_repeat" if hap_interrupted else "pure_tandem", "optimal_tie")

    single_pure_ref = len(ref_counts) == 1 and ref_unassigned == 0 and not ref_interrupted and not any(c.has_internal_snp for c in ref_counts)
    single_pure_hap = (
        len(hap_counts) == 1 and hap_unassigned == 0 and not hap_interrupted and not has_snp
        and (hap_counts[0].unit_id, hap_counts[0].unit_orient) == (ref_counts[0].unit_id, ref_counts[0].unit_orient)
    )
    if (single_pure_ref and single_pure_hap) or (is_exact_ref and u_status == "exact"):
        return ("exact", "exact", "reference" if is_exact_ref else "pure_tandem", ".")
    if is_exact_ref:
        return (u_status, "unknown", "reference", "structural_conflict" if has_snp else ".")
    if hap_interrupted or hap_unassigned > 0 or has_snp or ref_interrupted or ref_unassigned > 0:
        return (u_status, "unknown", "interrupted_repeat", "structural_conflict")
    return (u_status, "unknown", "indel", "structural_conflict")


def _make_iv_record(
    plan: _ResolvedLocusPlan, hap: str, src_str: str, path_bp: int | None, delta_bp: int | None,
    span_st: str, unit_st: str, cn_st: str, struct_st: str, reason: str,
) -> RepeatIntervalRecord:
    diag = plan.anchor_diag
    return RepeatIntervalRecord(
        plan.region_id, plan.parent_region_id, plan.chrom, plan.ref_start, plan.ref_end,
        diag.left_anchor, diag.right_anchor, hap, diag.ref_bp, path_bp, delta_bp,
        span_st, unit_st, cn_st, struct_st, reason, src_str,
    )


def _emit_region_records(
    plan: _ResolvedLocusPlan, graph: GFAGraph, ref_anchor_map: Mapping[str, tuple[int, str]]
) -> tuple[list[RepeatIntervalRecord], list[RepeatUnitCountRecord], RepeatRegionSummary]:
    ref_steps, ref_hap = graph.ref_fragment.steps, graph.ref_fragment.hap_id
    all_haps = sorted(graph.all_haplotypes, key=lambda h: (0 if h == ref_hap else 1, h))
    src_ids = tuple(sorted({c.cand_id for c in plan.source_cands}))
    src_str, diag = (",".join(src_ids) if src_ids else "."), plan.anchor_diag
    iv_recs: list[RepeatIntervalRecord] = []
    uc_recs: list[RepeatUnitCountRecord] = []
    n_meas = n_exact = 0

    if plan.anc_l is None or plan.anc_r is None:
        for hap in all_haps:
            span_st, rsn, *_ = plan.hap_evals[hap]
            iv_recs.append(_make_iv_record(plan, hap, src_str, None, None, span_st, "unknown", "unknown", "unknown", rsn))
    else:
        ref_inner = ref_steps[plan.anc_l + 1 : plan.anc_r]
        hap_inners = {
            hap: (fi.norm_frag.steps[bl + 1 : br], fi, bl, br)
            for hap in all_haps
            for st, _, fi, bl, br in (plan.hap_evals[hap],)
            if st == "measurable" and fi is not None and bl is not None and br is not None
        }
        units = _collect_locus_units(ref_inner, [hi for hi, *_ in hap_inners.values()], plan.units_seed, graph.nodes)
        use_codes = _can_use_codes([ref_inner, *(hi for hi, *_ in hap_inners.values())], graph.nodes, units)
        prep_units = _prepare_region_units(units, graph.nodes, use_codes) if units else ()
        ref_spans = _node_spans_steps(ref_inner) if len(ref_inner) >= 2 else {}
        ref_u_res, ref_unass, ref_intr = (
            _count_units_on_hap(ref_inner, units, graph.nodes, prep_units, use_codes=use_codes)
            if units else ([], diag.ref_bp, False)
        )
        path_cache: dict[bytes, tuple[int, list[_UnitCountResult], int, bool, bool]] = {}
        if isinstance(ref_inner, LazyStepTuple):
            path_cache[ref_inner._codes.tobytes()] = (diag.ref_bp, ref_u_res, ref_unass, ref_intr, False)
        unmeas_meta = [(",".join(f"{nid}{ori}" for nid, ori in cu), bo) for cu, bo in (_canonicalize_unit(u) for u in units)]

        for hap in all_haps:
            span_st, raw_reason, _, _, _ = plan.hap_evals[hap]
            if span_st != "measurable":
                iv_recs.append(_make_iv_record(plan, hap, src_str, None, None, span_st, "unknown", "unknown", "unknown", raw_reason))
                uc_recs.extend(RepeatUnitCountRecord(plan.region_id, hap, uid, bo, None, None, False, None, False) for uid, bo in unmeas_meta)
                continue
            n_meas += 1
            h_inner, fi, bl, br = hap_inners[hap]
            ckey = h_inner._codes.tobytes() if isinstance(h_inner, LazyStepTuple) else None
            cached_path = path_cache.get(ckey) if ckey is not None else None
            if cached_path is not None:
                p_bp, h_u_res, h_unass, h_intr, path_rearr = cached_path
            else:
                p_bp = _steps_bp(h_inner, graph.nodes)
                if hap == ref_hap:
                    h_u_res, h_unass, h_intr = list(ref_u_res), ref_unass, ref_intr
                elif units:
                    h_u_res, h_unass, h_intr = _count_units_on_hap(h_inner, units, graph.nodes, prep_units, use_codes=use_codes)
                else:
                    h_u_res, h_unass, h_intr = ([], p_bp, False)
                path_rearr = _detect_order_crossing_or_rearrangement(
                    ref_inner, h_inner, fi, bl, br, plan.anc_l, plan.anc_r, ref_anchor_map, ref_spans, skip_inv_check=True
                )
                if ckey is not None:
                    path_cache[ckey] = (p_bp, h_u_res, h_unass, h_intr, path_rearr)
            rearranged = path_rearr or _has_frag_inv_conflict(fi, bl, br, plan.anc_l, plan.anc_r)
            u_st, cn_st, st_st, fin_rsn = _classify_measurable_hap(
                ref_inner, h_inner, ref_u_res, h_u_res, ref_unass, h_unass, ref_intr, h_intr, rearranged, bool(units)
            )
            n_exact += int(cn_st == "exact")
            iv_recs.append(_make_iv_record(plan, hap, src_str, p_bp, p_bp - diag.ref_bp, "measurable", u_st, cn_st, st_st, fin_rsn))
            uc_recs.extend(
                RepeatUnitCountRecord(plan.region_id, hap, ur.unit_id, ur.unit_orient, ur.exact_copies, ur.mutated_copies, ur.has_internal_snp, h_unass, h_intr)
                for ur in sorted(h_u_res, key=lambda x: (x.unit_id, x.unit_orient))
            )

    summary = RepeatRegionSummary(
        plan.region_id, plan.parent_region_id, plan.role,
        (plan.chrom, plan.ref_start, plan.ref_end, diag.left_anchor, diag.right_anchor, plan.role),
        plan.chrom, plan.ref_start, plan.ref_end, diag.left_anchor, diag.right_anchor, diag,
        src_ids, n_meas, n_exact, diag.in_centromere,
    )
    return iv_recs, uc_recs, summary


def _map_intervals_to_segments(
    items: Sequence[Any], get_id: Callable[[Any], str], sorted_pts: tuple[int, ...],
    point_seg_idx: Mapping[int, int], iv_seg_idx_by_pt: Sequence[int], seg_ids: list[list[str]],
) -> dict[str, tuple[int, ...]]:
    n_pts = len(sorted_pts)
    item_to_segs: dict[str, tuple[int, ...]] = {}
    for item in items:
        item_id = get_id(item)
        if item.ref_start == item.ref_end:
            si = point_seg_idx[item.ref_start]
            seg_ids[si].append(item_id)
            item_to_segs[item_id] = (si,)
        else:
            p_i = bisect.bisect_left(sorted_pts, item.ref_start)
            hit_segs: list[int] = []
            while p_i < n_pts - 1 and sorted_pts[p_i] < item.ref_end:
                si = iv_seg_idx_by_pt[p_i]
                seg_ids[si].append(item_id)
                hit_segs.append(si)
                p_i += 1
            if hit_segs:
                item_to_segs[item_id] = tuple(hit_segs)
    return item_to_segs


def _build_breakpoint_index(
    chrom: str, candidates: Sequence[DiscoveryCandidate], regions: Sequence[RepeatRegionSummary]
) -> PopulationBreakpointIndex:
    pts: set[int] = set()
    point_coords: set[int] = set()
    for items in (candidates, regions):
        for item in items:
            pts.add(item.ref_start)
            pts.add(item.ref_end)
            if item.ref_start == item.ref_end:
                point_coords.add(item.ref_start)

    sorted_pts = tuple(sorted(pts))
    raw_segs: list[tuple[int, int, bool]] = []
    point_seg_idx: dict[int, int] = {}
    iv_seg_idx_by_pt = [-1] * len(sorted_pts)
    for idx_p, pt in enumerate(sorted_pts):
        if pt in point_coords:
            point_seg_idx[pt] = len(raw_segs)
            raw_segs.append((pt, pt, True))
        if idx_p + 1 < len(sorted_pts) and pt < sorted_pts[idx_p + 1]:
            iv_seg_idx_by_pt[idx_p] = len(raw_segs)
            raw_segs.append((pt, sorted_pts[idx_p + 1], False))

    seg_cids: list[list[str]] = [[] for _ in range(len(raw_segs))]
    seg_rids: list[list[str]] = [[] for _ in range(len(raw_segs))]
    cand_to_segs = _map_intervals_to_segments(candidates, lambda c: c.cand_id, sorted_pts, point_seg_idx, iv_seg_idx_by_pt, seg_cids)
    reg_to_segs = _map_intervals_to_segments(regions, lambda r: r.region_id, sorted_pts, point_seg_idx, iv_seg_idx_by_pt, seg_rids)
    segments = tuple(
        BreakpointSegment(chrom, seg_i, ss, se, is_pt, tuple(sorted(seg_cids[seg_i])), tuple(sorted(seg_rids[seg_i])))
        for seg_i, (ss, se, is_pt) in enumerate(raw_segs)
    )
    return PopulationBreakpointIndex(chrom, sorted_pts, segments, cand_to_segs, reg_to_segs)


def analyze_repeat_intervals_from_graph(
    graph: GFAGraph,
    config: BuildConfig | None = None,
    *,
    max_interval_bp: int | None = None,
    core_anchor_min_frac: float = 0.5,
    centromere_ranges: Sequence[tuple[int, int]] = (),
    extra_intervals: Sequence[CandidateIntervalSeed] = (),
    threads: int | None = None,
) -> RepeatIntervalAnalysisResult:
    """
    Shadow entrypoint reading pre-mount, pre-dedup raw paths from `GFAGraph` to produce
    deterministic two-tier repeat-interval measurements and directed unit counts (§1, §3–§6).
    """
    eff_cfg = config or BuildConfig(gfa=graph.gfa_path, ref_fa="", backbone_prefix=graph.ref_fragment.hap_id, out_prefix="")
    eff_max_bp = max_interval_bp if max_interval_bp is not None else eff_cfg.max_jump
    eff_threads = threads if threads is not None else eff_cfg.threads

    cen_ranges = _resolve_centromere_ranges(graph, eff_cfg, centromere_ranges)
    ref_anchor_map, frags_by_hap, node_occ_by_hap = _build_hap_index(graph, eff_cfg, eff_threads)

    cands = _discover_repeat_candidates(graph, frags_by_hap)
    cands.extend(_discover_deviation_and_unresolved_candidates(graph, frags_by_hap, eff_cfg, eff_max_bp, extra_intervals))
    plans = _group_candidates_non_transitively(
        cands, graph, ref_anchor_map, frags_by_hap, node_occ_by_hap, cen_ranges, eff_max_bp, core_anchor_min_frac
    )

    all_ivs, all_ucs, all_regs = [], [], []
    for pl in plans:
        ivs, ucs, reg = _emit_region_records(pl, graph, ref_anchor_map)
        all_ivs.extend(ivs)
        all_ucs.extend(ucs)
        all_regs.append(reg)

    bp_index = _build_breakpoint_index(graph.ref_chrom, cands, all_regs)
    return RepeatIntervalAnalysisResult(
        graph.ref_chrom, tuple(all_ivs), tuple(all_ucs), tuple(all_regs), bp_index, tuple(cands)
    )
