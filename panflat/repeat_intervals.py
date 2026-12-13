"""Phase 1 & Phase 2 shadow repeat-interval measurement & population aggregation (§3, §4, §5, §6)."""

from __future__ import annotations

import bisect
import collections
import collections.abc
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
import heapq
import math
from pathlib import Path
from typing import AbstractSet, Any, Iterator, Literal, Mapping, Sequence

import numpy as np

from panflat.centromere import delimit_centromere_regions
from panflat.gfa_io import revcomp, spell_steps
from panflat.models import (
    BuildConfig,
    CompactNodeStore,
    CompactRefNodeSet,
    GFAGraph,
    LazyProjectedAnchorSequence,
    LazyProvenanceTuple,
    LazyStepTuple,
    PathFragment,
    ProjectedAnchor,
    Step,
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
    "region_id",
    "parent_region_id",
    "chrom",
    "ref_start",
    "ref_end",
    "left_anchor",
    "right_anchor",
    "hap",
    "ref_bp",
    "path_bp",
    "delta_bp",
    "span_status",
    "unit_status",
    "exact_cn_status",
    "structure_status",
    "reason",
    "source_event_ids",
)

REPEAT_UNIT_COUNT_COLUMNS: tuple[str, ...] = (
    "region_id",
    "hap",
    "unit_id",
    "unit_orient",
    "exact_unit_copies",
    "mutated_unit_copies",
    "has_internal_snp",
    "unassigned_bp",
    "interrupted",
)

REASON_CODES: frozenset[str] = frozenset(
    {
        "not_spanned",
        "anchor_missing",
        "structural_conflict",
        "optimal_tie",
        "budget_exhausted",
    }
)


def _fmt_opt_int(val: int | None) -> str:
    return "." if val is None else str(val)


def _fmt_bool(val: bool) -> str:
    return "true" if val else "false"


def _parse_opt_int(raw: str) -> int | None:
    return None if raw == "." else int(raw)


def _parse_bool(raw: str) -> bool:
    return raw.lower() in ("true", "1", "yes")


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
            self.region_id,
            self.parent_region_id,
            self.chrom,
            str(self.ref_start),
            str(self.ref_end),
            self.left_anchor,
            self.right_anchor,
            self.hap,
            str(self.ref_bp),
            _fmt_opt_int(self.path_bp),
            _fmt_opt_int(self.delta_bp),
            self.span_status,
            self.unit_status,
            self.exact_cn_status,
            self.structure_status,
            self.reason,
            self.source_event_ids,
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
            self.region_id,
            self.hap,
            self.unit_id,
            self.unit_orient,
            _fmt_opt_int(self.exact_unit_copies),
            _fmt_opt_int(self.mutated_unit_copies),
            _fmt_bool(self.has_internal_snp),
            _fmt_opt_int(self.unassigned_bp),
            _fmt_bool(self.interrupted),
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
        self.nid_to_rank = nid_to_rank
        self.nid_to_sign = nid_to_sign
        self._max_nid = int(nid_to_rank.shape[0]) - 1
        self._count = int(np.count_nonzero(nid_to_rank >= 0))

    def get_rank_int(self, nid: int) -> int:
        if 0 <= nid <= self._max_nid:
            return int(self.nid_to_rank[nid])
        return -1

    def ranks_of_codes(self, codes: np.ndarray) -> np.ndarray:
        nids = np.abs(codes)
        arr_len = self._max_nid + 1
        if arr_len <= 0:
            return np.full(codes.shape[0], -1, dtype=np.int32)
        in_b = nids < arr_len
        safe = np.where(in_b, nids, 0)
        return np.where(in_b, self.nid_to_rank[safe], -1)

    def __contains__(self, key: object) -> bool:
        if is_compact_nid_str(key, self._max_nid):
            return int(self.nid_to_rank[int(key)]) >= 0  # type: ignore[arg-type]
        return False

    def __getitem__(self, key: str) -> tuple[int, str]:
        if is_compact_nid_str(key, self._max_nid):
            nid = int(key)
            r = int(self.nid_to_rank[nid])
            if r >= 0:
                return (r, "+" if int(self.nid_to_sign[nid]) > 0 else "-")
        raise KeyError(key)

    def __len__(self) -> int:
        return self._count

    def __iter__(self) -> Iterator[str]:
        for nid in np.flatnonzero(self.nid_to_rank >= 0).tolist():
            yield str(nid)


class _LazyRankToBranchMap(collections.abc.Mapping[int, int]):
    """O(1)-bounded Mapping[rank_in_b, branch_step_idx] over sorted LazyProjectedAnchorSequence arrays."""

    __slots__ = ("_ranks", "_b_idxs", "_n", "_max_r", "_mv_r", "_mv_b", "_blk")

    def __init__(self, ranks: np.ndarray, b_idxs: np.ndarray) -> None:
        r_c = np.ascontiguousarray(ranks, dtype=np.int32)
        b_c = np.ascontiguousarray(b_idxs, dtype=np.int32)
        self._ranks = r_c
        self._b_idxs = b_c
        self._n = int(r_c.shape[0])
        self._max_r = int(r_c[-1]) if self._n > 0 else -1
        self._mv_r = memoryview(r_c) if self._n > 0 else None
        self._mv_b = memoryview(b_c) if self._n > 0 else None
        if self._n > 1024:
            self._blk: list[int] | None = np.searchsorted(
                r_c, np.arange(0, self._max_r + 1025, 1024)
            ).tolist()
        else:
            self._blk = None

    def __contains__(self, key: object) -> bool:
        return isinstance(key, (int, np.integer)) and self.get(int(key)) is not None

    def get(self, key: int, default: Any = None) -> Any:
        if self._n == 0 or key < 0 or key > self._max_r or self._mv_r is None or self._mv_b is None:
            return default
        if self._blk is not None:
            ib = key >> 10
            pos = bisect.bisect_left(self._mv_r, key, lo=self._blk[ib], hi=self._blk[ib + 1])
        else:
            pos = bisect.bisect_left(self._mv_r, key)
        if pos < self._n and self._mv_r[pos] == key:
            return self._mv_b[pos]
        return default

    def __getitem__(self, key: int) -> int:
        val = self.get(key)
        if val is None:
            raise KeyError(key)
        return int(val)

    def __len__(self) -> int:
        return self._n

    def __iter__(self) -> Iterator[int]:
        return iter(self._ranks.tolist())


class _IdentityRankMap(collections.abc.Mapping[int, int]):
    """O(1) identity Mapping[rank, rank] for unique reference steps."""

    __slots__ = ("_is_uniq", "_count")

    def __init__(self, is_uniq: np.ndarray) -> None:
        self._is_uniq = is_uniq
        self._count = int(np.count_nonzero(is_uniq))

    def get(self, key: int, default: Any = None) -> Any:
        if 0 <= key < int(self._is_uniq.shape[0]) and bool(self._is_uniq[key]):
            return key
        return default

    def __getitem__(self, key: int) -> int:
        if 0 <= key < int(self._is_uniq.shape[0]) and bool(self._is_uniq[key]):
            return key
        raise KeyError(key)

    def __len__(self) -> int:
        return self._count

    def __iter__(self) -> Iterator[int]:
        return iter(np.flatnonzero(self._is_uniq).tolist())


class _CompactOccMap(collections.abc.Mapping[str, int]):
    """Memory-compact Mapping[str, int] of node visit counts using packed bits + sorted multi-visit arrays."""

    __slots__ = (
        "_bits",
        "_max_nid",
        "_multi_nids",
        "_multi_counts",
        "_total",
        "_mv_bits",
        "_mv_mn",
        "_mv_mc",
        "_n_m",
    )

    def __init__(
        self,
        bits: np.ndarray,
        max_nid: int,
        multi_nids: np.ndarray,
        multi_counts: np.ndarray,
        total: int,
    ) -> None:
        mn_c = np.ascontiguousarray(multi_nids, dtype=np.int32)
        mc_c = np.ascontiguousarray(multi_counts, dtype=np.int32)
        self._bits = np.ascontiguousarray(bits, dtype=np.uint8)
        self._max_nid = max_nid
        self._multi_nids = mn_c
        self._multi_counts = mc_c
        self._total = total
        self._mv_bits = memoryview(self._bits)
        self._n_m = int(mn_c.shape[0])
        self._mv_mn = memoryview(mn_c) if self._n_m > 0 else None
        self._mv_mc = memoryview(mc_c) if self._n_m > 0 else None

    def get_int(self, nid: int) -> int:
        if nid < 1 or nid > self._max_nid:
            return 0
        if not ((self._mv_bits[nid >> 3] >> (7 - (nid & 7))) & 1):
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
        unpacked = np.unpackbits(self._bits, count=self._max_nid + 1)
        for nid in np.flatnonzero(unpacked).tolist():
            yield str(nid)


@dataclass
class _HapFragmentInfo:
    raw_frag: PathFragment
    norm_frag: PathFragment
    oriented_prov: Any
    unnorm_branch_ranges: tuple[tuple[int, int], ...]
    inv_chains: tuple[Any, ...]
    proj_anchors: Sequence[ProjectedAnchor]
    main_chain: Sequence[ProjectedAnchor]
    main_rank_to_b: Mapping[int, int]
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


def format_repeat_intervals_tsv(records: Sequence[RepeatIntervalRecord]) -> str:
    """Format `RepeatIntervalRecord` rows as a TSV string with header (§4.6)."""
    lines = ["\t".join(REPEAT_INTERVAL_COLUMNS)]
    lines.extend(rec.to_tsv_line() for rec in records)
    return "\n".join(lines) + "\n"


def format_repeat_unit_counts_tsv(records: Sequence[RepeatUnitCountRecord]) -> str:
    """Format `RepeatUnitCountRecord` rows as a TSV string with header (§4.6)."""
    lines = ["\t".join(REPEAT_UNIT_COUNT_COLUMNS)]
    lines.extend(rec.to_tsv_line() for rec in records)
    return "\n".join(lines) + "\n"


def write_repeat_interval_tsvs(
    result: RepeatIntervalAnalysisResult,
    out_prefix: str | Path,
) -> dict[str, str]:
    """Atomically write `{out_prefix}.repeat_intervals.tsv` and `{out_prefix}.repeat_unit_counts.tsv`."""
    prefix = Path(out_prefix)
    if prefix.parent and str(prefix.parent) != "":
        prefix.parent.mkdir(parents=True, exist_ok=True)
    p = str(prefix)
    iv_path = Path(f"{p}.repeat_intervals.tsv")
    uc_path = Path(f"{p}.repeat_unit_counts.tsv")
    for path, content in (
        (iv_path, format_repeat_intervals_tsv(result.intervals)),
        (uc_path, format_repeat_unit_counts_tsv(result.unit_counts)),
    ):
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_text(content, encoding="utf-8")
        tmp.replace(path)
    return {"repeat_intervals_tsv": str(iv_path), "repeat_unit_counts_tsv": str(uc_path)}


def parse_repeat_intervals_tsv(text: str) -> list[RepeatIntervalRecord]:
    """Parse a `repeat_intervals.tsv` payload back into `RepeatIntervalRecord` instances."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []
    header = lines[0].split("\t")
    if tuple(header) != REPEAT_INTERVAL_COLUMNS:
        raise ValueError(f"Unexpected repeat intervals header: {header}")
    out: list[RepeatIntervalRecord] = []
    for ln in lines[1:]:
        f = ln.split("\t")
        out.append(
            RepeatIntervalRecord(
                region_id=f[0],
                parent_region_id=f[1],
                chrom=f[2],
                ref_start=int(f[3]),
                ref_end=int(f[4]),
                left_anchor=f[5],
                right_anchor=f[6],
                hap=f[7],
                ref_bp=int(f[8]),
                path_bp=_parse_opt_int(f[9]),
                delta_bp=_parse_opt_int(f[10]),
                span_status=f[11],
                unit_status=f[12],
                exact_cn_status=f[13],
                structure_status=f[14],
                reason=f[15],
                source_event_ids=f[16],
            )
        )
    return out


def parse_repeat_unit_counts_tsv(text: str) -> list[RepeatUnitCountRecord]:
    """Parse a `repeat_unit_counts.tsv` payload back into `RepeatUnitCountRecord` instances."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return []
    header = lines[0].split("\t")
    if tuple(header) != REPEAT_UNIT_COUNT_COLUMNS:
        raise ValueError(f"Unexpected repeat unit counts header: {header}")
    out: list[RepeatUnitCountRecord] = []
    for ln in lines[1:]:
        f = ln.split("\t")
        out.append(
            RepeatUnitCountRecord(
                region_id=f[0],
                hap=f[1],
                unit_id=f[2],
                unit_orient=f[3],
                exact_unit_copies=_parse_opt_int(f[4]),
                mutated_unit_copies=_parse_opt_int(f[5]),
                has_internal_snp=_parse_bool(f[6]),
                unassigned_bp=_parse_opt_int(f[7]),
                interrupted=_parse_bool(f[8]),
            )
        )
    return out


def _step_bp(step: Step, nodes: Mapping[str, str]) -> int:
    return step.step_len(nodes)


def _steps_bp(steps: Sequence[Step], nodes: Mapping[str, str]) -> int:
    if isinstance(steps, LazyStepTuple) and isinstance(nodes, CompactNodeStore) and not nodes._extra:
        codes = steps._codes
        if int(codes.shape[0]) == 0:
            return 0
        return int(nodes._node_lens[np.abs(codes)].sum(dtype=np.int64))
    return sum(_step_bp(st, nodes) for st in steps)


def _step_seq_upper(step: Step, nodes: Mapping[str, str]) -> str:
    raw = nodes[step.node_id]
    if step.orient == "-":
        raw = revcomp(raw)
    if step.is_partial:
        s0 = step.slice_start
        s1 = len(raw) if step.slice_end is None else step.slice_end
        return raw[s0:s1].upper()
    return raw.upper()


def _has_assembly_gap(steps: Sequence[Step], nodes: Mapping[str, str]) -> bool:
    for st in steps:
        if "N" in _step_seq_upper(st, nodes):
            return True
    return False


def _build_graph_n_mask(graph: GFAGraph) -> np.ndarray | None:
    nodes = graph.nodes
    if not isinstance(nodes, CompactNodeStore) or nodes._extra:
        return None
    buf = np.frombuffer(nodes._seq_bytes, dtype=np.uint8)
    n_pos = np.flatnonzero((buf == 78) | (buf == 110))
    if int(n_pos.shape[0]) == 0:
        return np.empty(0, dtype=bool)
    mask = np.zeros(nodes._max_nid + 1, dtype=bool)
    nids = np.searchsorted(nodes._offsets[1:-1], n_pos, side="right").astype(np.int32)
    mask[nids] = True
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
        nids = np.abs(codes)
        mlen = int(n_mask.shape[0])
        hits = (nids < mlen) & n_mask[np.minimum(nids, mlen - 1)]
        np.cumsum(hits, dtype=np.int32, out=cum[1:])
    return cum


def _extract_inv_split_points(prov: Sequence[StepProvenance]) -> tuple[int, ...] | None:
    if not isinstance(prov, LazyProvenanceTuple):
        return None
    if not prov._inv_intervals:
        return ()
    n = len(prov)
    pts: set[int] = set()
    for iv_s, iv_e in prov._inv_intervals:
        s_rel = iv_s - prov._slice_start
        e_rel = iv_e - prov._slice_start
        if 0 < s_rel <= n:
            pts.add(s_rel)
        if 0 < e_rel <= n:
            pts.add(e_rel)
    return tuple(sorted(pts))


def _build_merged_inv_bounds(
    inv_chains: Sequence[Any],
    unnorm_branch_ranges: Sequence[tuple[int, int]],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    ivs: list[tuple[int, int]] = []
    for ch in inv_chains:
        if ch.branch_start_idx <= ch.branch_end_idx:
            ivs.append((ch.branch_start_idx, ch.branch_end_idx))
    for us, ue in unnorm_branch_ranges:
        if us < ue:
            ivs.append((us, ue - 1))
    if not ivs:
        return (), ()
    ivs.sort()
    ms: list[int] = [ivs[0][0]]
    me: list[int] = [ivs[0][1]]
    for s, e in ivs[1:]:
        if s <= me[-1] + 1:
            if e > me[-1]:
                me[-1] = e
        else:
            ms.append(s)
            me.append(e)
    return tuple(ms), tuple(me)


def _anchor_label(step: Step, rank: int) -> str:
    return f"{rank}:{step.node_id}{step.orient}"


def _format_unit_tokens(unit_tokens: Sequence[tuple[str, str]]) -> str:
    return ",".join(f"{nid}{ori}" for nid, ori in unit_tokens)


def _rc_tokens(tokens: Sequence[tuple[str, str]]) -> tuple[tuple[str, str], ...]:
    return tuple((nid, "-" if ori == "+" else "+") for nid, ori in reversed(tokens))


def _canonicalize_unit(
    unit_tokens: Sequence[tuple[str, str]],
) -> tuple[tuple[tuple[str, str], ...], Literal["+", "-"]]:
    fwd = canonical_rotation(unit_tokens)
    rev = canonical_rotation(_rc_tokens(unit_tokens))
    if fwd <= rev:
        return fwd, "+"
    return rev, "-"


def _hap_sort_key(hap: str, ref_hap_id: str) -> tuple[int, str]:
    return (0 if hap == ref_hap_id else 1, hap)


def _count_fragment_nodes(
    steps: Sequence[Step],
    max_compact_nid: int = 0,
) -> Mapping[str, int]:
    if isinstance(steps, LazyStepTuple) and max_compact_nid > 0 and len(steps) > 10_000:
        nids = np.abs(steps._codes)
        if int(nids.shape[0]) == 0 or int(nids.max()) <= max_compact_nid:
            u_nids, cnts = np.unique(nids, return_counts=True)
            bool_arr = np.zeros(max_compact_nid + 1, dtype=bool)
            bool_arr[u_nids] = True
            bits = np.packbits(bool_arr)
            multi_m = cnts >= 2
            return _CompactOccMap(
                bits=bits,
                max_nid=max_compact_nid,
                multi_nids=u_nids[multi_m].astype(np.int32),
                multi_counts=cnts[multi_m].astype(np.int32),
                total=int(u_nids.shape[0]),
            )
    if isinstance(steps, LazyStepTuple) and len(steps) > 10_000:
        u_nids, cnts = np.unique(np.abs(steps._codes), return_counts=True)
        return collections.Counter(
            {str(int(n)): int(c) for n, c in zip(u_nids.tolist(), cnts.tolist())}
        )
    return collections.Counter(st.node_id for st in steps)


def _merge_hap_node_occ(
    frags: Sequence[_HapFragmentInfo],
    max_compact_nid: int,
) -> Mapping[str, int]:
    if len(frags) == 1:
        return frags[0].raw_node_occ
    if (
        max_compact_nid > 0
        and frags
        and all(isinstance(fi.raw_frag.steps, LazyStepTuple) for fi in frags)
        and sum(len(fi.raw_frag.steps) for fi in frags) > 10_000
    ):
        all_codes = np.concatenate([np.abs(fi.raw_frag.steps._codes) for fi in frags])
        if int(all_codes.shape[0]) == 0 or int(all_codes.max()) <= max_compact_nid:
            u_nids, cnts = np.unique(all_codes, return_counts=True)
            bool_arr = np.zeros(max_compact_nid + 1, dtype=bool)
            bool_arr[u_nids] = True
            multi_m = cnts >= 2
            return _CompactOccMap(
                bits=np.packbits(bool_arr),
                max_nid=max_compact_nid,
                multi_nids=u_nids[multi_m].astype(np.int32),
                multi_counts=cnts[multi_m].astype(np.int32),
                total=int(u_nids.shape[0]),
            )
    total_cnt: collections.Counter[str] = collections.Counter()
    for info in frags:
        total_cnt.update(info.raw_node_occ)
    return total_cnt


def _build_ref_fragment_info(
    graph: GFAGraph,
    ref_anchor_map: Mapping[str, tuple[int, str]],
    n_mask: np.ndarray | None,
) -> _HapFragmentInfo:
    ref_frag = graph.ref_fragment
    n_ref = len(ref_frag.steps)
    max_nid = graph.nodes._max_nid if isinstance(graph.nodes, CompactNodeStore) else 0
    if (
        isinstance(ref_frag.steps, LazyStepTuple)
        and isinstance(ref_anchor_map, _LazyRefAnchorMap)
        and isinstance(graph.nodes, CompactNodeStore)
        and not graph.nodes._extra
    ):
        r_codes = ref_frag.steps._codes
        r_nids = np.abs(r_codes)
        is_uniq = ref_anchor_map.ranks_of_codes(r_codes) >= 0
        uniq_idx = np.flatnonzero(is_uniq).astype(np.int32)
        main_chain: Any = LazyProjectedAnchorSequence(
            branch_step_idx=uniq_idx,
            rank_in_b=uniq_idx,
            rel_sign=np.ones(int(uniq_idx.shape[0]), dtype=np.int8),
            weights=graph.nodes._node_lens[r_nids[uniq_idx]],
            steps=ref_frag.steps,
            provenance=ref_frag.provenance,
        )
        main_rank_to_b: Mapping[int, int] = _IdentityRankMap(is_uniq)
    else:
        mc_list: list[ProjectedAnchor] = []
        rank_map: dict[int, int] = {}
        for rank_i, st in enumerate(ref_frag.steps):
            if _is_full_step(st) and st.node_id in ref_anchor_map:
                rank_map[rank_i] = rank_i
                mc_list.append(
                    ProjectedAnchor(
                        branch_step_idx=rank_i,
                        rank_in_b=rank_i,
                        rel_orient="+",
                        node_id=st.node_id,
                        weight=_step_bp(st, graph.nodes),
                        step=st,
                        provenance=ref_frag.provenance[rank_i],
                    )
                )
        main_chain = mc_list
        main_rank_to_b = rank_map

    return _HapFragmentInfo(
        raw_frag=ref_frag,
        norm_frag=ref_frag,
        oriented_prov=ref_frag.provenance,
        unnorm_branch_ranges=(),
        inv_chains=(),
        proj_anchors=main_chain,
        main_chain=main_chain,
        main_rank_to_b=main_rank_to_b,
        raw_node_occ=_count_fragment_nodes(ref_frag.steps, max_nid),
        min_proj_rank=0 if n_ref > 0 else 10**9,
        max_proj_rank=(n_ref - 1) if n_ref > 0 else -1,
        cum_n_steps=_build_frag_n_prefix(ref_frag.steps, n_mask),
        inv_split_points=_extract_inv_split_points(ref_frag.provenance),
        is_ref=True,
    )


def _analyze_single_fragment(
    frag: PathFragment,
    graph: GFAGraph,
    config: BuildConfig,
    precomputed_anchor_map: Mapping[str, tuple[int, str]],
    n_mask: np.ndarray | None,
) -> _HapFragmentInfo:
    oriented = orient_contig_top_level(frag, graph)
    inv_res = normalize_inversions_top_level(oriented, graph, config)
    norm_frag = inv_res.normalized_fragment
    proj = project_steps_onto_backbone(
        norm_frag.steps,
        norm_frag.provenance,
        graph.ref_fragment.steps,
        graph.nodes,
        precomputed_anchor_map=precomputed_anchor_map,
    )
    main_chain, _ = compute_weighted_lis(proj)
    if isinstance(main_chain, LazyProjectedAnchorSequence):
        main_rank_to_b: Mapping[int, int] = _LazyRankToBranchMap(
            main_chain.rank_in_b, main_chain.branch_step_idx
        )
    else:
        main_rank_to_b = {anc.rank_in_b: anc.branch_step_idx for anc in main_chain}
    if isinstance(proj, LazyProjectedAnchorSequence):
        ranks_arr = proj.rank_in_b
        min_r = int(ranks_arr.min()) if int(ranks_arr.shape[0]) > 0 else 10**9
        max_r = int(ranks_arr.max()) if int(ranks_arr.shape[0]) > 0 else -1
    else:
        all_proj = {anc.rank_in_b for anc in proj}
        min_r = min(all_proj) if all_proj else 10**9
        max_r = max(all_proj) if all_proj else -1
    max_nid = graph.nodes._max_nid if isinstance(graph.nodes, CompactNodeStore) else 0
    inv_ms, inv_me = _build_merged_inv_bounds(inv_res.chains, inv_res.unnormalized_branch_ranges)
    return _HapFragmentInfo(
        raw_frag=frag,
        norm_frag=norm_frag,
        oriented_prov=oriented.provenance,
        unnorm_branch_ranges=inv_res.unnormalized_branch_ranges,
        inv_chains=inv_res.chains,
        proj_anchors=proj,
        main_chain=main_chain,
        main_rank_to_b=main_rank_to_b,
        raw_node_occ=_count_fragment_nodes(frag.steps, max_nid),
        min_proj_rank=min_r,
        max_proj_rank=max_r,
        cum_n_steps=_build_frag_n_prefix(norm_frag.steps, n_mask),
        inv_split_points=_extract_inv_split_points(oriented.provenance),
        inv_merged_starts=inv_ms,
        inv_merged_ends=inv_me,
        is_ref=False,
    )


def _build_hap_index(
    graph: GFAGraph,
    config: BuildConfig,
    threads: int,
) -> tuple[
    Mapping[str, tuple[int, str]],
    dict[str, list[_HapFragmentInfo]],
    dict[str, Mapping[str, int]],
]:
    ref_steps = graph.ref_fragment.steps
    if (
        isinstance(ref_steps, LazyStepTuple)
        and isinstance(graph.nodes, CompactNodeStore)
        and not graph.nodes._extra
        and (len(ref_steps) == 0 or int(np.abs(ref_steps._codes).max()) <= graph.nodes._max_nid)
    ):
        nid_to_rank, nid_to_sign = _get_lazy_backbone_anchor_arrays(
            ref_steps, graph.nodes._max_nid
        )
        ref_anchor_map: Mapping[str, tuple[int, str]] = _LazyRefAnchorMap(nid_to_rank, nid_to_sign)
        max_nid = graph.nodes._max_nid
    else:
        ref_anchor_map = build_backbone_anchor_map(ref_steps)
        max_nid = 0

    n_mask = _build_graph_n_mask(graph)
    ref_info = _build_ref_fragment_info(graph, ref_anchor_map, n_mask)
    alt_sorted = sorted(
        graph.alt_fragments,
        key=lambda f: (f.hap_id, f.src_path, f.base_offset),
    )
    if threads > 1 and len(alt_sorted) >= 2:
        with ThreadPoolExecutor(max_workers=min(threads, len(alt_sorted))) as pool:
            alt_infos = list(
                pool.map(
                    lambda f: _analyze_single_fragment(f, graph, config, ref_anchor_map, n_mask),
                    alt_sorted,
                )
            )
    else:
        alt_infos = [
            _analyze_single_fragment(f, graph, config, ref_anchor_map, n_mask)
            for f in alt_sorted
        ]
    frags_by_hap: dict[str, list[_HapFragmentInfo]] = collections.defaultdict(list)
    frags_by_hap[graph.ref_fragment.hap_id].append(ref_info)
    for info in alt_infos:
        frags_by_hap[info.raw_frag.hap_id].append(info)
    node_occ_by_hap: dict[str, Mapping[str, int]] = {
        hap_id: _merge_hap_node_occ(frags_by_hap.get(hap_id, ()), max_nid)
        for hap_id in sorted(graph.all_haplotypes)
    }
    return ref_anchor_map, frags_by_hap, node_occ_by_hap


def _resolve_centromere_ranges(
    graph: GFAGraph,
    config: BuildConfig,
    explicit_ranges: Sequence[tuple[int, int]],
) -> list[tuple[int, int]]:
    ranges = [(int(s), int(e)) for s, e in explicit_ranges if s < e]
    if config.effective_centromere_mode != "off" and config.centromere_bed is not None:
        cen_regs, _ = delimit_centromere_regions(graph, config)
        for reg in cen_regs:
            if reg.ref_start < reg.ref_end:
                ranges.append((reg.ref_start, reg.ref_end))
    return sorted(set(ranges))


def _is_in_centromere(
    ref_s: int,
    ref_e: int,
    cen_ranges: Sequence[tuple[int, int]],
) -> bool:
    for cs, ce in cen_ranges:
        if ref_s == ref_e:
            if cs <= ref_s <= ce:
                return True
        elif max(ref_s, cs) < min(ref_e, ce):
            return True
    return False


def _anchor_pos_in_inv(b_pos: int, frag_info: _HapFragmentInfo) -> bool:
    starts = frag_info.inv_merged_starts
    if not starts:
        return False
    idx = bisect.bisect_right(starts, b_pos) - 1
    return idx >= 0 and b_pos <= frag_info.inv_merged_ends[idx]


def _anchor_conflicts_with_inversion(
    b_l: int,
    b_r: int,
    frag_info: _HapFragmentInfo,
) -> bool:
    return _anchor_pos_in_inv(b_l, frag_info) or _anchor_pos_in_inv(b_r, frag_info)


def _has_internal_discontinuity(frag_info: _HapFragmentInfo, b_l: int, b_r: int) -> bool:
    pts = frag_info.inv_split_points
    if pts is not None:
        if not pts:
            return False
        return bisect.bisect_right(pts, b_l) < bisect.bisect_right(pts, b_r)
    prov = frag_info.oriented_prov
    for idx in range(b_l + 1, b_r + 1):
        if not _step_boundary_contiguous(prov, idx):
            return True
    return False


def _has_frag_assembly_gap(
    frag_info: _HapFragmentInfo,
    steps: Sequence[Step],
    b_l: int,
    b_r: int,
    nodes: Mapping[str, str],
) -> bool:
    cum = frag_info.cum_n_steps
    if cum is not None:
        if int(cum.shape[0]) == 0:
            return False
        return bool(int(cum[b_r + 1]) - int(cum[b_l]) > 0)
    return _has_assembly_gap(steps[b_l : b_r + 1], nodes)


def _has_multi_fragment_conflict(
    frag_info: _HapFragmentInfo,
    hap_frags: Sequence[_HapFragmentInfo],
    r_l: int,
    r_r: int,
) -> bool:
    if len(hap_frags) <= 1:
        return False
    for other in hap_frags:
        if other is frag_info:
            continue
        if other.min_proj_rank <= r_r and other.max_proj_rank >= r_l:
            return True
    return False


def _check_hap_anchor_pair(
    hap_id: str,
    r_l: int,
    r_r: int,
    hap_frags: Sequence[_HapFragmentInfo],
    hap_node_occ: Mapping[str, int],
    graph: GFAGraph,
) -> tuple[str, str, _HapFragmentInfo | None, int | None, int | None]:
    ref_steps = graph.ref_fragment.steps
    if not hap_frags:
        return ("not_spanned", "not_spanned", None, None, None)
    if hap_id == graph.ref_fragment.hap_id:
        ref_info = hap_frags[0]
        if _has_frag_assembly_gap(ref_info, ref_steps, r_l, r_r, graph.nodes):
            return ("not_spanned", "not_spanned", None, None, None)
        return ("measurable", ".", ref_info, r_l, r_r)

    node_l = ref_steps[r_l].node_id
    node_r = ref_steps[r_r].node_id
    if hap_node_occ.get(node_l, 0) != 1 or hap_node_occ.get(node_r, 0) != 1:
        return ("anchor_missing", "anchor_missing", None, None, None)

    frag_l = hap_frags[0] if len(hap_frags) == 1 else next(
        (fi for fi in hap_frags if fi.raw_node_occ.get(node_l, 0) > 0), None
    )
    frag_r = hap_frags[0] if len(hap_frags) == 1 else next(
        (fi for fi in hap_frags if fi.raw_node_occ.get(node_r, 0) > 0), None
    )
    if frag_l is None or frag_r is None:
        return ("anchor_missing", "anchor_missing", None, None, None)
    if frag_l is not frag_r:
        return ("not_spanned", "not_spanned", None, None, None)

    fi = frag_l
    if _has_multi_fragment_conflict(fi, hap_frags, r_l, r_r):
        return ("structural_conflict", "structural_conflict", None, None, None)
    b_l = fi.main_rank_to_b.get(r_l)
    b_r = fi.main_rank_to_b.get(r_r)
    if b_l is None or b_r is None or b_l >= b_r or _anchor_conflicts_with_inversion(b_l, b_r, fi):
        return ("structural_conflict", "structural_conflict", None, None, None)
    if _has_internal_discontinuity(fi, b_l, b_r):
        return ("not_spanned", "not_spanned", None, None, None)
    if _has_frag_assembly_gap(fi, fi.norm_frag.steps, b_l, b_r, graph.nodes):
        return ("not_spanned", "not_spanned", None, None, None)
    return ("measurable", ".", fi, b_l, b_r)


def _find_anchor_candidates(
    r_lo: int,
    r_hi: int,
    graph: GFAGraph,
    ref_anchor_map: Mapping[str, tuple[int, str]],
    protected_nids: AbstractSet[str],
    cen_ranges: Sequence[tuple[int, int]],
    max_interval_bp: int,
) -> tuple[list[int], list[int], bool]:
    ref_steps = graph.ref_fragment.steps
    n_ref = len(ref_steps)
    ranges = graph.ref_step_ranges
    ref_total_bp = len(graph.ref_seq)
    inner_start_bp = ranges[r_lo][0] if r_lo < n_ref else ref_total_bp
    inner_end_bp = ranges[r_hi - 1][1] if (r_hi > r_lo and r_hi <= n_ref) else inner_start_bp

    left_cands: list[int] = []
    right_cands: list[int] = []
    has_wider = False

    if isinstance(ref_steps, LazyStepTuple) and isinstance(ref_anchor_map, _LazyRefAnchorMap):
        ref_codes = ref_steps._codes
        nid_to_rank = ref_anchor_map.nid_to_rank
        max_nid = ref_anchor_map._max_nid
        prot_ints = {int(x) for x in protected_nids if is_compact_nid_str(x)}
        cum_off = graph._ref_cum_offsets
        for r in range(r_lo - 1, -1, -1):
            nid = abs(int(ref_codes[r]))
            if nid > max_nid or int(nid_to_rank[nid]) < 0 or nid in prot_ints:
                continue
            rs_bp = int(cum_off[r]) if cum_off is not None else ranges[r][0]
            re_bp = int(cum_off[r + 1]) if cum_off is not None else ranges[r][1]
            if cen_ranges and _is_in_centromere(rs_bp, re_bp, cen_ranges):
                continue
            if inner_end_bp - re_bp > max_interval_bp:
                has_wider = True
                break
            left_cands.append(r)
            if len(left_cands) >= 64:
                break
        for r in range(r_hi, n_ref):
            nid = abs(int(ref_codes[r]))
            if nid > max_nid or int(nid_to_rank[nid]) < 0 or nid in prot_ints:
                continue
            rs_bp = int(cum_off[r]) if cum_off is not None else ranges[r][0]
            re_bp = int(cum_off[r + 1]) if cum_off is not None else ranges[r][1]
            if cen_ranges and _is_in_centromere(rs_bp, re_bp, cen_ranges):
                continue
            if rs_bp - inner_start_bp > max_interval_bp:
                has_wider = True
                break
            right_cands.append(r)
            if len(right_cands) >= 64:
                break
        return left_cands, right_cands, has_wider

    for r in range(r_lo - 1, -1, -1):
        st = ref_steps[r]
        if not _is_full_step(st) or st.node_id not in ref_anchor_map or st.node_id in protected_nids:
            continue
        if cen_ranges and _is_in_centromere(ranges[r][0], ranges[r][1], cen_ranges):
            continue
        if inner_end_bp - ranges[r][1] > max_interval_bp:
            has_wider = True
            break
        left_cands.append(r)
        if len(left_cands) >= 64:
            break

    for r in range(r_hi, n_ref):
        st = ref_steps[r]
        if not _is_full_step(st) or st.node_id not in ref_anchor_map or st.node_id in protected_nids:
            continue
        if cen_ranges and _is_in_centromere(ranges[r][0], ranges[r][1], cen_ranges):
            continue
        if ranges[r][0] - inner_start_bp > max_interval_bp:
            has_wider = True
            break
        right_cands.append(r)
        if len(right_cands) >= 64:
            break

    return left_cands, right_cands, has_wider


def _resolve_single_anchor_hap(
    r: int,
    hap: str,
    ref_hap: str,
    nid_int: int,
    nid_str: str,
    use_lazy_codes: bool,
    frags_by_hap: Mapping[str, Sequence[_HapFragmentInfo]],
    node_occ_by_hap: Mapping[str, Mapping[str, int]],
) -> tuple[bool, int, int | None, bool] | None:
    hap_frags = frags_by_hap.get(hap, ())
    if not hap_frags or hap == ref_hap:
        return None
    hap_occ = node_occ_by_hap.get(hap, {})
    occ = hap_occ.get_int(nid_int) if (isinstance(hap_occ, _CompactOccMap) and use_lazy_codes) else hap_occ.get(nid_str or str(nid_int), 0)
    if occ != 1:
        return (False, -1, None, True)
    if len(hap_frags) == 1:
        fi_idx, fi = 0, hap_frags[0]
    else:
        key_s = nid_str or str(nid_int)
        fi_idx = -1
        for idx_f, cand_fi in enumerate(hap_frags):
            c_f = cand_fi.raw_node_occ.get_int(nid_int) if (isinstance(cand_fi.raw_node_occ, _CompactOccMap) and nid_int > 0) else cand_fi.raw_node_occ.get(key_s, 0)
            if c_f > 0:
                fi_idx = idx_f
                break
        if fi_idx < 0:
            return (False, -1, None, True)
        fi = hap_frags[fi_idx]
    b_pos = fi.main_rank_to_b.get(r)
    inv_ok = (b_pos is not None) and (not _anchor_pos_in_inv(b_pos, fi))
    return (True, fi_idx, b_pos, inv_ok)


def _resolve_anchor_rank_tuple(
    r: int,
    eff_haps: Sequence[str],
    frags_by_hap: Mapping[str, Sequence[_HapFragmentInfo]],
    node_occ_by_hap: Mapping[str, Mapping[str, int]],
    graph: GFAGraph,
    rank_cache: dict[int, tuple[tuple[bool, int, int | None, bool] | None, ...]],
) -> tuple[tuple[bool, int, int | None, bool] | None, ...]:
    cached = rank_cache.get(r)
    if cached is not None:
        return cached
    ref_steps = graph.ref_fragment.steps
    ref_hap = graph.ref_fragment.hap_id
    use_lazy_codes = isinstance(ref_steps, LazyStepTuple)
    nid_int = abs(int(ref_steps._codes[r])) if use_lazy_codes else -1  # type: ignore[attr-defined]
    nid_str = "" if use_lazy_codes else ref_steps[r].node_id
    res = tuple(
        _resolve_single_anchor_hap(
            r, hap, ref_hap, nid_int, nid_str, use_lazy_codes, frags_by_hap, node_occ_by_hap
        )
        for hap in eff_haps
    )
    if len(rank_cache) >= 32_768:
        rank_cache.clear()
    rank_cache[r] = res
    return res


def _eval_pair_from_rank_tuples(
    r_l: int,
    r_r: int,
    eff_haps: Sequence[str],
    haps_frags: Sequence[Sequence[_HapFragmentInfo]],
    l_tup: tuple[tuple[bool, int, int | None, bool] | None, ...],
    r_tup: tuple[tuple[bool, int, int | None, bool] | None, ...],
    graph: GFAGraph,
) -> tuple[int, dict[str, tuple[str, str, _HapFragmentInfo | None, int | None, int | None]]]:
    ref_hap = graph.ref_fragment.hap_id
    ref_steps = graph.ref_fragment.steps
    nodes = graph.nodes
    evals: dict[str, tuple[str, str, _HapFragmentInfo | None, int | None, int | None]] = {}
    sup = 0
    for idx_h, hap in enumerate(eff_haps):
        hap_frags = haps_frags[idx_h]
        if not hap_frags:
            evals[hap] = ("not_spanned", "not_spanned", None, None, None)
            continue
        if hap == ref_hap:
            ref_info = hap_frags[0]
            if _has_frag_assembly_gap(ref_info, ref_steps, r_l, r_r, nodes):
                evals[hap] = ("not_spanned", "not_spanned", None, None, None)
            else:
                evals[hap] = ("measurable", ".", ref_info, r_l, r_r)
                sup += 1
            continue
        lt = l_tup[idx_h]
        rt = r_tup[idx_h]
        assert lt is not None and rt is not None
        occ_l, fl_i, b_l, inv_l = lt
        occ_r, fr_i, b_r, inv_r = rt
        if not occ_l or not occ_r:
            evals[hap] = ("anchor_missing", "anchor_missing", None, None, None)
            continue
        if fl_i != fr_i:
            evals[hap] = ("not_spanned", "not_spanned", None, None, None)
            continue
        fi = hap_frags[fl_i]
        if len(hap_frags) > 1 and _has_multi_fragment_conflict(fi, hap_frags, r_l, r_r):
            evals[hap] = ("structural_conflict", "structural_conflict", None, None, None)
        elif b_l is None or b_r is None or b_l >= b_r or not inv_l or not inv_r:
            evals[hap] = ("structural_conflict", "structural_conflict", None, None, None)
        elif _has_internal_discontinuity(fi, b_l, b_r) or _has_frag_assembly_gap(fi, fi.norm_frag.steps, b_l, b_r, nodes):
            evals[hap] = ("not_spanned", "not_spanned", None, None, None)
        else:
            evals[hap] = ("measurable", ".", fi, b_l, b_r)
            sup += 1
    return sup, evals


def _make_anchor_diag(
    r_l: int | None,
    r_r: int | None,
    ref_s: int,
    ref_e: int,
    support_cnt: int,
    total_haps: int,
    graph: GFAGraph,
    cen_ranges: Sequence[tuple[int, int]],
) -> AnchorPairDiagnostic:
    ref_steps = graph.ref_fragment.steps
    ranges = graph.ref_step_ranges
    l_lbl = _anchor_label(ref_steps[r_l], r_l) if r_l is not None else "VIRTUAL_START"
    r_lbl = _anchor_label(ref_steps[r_r], r_r) if r_r is not None else "VIRTUAL_END"
    l_bp = (ranges[r_l][1] - ranges[r_l][0]) if r_l is not None else 0
    r_bp = (ranges[r_r][1] - ranges[r_r][0]) if r_r is not None else 0
    return AnchorPairDiagnostic(
        left_rank=r_l,
        right_rank=r_r,
        left_anchor=l_lbl,
        right_anchor=r_lbl,
        left_anchor_bp=l_bp,
        right_anchor_bp=r_bp,
        ref_start=ref_s,
        ref_end=ref_e,
        ref_bp=max(0, ref_e - ref_s),
        core_support_count=support_cnt,
        total_haps=total_haps,
        in_centromere=_is_in_centromere(ref_s, ref_e, cen_ranges),
    )


def _tup_valid_mask(
    tup: tuple[tuple[bool, int, int | None, bool] | None, ...],
    ref_idx: int,
    has_ref: bool,
) -> int:
    mask = (1 << ref_idx) if (has_ref and ref_idx >= 0) else 0
    for idx_h, t in enumerate(tup):
        if t is not None and t[0] and t[2] is not None and t[3]:
            mask |= 1 << idx_h
    return mask


def _finish_core_pair_with_masks(
    left_cands: Sequence[int],
    right_cands: Sequence[int],
    l_ends: Sequence[int],
    r_starts: Sequence[int],
    eff_haps: Sequence[str],
    haps_frags: Sequence[Sequence[_HapFragmentInfo]],
    frags_by_hap: Mapping[str, Sequence[_HapFragmentInfo]],
    node_occ_by_hap: Mapping[str, Mapping[str, int]],
    graph: GFAGraph,
    max_interval_bp: int,
    stop_target: int,
    rank_cache: dict[int, tuple[tuple[bool, int, int | None, bool] | None, ...]],
    done_pairs: set[tuple[int, int]],
    evaluated: list[tuple[int, int, int, int, dict[str, Any]]],
) -> tuple[tuple[int, int, int, int, dict[str, Any]] | None, list[tuple[int, int, int, int, dict[str, Any]]]]:
    ref_hap = graph.ref_fragment.hap_id
    ref_idx = eff_haps.index(ref_hap) if ref_hap in eff_haps else -1
    has_ref = bool(haps_frags[ref_idx]) if ref_idx >= 0 else False
    l_tups = [_resolve_anchor_rank_tuple(r, eff_haps, frags_by_hap, node_occ_by_hap, graph, rank_cache) for r in left_cands]
    r_tups = [_resolve_anchor_rank_tuple(r, eff_haps, frags_by_hap, node_occ_by_hap, graph, rank_cache) for r in right_cands]
    l_masks = [_tup_valid_mask(lt, ref_idx, has_ref) for lt in l_tups]
    r_masks = [_tup_valid_mask(rt, ref_idx, has_ref) for rt in r_tups]

    stop_cands: list[tuple[int, int, int, int, int]] = []
    rest_cands: list[tuple[int, int, int, int, int, int, int]] = []
    for i, r_l in enumerate(left_cands):
        lm = l_masks[i]
        if lm == 0:
            continue
        l_end = l_ends[i]
        for j, r_r in enumerate(right_cands):
            r_bp = r_starts[j] - l_end
            if r_bp > max_interval_bp:
                break
            if (i, j) in done_pairs:
                continue
            ub = (lm & r_masks[j]).bit_count()
            if ub >= stop_target:
                stop_cands.append((r_bp, -r_l, r_r, i, j))
            elif ub > 0:
                rest_cands.append((-ub, r_bp, -r_l, r_r, i, j, ub))

    stop_cands.sort()
    for r_bp, neg_l, r_r, i, j in stop_cands:
        sup, evals = _eval_pair_from_rank_tuples(-neg_l, r_r, eff_haps, haps_frags, l_tups[i], r_tups[j], graph)
        if sup > 0:
            item = (r_bp, neg_l, r_r, sup, evals)
            evaluated.append(item)
            if sup >= stop_target:
                return item, evaluated

    best_sup = 0
    best_item: tuple[int, int, int, int, dict[str, Any]] | None = None
    for x in evaluated:
        if best_item is None or x[3] > best_sup or (x[3] == best_sup and x[:3] < best_item[:3]):
            best_sup, best_item = x[3], x

    rest_cands.sort()
    for _, r_bp, neg_l, r_r, i, j, ub in rest_cands:
        if best_item is not None:
            if ub < best_sup or (ub == best_sup and (r_bp, neg_l, r_r) >= best_item[:3]):
                break
        sup, evals = _eval_pair_from_rank_tuples(-neg_l, r_r, eff_haps, haps_frags, l_tups[i], r_tups[j], graph)
        if sup > 0:
            item = (r_bp, neg_l, r_r, sup, evals)
            evaluated.append(item)
            if best_item is None or sup > best_sup or (sup == best_sup and item[:3] < best_item[:3]):
                best_sup, best_item = sup, item
    return best_item, evaluated


def _find_core_pair_masked(
    left_cands: Sequence[int],
    right_cands: Sequence[int],
    eff_haps: Sequence[str],
    haps_frags: Sequence[Sequence[_HapFragmentInfo]],
    frags_by_hap: Mapping[str, Sequence[_HapFragmentInfo]],
    node_occ_by_hap: Mapping[str, Mapping[str, int]],
    graph: GFAGraph,
    max_interval_bp: int,
    core_anchor_min_frac: float,
    rank_cache: dict[int, tuple[tuple[bool, int, int | None, bool] | None, ...]],
) -> tuple[tuple[int, int, int, int, dict[str, Any]] | None, list[tuple[int, int, int, int, dict[str, Any]]]]:
    if not left_cands or not right_cands:
        return None, []
    ranges = graph.ref_step_ranges
    cum_off = graph._ref_cum_offsets
    l_ends = [int(cum_off[r + 1]) if cum_off is not None else ranges[r][1] for r in left_cands]
    r_starts = [int(cum_off[r]) if cum_off is not None else ranges[r][0] for r in right_cands]

    n_l, n_r = len(left_cands), len(right_cands)
    n_haps = len(eff_haps)
    maj_target = int(math.floor(n_haps * core_anchor_min_frac)) + 1
    stop_target = max(2 if n_haps >= 2 else 1, maj_target)

    heap: list[tuple[int, int, int, int, int]] = []
    first_bp = r_starts[0] - l_ends[0]
    if first_bp <= max_interval_bp:
        heap.append((first_bp, -left_cands[0], right_cands[0], 0, 0))

    evaluated: list[tuple[int, int, int, int, dict[str, Any]]] = []
    done_pairs: set[tuple[int, int]] = set()
    pops = 0
    while heap:
        r_bp, neg_l, r_r, i, j = heapq.heappop(heap)
        if j == 0 and i + 1 < n_l:
            bp_d = r_starts[0] - l_ends[i + 1]
            if bp_d <= max_interval_bp:
                heapq.heappush(heap, (bp_d, -left_cands[i + 1], right_cands[0], i + 1, 0))
        if j + 1 < n_r:
            bp_r = r_starts[j + 1] - l_ends[i]
            if bp_r <= max_interval_bp:
                heapq.heappush(heap, (bp_r, neg_l, right_cands[j + 1], i, j + 1))

        done_pairs.add((i, j))
        pops += 1
        r_l = -neg_l
        l_tup = _resolve_anchor_rank_tuple(r_l, eff_haps, frags_by_hap, node_occ_by_hap, graph, rank_cache)
        r_tup = _resolve_anchor_rank_tuple(r_r, eff_haps, frags_by_hap, node_occ_by_hap, graph, rank_cache)
        sup, evals = _eval_pair_from_rank_tuples(r_l, r_r, eff_haps, haps_frags, l_tup, r_tup, graph)
        if sup > 0:
            item = (r_bp, neg_l, r_r, sup, evals)
            evaluated.append(item)
            if sup >= stop_target:
                return item, evaluated
        if pops >= 8 and heap:
            return _finish_core_pair_with_masks(
                left_cands, right_cands, l_ends, r_starts, eff_haps, haps_frags,
                frags_by_hap, node_occ_by_hap, graph, max_interval_bp, stop_target,
                rank_cache, done_pairs, evaluated,
            )

    if not evaluated:
        return None, evaluated
    max_sup = max(x[3] for x in evaluated)
    core_min = min(max_sup, max(2 if max_sup >= 2 else 1, maj_target))
    core_cands = [x for x in evaluated if x[3] >= core_min]
    return min(core_cands, key=lambda x: (x[0], x[1], x[2], -x[3])), evaluated


def _broken_fix_mask_for_rank(
    r: int,
    broken_idx: Sequence[int],
    eff_haps: Sequence[str],
    frags_by_hap: Mapping[str, Sequence[_HapFragmentInfo]],
    node_occ_by_hap: Mapping[str, Mapping[str, int]],
    graph: GFAGraph,
    rank_cache: Mapping[int, tuple[tuple[bool, int, int | None, bool] | None, ...]],
) -> int:
    cached = rank_cache.get(r)
    mask = 0
    if cached is not None:
        for bit_i, idx_h in enumerate(broken_idx):
            t = cached[idx_h]
            if t is not None and t[0] and t[2] is not None and t[3]:
                mask |= 1 << bit_i
        return mask
    ref_steps = graph.ref_fragment.steps
    ref_hap = graph.ref_fragment.hap_id
    use_lazy_codes = isinstance(ref_steps, LazyStepTuple)
    nid_int = abs(int(ref_steps._codes[r])) if use_lazy_codes else -1  # type: ignore[attr-defined]
    nid_str = "" if use_lazy_codes else ref_steps[r].node_id
    for bit_i, idx_h in enumerate(broken_idx):
        t = _resolve_single_anchor_hap(
            r, eff_haps[idx_h], ref_hap, nid_int, nid_str, use_lazy_codes, frags_by_hap, node_occ_by_hap
        )
        if t is not None and t[0] and t[2] is not None and t[3]:
            mask |= 1 << bit_i
    return mask


def _find_parent_pair_pruned(
    core_l: int,
    core_r: int,
    core_evals: Mapping[str, tuple[str, str, _HapFragmentInfo | None, int | None, int | None]],
    left_cands: Sequence[int],
    right_cands: Sequence[int],
    has_wider: bool,
    eff_haps: Sequence[str],
    haps_frags: Sequence[Sequence[_HapFragmentInfo]],
    frags_by_hap: Mapping[str, Sequence[_HapFragmentInfo]],
    node_occ_by_hap: Mapping[str, Mapping[str, int]],
    graph: GFAGraph,
    cen_ranges: Sequence[tuple[int, int]],
    max_interval_bp: int,
    rank_cache: dict[int, tuple[tuple[bool, int, int | None, bool] | None, ...]],
) -> tuple[_ResolvedLocusPlan | None, dict[str, Any], set[str]]:
    broken_idx = [
        idx_h for idx_h, h in enumerate(eff_haps)
        if core_evals[h][0] in ("anchor_missing", "structural_conflict")
    ]
    if not broken_idx:
        return None, dict(core_evals), set()

    broken_haps = {eff_haps[i] for i in broken_idx}
    perm_unspanned = sum(
        1 for idx_h, h in enumerate(eff_haps)
        if core_evals[h][0] == "not_spanned" and len(haps_frags[idx_h]) <= 1
    )
    max_possible_sup = len(eff_haps) - perm_unspanned

    enc_l = [r_l for r_l in left_cands if r_l <= core_l]
    enc_r = [r_r for r_r in right_cands if r_r >= core_r]
    l_masks = {
        r_l: _broken_fix_mask_for_rank(r_l, broken_idx, eff_haps, frags_by_hap, node_occ_by_hap, graph, rank_cache)
        for r_l in enc_l
    }
    r_masks = {
        r_r: _broken_fix_mask_for_rank(r_r, broken_idx, eff_haps, frags_by_hap, node_occ_by_hap, graph, rank_cache)
        for r_r in enc_r
    }
    ranges = graph.ref_step_ranges
    cum_off = graph._ref_cum_offsets

    cand_enc: list[tuple[int, int, int, int, int]] = []
    for r_l in enc_l:
        lm = l_masks[r_l]
        if lm == 0:
            continue
        l_end = int(cum_off[r_l + 1]) if cum_off is not None else ranges[r_l][1]
        for r_r in enc_r:
            if r_l == core_l and r_r == core_r:
                continue
            r_start = int(cum_off[r_r]) if cum_off is not None else ranges[r_r][0]
            r_bp = r_start - l_end
            if r_bp > max_interval_bp:
                break
            ub_fix = (lm & r_masks[r_r]).bit_count()
            if ub_fix > 0:
                cand_enc.append((-ub_fix, r_bp, -r_l, r_r, ub_fix))
    cand_enc.sort()

    best_p: tuple[int, int, int, int, int, int, int, dict[str, Any]] | None = None
    n_broken = len(broken_idx)
    for _, r_bp, neg_l, r_r, ub_fix in cand_enc:
        r_l = -neg_l
        if best_p is not None:
            if ub_fix < best_p[0]:
                break
            pair_max_sup = max_possible_sup - (n_broken - ub_fix)
            if ub_fix == best_p[0] and best_p[1] >= pair_max_sup and (-r_bp, r_l, -r_r) < (best_p[2], best_p[3], best_p[4]):
                break
        l_tup = _resolve_anchor_rank_tuple(r_l, eff_haps, frags_by_hap, node_occ_by_hap, graph, rank_cache)
        r_tup = _resolve_anchor_rank_tuple(r_r, eff_haps, frags_by_hap, node_occ_by_hap, graph, rank_cache)
        sup, evals = _eval_pair_from_rank_tuples(r_l, r_r, eff_haps, haps_frags, l_tup, r_tup, graph)
        fixed = sum(1 for i in broken_idx if evals[eff_haps[i]][0] == "measurable")
        if fixed > 0:
            cand_score = (fixed, sup, -r_bp, r_l, -r_r, r_l, r_r, evals)
            if best_p is None or cand_score[:5] > best_p[:5]:
                best_p = cand_score

    updated_core = dict(core_evals)
    budget_haps: set[str] = set()
    parent_plan: _ResolvedLocusPlan | None = None
    if best_p is not None:
        _, p_sup, _, _, _, p_l, p_r, p_evals = best_p
        p_s, p_e = ranges[p_l][1], ranges[p_r][0]
        p_diag = _make_anchor_diag(p_l, p_r, p_s, p_e, p_sup, len(eff_haps), graph, cen_ranges)
        parent_plan = _ResolvedLocusPlan(
            role="parent", chrom=graph.ref_chrom, r_lo=p_l + 1, r_hi=p_r,
            anc_l=p_l, anc_r=p_r, ref_start=p_s, ref_end=p_e,
            anchor_diag=p_diag, hap_evals=p_evals, parent_key=None,
        )
        for h in broken_haps:
            if p_evals[h][0] == "measurable" and updated_core[h][0] == "structural_conflict":
                updated_core[h] = ("anchor_missing", "anchor_missing", None, None, None)
        still_broken = {h for h in broken_haps if p_evals[h][0] == "anchor_missing"}
        if still_broken and has_wider:
            budget_haps.update(still_broken)
    elif has_wider:
        budget_haps.update(h for h, ev in core_evals.items() if ev[0] == "anchor_missing")

    for h in budget_haps:
        updated_core[h] = ("anchor_missing", "budget_exhausted", None, None, None)
    return parent_plan, updated_core, budget_haps


def _select_two_tier_anchors(
    r_lo: int,
    r_hi: int,
    protected_nids: AbstractSet[str],
    graph: GFAGraph,
    ref_anchor_map: Mapping[str, tuple[int, str]],
    frags_by_hap: Mapping[str, Sequence[_HapFragmentInfo]],
    node_occ_by_hap: Mapping[str, Mapping[str, int]],
    cen_ranges: Sequence[tuple[int, int]],
    max_interval_bp: int,
    core_anchor_min_frac: float,
    all_haps: Sequence[str] | None = None,
    rank_cache: dict[int, tuple[tuple[bool, int, int | None, bool] | None, ...]] | None = None,
    haps_frags: Sequence[Sequence[_HapFragmentInfo]] | None = None,
) -> tuple[_ResolvedLocusPlan, _ResolvedLocusPlan | None]:
    ranges = graph.ref_step_ranges
    cum_off = graph._ref_cum_offsets
    n_ref = len(graph.ref_fragment.steps)
    eff_haps = tuple(all_haps) if all_haps is not None else tuple(
        sorted(graph.all_haplotypes, key=lambda h: _hap_sort_key(h, graph.ref_fragment.hap_id))
    )
    eff_haps_frags = haps_frags if haps_frags is not None else tuple(frags_by_hap.get(h, ()) for h in eff_haps)
    eff_cache = rank_cache if rank_cache is not None else {}
    raw_ref_s = ranges[r_lo][0] if r_lo < n_ref else len(graph.ref_seq)
    raw_ref_e = ranges[r_hi - 1][1] if (r_hi > r_lo and r_hi <= n_ref) else raw_ref_s

    left_cands, right_cands, has_wider = _find_anchor_candidates(
        r_lo, r_hi, graph, ref_anchor_map, protected_nids, cen_ranges, max_interval_bp
    )
    if not has_wider and left_cands and right_cands:
        max_r_s = int(cum_off[right_cands[-1]]) if cum_off is not None else ranges[right_cands[-1]][0]
        for r_l in left_cands:
            l_end = int(cum_off[r_l + 1]) if cum_off is not None else ranges[r_l][1]
            if max_r_s - l_end > max_interval_bp:
                has_wider = True
                break

    best_core, _ = _find_core_pair_masked(
        left_cands, right_cands, eff_haps, eff_haps_frags, frags_by_hap, node_occ_by_hap,
        graph, max_interval_bp, core_anchor_min_frac, eff_cache,
    )
    if best_core is None:
        reason = "budget_exhausted" if (has_wider or raw_ref_e - raw_ref_s > max_interval_bp) else "anchor_missing"
        unanch_evals = {h: ("anchor_missing", reason, None, None, None) for h in eff_haps}
        diag = _make_anchor_diag(None, None, raw_ref_s, raw_ref_e, 0, len(eff_haps), graph, cen_ranges)
        return (
            _ResolvedLocusPlan(
                role="unanchored", chrom=graph.ref_chrom, r_lo=r_lo, r_hi=r_hi,
                anc_l=None, anc_r=None, ref_start=raw_ref_s, ref_end=raw_ref_e,
                anchor_diag=diag, hap_evals=unanch_evals,
            ),
            None,
        )

    _, neg_l, core_r, core_sup, core_evals = best_core
    core_l = -neg_l
    core_s, core_e = ranges[core_l][1], ranges[core_r][0]
    core_diag = _make_anchor_diag(core_l, core_r, core_s, core_e, core_sup, len(eff_haps), graph, cen_ranges)
    parent_plan, updated_core, budget_haps = _find_parent_pair_pruned(
        core_l, core_r, core_evals, left_cands, right_cands, has_wider, eff_haps,
        eff_haps_frags, frags_by_hap, node_occ_by_hap, graph, cen_ranges, max_interval_bp, eff_cache,
    )
    pkey = (
        (parent_plan.anc_l, parent_plan.anc_r)
        if parent_plan and parent_plan.anc_l is not None and parent_plan.anc_r is not None
        else None
    )
    core_plan = _ResolvedLocusPlan(
        role="core", chrom=graph.ref_chrom, r_lo=core_l + 1, r_hi=core_r,
        anc_l=core_l, anc_r=core_r, ref_start=core_s, ref_end=core_e,
        anchor_diag=core_diag, hap_evals=updated_core, parent_key=pkey,
        budget_exhausted_haps=budget_haps,
    )
    return core_plan, parent_plan


def _step_tokens_for_runs(steps: Sequence[Step]) -> list[tuple[str, str] | None]:
    return [st.token if _is_full_step(st) else None for st in steps]


def _extract_repeat_slices_codes(codes: np.ndarray) -> list[tuple[int, int]]:
    """Exact iterative unique-token barrier decomposition on signed int32 step codes."""
    n = int(codes.shape[0])
    if n < 2:
        return []
    if n <= 32:
        lst = codes.tolist()
        if len(set(lst)) == n:
            return []
        if n == 2:
            return [(0, 2)]
        cnts = collections.Counter(lst)
        out_s: list[tuple[int, int]] = []
        cur = -1
        for i, c in enumerate(lst):
            if cnts[c] >= 2:
                if cur < 0:
                    cur = i
            elif cur >= 0:
                if i - cur >= 2:
                    out_s.append((cur, i))
                cur = -1
        if cur >= 0 and n - cur >= 2:
            out_s.append((cur, n))
        return out_s
    _, inv, counts = np.unique(codes, return_inverse=True, return_counts=True)
    is_rep = counts[inv] >= 2
    if not bool(np.any(is_rep)):
        return []
    padded = np.empty(n + 2, dtype=np.int8)
    padded[0] = 0
    padded[1:-1] = is_rep.astype(np.int8)
    padded[-1] = 0
    diffs = np.diff(padded)
    starts = np.flatnonzero(diffs == 1)
    ends = np.flatnonzero(diffs == -1)
    out: list[tuple[int, int]] = []
    stack = [(int(s), int(e)) for s, e in zip(starts.tolist(), ends.tolist()) if e - s >= 2]
    while stack:
        s, e = stack.pop()
        sub = codes[s:e]
        _, sinv, scnt = np.unique(sub, return_inverse=True, return_counts=True)
        if not bool(np.any(scnt >= 2)):
            continue
        sub_rep = scnt[sinv] >= 2
        if bool(np.all(sub_rep)):
            out.append((s, e))
        else:
            sp = np.empty(len(sub) + 2, dtype=np.int8)
            sp[0] = 0
            sp[1:-1] = sub_rep.astype(np.int8)
            sp[-1] = 0
            sd = np.diff(sp)
            for ss, se in zip(np.flatnonzero(sd == 1).tolist(), np.flatnonzero(sd == -1).tolist()):
                if se - ss >= 2:
                    stack.append((s + ss, s + se))
    out.sort()
    return out


def _unit_from_codes(codes: np.ndarray, start: int, period: int) -> tuple[tuple[str, str], ...]:
    raw = tuple((str(abs(c)), "+" if c > 0 else "-") for c in codes[start : start + period].tolist())
    return canonical_rotation(raw)


def _nids_from_codes(codes: np.ndarray, start: int, end: int) -> frozenset[str]:
    return frozenset(str(int(n)) for n in np.unique(np.abs(codes[start:end])).tolist())


def _iter_runs_fast(steps: Sequence[Step]) -> Iterator[tuple[int, int, int]]:
    if isinstance(steps, LazyStepTuple):
        codes = steps._codes
        for s, e in _extract_repeat_slices_codes(codes):
            for rs_rel, re_rel, period in primitive_runs(codes[s:e].tolist()):
                if re_rel - rs_rel >= 2 * period:
                    yield s + rs_rel, s + re_rel, period
        return
    for rs, re_idx, period in primitive_runs(_step_tokens_for_runs(steps)):
        if re_idx - rs >= 2 * period:
            yield rs, re_idx, period


def _discover_repeat_candidates(
    graph: GFAGraph,
    frags_by_hap: Mapping[str, Sequence[_HapFragmentInfo]],
) -> list[DiscoveryCandidate]:
    candidates: list[DiscoveryCandidate] = []
    ref_steps = graph.ref_fragment.steps
    ranges = graph.ref_step_ranges
    n_ref = len(ref_steps)
    ref_hap = graph.ref_fragment.hap_id
    ref_codes = ref_steps._codes if isinstance(ref_steps, LazyStepTuple) else None
    cnt = 0

    for rs, re_idx, period in _iter_runs_fast(ref_steps):
        unit = (
            _unit_from_codes(ref_codes, rs, period)
            if ref_codes is not None
            else canonical_rotation(tuple(st.token for st in ref_steps[rs : rs + period]))
        )
        p_nids = (
            _nids_from_codes(ref_codes, rs, re_idx)
            if ref_codes is not None
            else frozenset(st.node_id for st in ref_steps[rs:re_idx])
        )
        cnt += 1
        candidates.append(
            DiscoveryCandidate(
                cand_id=f"RPT_REF_{cnt}",
                source_kind="repeat_candidate",
                chrom=graph.ref_chrom,
                r_lo=rs,
                r_hi=re_idx,
                ref_start=ranges[rs][0],
                ref_end=ranges[re_idx - 1][1],
                hap_id=ref_hap,
                unit_tokens=unit,
                protected_nids=p_nids,
            )
        )

    for hap_id in sorted(frags_by_hap.keys()):
        if hap_id == ref_hap:
            continue
        for fi in frags_by_hap[hap_id]:
            mc = fi.main_chain
            if len(mc) < 2:
                continue
            b_steps = fi.norm_frag.steps
            b_codes = b_steps._codes if isinstance(b_steps, LazyStepTuple) else None
            is_lazy_mc = isinstance(mc, LazyProjectedAnchorSequence)
            mc_b_arr = mc.branch_step_idx if is_lazy_mc else None
            mc_r_arr = mc.rank_in_b if is_lazy_mc else None
            mc_b_list = None if is_lazy_mc else [a.branch_step_idx for a in mc]
            mc_r_list = None if is_lazy_mc else [a.rank_in_b for a in mc]
            n_mc = len(mc)
            for bs, be, period in _iter_runs_fast(b_steps):
                if is_lazy_mc:
                    li = int(np.searchsorted(mc_b_arr, bs, side="left")) - 1  # type: ignore[arg-type]
                    ri = int(np.searchsorted(mc_b_arr, be - 1, side="right"))  # type: ignore[arg-type]
                    if li < 0 or ri >= n_mc:
                        continue
                    ra, rb = int(mc_r_arr[li]), int(mc_r_arr[ri])  # type: ignore[index]
                else:
                    li = bisect.bisect_left(mc_b_list, bs) - 1  # type: ignore[arg-type]
                    ri = bisect.bisect_right(mc_b_list, be - 1)  # type: ignore[arg-type]
                    if li < 0 or ri >= n_mc:
                        continue
                    ra, rb = mc_r_list[li], mc_r_list[ri]  # type: ignore[index]
                if rb <= ra or ra < 0 or rb >= n_ref:
                    continue
                r_lo, r_hi = ra + 1, rb
                ref_s = ranges[r_lo][0] if r_lo < r_hi else ranges[rb][0]
                ref_e = ranges[r_hi - 1][1] if r_lo < r_hi else ranges[rb][0]
                unit = (
                    _unit_from_codes(b_codes, bs, period)
                    if b_codes is not None
                    else canonical_rotation(tuple(st.token for st in b_steps[bs : bs + period]))
                )
                p_nids = (
                    _nids_from_codes(b_codes, bs, be)
                    if b_codes is not None
                    else frozenset(st.node_id for st in b_steps[bs:be])
                )
                cnt += 1
                candidates.append(
                    DiscoveryCandidate(
                        cand_id=f"RPT_ALT_{cnt}",
                        source_kind="repeat_candidate",
                        chrom=graph.ref_chrom,
                        r_lo=r_lo,
                        r_hi=r_hi,
                        ref_start=ref_s,
                        ref_end=ref_e,
                        hap_id=hap_id,
                        unit_tokens=unit,
                        protected_nids=p_nids,
                        is_zero_width_ins=(r_lo == r_hi),
                    )
                )
    return candidates


def _is_trivial_nonrepeat_micro_dev(
    ref_slice: Sequence[Step],
    br_slice: Sequence[Step],
    nodes: Mapping[str, str],
    min_sv_len: int,
) -> bool:
    r_bp = _steps_bp(ref_slice, nodes)
    b_bp = _steps_bp(br_slice, nodes)
    if r_bp >= min_sv_len or b_bp >= min_sv_len:
        return False
    if any(True for _ in primitive_runs(_step_tokens_for_runs(ref_slice))):
        return False
    if any(True for _ in primitive_runs(_step_tokens_for_runs(br_slice))):
        return False
    r_cnt = collections.Counter(st.token for st in ref_slice if _is_full_step(st))
    b_cnt = collections.Counter(st.token for st in br_slice if _is_full_step(st))
    if any(v >= 2 for v in r_cnt.values()) or any(v >= 2 for v in b_cnt.values()):
        return False
    if r_cnt.keys() & b_cnt.keys():
        return False
    return True


def _expand_dev_repeat_boundaries(
    ra: int,
    rb: int,
    br_steps: Sequence[Step],
    ref_steps: Sequence[Step],
) -> tuple[int, int, frozenset[str]]:
    br_nids = {st.node_id for st in br_steps}
    prot: set[str] = set()
    n_ref = len(ref_steps)
    while ra > 0 and ref_steps[ra].node_id in br_nids:
        prot.add(ref_steps[ra].node_id)
        ra -= 1
    while rb < n_ref - 1 and ref_steps[rb].node_id in br_nids:
        prot.add(ref_steps[rb].node_id)
        rb += 1
    return ra, rb, frozenset(prot)


def _expand_dev_repeat_boundaries_codes(
    ra: int,
    rb: int,
    br_codes: np.ndarray,
    ref_codes: np.ndarray,
) -> tuple[int, int, frozenset[str]]:
    br_nids = set(np.abs(br_codes).tolist())
    prot: set[str] = set()
    n_ref = int(ref_codes.shape[0])
    while ra > 0:
        nid = abs(int(ref_codes[ra]))
        if nid not in br_nids:
            break
        prot.add(str(nid))
        ra -= 1
    while rb < n_ref - 1:
        nid = abs(int(ref_codes[rb]))
        if nid not in br_nids:
            break
        prot.add(str(nid))
        rb += 1
    return ra, rb, frozenset(prot)


def _overlaps_unnorm_ranges(b_start: int, b_end: int, unnorm: Sequence[tuple[int, int]]) -> bool:
    if not unnorm:
        return False
    for us, ue in unnorm:
        if b_start == b_end:
            if us <= b_start <= ue:
                return True
        elif max(b_start, us) < min(b_end, ue):
            return True
    return False


def _collect_lazy_gap_candidates(
    fi: _HapFragmentInfo,
    hap_id: str,
    graph: GFAGraph,
    config: BuildConfig,
    max_interval_bp: int,
    dev_idx: int,
    unr_idx: int,
) -> tuple[list[DiscoveryCandidate], int, int]:
    mc = fi.main_chain
    assert isinstance(mc, LazyProjectedAnchorSequence)
    assert isinstance(fi.norm_frag.steps, LazyStepTuple)
    assert isinstance(graph.ref_fragment.steps, LazyStepTuple)
    assert graph._node_lens is not None and graph._ref_cum_offsets is not None
    assert graph._nid_to_ref_rank is not None
    mc_b, mc_r = mc.branch_step_idx, mc.rank_in_b
    if int(mc_b.shape[0]) <= 1:
        return [], dev_idx, unr_idx
    f_codes = fi.norm_frag.steps._codes
    r_codes = graph.ref_fragment.steps._codes
    n_ref = int(r_codes.shape[0])
    f_nids = np.abs(f_codes)
    frag_cum_bp = np.empty(int(f_codes.shape[0]) + 1, dtype=np.int64)
    frag_cum_bp[0] = 0
    np.cumsum(graph._node_lens[f_nids], dtype=np.int64, out=frag_cum_bp[1:])
    r_rank_len = int(graph._nid_to_ref_rank.shape[0])
    f_is_uniq = ((f_nids < r_rank_len) & (graph._nid_to_ref_rank[np.minimum(f_nids, max(0, r_rank_len - 1))] >= 0)).astype(np.int32)
    frag_cum_uniq = np.empty(int(f_codes.shape[0]) + 1, dtype=np.int32)
    frag_cum_uniq[0] = 0
    np.cumsum(f_is_uniq, dtype=np.int32, out=frag_cum_uniq[1:])

    b_starts, b_ends = mc_b[:-1] + 1, mc_b[1:]
    r_starts, r_ends = mc_r[:-1] + 1, mc_r[1:]
    b_lens, r_lens = b_ends - b_starts, r_ends - r_starts
    diff_mask = (b_lens != r_lens) | (b_lens > 0)
    one_step = (b_lens == 1) & (r_lens == 1)
    if bool(np.any(one_step)):
        oi = np.flatnonzero(one_step)
        diff_mask[oi[f_codes[b_starts[oi]] == r_codes[r_starts[oi]]]] = False

    b_bp = frag_cum_bp[b_ends] - frag_cum_bp[b_starts]
    r_bp = graph._ref_cum_offsets[r_ends] - graph._ref_cum_offsets[r_starts]
    b_uniq = frag_cum_uniq[b_ends] - frag_cum_uniq[b_starts]
    min_sv = config.min_sv_len
    cand_mask = diff_mask & (
        (b_bp >= min_sv) | (r_bp >= min_sv) | (r_bp > max_interval_bp) | (r_bp > config.max_jump) | (b_uniq > 0) | (b_lens >= 2) | (r_lens >= 2)
    )
    out: list[DiscoveryCandidate] = []
    ref_cum = graph._ref_cum_offsets
    unnorm = fi.unnorm_branch_ranges
    for k in np.flatnonzero(cand_mask).tolist():
        b_s, b_e = int(b_starts[k]), int(b_ends[k])
        r_s, r_e = int(r_starts[k]), int(r_ends[k])
        if b_e - b_s == r_e - r_s > 1 and bool(np.array_equal(f_codes[b_s:b_e], r_codes[r_s:r_e])):
            continue
        if _overlaps_unnorm_ranges(b_s, b_e, unnorm):
            continue
        ra, rb = int(mc_r[k]), int(mc_r[k + 1])
        prot: frozenset[str] = frozenset()
        if int(b_uniq[k]) > 0:
            ra, rb, prot = _expand_dev_repeat_boundaries_codes(ra, rb, f_codes[b_s:b_e], r_codes)
        r_lo, r_hi = ra + 1, rb
        is_ins = r_lo == r_hi
        ref_s = int(ref_cum[rb]) if is_ins else int(ref_cum[r_lo])
        ref_e = ref_s if is_ins else int(ref_cum[r_hi])
        span_bp = ref_e - ref_s
        if span_bp > max_interval_bp or span_bp > config.max_jump:
            unr_idx += 1
            out.append(DiscoveryCandidate(
                cand_id=f"UNRES_LJ_{unr_idx}", source_kind="unresolved_window", chrom=graph.ref_chrom,
                r_lo=r_lo, r_hi=r_hi, ref_start=ref_s, ref_end=ref_e, hap_id=hap_id, protected_nids=prot,
            ))
            continue
        if int(b_bp[k]) < min_sv and span_bp < min_sv:
            r_sub = r_codes[r_lo:r_hi].tolist()
            b_sub = f_codes[b_s:b_e].tolist()
            if len(set(r_sub)) == len(r_sub) and len(set(b_sub)) == len(b_sub) and not (set(r_sub) & set(b_sub)):
                continue
            if _is_trivial_nonrepeat_micro_dev(graph.ref_fragment.steps[r_lo:r_hi], fi.norm_frag.steps[b_s:b_e], graph.nodes, min_sv):
                continue
        dev_idx += 1
        out.append(DiscoveryCandidate(
            cand_id=f"DEV_{dev_idx}", source_kind="raw_deviation", chrom=graph.ref_chrom,
            r_lo=r_lo, r_hi=r_hi, ref_start=ref_s, ref_end=ref_e, hap_id=hap_id, protected_nids=prot, is_zero_width_ins=is_ins,
        ))
    return out, dev_idx, unr_idx


def _collect_frag_deviation_candidates(
    fi: _HapFragmentInfo,
    hap_id: str,
    graph: GFAGraph,
    config: BuildConfig,
    max_interval_bp: int,
    dev_idx_start: int,
    unr_idx_start: int,
) -> tuple[list[DiscoveryCandidate], int, int]:
    ref_steps = graph.ref_fragment.steps
    ranges = graph.ref_step_ranges
    n_ref = len(ref_steps)
    out: list[DiscoveryCandidate] = []
    dev_idx = dev_idx_start
    unr_idx = unr_idx_start

    for ch in fi.inv_chains:
        if not ch.normalized:
            unr_idx += 1
            r_lo, r_hi = max(0, ch.rmin), min(n_ref, ch.rmax + 1)
            out.append(
                DiscoveryCandidate(
                    cand_id=f"UNRES_INV_{unr_idx}",
                    source_kind="unresolved_window",
                    chrom=graph.ref_chrom,
                    r_lo=r_lo,
                    r_hi=r_hi,
                    ref_start=ranges[r_lo][0],
                    ref_end=ranges[r_hi - 1][1],
                    hap_id=hap_id,
                )
            )

    if (
        isinstance(fi.main_chain, LazyProjectedAnchorSequence)
        and isinstance(fi.norm_frag.steps, LazyStepTuple)
        and isinstance(ref_steps, LazyStepTuple)
        and graph._node_lens is not None
        and graph._ref_cum_offsets is not None
        and graph._nid_to_ref_rank is not None
        and (
            int(fi.norm_frag.steps._codes.shape[0]) == 0
            or int(np.abs(fi.norm_frag.steps._codes).max()) < int(graph._node_lens.shape[0])
        )
    ):
        gap_cands, dev_idx, unr_idx = _collect_lazy_gap_candidates(
            fi, hap_id, graph, config, max_interval_bp, dev_idx, unr_idx
        )
        out.extend(gap_cands)
        return out, dev_idx, unr_idx

    raw_devs = extract_deviations(
        fragment=fi.norm_frag,
        main_chain=fi.main_chain,
        backbone_steps=ref_steps,
        is_top_level=True,
        lo=0,
        hi=n_ref,
        unnormalized_branch_ranges=fi.unnorm_branch_ranges,
        all_projected_anchors=fi.proj_anchors,
    )
    for dev in raw_devs:
        if dev.is_unanchored_start or dev.is_unanchored_end:
            continue
        ra, rb, prot = _expand_dev_repeat_boundaries(
            int(dev.left_anchor_rank), int(dev.right_anchor_rank), dev.branch_steps, ref_steps
        )
        r_lo, r_hi = ra + 1, rb
        is_ins = r_lo == r_hi
        ref_s = ranges[rb][0] if is_ins else ranges[r_lo][0]
        ref_e = ranges[rb][0] if is_ins else ranges[r_hi - 1][1]
        span_bp = ref_e - ref_s
        if span_bp > max_interval_bp or span_bp > config.max_jump:
            unr_idx += 1
            out.append(
                DiscoveryCandidate(
                    cand_id=f"UNRES_LJ_{unr_idx}",
                    source_kind="unresolved_window",
                    chrom=graph.ref_chrom,
                    r_lo=r_lo,
                    r_hi=r_hi,
                    ref_start=ref_s,
                    ref_end=ref_e,
                    hap_id=hap_id,
                    protected_nids=prot,
                )
            )
            continue
        if _is_trivial_nonrepeat_micro_dev(
            ref_steps[r_lo:r_hi], dev.branch_steps, graph.nodes, config.min_sv_len
        ):
            continue
        dev_idx += 1
        out.append(
            DiscoveryCandidate(
                cand_id=f"DEV_{dev_idx}",
                source_kind="raw_deviation",
                chrom=graph.ref_chrom,
                r_lo=r_lo,
                r_hi=r_hi,
                ref_start=ref_s,
                ref_end=ref_e,
                hap_id=hap_id,
                protected_nids=prot,
                is_zero_width_ins=is_ins,
            )
        )
    return out, dev_idx, unr_idx


def _discover_deviation_and_unresolved_candidates(
    graph: GFAGraph,
    frags_by_hap: Mapping[str, Sequence[_HapFragmentInfo]],
    config: BuildConfig,
    max_interval_bp: int,
    extra_intervals: Sequence[CandidateIntervalSeed],
) -> list[DiscoveryCandidate]:
    ranges = graph.ref_step_ranges
    n_ref = len(graph.ref_fragment.steps)
    ref_hap = graph.ref_fragment.hap_id
    out: list[DiscoveryCandidate] = []
    dev_idx = 0
    unr_idx = 0

    for hap_id in sorted(frags_by_hap.keys()):
        if hap_id == ref_hap:
            continue
        for fi in frags_by_hap[hap_id]:
            sub, dev_idx, unr_idx = _collect_frag_deviation_candidates(
                fi, hap_id, graph, config, max_interval_bp, dev_idx, unr_idx
            )
            out.extend(sub)

    for s_idx, seed in enumerate(extra_intervals, start=1):
        r_lo = max(0, min(n_ref, seed.r_lo))
        r_hi = max(r_lo, min(n_ref, seed.r_hi))
        is_ins = r_lo == r_hi
        ref_s = ranges[r_lo][0] if r_lo < n_ref else len(graph.ref_seq)
        ref_e = ref_s if is_ins else ranges[r_hi - 1][1]
        out.append(
            DiscoveryCandidate(
                cand_id=seed.cand_id or f"SEED_{s_idx}",
                source_kind="unresolved_window",
                chrom=graph.ref_chrom,
                r_lo=r_lo,
                r_hi=r_hi,
                ref_start=ref_s,
                ref_end=ref_e,
                hap_id=seed.hap_id or ref_hap,
                unit_tokens=seed.unit_tokens,
                is_zero_width_ins=is_ins,
            )
        )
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

    all_plans = list(merged_plans.values())
    all_plans.sort(
        key=lambda pl: (
            pl.ref_start,
            pl.ref_end,
            0 if pl.role == "core" else (1 if pl.role == "parent" else 2),
            pl.anc_l if pl.anc_l is not None else -1,
            pl.anc_r if pl.anc_r is not None else -1,
        )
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
    candidates: Sequence[DiscoveryCandidate],
    graph: GFAGraph,
    ref_anchor_map: Mapping[str, tuple[int, str]],
    frags_by_hap: Mapping[str, Sequence[_HapFragmentInfo]],
    node_occ_by_hap: Mapping[str, Mapping[str, int]],
    cen_ranges: Sequence[tuple[int, int]],
    max_interval_bp: int,
    core_anchor_min_frac: float,
) -> list[_ResolvedLocusPlan]:
    all_haps = tuple(
        sorted(graph.all_haplotypes, key=lambda h: _hap_sort_key(h, graph.ref_fragment.hap_id))
    )
    haps_frags = tuple(frags_by_hap.get(h, ()) for h in all_haps)
    core_by_key: dict[tuple[Any, ...], _ResolvedLocusPlan] = {}
    parent_by_key: dict[tuple[int, int], _ResolvedLocusPlan] = {}
    protected_by_span: dict[tuple[int, int], set[str]] = collections.defaultdict(set)
    for cand in candidates:
        protected_by_span[(cand.r_lo, cand.r_hi)].update(cand.protected_nids)

    rank_cache: dict[int, tuple[tuple[bool, int, int | None, bool] | None, ...]] = {}
    span_cache: dict[tuple[int, int], tuple[tuple[Any, ...], tuple[int, int] | None]] = {}
    for cand in candidates:
        span_key = (cand.r_lo, cand.r_hi)
        cached = span_cache.get(span_key)
        if cached is not None:
            gkey, pkey = cached
            existing = core_by_key[gkey]
            existing.source_cands.append(cand)
            if cand.unit_tokens and cand.unit_tokens not in existing.units_seed:
                existing.units_seed.append(cand.unit_tokens)
            if pkey is not None:
                p_plan = parent_by_key[pkey]
                p_plan.source_cands.append(cand)
                if cand.unit_tokens and cand.unit_tokens not in p_plan.units_seed:
                    p_plan.units_seed.append(cand.unit_tokens)
            continue

        core_plan, parent_plan = _select_two_tier_anchors(
            r_lo=cand.r_lo,
            r_hi=cand.r_hi,
            protected_nids=protected_by_span[span_key],
            graph=graph,
            ref_anchor_map=ref_anchor_map,
            frags_by_hap=frags_by_hap,
            node_occ_by_hap=node_occ_by_hap,
            cen_ranges=cen_ranges,
            max_interval_bp=max_interval_bp,
            core_anchor_min_frac=core_anchor_min_frac,
            all_haps=all_haps,
            rank_cache=rank_cache,
            haps_frags=haps_frags,
        )
        gkey = (
            ("CORE", core_plan.anc_l, core_plan.anc_r)
            if (core_plan.anc_l is not None and core_plan.anc_r is not None)
            else ("UNANCH", cand.r_lo, cand.r_hi)
        )
        pkey = (
            (parent_plan.anc_l, parent_plan.anc_r)
            if (parent_plan is not None and parent_plan.anc_l is not None and parent_plan.anc_r is not None)
            else None
        )
        span_cache[span_key] = (gkey, pkey)

        existing = core_by_key.get(gkey)
        if existing is None:
            core_plan.source_cands.append(cand)
            if cand.unit_tokens:
                core_plan.units_seed.append(cand.unit_tokens)
            core_by_key[gkey] = core_plan
        else:
            existing.source_cands.append(cand)
            if cand.unit_tokens and cand.unit_tokens not in existing.units_seed:
                existing.units_seed.append(cand.unit_tokens)

        if parent_plan is not None and pkey is not None:
            if pkey not in parent_by_key:
                parent_by_key[pkey] = parent_plan
            parent_by_key[pkey].source_cands.append(cand)
            if cand.unit_tokens and cand.unit_tokens not in parent_by_key[pkey].units_seed:
                parent_by_key[pkey].units_seed.append(cand.unit_tokens)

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
    u: tuple[tuple[str, str], ...],
    nodes: Mapping[str, str],
    bp_cache: dict[tuple[tuple[str, str], ...], int] | None = None,
) -> int:
    if bp_cache is not None and u in bp_cache:
        return bp_cache[u]
    if isinstance(nodes, CompactNodeStore) and not nodes._extra:
        lens = nodes._node_lens
        max_nid = nodes._max_nid
        if all(is_compact_nid_str(nid, max_nid) for nid, _ in u):
            bp = sum(int(lens[int(nid)]) for nid, _ in u)
            if bp_cache is not None:
                bp_cache[u] = bp
            return bp
    bp = _steps_bp([Step(nid, ori) for nid, ori in u], nodes)
    if bp_cache is not None:
        bp_cache[u] = bp
    return bp


def _are_equal_len_snp_variants(
    u_a: tuple[tuple[str, str], ...],
    u_b: tuple[tuple[str, str], ...],
    nodes: Mapping[str, str],
    bp_cache: dict[tuple[tuple[str, str], ...], int] | None = None,
    tok_seq_cache: dict[tuple[str, str], str] | None = None,
) -> bool:
    bp_a = _tokens_bp_cached(u_a, nodes, bp_cache)
    if bp_a != _tokens_bp_cached(u_b, nodes, bp_cache) or bp_a == 0:
        return False

    def _spell_u(toks: Sequence[tuple[str, str]]) -> str:
        if tok_seq_cache is None:
            return spell_steps([Step(nid, ori) for nid, ori in toks], nodes).upper()
        parts: list[str] = []
        for t in toks:
            s = tok_seq_cache.get(t)
            if s is None:
                s = _step_seq_upper(Step(t[0], t[1]), nodes)
                tok_seq_cache[t] = s
            parts.append(s)
        return "".join(parts)

    seq_a = _spell_u(u_a)
    max_d = 1 if bp_a < 20 else 2
    if len(u_a) == 1 and len(u_b) == 1:
        hd = _hamming_within(seq_a, _spell_u(u_b), max_d)
        return hd is not None and hd > 0
    if len(u_a) > 1 and len(u_a) == len(u_b):
        for sh in range(len(u_b)):
            rot_b = tuple(u_b[sh:]) + tuple(u_b[:sh])
            if not any(ta == tb for ta, tb in zip(u_a, rot_b)):
                continue
            hd = _hamming_within(seq_a, _spell_u(rot_b), max_d)
            if hd is not None and hd > 0:
                return True
    return False


def _unique_steps_paths(all_paths: Sequence[Sequence[Step]]) -> list[Sequence[Step]]:
    seen_bytes: set[bytes] = set()
    seen_tuples: set[tuple[Step, ...]] = set()
    unique: list[Sequence[Step]] = []
    for p in all_paths:
        if isinstance(p, LazyStepTuple):
            key_b = p._codes.tobytes()
            if key_b not in seen_bytes:
                seen_bytes.add(key_b)
                unique.append(p)
        else:
            key_t = tuple(p)
            if key_t not in seen_tuples:
                seen_tuples.add(key_t)
                unique.append(p)
    return unique


def _build_subsumption_path_reps(
    unique_paths: Sequence[Sequence[Step]],
    use_codes: bool,
) -> list[tuple[tuple[Any, ...], frozenset[Any]]]:
    reps: list[tuple[tuple[Any, ...], frozenset[Any]]] = []
    for p in unique_paths:
        if use_codes and isinstance(p, LazyStepTuple):
            seq_t: tuple[Any, ...] = tuple(p._codes.tolist())
        elif isinstance(p, LazyStepTuple):
            seq_t = tuple((str(abs(c)), "+" if c > 0 else "-") for c in p._codes.tolist())
        else:
            seq_t = tuple(st.token for st in p)
        reps.append((seq_t, frozenset(seq_t)))
    return reps


def _collect_locus_units(
    ref_inner: Sequence[Step],
    hap_inners: Sequence[Sequence[Step]],
    seed_units: Sequence[tuple[tuple[str, str], ...]],
    nodes: Mapping[str, str],
) -> list[tuple[tuple[str, str], ...]]:
    raw_units: list[tuple[tuple[str, str], ...]] = []
    seen_canon: set[tuple[tuple[str, str], ...]] = set()

    def _add_unit(toks: Sequence[tuple[str, str]]) -> None:
        if not toks:
            return
        canon, _ = _canonicalize_unit(toks)
        if canon not in seen_canon:
            seen_canon.add(canon)
            raw_units.append(canon)

    for u in seed_units:
        _add_unit(u)

    unique_paths = _unique_steps_paths([ref_inner, *hap_inners])
    for path_steps in unique_paths:
        p_codes = path_steps._codes if isinstance(path_steps, LazyStepTuple) else None
        for s_i, _, per in _iter_runs_fast(path_steps):
            if p_codes is not None:
                _add_unit(tuple((str(abs(c)), "+" if c > 0 else "-") for c in p_codes[s_i : s_i + per].tolist()))
            else:
                _add_unit(tuple(st.token for st in path_steps[s_i : s_i + per]))

    if isinstance(ref_inner, LazyStepTuple):
        ref_set = {(str(abs(c)), "+" if c > 0 else "-") for c in np.unique(ref_inner._codes).tolist()}
    else:
        ref_set = {st.token for st in ref_inner if _is_full_step(st)}

    bp_cache: dict[tuple[tuple[str, str], ...], int] = {}
    tok_seq_cache: dict[tuple[str, str], str] = {}
    raw_units.sort(
        key=lambda u: (
            0 if set(u).issubset(ref_set) else 1,
            -len(u),
            -_tokens_bp_cached(u, nodes, bp_cache),
            u,
        )
    )

    use_codes = (
        isinstance(nodes, CompactNodeStore)
        and not nodes._extra
        and all(isinstance(p, LazyStepTuple) for p in unique_paths)
        and all(is_compact_nid_str(nid, nodes._max_nid) for u in raw_units for nid, _ in u)
    )
    path_reps: list[tuple[tuple[Any, ...], frozenset[Any]]] | None = None
    unit_sets = {u: frozenset(u) for u in raw_units}
    code_key = (
        {u: tuple(int(nid) if ori == "+" else -int(nid) for nid, ori in u) for u in raw_units}
        if use_codes
        else None
    )
    comp_rots_cache: dict[tuple[tuple[str, str], ...], set[tuple[Any, ...]]] = {}

    kept: list[tuple[tuple[str, str], ...]] = []
    for u in raw_units:
        if any(_are_equal_len_snp_variants(k, u, nodes, bp_cache, tok_seq_cache) for k in kept):
            continue
        sub_skip = False
        u_set = unit_sets[u]
        for k in kept:
            if len(k) > len(u) and len(k) % len(u) != 0 and u_set.issubset(unit_sets[k]):
                if path_reps is None:
                    path_reps = _build_subsumption_path_reps(unique_paths, use_codes)
                if _unit_subsumed_by_composite_fast(u, k, path_reps, code_key, comp_rots_cache):
                    sub_skip = True
                    break
        if not sub_skip:
            kept.append(u)
    return kept


def _unit_subsumed_by_composite_fast(
    sub_u: tuple[tuple[str, str], ...],
    comp_u: tuple[tuple[str, str], ...],
    path_reps: Sequence[tuple[tuple[Any, ...], frozenset[Any]]],
    code_key: Mapping[tuple[tuple[str, str], ...], tuple[int, ...]] | None,
    comp_rots_cache: dict[tuple[tuple[str, str], ...], set[tuple[Any, ...]]],
) -> bool:
    s_seq: tuple[Any, ...] = code_key[sub_u] if code_key is not None else sub_u
    c_seq: tuple[Any, ...] = code_key[comp_u] if code_key is not None else comp_u
    p_sub = len(s_seq)
    p_comp = len(c_seq)
    comp_rots = comp_rots_cache.get(comp_u)
    if comp_rots is None:
        comp_rots = {tuple(c_seq[r:] + c_seq[:r]) for r in range(p_comp)}
        if code_key is None:
            comp_rots.add(canonical_rotation(comp_u))
        comp_rots_cache[comp_u] = comp_rots
    sub_rots = {tuple(s_seq[r:] + s_seq[:r]) for r in range(p_sub)}
    comp_starts = frozenset(rc[0] for rc in comp_rots)
    sub_starts = frozenset(rs[0] for rs in sub_rots)
    sub_set = frozenset(s_seq)
    for seq_t, seq_set in path_reps:
        if not (sub_set & seq_set):
            continue
        n = len(seq_t)
        i = 0
        while i < n:
            st0 = seq_t[i]
            if st0 in comp_starts and i + p_comp <= n and seq_t[i : i + p_comp] in comp_rots:
                i += p_comp
            elif st0 in sub_starts and i + p_sub <= n and seq_t[i : i + p_sub] in sub_rots:
                return False
            else:
                i += 1
    return True


def _unit_subsumed_by_composite(
    sub_u: tuple[tuple[str, str], ...],
    comp_u: tuple[tuple[str, str], ...],
    all_paths: Sequence[Sequence[Step]],
) -> bool:
    reps = _build_subsumption_path_reps(all_paths, use_codes=False)
    return _unit_subsumed_by_composite_fast(sub_u, comp_u, reps, None, {})


def _match_mutated_via_pigeon(
    cand_seq: str,
    cand_codes: Sequence[int],
    p: int,
    max_hd: int,
    pigeon_chunks: Sequence[tuple[int, int, Mapping[str, tuple[int, ...]]]],
    rot_code_specs: Sequence[tuple[tuple[int, ...], str]],
) -> bool:
    cand_idxs: set[int] = set()
    for a, b, cmap in pigeon_chunks:
        hits = cmap.get(cand_seq[a:b])
        if hits is not None:
            cand_idxs.update(hits)
    if not cand_idxs:
        return False
    for idx_r in sorted(cand_idxs):
        rot_c, rot_seq = rot_code_specs[idx_r]
        if p == 1 or (len(cand_codes) == p and any(cand_codes[k] == rot_c[k] for k in range(p))):
            hd = _hamming_within(cand_seq, rot_seq, max_hd)
            if hd is not None and hd > 0:
                return True
    return False


def _match_mutated_unit_at(
    cand_slice: Sequence[Step] | None,
    rot_specs: Sequence[tuple[tuple[tuple[str, str], ...], str]],
    p: int,
    max_hd: int,
    nodes: Mapping[str, str],
    cand_seq_override: str | None = None,
) -> bool:
    if cand_seq_override is None:
        assert cand_slice is not None
        if not all(_is_full_step(st) for st in cand_slice):
            return False
        cand_seq = spell_steps(cand_slice, nodes).upper()
    else:
        cand_seq = cand_seq_override
    for rot_u, rot_seq in rot_specs:
        if p > 1 and cand_slice is not None:
            if len(cand_slice) != p or not any(st.token == rot_u[idx] for idx, st in enumerate(cand_slice)):
                continue
        hd = _hamming_within(cand_seq, rot_seq, max_hd)
        if hd is not None and hd > 0:
            return True
    return False


def _build_cum_bp_and_codes(
    inner_steps: Sequence[Step],
    nodes: Mapping[str, str],
) -> tuple[list[int], list[int] | None]:
    n = len(inner_steps)
    if isinstance(inner_steps, LazyStepTuple) and isinstance(nodes, CompactNodeStore) and not nodes._extra:
        codes = inner_steps._codes
        cum_arr = np.zeros(n + 1, dtype=np.int64)
        if n > 0:
            np.cumsum(nodes._node_lens[np.abs(codes)], dtype=np.int64, out=cum_arr[1:])
        return cum_arr.tolist(), codes.tolist()
    cum_bp = [0] * (n + 1)
    for idx_s, st in enumerate(inner_steps):
        cum_bp[idx_s + 1] = cum_bp[idx_s] + _step_bp(st, nodes)
    return cum_bp, None


@dataclass(frozen=True, slots=True)
class _PreparedMatchUnit:
    unit: tuple[tuple[str, str], ...]
    p: int
    unit_bp: int
    max_hd: int
    rot_specs: tuple[tuple[tuple[tuple[str, str], ...], str], ...]
    rot_code_set: frozenset[tuple[int, ...]] | None
    unit_code_set: frozenset[int] | None
    rot_code_specs: tuple[tuple[tuple[int, ...], str], ...] | None
    pigeon_chunks: tuple[tuple[int, int, Mapping[str, tuple[int, ...]]], ...] | None


def _build_pigeon_chunks(
    rot_seqs: Sequence[str],
    unit_bp: int,
    max_hd: int,
) -> tuple[tuple[int, int, Mapping[str, tuple[int, ...]]], ...] | None:
    n_chunks = max_hd + 1
    if unit_bp < n_chunks or not rot_seqs:
        return None
    bounds = (
        ((0, unit_bp // 2), (unit_bp // 2, unit_bp))
        if n_chunks == 2
        else ((0, unit_bp // 3), (unit_bp // 3, (2 * unit_bp) // 3), ((2 * unit_bp) // 3, unit_bp))
    )
    out: list[tuple[int, int, Mapping[str, tuple[int, ...]]]] = []
    for a, b in bounds:
        cmap: dict[str, list[int]] = {}
        for idx_r, rseq in enumerate(rot_seqs):
            cmap.setdefault(rseq[a:b], []).append(idx_r)
        out.append((a, b, {k: tuple(v) for k, v in cmap.items()}))
    return tuple(out)


def _prepare_match_unit(
    unit: tuple[tuple[str, str], ...],
    nodes: Mapping[str, str],
) -> _PreparedMatchUnit:
    p = len(unit)
    tok_seqs = tuple(_step_seq_upper(Step(nid, ori), nodes) for nid, ori in unit)
    unit_bp = sum(len(s) for s in tok_seqs)
    max_hd = 1 if unit_bp < 20 else 2
    rot_specs: list[tuple[tuple[tuple[str, str], ...], str]] = []
    rot_indices: list[int] = []
    rots: set[tuple[tuple[str, str], ...]] = set()
    for r in range(p):
        ru = tuple(unit[r:] + unit[:r])
        if ru not in rots:
            rots.add(ru)
            rot_specs.append((ru, "".join(tok_seqs[r:] + tok_seqs[:r])))
            rot_indices.append(r)
    rot_code_set: frozenset[tuple[int, ...]] | None = None
    unit_code_set: frozenset[int] | None = None
    rot_code_specs: tuple[tuple[tuple[int, ...], str], ...] | None = None
    pigeon_chunks: tuple[tuple[int, int, Mapping[str, tuple[int, ...]]], ...] | None = None
    if isinstance(nodes, CompactNodeStore) and not nodes._extra:
        max_nid = nodes._max_nid
        if all(is_compact_nid_str(nid, max_nid) for nid, _ in unit):
            ucodes = [int(nid) if ori == "+" else -int(nid) for nid, ori in unit]
            rc_list = [tuple(ucodes[r:] + ucodes[:r]) for r in rot_indices]
            rot_code_set = frozenset(rc_list)
            unit_code_set = frozenset(ucodes)
            rot_code_specs = tuple((rc_list[idx], rot_specs[idx][1]) for idx in range(len(rot_specs)))
            pigeon_chunks = _build_pigeon_chunks([s for _, s in rot_specs], unit_bp, max_hd)
    return _PreparedMatchUnit(
        unit=unit,
        p=p,
        unit_bp=unit_bp,
        max_hd=max_hd,
        rot_specs=tuple(rot_specs),
        rot_code_set=rot_code_set,
        unit_code_set=unit_code_set,
        rot_code_specs=rot_code_specs,
        pigeon_chunks=pigeon_chunks,
    )


def _match_unit_on_steps(
    inner_steps: Sequence[Step],
    unit: tuple[tuple[str, str], ...],
    nodes: Mapping[str, str],
    occupied: list[bool],
    cum_bp_cache: list[int] | None = None,
    codes_list: list[int] | None = None,
    seq_cache: list[str] | None = None,
    prepared: _PreparedMatchUnit | None = None,
) -> tuple[int, int, int, int]:
    """Match exact & equal-bp SNP-mutated occurrences of `unit` on `inner_steps` without overlap."""
    prep = prepared if prepared is not None else _prepare_match_unit(unit, nodes)
    n = len(inner_steps)
    p = prep.p
    unit_bp = prep.unit_bp
    if n == 0 or (p > 1 and n < p):
        return 0, 0, 0, 0
    cum_bp = cum_bp_cache
    if cum_bp is None:
        cum_bp, codes_list = _build_cum_bp_and_codes(inner_steps, nodes)
    if cum_bp[-1] < unit_bp:
        return 0, 0, 0, 0

    rot_specs = prep.rot_specs
    rot_code_set = prep.rot_code_set
    unit_code_set = prep.unit_code_set
    rots = {ru for ru, _ in rot_specs} if (rot_code_set is None or codes_list is None) else ()
    max_hd = prep.max_hd

    exact_cnt = mut_cnt = assigned_bp = runs_count = 0
    in_run = False
    i = 0
    while i < n:
        if occupied[i] or (codes_list is None and not _is_full_step(inner_steps[i])):
            in_run = False
            i += 1
            continue
        if i + p <= n and (unit_code_set is None or codes_list is None or codes_list[i] in unit_code_set):
            if rot_code_set is not None and codes_list is not None:
                is_ex = (not any(occupied[i : i + p])) and (tuple(codes_list[i : i + p]) in rot_code_set)
            else:
                is_ex = (
                    not any(occupied[i : i + p])
                    and all(_is_full_step(st) for st in inner_steps[i : i + p])
                    and tuple(st.token for st in inner_steps[i : i + p]) in rots
                )
            if is_ex:
                for k in range(i, i + p):
                    occupied[k] = True
                exact_cnt += 1
                assigned_bp += unit_bp
                if not in_run:
                    runs_count += 1
                    in_run = True
                i += p
                continue

        if p > 1:
            j = i + p
            ok_span = j <= n and (cum_bp[j] - cum_bp[i] == unit_bp) and (
                unit_code_set is None or codes_list is None or any(c in unit_code_set for c in codes_list[i:j])
            )
        elif cum_bp[i + 1] - cum_bp[i] > unit_bp:
            ok_span = False
            j = i + 1
        else:
            target_bp = cum_bp[i] + unit_bp
            j = bisect.bisect_left(cum_bp, target_bp, lo=i + 1, hi=min(n + 1, i + unit_bp + 1))
            ok_span = j <= n and cum_bp[j] == target_bp

        if ok_span and not any(occupied[i:j]):
            cand_seq_ov: str | None = None
            if codes_list is not None and seq_cache is not None:
                if not seq_cache:
                    seq_cache.append(spell_steps(inner_steps, nodes).upper())
                cand_seq_ov = seq_cache[0][cum_bp[i] : cum_bp[j]]
            if (
                cand_seq_ov is not None
                and codes_list is not None
                and prep.pigeon_chunks is not None
                and prep.rot_code_specs is not None
            ):
                is_mut = _match_mutated_via_pigeon(
                    cand_seq_ov, codes_list[i:j], p, max_hd, prep.pigeon_chunks, prep.rot_code_specs
                )
            else:
                is_mut = _match_mutated_unit_at(
                    inner_steps[i:j], rot_specs, p, max_hd, nodes, cand_seq_override=cand_seq_ov
                )
            if is_mut:
                for k in range(i, j):
                    occupied[k] = True
                mut_cnt += 1
                assigned_bp += unit_bp
                in_run = False
                i = j
                continue
        in_run = False
        i += 1
    return exact_cnt, mut_cnt, assigned_bp, runs_count


def _prepare_region_units(
    units: Sequence[tuple[tuple[str, str], ...]],
    nodes: Mapping[str, str],
) -> tuple[tuple[tuple[tuple[str, str], ...], str, str, _PreparedMatchUnit, _PreparedMatchUnit | None], ...]:
    out: list[tuple[tuple[tuple[str, str], ...], str, str, _PreparedMatchUnit, _PreparedMatchUnit | None]] = []
    for unit in units:
        canon_u, base_ori = _canonicalize_unit(unit)
        uid = _format_unit_tokens(canon_u)
        rc_u = _rc_tokens(unit)
        pf = _prepare_match_unit(unit, nodes)
        pr = _prepare_match_unit(rc_u, nodes) if rc_u != unit else None
        out.append((unit, uid, base_ori, pf, pr))
    return tuple(out)


def _count_units_on_hap(
    hap_inner: Sequence[Step],
    units: Sequence[tuple[tuple[str, str], ...]],
    nodes: Mapping[str, str],
    prepared_units: Sequence[tuple[tuple[tuple[str, str], ...], str, str, _PreparedMatchUnit, _PreparedMatchUnit | None]] | None = None,
) -> tuple[list[_UnitCountResult], int, bool]:
    n = len(hap_inner)
    occupied = [False] * n
    results: list[_UnitCountResult] = []
    total_assigned_bp = 0
    any_interrupted = False
    cum_bp, codes_list = _build_cum_bp_and_codes(hap_inner, nodes)
    seq_cache: list[str] = []
    specs = prepared_units if prepared_units is not None else _prepare_region_units(units, nodes)

    for unit, uid, base_ori, pf, pr in specs:
        ex_f, mut_f, bp_f, runs_f = _match_unit_on_steps(
            hap_inner, unit, nodes, occupied, cum_bp, codes_list, seq_cache, pf
        )
        ex_r, mut_r, bp_r, runs_r = (
            _match_unit_on_steps(hap_inner, pr.unit, nodes, occupied, cum_bp, codes_list, seq_cache, pr)
            if pr is not None
            else (0, 0, 0, 0)
        )
        total_assigned_bp += bp_f + bp_r
        if (ex_f + mut_f > 0) or (ex_f == 0 and mut_f == 0 and ex_r + mut_r == 0):
            results.append(
                _UnitCountResult(
                    unit_id=uid,
                    unit_orient=base_ori,
                    exact_copies=ex_f,
                    mutated_copies=mut_f,
                    has_internal_snp=(mut_f > 0),
                )
            )
        if ex_r + mut_r > 0:
            opp_ori = "-" if base_ori == "+" else "+"
            results.append(
                _UnitCountResult(
                    unit_id=uid,
                    unit_orient=opp_ori,
                    exact_copies=ex_r,
                    mutated_copies=mut_r,
                    has_internal_snp=(mut_r > 0),
                )
            )
        if (
            runs_f > 1
            or runs_r > 1
            or mut_f > 0
            or mut_r > 0
            or ((ex_f + mut_f > 0) and (ex_r + mut_r > 0))
        ):
            any_interrupted = True

    total_bp = cum_bp[-1] if cum_bp else _steps_bp(hap_inner, nodes)
    unassigned_bp = max(0, total_bp - total_assigned_bp)
    if unassigned_bp > 0 and any(r.exact_copies + r.mutated_copies > 0 for r in results):
        any_interrupted = True
    return results, unassigned_bp, any_interrupted


def _node_spans_steps(steps: Sequence[Step]) -> dict[Any, tuple[int, int]]:
    spans: dict[Any, tuple[int, int]] = {}
    if isinstance(steps, LazyStepTuple):
        for idx, nid in enumerate(np.abs(steps._codes).tolist()):
            if nid in spans:
                spans[nid] = (spans[nid][0], idx)
            else:
                spans[nid] = (idx, idx)
        return spans
    for idx, st in enumerate(steps):
        if _is_full_step(st):
            if st.node_id in spans:
                spans[st.node_id] = (spans[st.node_id][0], idx)
            else:
                spans[st.node_id] = (idx, idx)
    return spans


def _has_frag_inv_conflict(
    fi: _HapFragmentInfo | None,
    b_l: int,
    b_r: int,
    anc_l: int,
    anc_r: int,
) -> bool:
    if fi is None:
        return False
    for ch in fi.inv_chains:
        if max(anc_l + 1, ch.rmin) <= min(anc_r - 1, ch.rmax):
            return True
        if b_l < ch.branch_start_idx and ch.branch_end_idx < b_r:
            return True
    for us, ue in fi.unnorm_branch_ranges:
        if b_l < us and ue <= b_r:
            return True
    return False


def _detect_order_crossing_or_rearrangement(
    ref_inner: Sequence[Step],
    hap_inner: Sequence[Step],
    fi: _HapFragmentInfo | None,
    b_l: int,
    b_r: int,
    anc_l: int,
    anc_r: int,
    ref_anchor_map: Mapping[str, tuple[int, str]],
    ref_spans: dict[Any, tuple[int, int]] | None = None,
    skip_inv_check: bool = False,
) -> bool:
    if not skip_inv_check and _has_frag_inv_conflict(fi, b_l, b_r, anc_l, anc_r):
        return True
    is_h_lazy = isinstance(hap_inner, LazyStepTuple)
    if is_h_lazy and isinstance(ref_inner, LazyStepTuple):
        if np.array_equal(ref_inner._codes, hap_inner._codes):
            return False
    if is_h_lazy and isinstance(ref_anchor_map, _LazyRefAnchorMap):
        h_codes = hap_inner._codes
        nh = int(h_codes.shape[0])
        if nh > 0:
            if nh <= 128:
                n2r = ref_anchor_map.nid_to_rank
                max_nid_r = ref_anchor_map._max_nid
                for c in h_codes.tolist():
                    nid = c if c > 0 else -c
                    if nid <= max_nid_r:
                        rp = int(n2r[nid])
                        if rp >= 0 and (rp <= anc_l or rp >= anc_r):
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
    if is_h_lazy and isinstance(next(iter(r_sp)), int):
        h_sub: dict[int, tuple[int, int]] = {}
        for idx, c in enumerate(hap_inner._codes.tolist()):
            nid = c if c > 0 else -c
            if nid in r_sp:
                if nid in h_sub:
                    h_sub[nid] = (h_sub[nid][0], idx)
                else:
                    h_sub[nid] = (idx, idx)
        if len(h_sub) < 2:
            return False
        pts_lo = [(r_sp[nid][0], hh) for nid, (_, hh) in h_sub.items()]
        pts_hi = [(r_sp[nid][1], hl) for nid, (hl, _) in h_sub.items()]
    else:
        h_sp = _node_spans_steps(hap_inner)
        if type(next(iter(r_sp), None)) is not type(next(iter(h_sp), None)):
            r_sp = {str(k): v for k, v in r_sp.items()}
            h_sp = {str(k): v for k, v in h_sp.items()}
        shared = r_sp.keys() & h_sp.keys()
        if len(shared) < 2:
            return False
        pts_lo = [(r_sp[nid][0], h_sp[nid][1]) for nid in shared]
        pts_hi = [(r_sp[nid][1], h_sp[nid][0]) for nid in shared]

    pts_lo.sort()
    pts_hi.sort()
    max_ha_lo = -1
    hi_ptr = 0
    n_sh = len(pts_lo)
    for rb_lo, hb_hi in pts_lo:
        while hi_ptr < n_sh and pts_hi[hi_ptr][0] < rb_lo:
            if pts_hi[hi_ptr][1] > max_ha_lo:
                max_ha_lo = pts_hi[hi_ptr][1]
            hi_ptr += 1
        if hb_hi < max_ha_lo:
            return True
    return False


def _steps_equal(a: Sequence[Step], b: Sequence[Step]) -> bool:
    if isinstance(a, LazyStepTuple) and isinstance(b, LazyStepTuple):
        return bool(np.array_equal(a._codes, b._codes))
    if len(a) != len(b):
        return False
    return tuple(a) == tuple(b)


def _has_optimal_tie(
    ref_counts: Sequence[_UnitCountResult],
    hap_counts: Sequence[_UnitCountResult],
    ref_unassigned: int,
    hap_unassigned: int,
    ref_interrupted: bool,
    hap_interrupted: bool,
    ref_inner: Sequence[Step],
    hap_inner: Sequence[Step],
) -> bool:
    if len(ref_counts) == 1 and len(hap_counts) == 1:
        rc, hc = ref_counts[0], hap_counts[0]
        if rc.unit_id == hc.unit_id and rc.unit_orient == hc.unit_orient:
            if (
                not ref_interrupted
                and ref_unassigned == 0
                and hap_interrupted
                and hap_unassigned > 0
                and hc.exact_copies < rc.exact_copies
            ):
                return True
            if ref_interrupted and ref_unassigned > 0 and hc.exact_copies != rc.exact_copies:
                return True
    if not _steps_equal(ref_inner, hap_inner) and len(ref_counts) > 1:
        for rc in ref_counts:
            for hc in hap_counts:
                if (rc.unit_id, rc.unit_orient) == (hc.unit_id, hc.unit_orient) and hc.exact_copies != rc.exact_copies:
                    if ref_interrupted or hap_interrupted:
                        return True
    return False


def _has_opposite_unit_orientation(
    ref_counts: Sequence[_UnitCountResult],
    hap_counts: Sequence[_UnitCountResult],
) -> bool:
    ref_oris_by_uid: dict[str, set[str]] = collections.defaultdict(set)
    for rc in ref_counts:
        if rc.exact_copies + rc.mutated_copies > 0:
            ref_oris_by_uid[rc.unit_id].add(rc.unit_orient)
    hap_oris_by_uid: dict[str, set[str]] = collections.defaultdict(set)
    for hc in hap_counts:
        if hc.exact_copies + hc.mutated_copies > 0:
            hap_oris_by_uid[hc.unit_id].add(hc.unit_orient)
            if hc.unit_id in ref_oris_by_uid and hc.unit_orient not in ref_oris_by_uid[hc.unit_id]:
                return True
    return any(len(oris) > 1 for oris in hap_oris_by_uid.values())


def _classify_measurable_hap(
    ref_inner: Sequence[Step],
    hap_inner: Sequence[Step],
    ref_counts: Sequence[_UnitCountResult],
    hap_counts: Sequence[_UnitCountResult],
    ref_unassigned: int,
    hap_unassigned: int,
    ref_interrupted: bool,
    hap_interrupted: bool,
    rearranged: bool,
    has_units: bool,
) -> tuple[str, str, str, str]:
    is_exact_ref = _steps_equal(hap_inner, ref_inner)
    has_snp = any(c.has_internal_snp for c in hap_counts)
    has_opp_ori = _has_opposite_unit_orientation(ref_counts, hap_counts)

    if not has_units:
        struct = "reference" if is_exact_ref else ("rearranged" if rearranged else "indel")
        reason = "structural_conflict" if rearranged else "."
        return ("unknown", "unknown", struct, reason)

    u_status = "exact" if (hap_unassigned == 0 and not hap_interrupted and not has_snp and not has_opp_ori) else "partial"
    if rearranged or has_opp_ori:
        return (u_status, "unknown", "rearranged", "structural_conflict")

    tie = _has_optimal_tie(
        ref_counts, hap_counts, ref_unassigned, hap_unassigned, ref_interrupted, hap_interrupted, ref_inner, hap_inner
    )
    if tie:
        return (u_status, "unknown", "interrupted_repeat" if hap_interrupted else "pure_tandem", "optimal_tie")

    single_pure_ref = (
        len(ref_counts) == 1
        and ref_unassigned == 0
        and not ref_interrupted
        and not any(c.has_internal_snp for c in ref_counts)
    )
    single_pure_hap = (
        len(hap_counts) == 1
        and hap_unassigned == 0
        and not hap_interrupted
        and not has_snp
        and hap_counts[0].unit_id == ref_counts[0].unit_id
        and hap_counts[0].unit_orient == ref_counts[0].unit_orient
    )
    if single_pure_ref and single_pure_hap:
        struct = "reference" if is_exact_ref else "pure_tandem"
        return ("exact", "exact", struct, ".")

    if is_exact_ref and u_status == "exact":
        return ("exact", "exact", "reference", ".")
    if is_exact_ref:
        return (u_status, "unknown", "reference", "structural_conflict" if has_snp else ".")
    if hap_interrupted or hap_unassigned > 0 or has_snp or ref_interrupted or ref_unassigned > 0:
        return (u_status, "unknown", "interrupted_repeat", "structural_conflict")
    return (u_status, "unknown", "indel", "structural_conflict")


def _emit_unmeasurable_hap_rows(
    plan: _ResolvedLocusPlan,
    hap: str,
    span_st: str,
    raw_reason: str,
    src_str: str,
    units: Sequence[tuple[tuple[str, str], ...]],
) -> tuple[RepeatIntervalRecord, list[RepeatUnitCountRecord]]:
    diag = plan.anchor_diag
    iv = RepeatIntervalRecord(
        region_id=plan.region_id,
        parent_region_id=plan.parent_region_id,
        chrom=plan.chrom,
        ref_start=plan.ref_start,
        ref_end=plan.ref_end,
        left_anchor=diag.left_anchor,
        right_anchor=diag.right_anchor,
        hap=hap,
        ref_bp=diag.ref_bp,
        path_bp=None,
        delta_bp=None,
        span_status=span_st,
        unit_status="unknown",
        exact_cn_status="unknown",
        structure_status="unknown",
        reason=raw_reason,
        source_event_ids=src_str,
    )
    ucs: list[RepeatUnitCountRecord] = []
    for u in units:
        canon_u, base_ori = _canonicalize_unit(u)
        ucs.append(
            RepeatUnitCountRecord(
                region_id=plan.region_id,
                hap=hap,
                unit_id=_format_unit_tokens(canon_u),
                unit_orient=base_ori,
                exact_unit_copies=None,
                mutated_unit_copies=None,
                has_internal_snp=False,
                unassigned_bp=None,
                interrupted=False,
            )
        )
    return iv, ucs


def _emit_measurable_hap_rows(
    plan: _ResolvedLocusPlan,
    hap: str,
    h_inner: Sequence[Step],
    ref_inner: Sequence[Step],
    fi: _HapFragmentInfo | None,
    b_l: int,
    b_r: int,
    units: Sequence[tuple[tuple[str, str], ...]],
    ref_u_res: Sequence[_UnitCountResult],
    ref_unass: int,
    ref_intr: bool,
    graph: GFAGraph,
    ref_anchor_map: Mapping[str, tuple[int, str]],
    src_str: str,
    prepared_units: Sequence[tuple[tuple[tuple[str, str], ...], str, str, _PreparedMatchUnit, _PreparedMatchUnit | None]] | None = None,
    ref_spans: dict[Any, tuple[int, int]] | None = None,
    path_cache: dict[bytes, tuple[int, list[_UnitCountResult], int, bool, bool]] | None = None,
) -> tuple[RepeatIntervalRecord, list[RepeatUnitCountRecord], bool]:
    assert plan.anc_l is not None and plan.anc_r is not None
    diag = plan.anchor_diag
    cache_key = h_inner._codes.tobytes() if (path_cache is not None and isinstance(h_inner, LazyStepTuple)) else None
    cached_path = path_cache.get(cache_key) if (cache_key is not None and path_cache is not None) else None
    if cached_path is not None:
        p_bp, h_u_res, h_unass, h_intr, path_rearr = cached_path
        rearranged = path_rearr or _has_frag_inv_conflict(fi, b_l, b_r, plan.anc_l, plan.anc_r)
    else:
        p_bp = _steps_bp(h_inner, graph.nodes)
        if hap == graph.ref_fragment.hap_id:
            h_u_res, h_unass, h_intr = list(ref_u_res), ref_unass, ref_intr
        elif units:
            h_u_res, h_unass, h_intr = _count_units_on_hap(h_inner, units, graph.nodes, prepared_units)
        else:
            h_u_res, h_unass, h_intr = ([], p_bp, False)
        path_rearr = _detect_order_crossing_or_rearrangement(
            ref_inner, h_inner, fi, b_l, b_r, plan.anc_l, plan.anc_r, ref_anchor_map, ref_spans, skip_inv_check=True
        )
        if cache_key is not None and path_cache is not None:
            path_cache[cache_key] = (p_bp, h_u_res, h_unass, h_intr, path_rearr)
        rearranged = path_rearr or _has_frag_inv_conflict(fi, b_l, b_r, plan.anc_l, plan.anc_r)
    d_bp = p_bp - diag.ref_bp
    u_status, cn_status, struct_status, fin_reason = _classify_measurable_hap(
        ref_inner=ref_inner,
        hap_inner=h_inner,
        ref_counts=ref_u_res,
        hap_counts=h_u_res,
        ref_unassigned=ref_unass,
        hap_unassigned=h_unass,
        ref_interrupted=ref_intr,
        hap_interrupted=h_intr,
        rearranged=rearranged,
        has_units=bool(units),
    )
    iv = RepeatIntervalRecord(
        region_id=plan.region_id,
        parent_region_id=plan.parent_region_id,
        chrom=plan.chrom,
        ref_start=plan.ref_start,
        ref_end=plan.ref_end,
        left_anchor=diag.left_anchor,
        right_anchor=diag.right_anchor,
        hap=hap,
        ref_bp=diag.ref_bp,
        path_bp=p_bp,
        delta_bp=d_bp,
        span_status="measurable",
        unit_status=u_status,
        exact_cn_status=cn_status,
        structure_status=struct_status,
        reason=fin_reason,
        source_event_ids=src_str,
    )
    ucs = [
        RepeatUnitCountRecord(
            region_id=plan.region_id,
            hap=hap,
            unit_id=ur.unit_id,
            unit_orient=ur.unit_orient,
            exact_unit_copies=ur.exact_copies,
            mutated_unit_copies=ur.mutated_copies,
            has_internal_snp=ur.has_internal_snp,
            unassigned_bp=h_unass,
            interrupted=h_intr,
        )
        for ur in sorted(h_u_res, key=lambda x: (x.unit_id, x.unit_orient))
    ]
    return iv, ucs, (cn_status == "exact")


def _emit_region_records(
    plan: _ResolvedLocusPlan,
    graph: GFAGraph,
    ref_anchor_map: Mapping[str, tuple[int, str]],
) -> tuple[list[RepeatIntervalRecord], list[RepeatUnitCountRecord], RepeatRegionSummary]:
    ref_steps = graph.ref_fragment.steps
    ref_hap = graph.ref_fragment.hap_id
    all_haps = sorted(graph.all_haplotypes, key=lambda h: _hap_sort_key(h, ref_hap))
    src_ids = tuple(sorted({c.cand_id for c in plan.source_cands}))
    src_str = ",".join(src_ids) if src_ids else "."
    diag = plan.anchor_diag

    iv_recs: list[RepeatIntervalRecord] = []
    uc_recs: list[RepeatUnitCountRecord] = []
    n_meas = 0
    n_exact = 0

    if plan.anc_l is None or plan.anc_r is None:
        for hap in all_haps:
            st, rsn, *_ = plan.hap_evals[hap]
            iv, _ = _emit_unmeasurable_hap_rows(plan, hap, st, rsn, src_str, ())
            iv_recs.append(iv)
    else:
        ref_inner = ref_steps[plan.anc_l + 1 : plan.anc_r]
        hap_inners: dict[str, tuple[Sequence[Step], _HapFragmentInfo | None, int, int]] = {}
        for hap in all_haps:
            st, _, fi, bl, br = plan.hap_evals[hap]
            if st == "measurable" and fi is not None and bl is not None and br is not None:
                hap_inners[hap] = (fi.norm_frag.steps[bl + 1 : br], fi, bl, br)

        units = _collect_locus_units(
            ref_inner, [hi for hi, *_ in hap_inners.values()], plan.units_seed, graph.nodes
        )
        prep_units = _prepare_region_units(units, graph.nodes) if units else ()
        ref_spans = _node_spans_steps(ref_inner) if len(ref_inner) >= 2 else {}
        ref_u_res, ref_unass, ref_intr = (
            _count_units_on_hap(ref_inner, units, graph.nodes, prep_units)
            if units
            else ([], diag.ref_bp, False)
        )
        path_cache: dict[bytes, tuple[int, list[_UnitCountResult], int, bool, bool]] = {}
        if isinstance(ref_inner, LazyStepTuple):
            path_cache[ref_inner._codes.tobytes()] = (diag.ref_bp, ref_u_res, ref_unass, ref_intr, False)
        for hap in all_haps:
            span_st, raw_reason, _, _, _ = plan.hap_evals[hap]
            if span_st != "measurable":
                iv, ucs = _emit_unmeasurable_hap_rows(plan, hap, span_st, raw_reason, src_str, units)
                iv_recs.append(iv)
                uc_recs.extend(ucs)
                continue
            n_meas += 1
            h_inner, fi, bl, br = hap_inners[hap]
            iv, ucs, is_ex = _emit_measurable_hap_rows(
                plan, hap, h_inner, ref_inner, fi, bl, br, units, ref_u_res, ref_unass, ref_intr,
                graph, ref_anchor_map, src_str, prep_units, ref_spans, path_cache,
            )
            if is_ex:
                n_exact += 1
            iv_recs.append(iv)
            uc_recs.extend(ucs)

    summary = RepeatRegionSummary(
        region_id=plan.region_id,
        parent_region_id=plan.parent_region_id,
        role=plan.role,
        canonical_key=(plan.chrom, plan.ref_start, plan.ref_end, diag.left_anchor, diag.right_anchor, plan.role),
        chrom=plan.chrom,
        ref_start=plan.ref_start,
        ref_end=plan.ref_end,
        left_anchor=diag.left_anchor,
        right_anchor=diag.right_anchor,
        anchor_diag=diag,
        source_event_ids=src_ids,
        n_measurable_haps=n_meas,
        n_exact_cn_haps=n_exact,
        in_centromere=diag.in_centromere,
    )
    return iv_recs, uc_recs, summary


def _build_breakpoint_index(
    chrom: str,
    candidates: Sequence[DiscoveryCandidate],
    regions: Sequence[RepeatRegionSummary],
) -> PopulationBreakpointIndex:
    pts: set[int] = set()
    point_coords: set[int] = set()
    for c in candidates:
        pts.add(c.ref_start)
        pts.add(c.ref_end)
        if c.ref_start == c.ref_end:
            point_coords.add(c.ref_start)
    for r in regions:
        pts.add(r.ref_start)
        pts.add(r.ref_end)
        if r.ref_start == r.ref_end:
            point_coords.add(r.ref_start)

    sorted_pts = tuple(sorted(pts))
    raw_segs: list[tuple[int, int, bool]] = []
    point_seg_idx: dict[int, int] = {}
    iv_seg_idx_by_pt: list[int] = [-1] * len(sorted_pts)
    for idx_p, pt in enumerate(sorted_pts):
        if pt in point_coords:
            point_seg_idx[pt] = len(raw_segs)
            raw_segs.append((pt, pt, True))
        if idx_p + 1 < len(sorted_pts):
            nxt = sorted_pts[idx_p + 1]
            if pt < nxt:
                iv_seg_idx_by_pt[idx_p] = len(raw_segs)
                raw_segs.append((pt, nxt, False))

    n_segs = len(raw_segs)
    n_pts = len(sorted_pts)
    seg_cids: list[list[str]] = [[] for _ in range(n_segs)]
    seg_rids: list[list[str]] = [[] for _ in range(n_segs)]
    cand_to_segs: dict[str, tuple[int, ...]] = {}
    reg_to_segs: dict[str, tuple[int, ...]] = {}

    for c in candidates:
        if c.ref_start == c.ref_end:
            si = point_seg_idx[c.ref_start]
            seg_cids[si].append(c.cand_id)
            cand_to_segs[c.cand_id] = (si,)
        else:
            p_i = bisect.bisect_left(sorted_pts, c.ref_start)
            hit_segs: list[int] = []
            while p_i < n_pts - 1 and sorted_pts[p_i] < c.ref_end:
                si = iv_seg_idx_by_pt[p_i]
                seg_cids[si].append(c.cand_id)
                hit_segs.append(si)
                p_i += 1
            if hit_segs:
                cand_to_segs[c.cand_id] = tuple(hit_segs)

    for r in regions:
        if r.ref_start == r.ref_end:
            si = point_seg_idx[r.ref_start]
            seg_rids[si].append(r.region_id)
            reg_to_segs[r.region_id] = (si,)
        else:
            p_i = bisect.bisect_left(sorted_pts, r.ref_start)
            hit_segs_r: list[int] = []
            while p_i < n_pts - 1 and sorted_pts[p_i] < r.ref_end:
                si = iv_seg_idx_by_pt[p_i]
                seg_rids[si].append(r.region_id)
                hit_segs_r.append(si)
                p_i += 1
            if hit_segs_r:
                reg_to_segs[r.region_id] = tuple(hit_segs_r)

    segments = [
        BreakpointSegment(
            chrom=chrom,
            seg_idx=seg_i,
            start=ss,
            end=se,
            is_point=is_pt,
            candidate_ids=tuple(sorted(seg_cids[seg_i])),
            region_ids=tuple(sorted(seg_rids[seg_i])),
        )
        for seg_i, (ss, se, is_pt) in enumerate(raw_segs)
    ]

    return PopulationBreakpointIndex(
        chrom=chrom,
        breakpoints=sorted_pts,
        segments=tuple(segments),
        candidate_to_segments=cand_to_segs,
        region_to_segments=reg_to_segs,
    )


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
    eff_cfg = config or BuildConfig(
        gfa=graph.gfa_path,
        ref_fa="",
        backbone_prefix=graph.ref_fragment.hap_id,
        out_prefix="",
    )
    eff_max_bp = max_interval_bp if max_interval_bp is not None else eff_cfg.max_jump
    eff_threads = threads if threads is not None else eff_cfg.threads

    cen_ranges = _resolve_centromere_ranges(graph, eff_cfg, centromere_ranges)
    ref_anchor_map, frags_by_hap, node_occ_by_hap = _build_hap_index(
        graph, eff_cfg, eff_threads
    )

    cands = _discover_repeat_candidates(graph, frags_by_hap)
    cands.extend(
        _discover_deviation_and_unresolved_candidates(
            graph, frags_by_hap, eff_cfg, eff_max_bp, extra_intervals
        )
    )
    plans = _group_candidates_non_transitively(
        candidates=cands,
        graph=graph,
        ref_anchor_map=ref_anchor_map,
        frags_by_hap=frags_by_hap,
        node_occ_by_hap=node_occ_by_hap,
        cen_ranges=cen_ranges,
        max_interval_bp=eff_max_bp,
        core_anchor_min_frac=core_anchor_min_frac,
    )

    all_ivs: list[RepeatIntervalRecord] = []
    all_ucs: list[RepeatUnitCountRecord] = []
    all_regs: list[RepeatRegionSummary] = []
    for pl in plans:
        ivs, ucs, reg = _emit_region_records(pl, graph, ref_anchor_map)
        all_ivs.extend(ivs)
        all_ucs.extend(ucs)
        all_regs.append(reg)

    bp_index = _build_breakpoint_index(graph.ref_chrom, cands, all_regs)
    return RepeatIntervalAnalysisResult(
        chrom=graph.ref_chrom,
        intervals=tuple(all_ivs),
        unit_counts=tuple(all_ucs),
        regions=tuple(all_regs),
        breakpoint_index=bp_index,
        discovery_candidates=tuple(cands),
    )
