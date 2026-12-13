"""Phase 1 & Phase 2 shadow repeat-interval measurement & population aggregation (§3, §4, §5, §6)."""

from __future__ import annotations

import bisect
import collections
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
import math
from pathlib import Path
from typing import AbstractSet, Any, Literal, Mapping, Sequence

import numpy as np

from panflat.centromere import delimit_centromere_regions
from panflat.gfa_io import revcomp, spell_steps
from panflat.models import (
    BuildConfig,
    GFAGraph,
    LazyProjectedAnchorSequence,
    LazyStepTuple,
    PathFragment,
    ProjectedAnchor,
    Step,
)
from panflat.normalizer import (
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


@dataclass
class _HapFragmentInfo:
    raw_frag: PathFragment
    norm_frag: PathFragment
    oriented_prov: Any
    unnorm_branch_ranges: tuple[tuple[int, int], ...]
    inv_chains: tuple[Any, ...]
    proj_anchors: Sequence[ProjectedAnchor]
    main_chain: Sequence[ProjectedAnchor]
    main_rank_to_b: dict[int, int]
    all_proj_ranks: set[int]
    raw_node_occ: collections.Counter[str]
    min_proj_rank: int
    max_proj_rank: int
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


def _count_fragment_nodes(steps: Sequence[Step]) -> collections.Counter[str]:
    if isinstance(steps, LazyStepTuple) and len(steps) > 10_000:
        u_nids, cnts = np.unique(np.abs(steps._codes), return_counts=True)
        return collections.Counter(
            {str(int(n)): int(c) for n, c in zip(u_nids.tolist(), cnts.tolist())}
        )
    return collections.Counter(st.node_id for st in steps)


def _build_ref_fragment_info(
    graph: GFAGraph,
    ref_anchor_map: Mapping[str, tuple[int, str]],
) -> _HapFragmentInfo:
    ref_frag = graph.ref_fragment
    main_chain: list[ProjectedAnchor] = []
    main_rank_to_b: dict[int, int] = {}
    for rank_i, st in enumerate(ref_frag.steps):
        if _is_full_step(st) and st.node_id in ref_anchor_map:
            main_rank_to_b[rank_i] = rank_i
            main_chain.append(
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
    n_ref = len(ref_frag.steps)
    return _HapFragmentInfo(
        raw_frag=ref_frag,
        norm_frag=ref_frag,
        oriented_prov=ref_frag.provenance,
        unnorm_branch_ranges=(),
        inv_chains=(),
        proj_anchors=main_chain,
        main_chain=main_chain,
        main_rank_to_b=main_rank_to_b,
        all_proj_ranks=set(main_rank_to_b.keys()),
        raw_node_occ=_count_fragment_nodes(ref_frag.steps),
        min_proj_rank=0 if n_ref > 0 else 10**9,
        max_proj_rank=(n_ref - 1) if n_ref > 0 else -1,
        is_ref=True,
    )


def _analyze_single_fragment(
    frag: PathFragment,
    graph: GFAGraph,
    config: BuildConfig,
    precomputed_anchor_map: Mapping[str, tuple[int, str]],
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
        mc_r = main_chain.rank_in_b.tolist()
        mc_b = main_chain.branch_step_idx.tolist()
        main_rank_to_b = dict(zip(mc_r, mc_b))
    else:
        main_rank_to_b = {anc.rank_in_b: anc.branch_step_idx for anc in main_chain}
    if isinstance(proj, LazyProjectedAnchorSequence):
        all_proj = set(proj.rank_in_b.tolist())
    else:
        all_proj = {anc.rank_in_b for anc in proj}
    min_r = min(all_proj) if all_proj else 10**9
    max_r = max(all_proj) if all_proj else -1
    return _HapFragmentInfo(
        raw_frag=frag,
        norm_frag=norm_frag,
        oriented_prov=oriented.provenance,
        unnorm_branch_ranges=inv_res.unnormalized_branch_ranges,
        inv_chains=inv_res.chains,
        proj_anchors=proj,
        main_chain=main_chain,
        main_rank_to_b=main_rank_to_b,
        all_proj_ranks=all_proj,
        raw_node_occ=_count_fragment_nodes(frag.steps),
        min_proj_rank=min_r,
        max_proj_rank=max_r,
        is_ref=False,
    )


def _build_hap_index(
    graph: GFAGraph,
    config: BuildConfig,
    threads: int,
) -> tuple[
    dict[str, tuple[int, str]],
    dict[str, list[_HapFragmentInfo]],
    dict[str, collections.Counter[str]],
]:
    ref_anchor_map = build_backbone_anchor_map(graph.ref_fragment.steps)
    ref_info = _build_ref_fragment_info(graph, ref_anchor_map)
    alt_sorted = sorted(
        graph.alt_fragments,
        key=lambda f: (f.hap_id, f.src_path, f.base_offset),
    )
    if threads > 1 and len(alt_sorted) >= 2:
        with ThreadPoolExecutor(max_workers=min(threads, len(alt_sorted))) as pool:
            alt_infos = list(
                pool.map(
                    lambda f: _analyze_single_fragment(f, graph, config, ref_anchor_map),
                    alt_sorted,
                )
            )
    else:
        alt_infos = [
            _analyze_single_fragment(f, graph, config, ref_anchor_map)
            for f in alt_sorted
        ]
    frags_by_hap: dict[str, list[_HapFragmentInfo]] = collections.defaultdict(list)
    frags_by_hap[graph.ref_fragment.hap_id].append(ref_info)
    for info in alt_infos:
        frags_by_hap[info.raw_frag.hap_id].append(info)
    node_occ_by_hap: dict[str, collections.Counter[str]] = {}
    for hap_id in sorted(graph.all_haplotypes):
        total_cnt: collections.Counter[str] = collections.Counter()
        for info in frags_by_hap.get(hap_id, ()):
            total_cnt.update(info.raw_node_occ)
        node_occ_by_hap[hap_id] = total_cnt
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


def _anchor_conflicts_with_inversion(
    b_l: int,
    b_r: int,
    frag_info: _HapFragmentInfo,
) -> bool:
    for ch in frag_info.inv_chains:
        if (ch.branch_start_idx <= b_l <= ch.branch_end_idx) or (
            ch.branch_start_idx <= b_r <= ch.branch_end_idx
        ):
            return True
    for us, ue in frag_info.unnorm_branch_ranges:
        if (us <= b_l < ue) or (us <= b_r < ue):
            return True
    return False


def _has_internal_discontinuity(frag_info: _HapFragmentInfo, b_l: int, b_r: int) -> bool:
    prov = frag_info.oriented_prov
    for idx in range(b_l + 1, b_r + 1):
        if not _step_boundary_contiguous(prov, idx):
            return True
    return False


def _has_multi_fragment_conflict(
    frag_info: _HapFragmentInfo,
    hap_frags: Sequence[_HapFragmentInfo],
    r_l: int,
    r_r: int,
) -> bool:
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
        if _has_assembly_gap(ref_steps[r_l : r_r + 1], graph.nodes):
            return ("not_spanned", "not_spanned", None, None, None)
        return ("measurable", ".", ref_info, r_l, r_r)

    node_l = ref_steps[r_l].node_id
    node_r = ref_steps[r_r].node_id
    if hap_node_occ.get(node_l, 0) != 1 or hap_node_occ.get(node_r, 0) != 1:
        return ("anchor_missing", "anchor_missing", None, None, None)

    frag_l = next((fi for fi in hap_frags if fi.raw_node_occ.get(node_l, 0) > 0), None)
    frag_r = next((fi for fi in hap_frags if fi.raw_node_occ.get(node_r, 0) > 0), None)
    if frag_l is None or frag_r is None:
        return ("anchor_missing", "anchor_missing", None, None, None)
    if frag_l is not frag_r:
        return ("not_spanned", "not_spanned", None, None, None)

    fi = frag_l
    if _has_multi_fragment_conflict(fi, hap_frags, r_l, r_r):
        return ("structural_conflict", "structural_conflict", None, None, None)
    b_l = fi.main_rank_to_b.get(r_l)
    b_r = fi.main_rank_to_b.get(r_r)
    if b_l is None or b_r is None:
        return ("structural_conflict", "structural_conflict", None, None, None)
    if b_l >= b_r:
        return ("structural_conflict", "structural_conflict", None, None, None)
    if _anchor_conflicts_with_inversion(b_l, b_r, fi):
        return ("structural_conflict", "structural_conflict", None, None, None)
    if _has_internal_discontinuity(fi, b_l, b_r):
        return ("not_spanned", "not_spanned", None, None, None)
    if _has_assembly_gap(fi.norm_frag.steps[b_l : b_r + 1], graph.nodes):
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

    for r in range(r_lo - 1, -1, -1):
        st = ref_steps[r]
        if not _is_full_step(st) or st.node_id not in ref_anchor_map:
            continue
        if st.node_id in protected_nids:
            continue
        if _is_in_centromere(ranges[r][0], ranges[r][1], cen_ranges):
            continue
        if inner_end_bp - ranges[r][1] > max_interval_bp:
            has_wider = True
            break
        left_cands.append(r)
        if len(left_cands) >= 64:
            break

    for r in range(r_hi, n_ref):
        st = ref_steps[r]
        if not _is_full_step(st) or st.node_id not in ref_anchor_map:
            continue
        if st.node_id in protected_nids:
            continue
        if _is_in_centromere(ranges[r][0], ranges[r][1], cen_ranges):
            continue
        if ranges[r][0] - inner_start_bp > max_interval_bp:
            has_wider = True
            break
        right_cands.append(r)
        if len(right_cands) >= 64:
            break

    return left_cands, right_cands, has_wider


def _evaluate_pair_across_haps(
    r_l: int,
    r_r: int,
    all_haps: Sequence[str],
    frags_by_hap: Mapping[str, Sequence[_HapFragmentInfo]],
    node_occ_by_hap: Mapping[str, Mapping[str, int]],
    graph: GFAGraph,
) -> dict[str, tuple[str, str, _HapFragmentInfo | None, int | None, int | None]]:
    return {
        hap: _check_hap_anchor_pair(
            hap, r_l, r_r, frags_by_hap.get(hap, ()), node_occ_by_hap.get(hap, {}), graph
        )
        for hap in all_haps
    }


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


def _select_bounded_parent_pair(
    core_l: int,
    core_r: int,
    core_evals: Mapping[str, tuple[str, str, _HapFragmentInfo | None, int | None, int | None]],
    pair_evals: Sequence[tuple[int, int, int, int, dict[str, Any]]],
    has_wider: bool,
    graph: GFAGraph,
    cen_ranges: Sequence[tuple[int, int]],
    total_haps: int,
) -> tuple[_ResolvedLocusPlan | None, dict[str, Any], set[str]]:
    ranges = graph.ref_step_ranges
    broken_haps = {h for h, ev in core_evals.items() if ev[0] in ("anchor_missing", "structural_conflict")}
    if not broken_haps:
        return None, dict(core_evals), set()

    enclosing = [
        item
        for item in pair_evals
        if (-item[1]) <= core_l and item[2] >= core_r and ((-item[1]), item[2]) != (core_l, core_r)
    ]
    scored = [
        (
            sum(1 for h in broken_haps if item[4][h][0] == "measurable"),
            item[3],
            -item[0],
            -item[1],
            -item[2],
            item,
        )
        for item in enclosing
    ]
    best_p = max(scored, default=None, key=lambda x: (x[0], x[1], x[2], x[3], x[4]))
    updated_core = dict(core_evals)
    budget_haps: set[str] = set()
    parent_plan: _ResolvedLocusPlan | None = None

    if best_p is not None and best_p[0] > 0:
        _, p_neg_l, p_r, p_sup, p_evals = best_p[5]
        p_l = -p_neg_l
        p_s, p_e = ranges[p_l][1], ranges[p_r][0]
        p_diag = _make_anchor_diag(p_l, p_r, p_s, p_e, p_sup, total_haps, graph, cen_ranges)
        parent_plan = _ResolvedLocusPlan(
            role="parent",
            chrom=graph.ref_chrom,
            r_lo=p_l + 1,
            r_hi=p_r,
            anc_l=p_l,
            anc_r=p_r,
            ref_start=p_s,
            ref_end=p_e,
            anchor_diag=p_diag,
            hap_evals=p_evals,
            parent_key=None,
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
) -> tuple[_ResolvedLocusPlan, _ResolvedLocusPlan | None]:
    ranges = graph.ref_step_ranges
    n_ref = len(graph.ref_fragment.steps)
    all_haps = tuple(sorted(graph.all_haplotypes, key=lambda h: _hap_sort_key(h, graph.ref_fragment.hap_id)))
    raw_ref_s = ranges[r_lo][0] if r_lo < n_ref else len(graph.ref_seq)
    raw_ref_e = ranges[r_hi - 1][1] if (r_hi > r_lo and r_hi <= n_ref) else raw_ref_s

    left_cands, right_cands, has_wider = _find_anchor_candidates(
        r_lo, r_hi, graph, ref_anchor_map, protected_nids, cen_ranges, max_interval_bp
    )
    pair_evals: list[tuple[int, int, int, int, dict[str, Any]]] = []
    for r_l in left_cands:
        for r_r in right_cands:
            r_bp = ranges[r_r][0] - ranges[r_l][1]
            if r_bp > max_interval_bp:
                has_wider = True
                break
            evals = _evaluate_pair_across_haps(r_l, r_r, all_haps, frags_by_hap, node_occ_by_hap, graph)
            sup = sum(1 for st, *_ in evals.values() if st == "measurable")
            if sup > 0:
                pair_evals.append((r_bp, -r_l, r_r, sup, evals))

    if not pair_evals:
        reason = "budget_exhausted" if (has_wider or raw_ref_e - raw_ref_s > max_interval_bp) else "anchor_missing"
        unanch_evals = {h: ("anchor_missing", reason, None, None, None) for h in all_haps}
        diag = _make_anchor_diag(None, None, raw_ref_s, raw_ref_e, 0, len(all_haps), graph, cen_ranges)
        return (
            _ResolvedLocusPlan(
                role="unanchored",
                chrom=graph.ref_chrom,
                r_lo=r_lo,
                r_hi=r_hi,
                anc_l=None,
                anc_r=None,
                ref_start=raw_ref_s,
                ref_end=raw_ref_e,
                anchor_diag=diag,
                hap_evals=unanch_evals,
            ),
            None,
        )

    max_sup = max(item[3] for item in pair_evals)
    maj_target = int(math.floor(len(all_haps) * core_anchor_min_frac)) + 1
    core_min = min(max_sup, max(2 if max_sup >= 2 else 1, maj_target))
    core_cands = [item for item in pair_evals if item[3] >= core_min]
    _, neg_l, core_r, core_sup, core_evals = min(core_cands, key=lambda x: (x[0], x[1], x[2], -x[3]))
    core_l = -neg_l
    core_s, core_e = ranges[core_l][1], ranges[core_r][0]
    core_diag = _make_anchor_diag(core_l, core_r, core_s, core_e, core_sup, len(all_haps), graph, cen_ranges)

    parent_plan, updated_core, budget_haps = _select_bounded_parent_pair(
        core_l, core_r, core_evals, pair_evals, has_wider, graph, cen_ranges, len(all_haps)
    )
    pkey = (
        (parent_plan.anc_l, parent_plan.anc_r)
        if parent_plan and parent_plan.anc_l is not None and parent_plan.anc_r is not None
        else None
    )
    core_plan = _ResolvedLocusPlan(
        role="core",
        chrom=graph.ref_chrom,
        r_lo=core_l + 1,
        r_hi=core_r,
        anc_l=core_l,
        anc_r=core_r,
        ref_start=core_s,
        ref_end=core_e,
        anchor_diag=core_diag,
        hap_evals=updated_core,
        parent_key=pkey,
        budget_exhausted_haps=budget_haps,
    )
    return core_plan, parent_plan


def _step_tokens_for_runs(steps: Sequence[Step]) -> list[tuple[str, str] | None]:
    return [st.token if _is_full_step(st) else None for st in steps]


def _discover_repeat_candidates(
    graph: GFAGraph,
    frags_by_hap: Mapping[str, Sequence[_HapFragmentInfo]],
) -> list[DiscoveryCandidate]:
    candidates: list[DiscoveryCandidate] = []
    ref_steps = graph.ref_fragment.steps
    ranges = graph.ref_step_ranges
    n_ref = len(ref_steps)
    ref_hap = graph.ref_fragment.hap_id
    cnt = 0

    for rs, re_idx, period in primitive_runs(_step_tokens_for_runs(ref_steps)):
        if re_idx - rs < 2 * period:
            continue
        unit = canonical_rotation(tuple(st.token for st in ref_steps[rs : rs + period]))
        p_nids = frozenset(st.node_id for st in ref_steps[rs:re_idx])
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
            mc_b = [a.branch_step_idx for a in mc]
            mc_r = [a.rank_in_b for a in mc]
            for bs, be, period in primitive_runs(_step_tokens_for_runs(b_steps)):
                if be - bs < 2 * period:
                    continue
                li = bisect.bisect_left(mc_b, bs) - 1
                ri = bisect.bisect_right(mc_b, be - 1)
                if li < 0 or ri >= len(mc_b):
                    continue
                ra, rb = mc_r[li], mc_r[ri]
                if rb <= ra or ra < 0 or rb >= n_ref:
                    continue
                r_lo = ra + 1
                r_hi = rb
                ref_s = ranges[r_lo][0] if r_lo < r_hi else ranges[rb][0]
                ref_e = ranges[r_hi - 1][1] if r_lo < r_hi else ranges[rb][0]
                unit = canonical_rotation(tuple(st.token for st in b_steps[bs : bs + period]))
                p_nids = frozenset(st.node_id for st in b_steps[bs:be])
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
    core_by_key: dict[tuple[Any, ...], _ResolvedLocusPlan] = {}
    parent_by_key: dict[tuple[int, int], _ResolvedLocusPlan] = {}
    protected_by_span: dict[tuple[int, int], set[str]] = collections.defaultdict(set)
    for cand in candidates:
        protected_by_span[(cand.r_lo, cand.r_hi)].update(cand.protected_nids)

    for cand in candidates:
        p_nids = protected_by_span[(cand.r_lo, cand.r_hi)]
        core_plan, parent_plan = _select_two_tier_anchors(
            r_lo=cand.r_lo,
            r_hi=cand.r_hi,
            protected_nids=p_nids,
            graph=graph,
            ref_anchor_map=ref_anchor_map,
            frags_by_hap=frags_by_hap,
            node_occ_by_hap=node_occ_by_hap,
            cen_ranges=cen_ranges,
            max_interval_bp=max_interval_bp,
            core_anchor_min_frac=core_anchor_min_frac,
        )
        if core_plan.anc_l is not None and core_plan.anc_r is not None:
            gkey: tuple[Any, ...] = ("CORE", core_plan.anc_l, core_plan.anc_r)
        else:
            gkey = ("UNANCH", cand.r_lo, cand.r_hi)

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

        if parent_plan is not None and parent_plan.anc_l is not None and parent_plan.anc_r is not None:
            pkey = (parent_plan.anc_l, parent_plan.anc_r)
            if pkey not in parent_by_key:
                parent_by_key[pkey] = parent_plan
            parent_by_key[pkey].source_cands.append(cand)
            if cand.unit_tokens and cand.unit_tokens not in parent_by_key[pkey].units_seed:
                parent_by_key[pkey].units_seed.append(cand.unit_tokens)

    # Deduplicate parent intervals that coincide with an already-existing core locus
    merged_plans: dict[tuple[Any, ...], _ResolvedLocusPlan] = dict(core_by_key)
    for pkey, pplan in parent_by_key.items():
        ckey: tuple[Any, ...] = ("CORE", pkey[0], pkey[1])
        if ckey in merged_plans:
            existing = merged_plans[ckey]
            for c in pplan.source_cands:
                if c not in existing.source_cands:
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
    core_idx = 0
    parent_idx = 0
    for pl in all_plans:
        if pl.role == "parent" and pl.anc_l is not None and pl.anc_r is not None:
            parent_idx += 1
            pl.region_id = f"{graph.ref_chrom}_RPT_P{parent_idx}"
            parent_id_by_key[(pl.anc_l, pl.anc_r)] = pl.region_id
        else:
            core_idx += 1
            pl.region_id = f"{graph.ref_chrom}_RPT_{core_idx}"
            if pl.anc_l is not None and pl.anc_r is not None:
                parent_id_by_key.setdefault((pl.anc_l, pl.anc_r), pl.region_id)

    for pl in all_plans:
        if pl.parent_key is not None and pl.parent_key in parent_id_by_key:
            pid = parent_id_by_key[pl.parent_key]
            pl.parent_region_id = pid if pid != pl.region_id else "."
    return all_plans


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


def _are_equal_len_snp_variants(
    u_a: Sequence[tuple[str, str]],
    u_b: Sequence[tuple[str, str]],
    nodes: Mapping[str, str],
) -> bool:
    steps_a = [Step(nid, ori) for nid, ori in u_a]
    steps_b = [Step(nid, ori) for nid, ori in u_b]
    bp_a = _steps_bp(steps_a, nodes)
    if bp_a != _steps_bp(steps_b, nodes) or bp_a == 0:
        return False
    seq_a = spell_steps(steps_a, nodes).upper()
    max_d = 1 if bp_a < 20 else 2
    if len(u_a) == 1 and len(u_b) == 1:
        seq_b = spell_steps(steps_b, nodes).upper()
        hd = _hamming_within(seq_a, seq_b, max_d)
        return hd is not None and hd > 0
    if len(u_a) > 1 and len(u_a) == len(u_b):
        for sh in range(len(u_b)):
            rot_b = tuple(u_b[sh:]) + tuple(u_b[:sh])
            if not any(ta == tb for ta, tb in zip(u_a, rot_b)):
                continue
            seq_b = spell_steps([Step(nid, ori) for nid, ori in rot_b], nodes).upper()
            hd = _hamming_within(seq_a, seq_b, max_d)
            if hd is not None and hd > 0:
                return True
    return False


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

    all_paths: list[Sequence[Step]] = [ref_inner, *hap_inners]
    for path_steps in all_paths:
        runs = list(primitive_runs(_step_tokens_for_runs(path_steps)))
        for s_i, e_i, per in runs:
            _add_unit(tuple(st.token for st in path_steps[s_i : s_i + per]))

    # Prioritize reference-occurring units before alt-only units, and longer composite units
    ref_step_toks = tuple(st.token for st in ref_inner if _is_full_step(st))
    ref_set = set(ref_step_toks)
    raw_units.sort(
        key=lambda u: (
            0 if set(u).issubset(ref_set) else 1,
            -len(u),
            -_steps_bp([Step(nid, ori) for nid, ori in u], nodes),
            u,
        )
    )

    kept: list[tuple[tuple[str, str], ...]] = []
    for u in raw_units:
        if any(_are_equal_len_snp_variants(k, u, nodes) for k in kept):
            continue
        # Drop strict sub-unit if wholly subsumed by a longer kept composite unit on all paths
        if any(
            len(k) > len(u)
            and len(k) % len(u) != 0
            and set(u).issubset(set(k))
            and _unit_subsumed_by_composite(u, k, all_paths)
            for k in kept
        ):
            continue
        kept.append(u)
    return kept


def _unit_subsumed_by_composite(
    sub_u: tuple[tuple[str, str], ...],
    comp_u: tuple[tuple[str, str], ...],
    all_paths: Sequence[Sequence[Step]],
) -> bool:
    p_sub = len(sub_u)
    p_comp = len(comp_u)
    comp_rots = {canonical_rotation(comp_u)} | {
        tuple(comp_u[r:] + comp_u[:r]) for r in range(p_comp)
    }
    sub_rots = {tuple(sub_u[r:] + sub_u[:r]) for r in range(p_sub)}
    for path_steps in all_paths:
        toks = tuple(st.token for st in path_steps)
        n = len(toks)
        i = 0
        while i < n:
            if i + p_comp <= n and toks[i : i + p_comp] in comp_rots:
                i += p_comp
            elif i + p_sub <= n and toks[i : i + p_sub] in sub_rots:
                return False
            else:
                i += 1
    return True


def _match_mutated_unit_at(
    cand_slice: Sequence[Step],
    rot_specs: Sequence[tuple[tuple[tuple[str, str], ...], str]],
    p: int,
    max_hd: int,
    nodes: Mapping[str, str],
) -> bool:
    if not all(_is_full_step(st) for st in cand_slice):
        return False
    cand_seq = spell_steps(cand_slice, nodes).upper()
    for rot_u, rot_seq in rot_specs:
        hd = _hamming_within(cand_seq, rot_seq, max_hd)
        if hd is not None and hd > 0:
            if p == 1 or (
                len(cand_slice) == p
                and any(st.token == rot_u[idx] for idx, st in enumerate(cand_slice))
            ):
                return True
    return False


def _match_unit_on_steps(
    inner_steps: Sequence[Step],
    unit: tuple[tuple[str, str], ...],
    nodes: Mapping[str, str],
    occupied: list[bool],
) -> tuple[int, int, int, int]:
    """Match exact & equal-bp SNP-mutated occurrences of `unit` on `inner_steps` without overlap."""
    n = len(inner_steps)
    p = len(unit)
    unit_steps = tuple(Step(nid, ori) for nid, ori in unit)
    unit_bp = _steps_bp(unit_steps, nodes)
    rot_specs: list[tuple[tuple[tuple[str, str], ...], str]] = []
    rots: set[tuple[tuple[str, str], ...]] = set()
    for r in range(p):
        ru = tuple(unit[r:] + unit[:r])
        if ru not in rots:
            rots.add(ru)
            rot_specs.append((ru, spell_steps([Step(nid, ori) for nid, ori in ru], nodes).upper()))
    max_hd = 1 if unit_bp < 20 else 2

    cum_bp = [0] * (n + 1)
    for idx_s, st in enumerate(inner_steps):
        cum_bp[idx_s + 1] = cum_bp[idx_s] + _step_bp(st, nodes)

    exact_cnt = 0
    mut_cnt = 0
    assigned_bp = 0
    runs_count = 0
    in_run = False
    i = 0

    while i < n:
        if occupied[i] or not _is_full_step(inner_steps[i]):
            in_run = False
            i += 1
            continue
        if (
            i + p <= n
            and not any(occupied[i : i + p])
            and all(_is_full_step(st) for st in inner_steps[i : i + p])
            and tuple(st.token for st in inner_steps[i : i + p]) in rots
        ):
            for k in range(i, i + p):
                occupied[k] = True
            exact_cnt += 1
            assigned_bp += unit_bp
            if not in_run:
                runs_count += 1
                in_run = True
            i += p
            continue

        target_bp = cum_bp[i] + unit_bp
        j = bisect.bisect_left(cum_bp, target_bp, lo=i + 1)
        if (
            j <= n
            and cum_bp[j] == target_bp
            and not any(occupied[i:j])
            and _match_mutated_unit_at(inner_steps[i:j], rot_specs, p, max_hd, nodes)
        ):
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


def _count_units_on_hap(
    hap_inner: Sequence[Step],
    units: Sequence[tuple[tuple[str, str], ...]],
    nodes: Mapping[str, str],
) -> tuple[list[_UnitCountResult], int, bool]:
    n = len(hap_inner)
    occupied = [False] * n
    results: list[_UnitCountResult] = []
    total_assigned_bp = 0
    any_interrupted = False

    for unit in units:
        canon_u, base_ori = _canonicalize_unit(unit)
        uid = _format_unit_tokens(canon_u)
        rc_u = _rc_tokens(unit)
        ex_f, mut_f, bp_f, runs_f = _match_unit_on_steps(hap_inner, unit, nodes, occupied)
        ex_r, mut_r, bp_r, runs_r = (
            _match_unit_on_steps(hap_inner, rc_u, nodes, occupied)
            if rc_u != unit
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

    total_bp = _steps_bp(hap_inner, nodes)
    unassigned_bp = max(0, total_bp - total_assigned_bp)
    if unassigned_bp > 0 and any(r.exact_copies + r.mutated_copies > 0 for r in results):
        any_interrupted = True
    return results, unassigned_bp, any_interrupted


def _detect_order_crossing_or_rearrangement(
    ref_inner: Sequence[Step],
    hap_inner: Sequence[Step],
    fi: _HapFragmentInfo | None,
    b_l: int,
    b_r: int,
    anc_l: int,
    anc_r: int,
    ref_anchor_map: Mapping[str, tuple[int, str]],
) -> bool:
    for st in hap_inner:
        if _is_full_step(st) and st.node_id in ref_anchor_map:
            r_pos, _ = ref_anchor_map[st.node_id]
            if r_pos <= anc_l or r_pos >= anc_r:
                return True
    if fi is not None:
        for ch in fi.inv_chains:
            if max(anc_l + 1, ch.rmin) <= min(anc_r - 1, ch.rmax):
                return True
            if b_l < ch.branch_start_idx and ch.branch_end_idx < b_r:
                return True
        for us, ue in fi.unnorm_branch_ranges:
            if b_l < us and ue <= b_r:
                return True

    def _node_spans(steps: Sequence[Step]) -> dict[str, tuple[int, int]]:
        spans: dict[str, tuple[int, int]] = {}
        for idx, st in enumerate(steps):
            if _is_full_step(st):
                if st.node_id in spans:
                    lo, _ = spans[st.node_id]
                    spans[st.node_id] = (lo, idx)
                else:
                    spans[st.node_id] = (idx, idx)
        return spans

    r_sp = _node_spans(ref_inner)
    h_sp = _node_spans(hap_inner)
    shared = sorted(r_sp.keys() & h_sp.keys())
    for i in range(len(shared)):
        a = shared[i]
        ra_lo, ra_hi = r_sp[a]
        ha_lo, ha_hi = h_sp[a]
        for j in range(i + 1, len(shared)):
            b = shared[j]
            rb_lo, rb_hi = r_sp[b]
            hb_lo, hb_hi = h_sp[b]
            if (ra_hi < rb_lo and hb_hi < ha_lo) or (rb_hi < ra_lo and ha_hi < hb_lo):
                return True
    return False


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
            # Pure ref array broken into >=2 separated runs with fewer copies on alt (A^68 -> A^30 X A^30)
            if (
                not ref_interrupted
                and ref_unassigned == 0
                and hap_interrupted
                and hap_unassigned > 0
                and hc.exact_copies < rc.exact_copies
            ):
                return True
            # Ref has >=2 separated arrays of same unit while alt changes total copies (e.g. U A U -> U U U or (AB)^5 D (AB)^46 -> (AB)^52)
            if ref_interrupted and ref_unassigned > 0 and hc.exact_copies != rc.exact_copies:
                return True
    if tuple(ref_inner) != tuple(hap_inner) and len(ref_counts) > 1:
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
    is_exact_ref = tuple(hap_inner) == tuple(ref_inner)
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
) -> tuple[RepeatIntervalRecord, list[RepeatUnitCountRecord], bool]:
    assert plan.anc_l is not None and plan.anc_r is not None
    diag = plan.anchor_diag
    p_bp = _steps_bp(h_inner, graph.nodes)
    d_bp = p_bp - diag.ref_bp
    if hap == graph.ref_fragment.hap_id:
        h_u_res, h_unass, h_intr = list(ref_u_res), ref_unass, ref_intr
    elif units:
        h_u_res, h_unass, h_intr = _count_units_on_hap(h_inner, units, graph.nodes)
    else:
        h_u_res, h_unass, h_intr = ([], p_bp, False)

    rearranged = _detect_order_crossing_or_rearrangement(
        ref_inner, h_inner, fi, b_l, b_r, plan.anc_l, plan.anc_r, ref_anchor_map
    )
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
        ref_inner = tuple(ref_steps[plan.anc_l + 1 : plan.anc_r])
        hap_inners: dict[str, tuple[tuple[Step, ...], _HapFragmentInfo | None, int, int]] = {}
        for hap in all_haps:
            st, _, fi, bl, br = plan.hap_evals[hap]
            if st == "measurable" and fi is not None and bl is not None and br is not None:
                hap_inners[hap] = (tuple(fi.norm_frag.steps[bl + 1 : br]), fi, bl, br)

        units = _collect_locus_units(
            ref_inner, [hi for hi, *_ in hap_inners.values()], plan.units_seed, graph.nodes
        )
        ref_u_res, ref_unass, ref_intr = (
            _count_units_on_hap(ref_inner, units, graph.nodes)
            if units
            else ([], _steps_bp(ref_inner, graph.nodes), False)
        )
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
                plan, hap, h_inner, ref_inner, fi, bl, br, units, ref_u_res, ref_unass, ref_intr, graph, ref_anchor_map, src_str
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
    for idx_p, pt in enumerate(sorted_pts):
        if pt in point_coords:
            raw_segs.append((pt, pt, True))
        if idx_p + 1 < len(sorted_pts):
            nxt = sorted_pts[idx_p + 1]
            if pt < nxt:
                raw_segs.append((pt, nxt, False))

    cand_to_segs: dict[str, list[int]] = collections.defaultdict(list)
    reg_to_segs: dict[str, list[int]] = collections.defaultdict(list)
    segments: list[BreakpointSegment] = []

    for seg_i, (ss, se, is_pt) in enumerate(raw_segs):
        c_ids: list[str] = []
        r_ids: list[str] = []
        for c in candidates:
            hit = (c.ref_start == c.ref_end == ss) if is_pt else (c.ref_start <= ss and se <= c.ref_end and c.ref_start < c.ref_end)
            if hit:
                c_ids.append(c.cand_id)
                cand_to_segs[c.cand_id].append(seg_i)
        for r in regions:
            hit = (r.ref_start == r.ref_end == ss) if is_pt else (r.ref_start <= ss and se <= r.ref_end and r.ref_start < r.ref_end)
            if hit:
                r_ids.append(r.region_id)
                reg_to_segs[r.region_id].append(seg_i)
        segments.append(
            BreakpointSegment(
                chrom=chrom,
                seg_idx=seg_i,
                start=ss,
                end=se,
                is_point=is_pt,
                candidate_ids=tuple(sorted(c_ids)),
                region_ids=tuple(sorted(r_ids)),
            )
        )

    return PopulationBreakpointIndex(
        chrom=chrom,
        breakpoints=sorted_pts,
        segments=tuple(segments),
        candidate_to_segments={k: tuple(v) for k, v in cand_to_segs.items()},
        region_to_segments={k: tuple(v) for k, v in reg_to_segs.items()},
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
