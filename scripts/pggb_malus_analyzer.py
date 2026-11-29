#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PGGB Pan-genome Graph Analyzer (Malus / Pyrus Paper Style, Production-Hardened)

只需输入预处理后的 GFA v1 文件 (-g *.clean.gfa，支持单染色体或多染色体批量流式输入) 与参考路径名/前缀 (-r)，一键输出：
  1. {out}.graph_summary.tsv       -> 环节1: 全图节点/总长、原始非参考占比 + >=50bp 结构级非参考序列统计
  2. {out}.sv_catalog.tsv          -> 环节2: 全图 >=50bp SV 四分类总表 (Insertion, Deletion, Divergent, Multi-allelic) 及携带者与基因注释
  3. {out}.hap_specific_sv.tsv     -> 环节3a: 每个单倍型(或种质)特有 SV 的参考坐标 + 品种自身坐标 + 双维度基因注释表
  4. {out}.hap_specific_sv.fa      -> 环节3b: 每个单倍型(或种质)特有 SV 完整真实碱基序列 (支持上下游侧翼导出，直接用于引物设计)
  5. {out}.hap_private_segments.fa -> 环节3c: 图节点级纯私有连续片段 (附带品种自身坐标与内部私有新基因注释，复刻 s2410094 / SCAB-R)

双维度基因注释 (--gene-bed 传入全单倍型合并 PanSN BED 文件):
  - Ref_Overlap_Genes   : 变异在参考基因组断点处命中或邻近 (±2kb) 的参考基因；
  - Hap_Intrinsic_Genes : 变异在该品种单倍型自身序列内部直接编码/携带的品种私有基因及覆盖度百分比 (如 ParXLYc01AG01830.1(100%))。
"""

from __future__ import annotations

import argparse
import bisect
import gc
import gzip
import sys
from array import array
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

TRANS = str.maketrans(
    "ACGTNacgtnRYSWKMBDHVryswkmbdhv",
    "TGCANtgcanYRSWMKVHDByrswmkvhdb",
)


def rev_comp(seq: str) -> str:
    return seq.translate(TRANS)[::-1]


def open_maybe_gz(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def parse_pansn(path_name: str) -> Tuple[str, str]:
    """
    从 PanSN 路径名提取 (sample_id, hap_id):
      - 'Pyrar_xinyeli#1#Chr01A' -> ('Pyrar_xinyeli', 'Pyrar_xinyeli#1')
      - 'Fuji#Chr01'             -> ('Fuji', 'Fuji')
      - 'CultivarA'              -> ('CultivarA', 'CultivarA')
    """
    parts = path_name.split("#")
    if len(parts) >= 3:
        return parts[0], f"{parts[0]}#{parts[1]}"
    return parts[0], path_name


def parse_gfa(gfa_file: str):
    """流式解析 GFA v1 的 S 行与 P/W 行，使用 array('i') 紧凑编码有向步长 (+nid_idx / -nid_idx)。"""
    nid_to_idx: Dict[str, int] = {}
    idx_to_nid: List[str] = [""]
    node_seqs: List[str] = [""]
    node_lens: List[int] = [0]

    p_lines: List[Tuple[str, List[Tuple[str, str]]]] = []
    w_lines: List[Tuple[str, int, List[Tuple[str, str]]]] = []

    with open_maybe_gz(gfa_file) as f:
        for line_no, line in enumerate(f, 1):
            if not line:
                continue
            t = line[0]
            if t == "S":
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) < 3:
                    continue
                nid, seq = parts[1], parts[2]
                if seq == "*":
                    sys.exit(f"[错误] {gfa_file}:{line_no} 节点 '{nid}' 序列为 '*'，请提供含显式碱基序列的 GFA v1 文件。")
                idx = nid_to_idx.get(nid)
                if idx is None:
                    idx = len(node_seqs)
                    nid_to_idx[nid] = idx
                    idx_to_nid.append(nid)
                    node_seqs.append(seq)
                    node_lens.append(len(seq))
                else:
                    node_seqs[idx] = seq
                    node_lens[idx] = len(seq)
            elif t == "P":
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) < 3:
                    continue
                pname = parts[1]
                raw_steps = [(s[:-1], s[-1]) for s in parts[2].split(",") if s]
                p_lines.append((pname, raw_steps))
            elif t == "W":
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) < 7:
                    continue
                pname = f"{parts[1]}#{parts[2]}#{parts[3]}"
                w_start = int(parts[4]) if parts[4].isdigit() else 0
                walk_str = parts[6]
                raw_steps = []
                i, n = 0, len(walk_str)
                while i < n:
                    c = walk_str[i]
                    if c == ">" or c == "<":
                        orient = "+" if c == ">" else "-"
                        i += 1
                        j = i
                        while j < n and walk_str[j] not in "><":
                            j += 1
                        raw_steps.append((walk_str[i:j], orient))
                        i = j
                    else:
                        i += 1
                w_lines.append((pname, w_start, raw_steps))

    def encode_steps(pname: str, raw_steps: List[Tuple[str, str]]) -> array:
        arr = array("i")
        for nid, orient in raw_steps:
            idx = nid_to_idx.get(nid)
            if idx is None:
                sys.exit(f"[错误] {gfa_file} 中路径 '{pname}' 引用了未定义的 S 节点 '{nid}'。")
            arr.append(idx if orient == "+" else -idx)
        return arr

    tracks: List[Dict] = []
    for pname, raw_steps in p_lines:
        sample_id, hap_id = parse_pansn(pname)
        tracks.append({
            "pname": pname,
            "hap_id": hap_id,
            "sample_id": sample_id,
            "w_start": 0,
            "steps": encode_steps(pname, raw_steps),
        })

    w_lines.sort(key=lambda x: (x[0], x[1]))
    for pname, w_start, raw_steps in w_lines:
        sample_id, hap_id = parse_pansn(pname)
        tracks.append({
            "pname": pname,
            "hap_id": hap_id,
            "sample_id": sample_id,
            "w_start": w_start,
            "steps": encode_steps(pname, raw_steps),
        })

    return idx_to_nid, node_seqs, node_lens, tracks


def decode_steps_seq(steps: Sequence[int], node_seqs: List[str]) -> str:
    return "".join(node_seqs[s] if s > 0 else rev_comp(node_seqs[-s]) for s in steps)


def format_steps_str(steps: Sequence[int], idx_to_nid: List[str], max_nodes: int = 50) -> str:
    if not steps:
        return "DEL_EMPTY"
    if len(steps) <= max_nodes:
        return ",".join(f"{idx_to_nid[s]}+" if s > 0 else f"{idx_to_nid[-s]}-" for s in steps)
    head = ",".join(f"{idx_to_nid[s]}+" if s > 0 else f"{idx_to_nid[-s]}-" for s in steps[:25])
    tail = ",".join(f"{idx_to_nid[s]}+" if s > 0 else f"{idx_to_nid[-s]}-" for s in steps[-25:])
    return f"{head},...,{tail}(total={len(steps)}_steps)"


def weighted_lis_anchors(
    steps: array,
    ref_anchor_pos: Dict[int, int],
    node_lens: List[int],
) -> Tuple[int, List[Tuple[int, int]]]:
    """O(M log M) 树状数组求解按节点碱基长度加权的最长严格递增参考锚点链 (Weighted LIS)。"""
    hits: List[Tuple[int, int, int]] = []
    for p_idx, s in enumerate(steps):
        r_idx = ref_anchor_pos.get(s)
        if r_idx is not None:
            hits.append((p_idx, r_idx, node_lens[s if s > 0 else -s]))
    if not hits:
        return 0, []

    uniq_r = sorted({h[1] for h in hits})
    r_to_rank = {r: i + 1 for i, r in enumerate(uniq_r)}
    rank_freq = Counter(r_to_rank[h[1]] for h in hits)

    blocks: List[Tuple[int, int, int, int, int]] = []
    b_start = 0
    r_first = r_to_rank[hits[0][1]]
    r_prev = r_first
    w_sum = hits[0][2]
    for i in range(1, len(hits)):
        rk = r_to_rank[hits[i][1]]
        if rk == r_prev + 1 and rank_freq[r_prev] == 1 and rank_freq[rk] == 1:
            r_prev = rk
            w_sum += hits[i][2]
        else:
            blocks.append((r_first, r_prev, w_sum, b_start, i))
            b_start, r_first, r_prev, w_sum = i, rk, rk, hits[i][2]
    blocks.append((r_first, r_prev, w_sum, b_start, len(hits)))

    k_max = len(uniq_r)
    bit_w = [0] * (k_max + 1)
    bit_idx = [-1] * (k_max + 1)
    prev_blk = [-1] * len(blocks)
    best_total_w, best_last_blk = 0, -1

    for b_idx, (rf, rl, bw, _, _) in enumerate(blocks):
        q, best_w, best_p = rf - 1, 0, -1
        while q > 0:
            if bit_w[q] > best_w:
                best_w, best_p = bit_w[q], bit_idx[q]
            q -= q & -q
        cur_w = best_w + bw
        prev_blk[b_idx] = best_p
        if cur_w > best_total_w:
            best_total_w, best_last_blk = cur_w, b_idx
        u = rl
        while u <= k_max:
            if cur_w > bit_w[u]:
                bit_w[u], bit_idx[u] = cur_w, b_idx
            u += u & -u

    chosen_blocks: List[int] = []
    curr = best_last_blk
    while curr != -1:
        chosen_blocks.append(curr)
        curr = prev_blk[curr]
    chosen_blocks.reverse()

    chain: List[Tuple[int, int]] = []
    for b_idx in chosen_blocks:
        _, _, _, hs, he = blocks[b_idx]
        for i in range(hs, he):
            chain.append((hits[i][0], hits[i][1]))
    return best_total_w, chain


def classify_biallelic_sv(ref_unshared_bp: int, alt_unshared_bp: int, min_sv: int) -> str:
    """基于扣除共线共享节点后的净非共享长度判定双等位 SV 类型 (Insertion / Deletion / Divergent)。"""
    if ref_unshared_bp < min_sv and alt_unshared_bp >= min_sv:
        return "Insertion"
    if alt_unshared_bp < min_sv and ref_unshared_bp >= min_sv:
        return "Deletion"
    if ref_unshared_bp >= min_sv and alt_unshared_bp >= min_sv:
        return "Divergent"
    return "Small_Variant"


# 基因索引统一结构: seqid -> (sorted_genes, gene_starts)
# 每个 gene 条目为: (start0, end0, gene_label, sub_intervals, total_feature_bp)
GeneEntry = Tuple[int, int, str, List[Tuple[int, int]], int]
GeneIndex = Dict[str, Tuple[List[GeneEntry], List[int]]]


def _merge_intervals(ivs: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    if len(ivs) <= 1:
        return ivs
    ivs.sort()
    merged = [ivs[0]]
    for s, e in ivs[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            if e > pe:
                merged[-1] = (ps, e)
        else:
            merged.append((s, e))
    return merged


def parse_gene_bed(bed_file: str) -> GeneIndex:
    """
    解析合并的全单倍型 PanSN BED 文件 (兼容 Tab 或空格分隔，兼容 BED4/BED6+，兼容单行 gene/mRNA 或多行 exon/CDS)。
    示例格式:
      Pyrar_xinyeli#1#Chr01A  8679305  8679587  ParXLYc01AG01830.1  0  +
    """
    raw_by_chr: Dict[str, Dict[str, List[Tuple[int, int]]]] = defaultdict(lambda: defaultdict(list))
    n_records = 0

    with open_maybe_gz(bed_file) as f:
        for line_no, line in enumerate(f, 1):
            s_line = line.strip()
            if not s_line or s_line[0] == "#" or s_line.startswith(("track ", "browser ")):
                continue
            parts = s_line.split()
            if len(parts) < 4:
                continue
            seqid = parts[0]
            try:
                s0 = max(0, int(parts[1]))
                e0 = int(parts[2])
            except ValueError:
                sys.exit(f"[错误] BED 文件 {bed_file}:{line_no} 坐标非整数: '{s_line}'")
            if e0 <= s0:
                continue
            gid = parts[3]
            raw_by_chr[seqid][gid].append((s0, e0))
            n_records += 1

    index: GeneIndex = {}
    total_genes = 0
    for seqid, gmap in raw_by_chr.items():
        entries: List[GeneEntry] = []
        for gid, ivs in gmap.items():
            m_ivs = _merge_intervals(ivs)
            gs, ge = m_ivs[0][0], m_ivs[-1][1]
            tot_bp = sum(e - s for s, e in m_ivs)
            entries.append((gs, ge, gid, m_ivs, tot_bp))
        entries.sort(key=lambda x: (x[0], x[1], x[2]))
        index[seqid] = (entries, [x[0] for x in entries])
        total_genes += len(entries)

    print(f"      已加载 BED 基因索引: 共 {len(index):,} 条染色体/路径, {total_genes:,} 个唯一基因 ({n_records:,} 行)")
    return index


def parse_gff3_all(gff_file: str) -> GeneIndex:
    """解析参考 GFF3 注释，转为统一 GeneIndex 结构。"""
    genes_by_chr: Dict[str, Dict[str, List]] = defaultdict(dict)
    mrna_to_gene: Dict[str, Tuple[str, str]] = {}

    def get_attr(attr_str: str, key: str) -> Optional[str]:
        for item in attr_str.split(";"):
            if "=" in item:
                k, v = item.split("=", 1)
                if k.strip() == key:
                    return v.strip()
        return None

    with open_maybe_gz(gff_file) as f:
        for line in f:
            if not line or line[0] == "#":
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 9:
                continue
            seqid, ftype = parts[0], parts[2]
            s0, e0 = max(0, int(parts[3]) - 1), int(parts[4])
            if e0 <= s0:
                continue
            attrs = parts[8]
            if ftype in ("gene", "pseudogene"):
                gid = get_attr(attrs, "ID") or f"gene_{seqid}_{s0}_{e0}"
                gname = get_attr(attrs, "Name") or get_attr(attrs, "gene_name") or gid
                label = gname if gname == gid else f"{gid}({gname})"
                genes_by_chr[seqid][gid] = [s0, e0, label, []]
            elif ftype in ("mRNA", "transcript"):
                mid, pid = get_attr(attrs, "ID"), get_attr(attrs, "Parent")
                if mid and pid:
                    mrna_to_gene[mid] = (seqid, pid.split(",")[0])
            elif ftype == "CDS":
                pid = get_attr(attrs, "Parent")
                if pid:
                    p0 = pid.split(",")[0]
                    c_seqid, gid = mrna_to_gene.get(p0, (seqid, p0))
                    if gid in genes_by_chr[c_seqid]:
                        genes_by_chr[c_seqid][gid][3].append((s0, e0))

    index: GeneIndex = {}
    for seqid, gdict in genes_by_chr.items():
        entries: List[GeneEntry] = []
        for gs, ge, label, cds_ivs in gdict.values():
            m_cds = _merge_intervals(cds_ivs) if cds_ivs else []
            entries.append((gs, ge, label, m_cds, ge - gs))
        entries.sort(key=lambda x: (x[0], x[1], x[2]))
        index[seqid] = (entries, [x[0] for x in entries])
    return index


def lookup_seqid_genes(gene_db: GeneIndex, path_name: str) -> Tuple[List[GeneEntry], List[int]]:
    if not gene_db:
        return [], []
    if path_name in gene_db:
        return gene_db[path_name]
    short_chr = path_name.split("#")[-1]
    if short_chr in gene_db:
        return gene_db[short_chr]
    return [], []


def annotate_ref_genes(
    ref_start: int,
    ref_end: int,
    gene_list: List[GeneEntry],
    gene_starts: List[int],
    is_gff_cds_mode: bool = False,
    flank_bp: int = 2000,
) -> str:
    """注释变异在参考基因组断点处命中或上下游邻近 (±2kb) 的参考基因。"""
    if not gene_list:
        return "."
    hits = []
    idx = bisect.bisect_right(gene_starts, ref_end + flank_bp)
    for i in range(idx):
        gs, ge, glabel, sub_ivs, _ = gene_list[i]
        if ge + flank_bp < ref_start:
            continue
        if max(gs, ref_start) <= min(ge, ref_end) and (ge > ref_start or gs == ref_start):
            if is_gff_cds_mode and sub_ivs:
                in_cds = any(
                    max(cs, ref_start) < min(ce, ref_end) or (ref_start == ref_end and cs <= ref_start <= ce)
                    for cs, ce in sub_ivs
                )
                hits.append(f"{glabel}:{'CDS' if in_cds else 'GeneBody'}")
            else:
                if ref_end > ref_start and gs >= ref_start and ge <= ref_end:
                    hits.append(f"{glabel}:GeneDeleted100%")
                else:
                    hits.append(f"{glabel}:GeneOverlap")
        elif gs - flank_bp <= ref_end and ge + flank_bp >= ref_start:
            hits.append(f"{glabel}:Flank2kb")
    return ";".join(hits) if hits else "."


def annotate_hap_intrinsic_genes(
    hap_start: int,
    hap_end: int,
    gene_list: List[GeneEntry],
    gene_starts: List[int],
) -> str:
    """
    注释品种单倍型自身 SV 区间 [hap_start, hap_end) 内部直接携带/编码的品种自身基因：
      - 若 hap_end > hap_start (Insertion / Divergent)：计算基因落在 SV 序列内的精确碱基覆盖率，如 ParXLYc01AG01830.1(100%)
      - 若 hap_end == hap_start (纯 Deletion 断点)：若断点恰好切在某基因内部则标为 GeneID(DelBreakpoint)，否则为 '.'
    """
    if not gene_list:
        return "."
    hits = []
    idx = bisect.bisect_right(gene_starts, hap_end)
    if hap_end > hap_start:
        for i in range(idx):
            gs, ge, glabel, sub_ivs, tot_bp = gene_list[i]
            if ge <= hap_start:
                continue
            ovl_bp = sum(max(0, min(ce, hap_end) - max(cs, hap_start)) for cs, ce in sub_ivs) if sub_ivs else max(0, min(ge, hap_end) - max(gs, hap_start))
            if ovl_bp > 0 and tot_bp > 0:
                pct = min(100, max(1, int(round(ovl_bp * 100.0 / tot_bp))))
                hits.append(f"{glabel}({pct}%)")
    else:
        for i in range(idx):
            gs, ge, glabel, _, _ = gene_list[i]
            if gs < hap_start < ge:
                hits.append(f"{glabel}(DelBreakpoint)")
    return ";".join(hits) if hits else "."


def to_orig_hap_coords(tr: Dict, p_start: int, p_end: int) -> Tuple[int, int]:
    """将轨迹步长切片 [p_start, p_end) 换算回该单倍型原始 FASTA/BED 上的精确 0-based 半开物理坐标。"""
    cum_bp = tr["cum_bp"]
    s_bp = cum_bp[p_start]
    e_bp = cum_bp[p_end]
    w_start = tr["w_start"]
    if tr["is_rc"]:
        tot = tr["total_bp"]
        return w_start + (tot - e_bp), w_start + (tot - s_bp)
    return w_start + s_bp, w_start + e_bp


def cluster_locus_alleles(candidates: List[Dict], node_lens: List[int], cluster_id: float) -> List[Dict]:
    """将同一位点内的同源 SV 等位分支聚类为生物学等位基因簇，消除 SNP / 微小断点抖动导致的碎片化。"""
    candidates.sort(
        key=lambda c: (
            -len(c["hap_carriers"]),
            -(c["novel_alt_bp"] + c["deleted_ref_bp"]),
            -len(c["alt_steps"]),
            c["sv_ref_start"],
        )
    )
    clusters: List[Dict] = []

    for cand in candidates:
        placed = False
        for cl in clusters:
            if cl["btype"] != cand["btype"]:
                continue
            btype = cl["btype"]
            if btype == "Deletion":
                len_a = cl["sv_ref_end"] - cl["sv_ref_start"]
                len_b = cand["sv_ref_end"] - cand["sv_ref_start"]
                if len_a <= 0 or len_b <= 0:
                    continue
                ovl = max(0, min(cl["sv_ref_end"], cand["sv_ref_end"]) - max(cl["sv_ref_start"], cand["sv_ref_start"]))
                if (2.0 * ovl) / (len_a + len_b) >= cluster_id:
                    cl["hap_carriers"].update(cand["hap_carriers"])
                    cl["sample_carriers"].update(cand["sample_carriers"])
                    cl["path_carriers"].update(cand["path_carriers"])
                    cl["carrier_coords"].update(cand["carrier_coords"])
                    placed = True
                    break
            elif btype == "Insertion":
                la, lb = cl["novel_alt_bp"], cand["novel_alt_bp"]
                if la <= 0 or lb <= 0 or min(la, lb) / max(la, lb) < cluster_id:
                    continue
                dist = max(0, max(cl["sv_ref_start"], cand["sv_ref_start"]) - min(cl["sv_ref_end"], cand["sv_ref_end"]))
                if dist > max(50, int(0.1 * max(la, lb))):
                    continue
                ca, cb = cl["novel_alt_counter"], cand["novel_alt_counter"]
                shared_bp = sum(min(cnt_a, cb[s]) * node_lens[s if s > 0 else -s] for s, cnt_a in ca.items() if s in cb)
                if (2.0 * shared_bp) / (la + lb) >= cluster_id:
                    cl["hap_carriers"].update(cand["hap_carriers"])
                    cl["sample_carriers"].update(cand["sample_carriers"])
                    cl["path_carriers"].update(cand["path_carriers"])
                    cl["carrier_coords"].update(cand["carrier_coords"])
                    placed = True
                    break
            else:  # Divergent
                la, lb = cl["novel_alt_bp"], cand["novel_alt_bp"]
                da, db = cl["deleted_ref_bp"], cand["deleted_ref_bp"]
                if la <= 0 or lb <= 0 or da <= 0 or db <= 0:
                    continue
                if min(la, lb) / max(la, lb) < cluster_id or min(da, db) / max(da, db) < cluster_id:
                    continue
                ovl = max(0, min(cl["sv_ref_end"], cand["sv_ref_end"]) - max(cl["sv_ref_start"], cand["sv_ref_start"]))
                span_sum = (cl["sv_ref_end"] - cl["sv_ref_start"]) + (cand["sv_ref_end"] - cand["sv_ref_start"])
                if span_sum > 0 and (2.0 * ovl) / span_sum < cluster_id:
                    continue
                ca, cb = cl["novel_alt_counter"], cand["novel_alt_counter"]
                shared_bp = sum(min(cnt_a, cb[s]) * node_lens[s if s > 0 else -s] for s, cnt_a in ca.items() if s in cb)
                if (2.0 * shared_bp) / (la + lb) >= cluster_id:
                    cl["hap_carriers"].update(cand["hap_carriers"])
                    cl["sample_carriers"].update(cand["sample_carriers"])
                    cl["path_carriers"].update(cand["path_carriers"])
                    cl["carrier_coords"].update(cand["carrier_coords"])
                    placed = True
                    break

        if not placed:
            clusters.append({
                **cand,
                "hap_carriers": set(cand["hap_carriers"]),
                "sample_carriers": set(cand["sample_carriers"]),
                "path_carriers": set(cand["path_carriers"]),
                "carrier_coords": dict(cand["carrier_coords"]),
            })
    return clusters


def process_single_gfa(
    gfa_path: str,
    args,
    gene_bed_db: GeneIndex,
    ref_gff_db: GeneIndex,
    reg_start: Optional[int],
    reg_end: Optional[int],
    sv_idx_offset: int,
    priv_idx_offset: int,
    out_cat,
    out_pfa,
    out_co,
) -> Dict:
    """流式处理单个染色体的 GFA 文件，返回统计量与单倍型特异 SV 记录列表。"""
    idx_to_nid, node_seqs, node_lens, tracks = parse_gfa(gfa_path)
    total_nodes = len(node_seqs) - 1

    ref_tracks = [t for t in tracks if t["pname"] == args.ref or t["pname"].startswith(args.ref)]
    ref_pnames = sorted({t["pname"] for t in ref_tracks})
    if len(ref_pnames) == 0:
        avail = sorted({t["pname"] for t in tracks})[:5]
        sys.exit(f"[错误] 在 {gfa_path} 中找不到匹配 '{args.ref}' 的参考路径！可用路径示例: {avail}")
    if len(ref_pnames) > 1:
        sys.exit(f"[错误] 在 {gfa_path} 中前缀 '{args.ref}' 匹配到多条参考路径: {ref_pnames}，请按单染色体拆分 GFA 或指定精确路径名。")
    if len(ref_tracks) > 1:
        sys.exit(f"[错误] 在 {gfa_path} 中参考路径 '{ref_pnames[0]}' 由多段断裂 W 行组成，请提供连续染色体参考路径。")

    ref_track = ref_tracks[0]
    ref_name = ref_track["pname"]
    ref_steps = ref_track["steps"]
    print(f"      -> 正在分析 {gfa_path} | 参考主干: {ref_name} ({len(ref_steps):,} 步长, {total_nodes:,} 节点)")

    # 参考基因优先使用 --gff (含 CDS 精细分型)，若未传 --gff 则自动从 --gene-bed 中取参考路径基因
    if ref_gff_db:
        ref_genes, ref_gene_starts = lookup_seqid_genes(ref_gff_db, ref_name)
        is_gff_cds = True
    else:
        ref_genes, ref_gene_starts = lookup_seqid_genes(gene_bed_db, ref_name)
        is_gff_cds = False

    # 环节 1 统计
    ref_nid_set: Set[int] = {abs(s) for s in ref_steps}
    total_bp = sum(node_lens[1:])
    nonref_nids = [nid for nid in range(1, total_nodes + 1) if nid not in ref_nid_set]
    nonref_bp = sum(node_lens[nid] for nid in nonref_nids)
    nonref_ge50_nids = [nid for nid in nonref_nids if node_lens[nid] >= args.min_sv]
    nonref_ge50_bp = sum(node_lens[nid] for nid in nonref_ge50_nids)

    node_hap_carriers: List[Set[str]] = [set() for _ in range(total_nodes + 1)]
    node_sample_carriers: List[Set[str]] = [set() for _ in range(total_nodes + 1)]
    chr_haps: Set[str] = set()
    chr_samples: Set[str] = set()
    for tr in tracks:
        hid, sid = tr["hap_id"], tr["sample_id"]
        chr_haps.add(hid)
        chr_samples.add(sid)
        for s in tr["steps"]:
            nid = s if s > 0 else -s
            node_hap_carriers[nid].add(hid)
            node_sample_carriers[nid].add(sid)

    sv_block_nonref_nids: Set[int] = set()
    for tr in tracks:
        if tr is ref_track:
            continue
        run_nids: List[int] = []
        run_bp = 0
        for s in tr["steps"]:
            nid = s if s > 0 else -s
            if nid not in ref_nid_set:
                run_nids.append(nid)
                run_bp += node_lens[nid]
            else:
                if run_bp >= args.min_sv:
                    sv_block_nonref_nids.update(run_nids)
                run_nids, run_bp = [], 0
        if run_bp >= args.min_sv:
            sv_block_nonref_nids.update(run_nids)
    sv_block_nonref_bp = sum(node_lens[nid] for nid in sv_block_nonref_nids)

    # 参考主干坐标与单拷贝有向锚点
    ref_nid_counts = Counter(abs(s) for s in ref_steps)
    ref_step_coords: List[Tuple[int, int]] = []
    ref_anchor_pos: Dict[int, int] = {}
    ref_rev_anchor_pos: Dict[int, int] = {}
    n_ref = len(ref_steps)
    curr_pos = 0
    for idx, s in enumerate(ref_steps):
        elen = node_lens[s if s > 0 else -s]
        ref_step_coords.append((curr_pos, curr_pos + elen))
        if ref_nid_counts[s if s > 0 else -s] == 1:
            ref_anchor_pos[s] = idx
            ref_rev_anchor_pos[-s] = n_ref - 1 - idx
        curr_pos += elen

    ref_full_seq = decode_steps_seq(ref_steps, node_seqs) if args.flank > 0 else None

    # 扫描非参考轨迹：计算自身累积物理坐标 cum_bp，提取共线锚点链与纯私有连续块
    raw_departures: List[Tuple[int, int, int, int, int]] = []
    priv_cnt = 0

    for t_idx, tr in enumerate(tracks):
        if tr is ref_track:
            continue
        steps = tr["steps"]
        fwd_w, chain = weighted_lis_anchors(steps, ref_anchor_pos, node_lens)
        rev_w, _ = weighted_lis_anchors(steps, ref_rev_anchor_pos, node_lens)
        is_rc = False
        if rev_w > 5 * fwd_w and rev_w >= 1000:
            steps = array("i", (-x for x in reversed(steps)))
            tr["steps"] = steps
            is_rc = True
            _, chain = weighted_lis_anchors(steps, ref_anchor_pos, node_lens)

        # 建立该轨迹的精确前缀和物理坐标数组 (支持 >= 4Gb 单路径无溢出)
        cum_bp = array("Q", [0])
        acc = 0
        for s in steps:
            acc += node_lens[s if s > 0 else -s]
            cum_bp.append(acc)
        tr["cum_bp"] = cum_bp
        tr["total_bp"] = acc
        tr["is_rc"] = is_rc

        for i in range(len(chain) - 1):
            p_a, r_a = chain[i]
            p_b, r_b = chain[i + 1]
            if (ref_step_coords[r_b][0] - ref_step_coords[r_a][1]) > args.max_span:
                continue
            if (p_b > p_a + 1 or r_b > r_a + 1) and steps[p_a + 1 : p_b] != ref_steps[r_a + 1 : r_b]:
                raw_departures.append((r_a, r_b, t_idx, p_a, p_b))

        # 定位并流式写出纯私有连续节点块 (附带该单倍型自身坐标与内部私有基因注释)
        t_genes, t_gstarts = lookup_seqid_genes(gene_bed_db, tr["pname"])
        n_st = len(steps)
        up_ref_pos = [0] * n_st
        dn_ref_pos = [curr_pos] * n_st
        if chain:
            first_p, first_r = chain[0]
            for p in range(first_p + 1):
                up_ref_pos[p] = ref_step_coords[first_r][0]
            for i in range(len(chain) - 1):
                pa, ra = chain[i]
                pb, rb = chain[i + 1]
                pos_a, pos_b = ref_step_coords[ra][1], ref_step_coords[rb][0]
                for p in range(pa, pb):
                    up_ref_pos[p], dn_ref_pos[p] = pos_a, pos_b
            last_p, last_r = chain[-1]
            for p in range(last_p, n_st):
                up_ref_pos[p] = dn_ref_pos[p] = ref_step_coords[last_r][1]

        blk = array("i")
        blk_p_start = 0
        blk_up, blk_dn = 0, 0
        for p_i, s in enumerate(steps):
            nid = s if s > 0 else -s
            carriers_set = node_hap_carriers[nid] if args.spec_mode == "hap" else node_sample_carriers[nid]
            if nid not in ref_nid_set and len(carriers_set) == 1:
                if not blk:
                    blk_p_start = p_i
                    blk_up = up_ref_pos[p_i]
                blk_dn = dn_ref_pos[p_i]
                blk.append(s)
            elif blk:
                seq = decode_steps_seq(blk, node_seqs)
                if len(seq) >= args.min_sv and (reg_start is None or (blk_dn >= reg_start and blk_up <= reg_end)):
                    priv_cnt += 1
                    p_id = priv_idx_offset + priv_cnt
                    hs, he = to_orig_hap_coords(tr, blk_p_start, p_i)
                    h_genes = annotate_hap_intrinsic_genes(hs, he, t_genes, t_gstarts) if t_genes else "."
                    out_pfa.write(
                        f">PRIV_SEG_{p_id:06d} hap={tr['hap_id']} hap_coords={tr['pname']}:{hs}-{he} "
                        f"ref_interval={ref_name}:{blk_up}-{blk_dn} len={len(seq)} "
                        f"hap_genes={h_genes} nodes={format_steps_str(blk, idx_to_nid)}\n{seq}\n"
                    )
                blk = array("i")
        if blk:
            seq = decode_steps_seq(blk, node_seqs)
            if len(seq) >= args.min_sv and (reg_start is None or (blk_dn >= reg_start and blk_up <= reg_end)):
                priv_cnt += 1
                p_id = priv_idx_offset + priv_cnt
                hs, he = to_orig_hap_coords(tr, blk_p_start, n_st)
                h_genes = annotate_hap_intrinsic_genes(hs, he, t_genes, t_gstarts) if t_genes else "."
                out_pfa.write(
                    f">PRIV_SEG_{p_id:06d} hap={tr['hap_id']} hap_coords={tr['pname']}:{hs}-{he} "
                    f"ref_interval={ref_name}:{blk_up}-{blk_dn} len={len(seq)} "
                    f"hap_genes={h_genes} nodes={format_steps_str(blk, idx_to_nid)}\n{seq}\n"
                )

    # 合并开区间重叠子偏离为 Superbubble 位点
    raw_departures.sort(key=lambda x: (x[0], x[1]))
    loci: List[List] = []
    for dep in raw_departures:
        u, v = dep[0], dep[1]
        if not loci:
            loci.append([u, v, [dep]])
        else:
            prev_u, prev_v, _ = loci[-1]
            if (u == prev_u and v == prev_v) or (max(prev_u, u) < min(prev_v, v)):
                if v > prev_v:
                    loci[-1][1] = v
                loci[-1][2].append(dep)
            else:
                loci.append([u, v, [dep]])

    sv_counts: Counter = Counter()
    hap_specific_records: List[Dict] = []
    coseg_cnt = 0
    sv_idx = sv_idx_offset

    for u_idx, v_idx, deps in loci:
        ref_start = ref_step_coords[u_idx][1]
        ref_end = ref_step_coords[v_idx][0]
        if reg_start is not None and (ref_end < reg_start or ref_start > reg_end):
            continue
        ref_span_len = ref_end - ref_start

        deps_by_track: Dict[int, List[Tuple[int, int, int, int, int]]] = defaultdict(list)
        for d in deps:
            deps_by_track[d[2]].append(d)

        raw_candidates_map: Dict[Tuple[int, int, Tuple[int, ...], str], Dict] = {}

        for t_idx, t_deps in deps_by_track.items():
            t_deps.sort(key=lambda x: x[0])
            tr = tracks[t_idx]
            t_steps = tr["steps"]
            sv_sub_deps = []
            total_net_diff = 0

            for r_a, r_b, _, p_a, p_b in t_deps:
                sub_ref = ref_steps[r_a + 1 : r_b]
                sub_alt = t_steps[p_a + 1 : p_b]
                sub_ref_bp = ref_step_coords[r_b][0] - ref_step_coords[r_a][1]
                sub_alt_bp = sum(node_lens[s if s > 0 else -s] for s in sub_alt)
                total_net_diff += (sub_alt_bp - sub_ref_bp)

                c_ref, c_alt = Counter(sub_ref), Counter(sub_alt)
                shared_bp = sum(min(cnt, c_alt[s]) * node_lens[s if s > 0 else -s] for s, cnt in c_ref.items() if s in c_alt)
                r_unshared, a_unshared = sub_ref_bp - shared_bp, sub_alt_bp - shared_bp
                if classify_biallelic_sv(r_unshared, a_unshared, args.min_sv) != "Small_Variant":
                    sv_sub_deps.append((r_a, r_b, p_a, p_b, r_unshared, a_unshared))

            sv_groups: List[Tuple[int, int, int, int, str]] = []
            if sv_sub_deps:
                cur_grp = [sv_sub_deps[0]]
                for item in sv_sub_deps[1:]:
                    ref_gap = ref_step_coords[item[0]][1] - ref_step_coords[cur_grp[-1][1]][0]
                    if ref_gap <= 200:
                        cur_grp.append(item)
                    else:
                        gb = classify_biallelic_sv(sum(x[4] for x in cur_grp), sum(x[5] for x in cur_grp), args.min_sv)
                        if gb != "Small_Variant":
                            sv_groups.append((cur_grp[0][0], cur_grp[-1][1], cur_grp[0][2], cur_grp[-1][3], gb))
                        cur_grp = [item]
                gb = classify_biallelic_sv(sum(x[4] for x in cur_grp), sum(x[5] for x in cur_grp), args.min_sv)
                if gb != "Small_Variant":
                    sv_groups.append((cur_grp[0][0], cur_grp[-1][1], cur_grp[0][2], cur_grp[-1][3], gb))
            elif abs(total_net_diff) >= args.min_sv:
                if (ref_step_coords[t_deps[-1][1]][0] - ref_step_coords[t_deps[0][0]][1]) <= 10000:
                    gb = "Insertion" if total_net_diff > 0 else "Deletion"
                    sv_groups.append((t_deps[0][0], t_deps[-1][1], t_deps[0][3], t_deps[-1][4], gb))

            for sv_u, sv_v, sv_p_u, sv_p_v, btype in sv_groups:
                tight_alt_tuple = tuple(t_steps[sv_p_u + 1 : sv_p_v])
                hap_s, hap_e = to_orig_hap_coords(tr, sv_p_u + 1, sv_p_v)
                key = (sv_u, sv_v, tight_alt_tuple, btype)
                cand = raw_candidates_map.get(key)
                if cand is None:
                    c_tref = Counter(ref_steps[sv_u + 1 : sv_v])
                    c_talt = Counter(tight_alt_tuple)
                    novel_alt_cnt = c_talt - c_tref
                    deleted_ref_cnt = c_tref - c_talt
                    sv_r_start, sv_r_end = ref_step_coords[sv_u][1], ref_step_coords[sv_v][0]
                    raw_candidates_map[key] = {
                        "sv_u": sv_u,
                        "sv_v": sv_v,
                        "sv_ref_start": sv_r_start,
                        "sv_ref_end": sv_r_end,
                        "sv_ref_len": sv_r_end - sv_r_start,
                        "alt_steps": tight_alt_tuple,
                        "alt_len": sum(node_lens[s if s > 0 else -s] for s in tight_alt_tuple),
                        "btype": btype,
                        "novel_alt_counter": novel_alt_cnt,
                        "novel_alt_bp": sum(cnt * node_lens[s if s > 0 else -s] for s, cnt in novel_alt_cnt.items()),
                        "deleted_ref_bp": sum(cnt * node_lens[s if s > 0 else -s] for s, cnt in deleted_ref_cnt.items()),
                        "hap_carriers": {tr["hap_id"]},
                        "sample_carriers": {tr["sample_id"]},
                        "path_carriers": {tr["pname"]},
                        "rep_pname": tr["pname"],
                        "rep_hap_start": hap_s,
                        "rep_hap_end": hap_e,
                        "carrier_coords": {tr["hap_id"]: (tr["pname"], hap_s, hap_e)},
                    }
                else:
                    cand["hap_carriers"].add(tr["hap_id"])
                    cand["sample_carriers"].add(tr["sample_id"])
                    cand["path_carriers"].add(tr["pname"])
                    cand["carrier_coords"].setdefault(tr["hap_id"], (tr["pname"], hap_s, hap_e))

        if not raw_candidates_map:
            continue

        allele_clusters = cluster_locus_alleles(list(raw_candidates_map.values()), node_lens, args.cluster_id)
        if not allele_clusters:
            continue

        sv_idx += 1
        sv_id = f"SV_{sv_idx:06d}"
        locus_category = "Multi-allelic" if len(allele_clusters) >= 2 else allele_clusters[0]["btype"]
        sv_counts[locus_category] += 1

        ref_gene_anno = annotate_ref_genes(ref_start, ref_end, ref_genes, ref_gene_starts, is_gff_cds) if ref_genes else "."

        # 汇总每个等位基因簇代表路径内部携带的自身基因 (方便在总表里一眼检索所有含非参考新基因的 SV)
        cluster_hap_genes_list: List[str] = []
        for i, cl in enumerate(allele_clusters, 1):
            rp, rhs, rhe = cl["rep_pname"], cl["rep_hap_start"], cl["rep_hap_end"]
            cg, cgs = lookup_seqid_genes(gene_bed_db, rp)
            hg_str = annotate_hap_intrinsic_genes(rhs, rhe, cg, cgs) if cg else "."
            cl["_rep_hap_genes"] = hg_str
            if hg_str != ".":
                cluster_hap_genes_list.append(f"A{i}:{hg_str}")
        cat_hap_genes_str = "|".join(cluster_hap_genes_list) if cluster_hap_genes_list else "."

        out_cat.write(
            f"{sv_id}\t{ref_name}\t{ref_start}\t{ref_end}\t{locus_category}\t{ref_span_len}\t"
            f"{len(allele_clusters)}\t{','.join(cl['btype'] for cl in allele_clusters)}\t"
            f"{','.join(str(cl['alt_len']) for cl in allele_clusters)}\t"
            f"{','.join(str(len(cl['hap_carriers'])) for cl in allele_clusters)}\t"
            f"{','.join(str(len(cl['sample_carriers'])) for cl in allele_clusters)}\t"
            f"{ref_gene_anno}\t{cat_hap_genes_str}\t"
            f"{';'.join(f'A{i}(' + ','.join(sorted(cl['hap_carriers'])) + ')' for i, cl in enumerate(allele_clusters, 1))}\n"
        )

        for alt_idx, cl in enumerate(allele_clusters, 1):
            if out_co is not None and args.target_hap:
                matched_haps = [h for h in sorted(cl["hap_carriers"]) if h == args.target_hap or h.startswith(args.target_hap)]
                matched_paths = [p for p in sorted(cl["path_carriers"]) if p == args.target_hap or p.startswith(args.target_hap)]
                if matched_haps or matched_paths:
                    coseg_cnt += 1
                    th = matched_haps[0] if matched_haps else parse_pansn(matched_paths[0])[1]
                    tp, ths, the = cl["carrier_coords"].get(th, (cl["rep_pname"], cl["rep_hap_start"], cl["rep_hap_end"]))
                    tg, tgs = lookup_seqid_genes(gene_bed_db, tp)
                    th_genes = annotate_hap_intrinsic_genes(ths, the, tg, tgs) if tg else "."
                    r_anno = annotate_ref_genes(cl["sv_ref_start"], cl["sv_ref_end"], ref_genes, ref_gene_starts, is_gff_cds) if ref_genes else "."
                    out_co.write(
                        f"{sv_id}_A{alt_idx}\t{ref_name}\t{cl['sv_ref_start']}\t{cl['sv_ref_end']}\t"
                        f"{tp}:{ths}-{the}\t{cl['btype']}\t{locus_category}\t{cl['sv_ref_len']}\t{cl['alt_len']}\t"
                        f"{len(cl['hap_carriers'])}\t{len(cl['sample_carriers'])}\t{r_anno}\t{th_genes}\t"
                        f"{','.join(sorted(cl['hap_carriers']))}\n"
                    )

            is_specific = len(cl["hap_carriers"]) == 1 if args.spec_mode == "hap" else len(cl["sample_carriers"]) == 1
            if not is_specific:
                continue

            sorted_haps = sorted(cl["hap_carriers"])
            owner_label = sorted_haps[0] if len(sorted_haps) == 1 else ",".join(sorted_haps)
            spec_tag = "HAP_SPECIFIC" if len(sorted_haps) == 1 else "SAMPLE_HOMOZYGOUS_SPECIFIC"

            # 获取该特异单倍型自身的精确物理坐标与内部基因注释
            cp_name, c_hs, c_he = cl["carrier_coords"].get(sorted_haps[0], (cl["rep_pname"], cl["rep_hap_start"], cl["rep_hap_end"]))
            c_genes, c_gstarts = lookup_seqid_genes(gene_bed_db, cp_name)
            hap_intrinsic_anno = annotate_hap_intrinsic_genes(c_hs, c_he, c_genes, c_gstarts) if c_genes else "."
            tight_ref_anno = annotate_ref_genes(cl["sv_ref_start"], cl["sv_ref_end"], ref_genes, ref_gene_starts, is_gff_cds) if ref_genes else "."

            alt_seq_core = decode_steps_seq(cl["alt_steps"], node_seqs)
            if len(alt_seq_core) > 0:
                core_seq, seq_note = alt_seq_core, "ALT_SEQ"
            else:
                core_seq = decode_steps_seq(ref_steps[cl["sv_u"] + 1 : cl["sv_v"]], node_seqs)
                seq_note = "DELETED_REF_SEQ"

            if args.flank > 0 and ref_full_seq is not None:
                lf = ref_full_seq[max(0, cl["sv_ref_start"] - args.flank) : cl["sv_ref_start"]].lower()
                rf = ref_full_seq[cl["sv_ref_end"] : min(len(ref_full_seq), cl["sv_ref_end"] + args.flank)].lower()
                export_seq = f"{lf}{core_seq.upper()}{rf}"
                seq_note = f"{seq_note}+FLANK{args.flank}bp"
            else:
                export_seq = core_seq

            hap_specific_records.append({
                "sv_id": f"{sv_id}_A{alt_idx}",
                "haplotype": owner_label,
                "spec_tag": spec_tag,
                "ref_name": ref_name,
                "sv_ref_start": cl["sv_ref_start"],
                "sv_ref_end": cl["sv_ref_end"],
                "hap_coords": f"{cp_name}:{c_hs}-{c_he}",
                "locus_start": ref_start,
                "locus_end": ref_end,
                "locus_cat": locus_category,
                "allele_type": cl["btype"],
                "ref_len": cl["sv_ref_len"],
                "alt_len": cl["alt_len"],
                "ref_genes": tight_ref_anno,
                "hap_genes": hap_intrinsic_anno,
                "nodes": format_steps_str(cl["alt_steps"], idx_to_nid),
                "seq_note": seq_note,
                "seq": export_seq,
            })

    return {
        "ref_name": ref_name,
        "haps": chr_haps,
        "samples": chr_samples,
        "total_nodes": total_nodes,
        "total_bp": total_bp,
        "ref_nodes": len(ref_nid_set),
        "nonref_nodes": len(nonref_nids),
        "nonref_bp": nonref_bp,
        "nonref_ge50_nodes": len(nonref_ge50_nids),
        "nonref_ge50_bp": nonref_ge50_bp,
        "sv_block_nonref_bp": sv_block_nonref_bp,
        "sv_counts": sv_counts,
        "last_sv_idx": sv_idx,
        "priv_cnt": priv_cnt,
        "coseg_cnt": coseg_cnt,
        "hap_specific_records": hap_specific_records,
    }


def main():
    ap = argparse.ArgumentParser(
        description="PGGB 泛基因组统计与单倍型特异 SV 序列及私有新基因一键提取器"
    )
    ap.add_argument("-g", "--gfa", nargs="+", required=True, help="输入的 PGGB GFA v1 文件 (支持单个文件或 chr*.clean.gfa 多染色体列表，支持 .gz)")
    ap.add_argument("-r", "--ref", required=True, help="参考基因组路径名或前缀 (如 Pyrbr_ds#1# 或 Pyrbr_ds#1#Chr01A)")
    ap.add_argument("-o", "--out-prefix", required=True, help="输出文件前缀")
    ap.add_argument("--gene-bed", default=None, help="推荐: 全单倍型合并 PanSN 基因 BED 文件 (如 Pyrar_xinyeli#1#Chr01A 8679305 8679587 ParXLY... 0 +)，同时注释参考断点基因与品种特有内部新基因！")
    ap.add_argument("--gff", default=None, help="可选: 参考基因组 GFF3 注释文件 (若已提供含参考路径的 --gene-bed 可省略)")
    ap.add_argument("--min-sv", type=int, default=50, help="SV 最小净变异长度阈值 (默认: 50 bp)")
    ap.add_argument("--max-span", type=int, default=500000, help="气泡在参考上的最大锚点跨度 (默认: 500000 bp)")
    ap.add_argument("--cluster-id", type=float, default=0.85, help="同源 SV 分支图节点聚类相似度阈值, 防 SNP 碎片化 (默认: 0.85)")
    ap.add_argument(
        "--spec-mode",
        choices=["hap", "sample"],
        default="hap",
        help="特异 SV 口径: hap=严格单条单倍型独占(默认); sample=单一种质独占(兼容二倍体纯合特异 SV)",
    )
    ap.add_argument("--flank", type=int, default=0, help="导出特异 SV FASTA 时额外附带的上下游小写侧翼碱基长度 (默认: 0)")
    ap.add_argument("--region", default=None, help="可选: 仅聚焦特定参考物理区间 Start-End (单染色体输入时使用)")
    ap.add_argument("--target-hap", default=None, help="可选: 指定目标单倍型名/前缀 (如 Pyrar_xinyeli#1)，额外导出其所有 SV 的群体共分离表")
    args = ap.parse_args()

    reg_start, reg_end = None, None
    if args.region:
        if len(args.gfa) > 1:
            sys.exit("[错误] --region 仅支持针对单条染色体 GFA 文件使用。")
        s_str, e_str = args.region.replace(",", "").split("-")
        reg_start, reg_end = int(s_str), int(e_str)

    gene_bed_db: GeneIndex = {}
    if args.gene_bed:
        print(f"[预加载] 正在读取全单倍型 PanSN 基因 BED 文件: {args.gene_bed} ...")
        gene_bed_db = parse_gene_bed(args.gene_bed)

    ref_gff_db: GeneIndex = {}
    if args.gff:
        print(f"[预加载] 正在读取参考 GFF3 注释: {args.gff} ...")
        ref_gff_db = parse_gff3_all(args.gff)

    print(f"[开始] 共输入 {len(args.gfa)} 个染色体 GFA 文件，参考匹配条件: '{args.ref}'")

    tot_nodes = tot_bp = tot_ref_nodes = tot_nonref_nodes = tot_nonref_bp = 0
    tot_ge50_nodes = tot_ge50_bp = tot_sv_blk_bp = 0
    all_haps: Set[str] = set()
    all_samples: Set[str] = set()
    sv_counts_all: Counter = Counter()
    all_hap_specific: List[Dict] = []
    ref_names_used: List[str] = []
    sv_idx = 0
    priv_idx = 0
    tot_coseg = 0

    co_fh = open(f"{args.out_prefix}.target_cosegregation.tsv", "w", encoding="utf-8") if args.target_hap else None
    if co_fh is not None:
        co_fh.write(
            "Allele_SV_ID\tRef_Path\tSV_Ref_Start\tSV_Ref_End\tTarget_Hap_Coords\tAllele_SV_Type\t"
            "Locus_Category\tRef_Len\tAlt_Len\tHap_Carrier_Count\tSample_Carrier_Count\t"
            "Ref_Overlap_Genes\tTarget_Hap_Intrinsic_Genes\tCarrier_Haplotypes\n"
        )

    with open(f"{args.out_prefix}.sv_catalog.tsv", "w", encoding="utf-8") as out_cat, \
         open(f"{args.out_prefix}.hap_private_segments.fa", "w", encoding="utf-8") as out_pfa:

        out_cat.write(
            "SV_ID\tRef_Path\tRef_Start\tRef_End\tSV_Category\tRef_Span_Len\t"
            "Num_Alt_Alleles\tAlt_Allele_Types\tAlt_Allele_Lens\tHap_Carrier_Counts\t"
            "Sample_Carrier_Counts\tRef_Overlap_Genes\tAlt_Intrinsic_Genes\tCarrier_Haps_Per_Allele\n"
        )

        for gfa_path in args.gfa:
            st = process_single_gfa(
                gfa_path=gfa_path,
                args=args,
                gene_bed_db=gene_bed_db,
                ref_gff_db=ref_gff_db,
                reg_start=reg_start,
                reg_end=reg_end,
                sv_idx_offset=sv_idx,
                priv_idx_offset=priv_idx,
                out_cat=out_cat,
                out_pfa=out_pfa,
                out_co=co_fh,
            )
            ref_names_used.append(st["ref_name"])
            all_haps.update(st["haps"])
            all_samples.update(st["samples"])
            tot_nodes += st["total_nodes"]
            tot_bp += st["total_bp"]
            tot_ref_nodes += st["ref_nodes"]
            tot_nonref_nodes += st["nonref_nodes"]
            tot_nonref_bp += st["nonref_bp"]
            tot_ge50_nodes += st["nonref_ge50_nodes"]
            tot_ge50_bp += st["nonref_ge50_bp"]
            tot_sv_blk_bp += st["sv_block_nonref_bp"]
            sv_counts_all.update(st["sv_counts"])
            sv_idx = st["last_sv_idx"]
            priv_idx += st["priv_cnt"]
            tot_coseg += st["coseg_cnt"]
            all_hap_specific.extend(st["hap_specific_records"])
            gc.collect()

    if co_fh is not None:
        co_fh.close()

    nonref_pct = (tot_nonref_bp / tot_bp * 100.0) if tot_bp else 0.0
    ref_label = ref_names_used[0] if len(ref_names_used) == 1 else f"{args.ref}*({len(ref_names_used)}_chroms)"

    with open(f"{args.out_prefix}.graph_summary.tsv", "w", encoding="utf-8") as out_sum:
        out_sum.write("Metric\tCount_or_Length\tPercentage\n")
        out_sum.write(f"Reference_Backbone\t{ref_label}\t-\n")
        out_sum.write(f"Chromosomes_Processed\t{len(ref_names_used)}\t100.00%\n")
        out_sum.write(f"Total_Haplotypes\t{len(all_haps)}\t100.00%\n")
        out_sum.write(f"Total_Samples\t{len(all_samples)}\t100.00%\n")
        out_sum.write(f"Total_Segments\t{tot_nodes}\t100.00%\n")
        out_sum.write(f"Total_Graph_Length_bp\t{tot_bp}\t100.00%\n")
        out_sum.write(f"Reference_Segments\t{tot_ref_nodes}\t{(tot_ref_nodes / tot_nodes * 100 if tot_nodes else 0):.2f}%\n")
        out_sum.write(f"Reference_Length_bp\t{tot_bp - tot_nonref_bp}\t{((tot_bp - tot_nonref_bp) / tot_bp * 100 if tot_bp else 0):.2f}%\n")
        out_sum.write(f"Non_Reference_Segments_All\t{tot_nonref_nodes}\t{(tot_nonref_nodes / tot_nodes * 100 if tot_nodes else 0):.2f}%\n")
        out_sum.write(f"Non_Reference_Length_All_bp\t{tot_nonref_bp}\t{nonref_pct:.2f}%\n")
        out_sum.write(f"Non_Reference_Segments_ge{args.min_sv}bp\t{tot_ge50_nodes}\t{(tot_ge50_nodes / tot_nodes * 100 if tot_nodes else 0):.2f}%\n")
        out_sum.write(f"Non_Reference_Segments_ge{args.min_sv}bp_Length_bp\t{tot_ge50_bp}\t{(tot_ge50_bp / tot_bp * 100 if tot_bp else 0):.2f}%\n")
        out_sum.write(f"Non_Reference_ContiguousBlock_ge{args.min_sv}bp_Unique_bp\t{tot_sv_blk_bp}\t{(tot_sv_blk_bp / tot_bp * 100 if tot_bp else 0):.2f}%\n")

    all_hap_specific.sort(key=lambda r: (r["haplotype"], r["ref_name"], r["sv_ref_start"]))
    n_with_intrinsic_gene = sum(1 for r in all_hap_specific if r["hap_genes"] != ".")

    with open(f"{args.out_prefix}.hap_specific_sv.tsv", "w", encoding="utf-8") as out_htsv, \
         open(f"{args.out_prefix}.hap_specific_sv.fa", "w", encoding="utf-8") as out_hfa:

        out_htsv.write(
            "Allele_SV_ID\tHaplotype\tSpecificity\tRef_Path\tSV_Ref_Start\tSV_Ref_End\t"
            "Hap_Coords\tLocus_Start\tLocus_End\tAllele_SV_Type\tLocus_Category\tRef_Len\tAlt_Len\t"
            "Ref_Overlap_Genes\tHap_Intrinsic_Genes\tSeq_Exported_Type\tGraph_Nodes\n"
        )
        for r in all_hap_specific:
            out_htsv.write(
                f"{r['sv_id']}\t{r['haplotype']}\t{r['spec_tag']}\t{r['ref_name']}\t"
                f"{r['sv_ref_start']}\t{r['sv_ref_end']}\t{r['hap_coords']}\t"
                f"{r['locus_start']}\t{r['locus_end']}\t{r['allele_type']}\t{r['locus_cat']}\t"
                f"{r['ref_len']}\t{r['alt_len']}\t{r['ref_genes']}\t{r['hap_genes']}\t"
                f"{r['seq_note']}\t{r['nodes']}\n"
            )
            header = (
                f">{r['sv_id']} hap={r['haplotype']} spec={r['spec_tag']} type={r['allele_type']} "
                f"locus={r['locus_cat']} ref={r['ref_name']}:{r['sv_ref_start']}-{r['sv_ref_end']} "
                f"hap_coords={r['hap_coords']} ref_len={r['ref_len']} alt_len={r['alt_len']} "
                f"ref_genes={r['ref_genes']} hap_genes={r['hap_genes']} seq_type={r['seq_note']}"
            )
            out_hfa.write(f"{header}\n{r['seq']}\n")

    total_sv = sum(sv_counts_all.values())
    print("\n==================== 分析完成（Malus / Pyrus 论文同款统计） ====================")
    print(f"1. 染色体图数: {len(ref_names_used)} | 全图总节点数: {tot_nodes:,} | 全图总长: {tot_bp / 1e6:.2f} Mb")
    print(f"   原始非参考节点: {tot_nonref_nodes:,} | 长度: {tot_nonref_bp / 1e6:.2f} Mb ({nonref_pct:.2f}%)")
    print(f"   连续>={args.min_sv}bp非参考净长: {tot_sv_blk_bp / 1e6:.2f} Mb ({(tot_sv_blk_bp / tot_bp * 100 if tot_bp else 0):.2f}%)")
    print(f"2. 检出 SV 位点总数 (>={args.min_sv} bp): {total_sv:,}")
    for cat in ["Insertion", "Deletion", "Divergent", "Multi-allelic"]:
        print(f"   - {cat:<15}: {sv_counts_all[cat]:,}")
    print(f"3. 特异 SV 等位基因总数 ({args.spec_mode} 口径): {len(all_hap_specific):,} -> {args.out_prefix}.hap_specific_sv.fa")
    if args.gene_bed:
        print(f"   - 其中内部直接携带品种自身注释基因的特异 SV 数: {n_with_intrinsic_gene:,}")
    print(f"   纯私有连续节点块总数: {priv_idx:,} -> {args.out_prefix}.hap_private_segments.fa")
    if args.target_hap:
        print(f"4. 目标单倍型 ({args.target_hap}) 共分离位点数: {tot_coseg:,} -> {args.out_prefix}.target_cosegregation.tsv")
    print("================================================================================")


if __name__ == "__main__":
    main()
