# PanFlat 算法正确性审计与修复指南

## 第七轮修复复审（2026-12-11，当前工作区）

**W1–W3 的原始反例均通过。本轮确认一项会改变事件表的 P1，以及两项 P2：校验器拒绝一种受支持的自定义编号合并产物，也会接受插入片段对不存在等位型的引用。**

本地全量执行 `python -m pytest -q --tb=short -p no:cacheprovider` 得到 **679 passed in 101.01s**。其中专项文件单独执行为 **55 passed in 19.36s**。以下 X1–X3 来自另外运行的复现实验。

| 上轮项目 | 独立复现结果 |
|---|---|
| W1　外锚缺失 | 单样本构建同时生成 D 的 DEL 和 U 的 1→2 CNV。联合构建中 F、P 均为 2，Control 为 1，Split 为缺失调用 |
| W2　事件被错标到另一条染色体 | 同参考的双染色体正常合并通过。分别更改 DEL、CNV 的染色体后，显式和自动 backbone 校验均拒绝 |
| W3　插入片段失去父事件 | 把片段引用改成未声明的 `Chr01_INS_999` 后，verify 同时指出该引用无效和原 INS 已没有片段 |

### X1 · P1　边界 CNV 和部分 CNV 共用锚点组时，邻接 DEL 会漏报

参考为 `L A D B B R`，样本为 `L A A B B B R`，每个节点 80 bp。D 与 A 序列相同、节点 ID 不同。按本轮修复采用的拷贝归属规则，若两份样本 A 均用于证明 A 的 1→2 扩增，则不能再用第二份 A 覆盖 D。实际报告两个 CNV，A 为 1→2，B 为 2→3，缺少 `DEL [160,240)`。参考和样本分别为 480 和 560 bp，实际净增 80 bp。输出两个 CNV 各增加 80 bp，合计增加 160 bp。即使对同序列 A、D 的具体历史归属有不同解释，当前这组事件也无法同时成立。

**定位。** 跟踪 Stage 6c 的参考秩锚对 `(1,5)`，部分 CNV 已占用切片内的参考步骤 `[1,3)` 和样本步骤 `[1,4)`，即 B 的两份和三份。边界 CNV 另外传来了样本步骤 `[0,1)` 的 A。当前条件仅在两个已有占用变量均为空时接收边界记录，于是额外的 A 再次进入同源覆盖扣减，抹掉 D。整数、字符串节点均复现。控制实验将 D 改为与 B 相同，或反转步骤顺序为 `L B B D A R → L B B B A A R` 且仍令 D 与 A 相同，均报告两个 CNV 和预期的 DEL。[互斥接收条件](panflat/linearizer.py#L8567) · [传给有序对齐的占用参数](panflat/linearizer.py#L8618)

**修改与验收。** 分别在参考端和样本端合并所有已成立 CNV 的占用区间，允许多个不相邻区段。使用区间并集或步骤掩码，保留两段之间可用于同源匹配的自由碱基。除上述反例和镜像，还应测 `L A D B B R → L A A X B B B R` 且 X 与 D 同序列的情况，确保未被 CNV 占用的 X 仍可抵消 D。原例应保留两个 CNV、一个 80 bp DEL，事件净变化和样本实际长度差均为 +80 bp。

### X2 · P2　自定义事件编号和染色体名共用前缀时，merge 与 verify 的规则不一致

在 ChrA_SV 和 ChrA 上各建一个 DEL，将两份输入的事件表和基因型表同步使用仓库合并测试支持的自定义 ID `SV_000001`。两个输入单独 verify 均通过。使用原项目的 `merge_chromosomes` 合并，不修改其输出：

| 输入顺序 | 第二个事件的实际编号 | 合并后 verify |
|---|---|---|
| ChrA_SV、ChrA | `ChrA_SV_000001`，事件行属于 ChrA | 失败，校验器推断该事件属于 ChrA_SV |
| ChrA、ChrA_SV | `ChrA_SV_SV_000001`，事件行属于 ChrA_SV | 通过 |

**原因与验收。** 合并器以“本行染色体名 + 下划线 + 原 ID”处理冲突；验证器对自定义编号选择最长染色体前缀。自定义 ID 的开头可能刚好补全另一条染色体名，单凭最长前缀无法恢复原归属。建议统一生成与解析约定，例如对有歧义的重映射生成规范事件 ID，并同步重写所有引用。若继续支持既有自定义重映射，应明确其可验证的归属证据。回归应要求两个输入顺序都通过，同时保留 W2 中标准事件被错标染色体时的失败断言。[合并器处理冲突](panflat/writers.py#L480) · [验证器选择最长前缀](panflat/verify_qc.py#L919)

### X3 · P2　插入片段的事件有效，等位型引用仍可悬空

从 `L R → L U R` 生成单 ALT 的 INS，仅将 `inserts.tsv` 唯一片段的 `allele` 从 1 改为 999，保留事件 ID、区间、序列和基因型。verify 返回 `passed=True, errors=()`。输入的父事件只声明 ALT 1，按等位型重建插入时，ALT 1 已找不到该片段。

新检查看到了合法的父事件和完整的区间；后续对 `allele` 的相邻行比较也无法发现这个单行错误。建议按父事件复用已解析的 ALT 编号集合，核对片段上以逗号分隔的每个等位编号。保留合法的多 ALT 共享片段（如 `1,2`），并测试单值 999、多值中混入未声明编号和 CEN_ISLAND 的固定编号 1。[片段父事件检查](panflat/verify_qc.py#L2994) · [片段等位编号的格式约定](panflat_v1_final_revised.md#L403)

### 第七轮复现脚本

在仓库根目录用项目测试依赖运行。所有合并、编号替换及校验实验都使用临时目录。

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from tests.e2e.helpers import SyntheticInputBuilder, make_complex_seq, run_build
from panflat.verify_qc import verify_build_outputs
from panflat.writers import merge_chromosomes


def build(path, chrom, ref, alt, donor=None):
    graph = SyntheticInputBuilder(path, chrom=chrom, backbone_prefix="Ref#1#")
    nodes = {c: make_complex_seq(80, i + 50) for i, c in enumerate("ABDLRUX")}
    if donor:
        nodes["D"] = nodes[donor]
    for c, bases in nodes.items():
        graph.add_node(chrom + c, bases)
    graph.set_ref_path("Ref#1#" + chrom, [chrom + c + "+" for c in ref])
    graph.add_path("Alt#1#" + chrom, [chrom + c + "+" for c in alt])
    inputs = graph.write()
    _, out = run_build(inputs)
    return inputs, out


def verify(prefix, gfa, fa):
    report = verify_build_outputs(prefix, gfa, fa, raise_on_error=False)
    return report.passed, report.errors


with TemporaryDirectory() as tmp:
    root = Path(tmp)
    for j, (ref, alt, donor) in enumerate([
        ("LADBBR", "LAABBBR", "A"), ("LADBBR", "LAABBBR", "B"),
        ("LBBDAR", "LBBBAAR", "A"),
    ]):
        _, out = build(root / str(j), "Chr01", ref, alt, donor)
        print("X1", j, [(e["type"], e["ref_start"], e["ref_end"]) for e in out.sv_rows])

    prefixes, gfa_lines, fasta_records = [], [], []
    for j, chrom in enumerate(["ChrA_SV", "ChrA"]):
        inputs, out = build(root / chrom, chrom, "LUR", "LR")
        for path in (out.sv_path, out.genotypes_path):
            path.write_text(path.read_text().replace(chrom + "_DEL_1", "SV_000001"))
        print("X2 source", chrom, verify(out.prefix, inputs.gfa_path, inputs.ref_fa_path))
        prefixes.append(out.prefix)
        gfa_lines.extend(line for line in inputs.gfa_path.read_text().splitlines()
                         if j == 0 or not line.startswith("H\t"))
        fasta_records.append(inputs.ref_fa_path.read_text())
    gfa, fa = root / "both.gfa", root / "both.fa"
    gfa.write_text("\n".join(gfa_lines) + "\n")
    fa.write_text("".join(fasta_records))
    for j, order in enumerate((prefixes, prefixes[::-1])):
        merged = root / f"merged{j}"
        merge_chromosomes(order, merged)
        print("X2 merged", j, verify(merged, gfa, fa))

    inputs, out = build(root / "ins", "Chr01", "LR", "LUR")
    rows = out.inserts_path.read_text().splitlines()
    cols = rows[1].split("\t")
    cols[rows[0].split("\t").index("allele")] = "999"
    rows[1] = "\t".join(cols)
    out.inserts_path.write_text("\n".join(rows) + "\n")
    print("X3", verify(out.prefix, inputs.gfa_path, inputs.ref_fa_path))
```

## 第六轮修复复审（2026-12-11，历史基线）

**第五轮 V1–V3 的原始反例均已通过。新增用例确认一项默认构建漏报及两项输出校验漏检。** 坐标均为 0-based 半开区间。

在当前工作区独立执行 `python -m pytest -q --tb=short -p no:cacheprovider`，得到 **675 passed in 93.31s**。其中审计专项文件单跑为 **51 passed in 15.53s**。W1–W3 是在套件之外另行执行的对照实验。

| 检查 | 当前工作区实测 |
|---|---|
| V1　紧邻私有插入与单拷贝扩增 | 单独用 Left、Right 建图即发现 CNV，两者都是 2。联合 F 后三者仍为 2，Same 为 1，内部打断的 Split 为缺失调用 |
| V2　未知染色体 | 原例中 INS、DEL、CNV 改为 NoSuchChrom 后均被拒绝，显式与自动 backbone 模式一致 |
| V3　稀疏输入的裁剪性能 | 沿用报告原脚本，n=500、1,000、2,000、4,000 时三次调用中位数分别为 0.49、0.98、2.16、4.42 ms。四组均匹配全部 2n 个参考步骤 |

### W1 · P1　扩增单元旁的参考节点被删除时，已经数出的两份拷贝仍被丢弃

参考为 `L D U R`，每个节点由不同种子生成，均为 80 bp。样本 P 为 `L U U R`。它在共同外锚 L、R 之间少一份 D、多一份 U，U 在参考中只有一个位置，样本中的两份 U 连续同向。单独构建只得到 `DEL [80,160)`，还应有 `CNV [160,240)`，P=2。两次长度变化相抵，净长度为零。

| 联合构建的样本 | 路径 | 实际 CNV 调用 | 预期 |
|---|---|---:|---:|
| F | L D U U R | 2 | 2 |
| P | L U U R | . | 2 |
| Control | L U R | 1 | 1 |
| Split | L U X U R | . | . |

原表的 `n_carrier=1`，应为 2。上述结果在整数节点和字符串节点均复现。复合单元也有同样的现象：参考 `L D A A B R`，同时加入保留 D 和缺失 D 的两份 AAB 扩增样本，后者在该 CNV 上为 `.`。

**代码原因。** 对 P 跟踪 Stage 4 时，候选位点的直接外锚是 D、R，D 的参考秩为 1，覆盖检查失败并提前返回。Stage 6d 在 F 已建立位点的情况下成功使用 L、R 重建了 P 的阵列，实测 `anc_l=0, anc_r=3, k_found=2`。随即命中“参考只有一份、样本不等于一份、使用了更远锚点”的拒绝条件。这也解释了同样缺失 D 的 Control 为何能得到 1。[发现阶段的覆盖检查](panflat/linearizer.py#L4404) · [回查阶段丢弃结果](panflat/linearizer.py#L8931)

**修改与验收。** 在直接外锚已删除时，从两侧沿已映射且有向一致的参考节点寻找最近的可比较锚对。发现和分型都应核对扩展区间中参考单元的位置唯一、样本单元连续且周期完整，再接受计数。保留多个参考阵列无法归属时的缺失调用。例如参考 `L U A U B R` 删除分隔的 A 后，仅凭连成一串的 U 无法把额外拷贝分配给两个原位点。本轮这个歧义对照在两个位点都返回了 `.`。验收同时检查单样本产生两条事件，以及上表四个样本的具体调用。

### W2 · P2　合并产物中，DEL 或 CNV 被移到另一条合法染色体仍通过校验

合并 Chr01（参考 240 bp，含 `Chr01_DEL_1`）及 Chr02（参考 320 bp，含 `Chr02_CNV_1`），两条染色体的参考单倍型均为 Ref#1。正常产物通过 verify。只把 DEL 行的 `chrom` 从 Chr01 改成 Chr02，保留事件 ID、区域 ID、坐标和基因型，仍然通过。独立从原表出发，将 CNV 行从 Chr02 改成 Chr01，仍然通过。两种篡改在自动识别和显式传入 backbone 时都得到 `passed=True, errors=()`。

**原因与修改。** 目标染色体存在，坐标在目标范围内，参考列也恰好相同。校验没有检查事件 ID 和声明染色体是否符合项目规定的 `<chrom>_<类型>_<序号>`。可使用本行已知的染色体名、类型拼出完整前缀，然后验证序号；染色体名和事件类型均可能含下划线。验收须保留异构参考的正常合并，并覆盖同参考、坐标重叠、仅改一格的上述两例。[事件编号格式](panflat_v1_final_revised.md#L365) · [事件染色体校验](panflat/verify_qc.py#L885)

### W3 · P2　插入片段引用不存在的事件仍通过校验

正常构建 `L R → L U R`，输出一个 80 bp INS 和一条 `inserts.tsv` 片段。仅将片段的 `event_id` 由 `Chr01_INS_1` 改成未声明的 `Chr01_INS_999`。事件表、基因型、序列和坐标全部保留。verify 返回 `passed=True, errors=()`。按事件 ID 连接来源片段和事件表时，该片段已失去归属。

**原因与修改。** 当前代码只在片段的事件 ID 已存在于事件表映射中时比较染色体，对查无此 ID 的行直接跳过。应先要求每条实际输出的插入片段都能解析到一个允许含片段的事件，再比较染色体。用正常 INS、CEN_ISLAND 片段作正对照，同时覆盖未声明 ID 及已存在但染色体不符的 ID。[片段事件引用检查](panflat/verify_qc.py#L2942)

### 第六轮复现脚本

从仓库根目录运行，使用项目测试依赖。以下构建、合并和篡改均位于临时目录中。

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from tests.e2e.helpers import SyntheticInputBuilder, make_complex_seq, run_build
from panflat.verify_qc import verify_build_outputs
from panflat.writers import merge_chromosomes


def build(root, chrom, ref, samples):
    graph = SyntheticInputBuilder(root, chrom=chrom, backbone_prefix="Ref#1#")
    for i, c in enumerate("DLRUX"):
        graph.add_node(chrom + c, make_complex_seq(80, 50 + i))
    graph.set_ref_path("Ref#1#" + chrom, [chrom + c + "+" for c in ref])
    for hap, path in samples.items():
        graph.add_path(hap + "#1#" + chrom, [chrom + c + "+" for c in path])
    inputs = graph.write()
    _, out = run_build(inputs)
    return inputs, out


with TemporaryDirectory() as tmp:
    root = Path(tmp)
    for name, panel in [("single", {"P": "LUUR"}),
                        ("joint", {"P": "LUUR", "F": "LDUUR", "Control": "LUR", "Split": "LUXUR"})]:
        _, out = build(root / name, "Chr01", "LDUR", panel)
        print("W1", name, [(e["type"], out.genotypes[e["event_id"]]) for e in out.sv_rows])

    a, oa = build(root / "c1", "Chr01", "LUR", {"Alt": "LR"})
    b, ob = build(root / "c2", "Chr02", "LUUR", {"Alt": "LUUUR"})
    prefix = root / "merged"
    merge_chromosomes([oa.prefix, ob.prefix], prefix)
    gfa, fa = root / "both.gfa", root / "both.fa"
    second_lines = [s for s in b.gfa_path.read_text().splitlines() if not s.startswith("H\t")]
    gfa.write_text("\n".join(a.gfa_path.read_text().splitlines() + second_lines) + "\n")
    fa.write_text(a.ref_fa_path.read_text() + b.ref_fa_path.read_text())
    sv = Path(str(prefix) + ".sv.tsv")
    original = sv.read_text().splitlines()
    for row in (0, 1, 2):
        lines = original.copy()
        if row:
            cols = lines[row].split("\t")
            cols[0] = "Chr02" if cols[0] == "Chr01" else "Chr01"
            lines[row] = "\t".join(cols)
        sv.write_text("\n".join(lines) + "\n")
        for bp in (None, "Ref#1#"):
            r = verify_build_outputs(prefix, gfa, fa, backbone_prefix=bp, raise_on_error=False)
            print("W2", row, bp, r.passed, r.errors)

    inputs, out = build(root / "ins", "Chr01", "LR", {"Alt": "LUR"})
    pieces = Path(str(out.prefix) + ".inserts.tsv")
    raw = pieces.read_text()
    assert "Chr01_INS_1" in raw
    pieces.write_text(raw.replace("Chr01_INS_1", "Chr01_INS_999"))
    r = verify_build_outputs(out.prefix, inputs.gfa_path, inputs.ref_fa_path,
                             backbone_prefix=inputs.backbone_prefix, raise_on_error=False)
    print("W3", r.passed, r.errors)
```

## 第五轮修复复审（2026-12-11，历史基线）

**U1–U3 的原始反例均通过。仍有一项默认构建的 CNV 漏报、一项输出校验漏检，以及一项裁剪耗时退化。** 审查对象为 `b93588c` 加工作区改动。全量命令 `python -m pytest -q --tb=short -p no:cacheprovider` 得到 **671 passed in 91.56s**。单跑审计专项文件得到 **47 passed in 13.55s**，已包含在全量结果中。

| 检查 | 本轮观察 |
|---|---|
| U1　裁剪与有序匹配 | 原始 n=316、317 均成功构建。专项测试中的整数、字符串、镜像和原始索引断言均通过 |
| U2　等拷贝观测及冲突 | 原例得到 `Ref=2, F=3, H=., P=2`，`n_carrier=1`。另测参考 `L AA E AA R`：有 E 分隔时两个 CNV 位点的 2、3 份可分别分型，丢失 E 且两阵列连成一串时两个位点都返回缺失调用 |
| U3　参考列身份 | 原 INS、CNV 的交换均被拒绝。另将两条染色体以不同单倍型为参考合并，自动识别模式下正常文件通过，分别篡改 Chr01、Chr02 时，校验准确指出对应的 R#1、S#1 参考列 |

### V1 · P1　单拷贝扩增与紧邻插入并存时漏报 CNV

参考 `L D U R`，各节点 80 bp，U 只在参考出现一次。Left 为 `L D X U U R`，Right 为 `L D U U X R`。两者都有相同外锚 D、R，U 的两份在样本中连续同向，扩增量 80 bp，X 是另一段插入。分别单独构建时都只报告 X 的 INS。将两者放在同一构建中也没有 CNV。

| 样本 | 在 D、R 之间的步骤 | 加入纯扩增 F 后，CNV 的实际调用 | 预期 |
|---|---|---:|---:|
| F | U U | 2 | 2 |
| Left | X U U | . | 2 |
| Right | U U X | . | 2 |
| Same | U | 1 | 1 |
| Split | U X U | . | . |

**定位。** Left 的额外 U 进入边界扩增检测，但恢复连续 UU 后，其左邻是 X，外锚紧邻检查使检测提前结束。Right 的终端分支含 `U,X`，在要求分支全为参考节点的检查处退出。若 F 已建立位点，Stage 6d 会把触及边界 U 的这类偏离记为不确定，仍未回收上述两份拷贝。整数与字符串节点得到相同结果。[边界分支筛选](panflat/linearizer.py#L4271) · [阵列紧邻检查](panflat/linearizer.py#L4387) · [已有位点的回查](panflat/linearizer.py#L8886)

**修改与验收。** 在可同位比较的 D、R 外锚之间先定位完整、连续的有向 U 阵列，允许私有插入位于阵列之前或之后，仍需检查阵列是否在该锚对中唯一。发现事件和对已有事件分型都应使用这一判断。仅有 Left、Right 时应报告一条参考区间 `[160,240)` 的 CNV，两个样本均为 2；加入 F 后三者均为 2，`n_carrier=3`。保留 Split 的缺失调用和 X 的插入事件。

### V2 · P2　未知事件染色体会跳过参考列校验

在正常的单染色体构建中，仅将 `sv.tsv` 一条事件的 `chrom` 从 Chr01 改为 NoSuchChrom，保留事件 ID、基因型和所有其他文件。INS、DEL、CNV 的输出均仍通过 verify。继续交换同一事件的参考与 ALT 调用，三个事件类型仍返回 `passed=True, errors=()`，显式和自动识别 backbone 两种模式一致。本例影响损坏文件的验证。

**原因与验收。** 函数依赖行内 `chrom` 查找参考单倍型，仅在查到时才检查参考调用。应对每条事件先确认染色体存在于本次构建的染色体集合，且能解析到对应的参考列。未知染色体本身即可报告错误。验收同时覆盖单改染色体、再交换基因型以及两条合法染色体有不同参考列的正常合并产物。[按染色体查找后的条件判断](panflat/verify_qc.py#L882)

### V3 · 性能　重复过滤与裁剪在稀疏输入上可耗费平方时间

取 n 个不同的有向键，参考中每个键连续出现 2 次，分支中同序出现 3 次，步骤权重均为 1。每轮裁剪后要重新遍历中间区间建集合、过滤和切片，剩余单侧副本阻止裁剪一次跨过相邻的键。每轮只消去常数个键，总工作量为 Θ(n²)。实际候选对数仅为 6n。以下为直接调用函数三次的中位耗时，单位 ms。

| n | 当前有序匹配入口 | 直接调用仓库已有 Fenwick 后端 |
|---:|---:|---:|
| 500 | 7.75 | 1.62 |
| 1,000 | 32.28 | 3.50 |
| 2,000 | 134.19 | 7.51 |
| 4,000 | 493.99 | 16.32 |

两种实现都匹配了全部 2n 个参考步骤。此处测量的是对齐函数耗时。可先统计候选对数，对满足现有预算的中间区间直接使用精确后端，或限制裁剪轮数、在转入后端之前做最后一次键过滤。验收须兼顾此输入的增长趋势与 U1 单侧残留键的正确处理。[反复过滤和裁剪](panflat/linearizer.py#L756) · [当前预算判断位置](panflat/linearizer.py#L819)

### 第五轮复现脚本

在仓库根目录的项目测试环境运行，所有 GFA 和构建输出位于临时目录。

```python
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from panflat.linearizer import _ordered_wlcs_pairs, _fenwick_wlcs_pairs
from panflat.verify_qc import verify_build_outputs
from tests.e2e.helpers import SyntheticInputBuilder, make_complex_seq, run_build


def build(path, ref, samples):
    g = SyntheticInputBuilder(path)
    for i, c in enumerate("DLRUX"):
        g.add_node(c, make_complex_seq(80, 50 + i))
    g.set_ref_path("Ref#1#Chr01", [c + "+" for c in ref])
    for h, text in samples.items():
        g.add_path(h + "#1#Chr01", [c + "+" for c in text])
    inputs = g.write()
    _, out = run_build(inputs)
    return inputs, out


with TemporaryDirectory() as tmp:
    root = Path(tmp)
    samples = {"Left": "LDXUUR", "Right": "LDUUXR"}
    for name, panel in [("pair", samples), ("joint", dict(samples, F="LDUUR", Same="LDUR", Split="LDUXUR"))]:
        _, out = build(root / name, "LDUR", panel)
        print("V1", name, [out.genotypes[e["event_id"]] for e in out.sv_rows if e["type"] == "CNV"])
    for kind, ref, alt in [("INS", "LR", "LUR"), ("DEL", "LUR", "LR"), ("CNV", "LUUR", "LUUUR")]:
        inputs, out = build(root / kind, ref, {"Alt": alt})
        for path in [out.sv_path, out.genotypes_path]:
            lines = path.read_text().splitlines()
            cols = lines[-1].split("\t")
            if path == out.sv_path:
                cols[0] = "NoSuchChrom"
            else:
                cols[1], cols[2] = cols[2], cols[1]
            lines[-1] = "\t".join(cols)
            path.write_text("\n".join(lines) + "\n")
            for bp in (inputs.backbone_prefix, None):
                report = verify_build_outputs(out.prefix, inputs.gfa_path, inputs.ref_fa_path,
                                              backbone_prefix=bp, raise_on_error=False)
                print("V2", kind, path.suffixes[-2], bp, report.passed, report.errors)

for n in (500, 1000, 2000, 4000):
    a = [i for i in range(n) for _ in range(2)]
    b = [i for i in range(n) for _ in range(3)]
    weights = [1] * len(a)
    for fn in (_ordered_wlcs_pairs, _fenwick_wlcs_pairs):
        times = []
        for _ in range(3):
            start = perf_counter()
            pairs = fn(range(len(a)), range(len(b)), a, b, weights)
            times.append(perf_counter() - start)
            assert len(pairs) == len(a) and all(a[i] == b[j] for i, j in pairs)
        print("V3", n, fn.__name__, round(1000 * median(times), 2))
```

## 第四轮修复复审（2026-12-11，历史基线）

**T1–T4 的原始复现均通过。另确认两个影响构建的 P1 问题，以及一个独立的 P2 校验缺口。** 针对仓库工作区执行 `python -m pytest -q --tb=short -p no:cacheprovider`，结果为 **666 passed in 86.46s**。单跑审计专项文件为 **42 passed in 10.45s**，已包含在全量结果中。以下新增用例均通过项目的 CLI 测试助手实际构建。

| 上轮项目 | 本轮独立验证 |
|---|---|
| T1　多样本 CNV 聚合 | 加入 F 后，P、Q 保持 3、4 份。3 份和 4 份 ALT 的携带数分别为 2、1 |
| T2　大重复区有序匹配 | 原例的 447 和 448 次重复均得到正确的 `DEL [80,160)`。另以固定种子 111 生成 5,000 对长度 1–29 的三字符短串，按键赋予 1–19 的权重，游程算法的权值均与逐格动态规划一致，返回的匹配对均为同键且严格单调。该试验检验游程算法，超预算分支仍使用启发式 |
| T3　远端含短 indel 的竞争拷贝 | 主匹配与第二拷贝相距约 10 kb 时，65,536 和 65,537 bp 均保留两个等位型。把第二拷贝移至起点 420 的对照也保留两个 |
| T4　规范整数校验 | 追加 `01` 和 `03` 的原篡改例均被拒绝，诊断包含非规范写法与数值重复 |

### U1 · P1　裁剪后的分支独有节点让大重复区构建中止

参考为 `L X A A (CD)^n R`，样本为 `L Y A A (DC)^n A R`。令 C 的序列为单碱基 C，D 的序列为单碱基 G，其余各为不同的 80 bp 节点。默认 CLI 在 n=316 时成功。n=317 时参考序列仅 1,034 bp，但构建退出码为 1，字符串节点报 `KeyError: ('A', '+')`，将同一张图改用整数节点后报 `KeyError: 1`。

过滤两侧独有的 X、Y 后，前缀 AA 被裁掉。剩余参考只含 C、D，分支仍以 A 结尾。两种重复键产生的候选对数由 199,712 增至 200,978，进入游程预算也不足以处理的贪心分支。权重表只从剩余参考生成，随后代码为分支每个节点查权重，处理末端 A 时抛出异常。[权重表来源](panflat/linearizer.py#L692) · [失败的查表](panflat/linearizer.py#L614)

**修改与验收。** 在裁剪之后按剩余两侧重新求交集，让后端仅接收仍可配对的索引，或传入覆盖两侧节点的真实长度表。若采用过滤方案，应保留原始索引映射，使独有步骤仍能进入差异分析。对 n=316、317 同时检查两套节点表示的退出码和公共匹配顺序，另测分支独有键出现在开头的镜像输入。

### U2 · P1　邻接缺失掩盖了同一单倍型真实的拷贝数冲突

参考为 `L D A A R`，每个节点 80 bp。在 A 的 CNV 位点 `[160,320)`，F 为 `L D A A A R`。P 为 `L A A R`，只缺失 D，仍有完整的两份 A。另给 H 两条 contig，一条为 `L D A A A R`，另一条为 `L A A R`。两条 contig 均完整跨越 L、R，且 A 在参考中只出现在此阵列。

| CNV 输出 | Ref | F | H | P | n_called | n_carrier |
|---|---:|---:|---:|---:|---:|---:|
| 实际 | 2 | 3 | 3 | . | 3 | 2 |
| 按路径计数及冲突规则 | 2 | 3 | . | 2 | 3 | 1 |

**定位与对照。** 部分 CNV 分支以 `detect_canonical_cnv` 同时充当事件检测和样本观察入口，即使把阈值降到 1，等拷贝数也会提前返回。于是 P 和 H 第二条 contig 中的两份 A 都没有登记。最终分型又因 D 缺失无法通过局部锚点回退，H 只余 3 份的观测。仅给 H 第二条 contig 加回 D，两份 A 不动，H 就正确变成冲突调用 `.`。本例的 `n_called` 恰好未变，须核对具体样本列。[部分观察入口](panflat/linearizer.py#L8210) · [等拷贝数返回条件](panflat/normalizer.py#L1853) · [最终分型](panflat/linearizer.py#L8675)

**修改与验收。** 对已经有达标证据的位点，按同一有向周期和外侧路径对应关系收集所有完整阵列的观测，包括 `k=k_ref`。可在聚合后回查，也可在识别部分阵列时保存等拷贝证据。仅有参考拷贝数的证据不应单独触发新事件。分别断言单 contig 的 P 为 2、存在 2/3 冲突的 H 为缺失、两条一致的 3 份 contig 只计一个携带者。

### U3 · P2　交换参考与 ALT 的调用仍可通过 verify

从合法的单 ALT 事件出发，只交换 `genotypes.tsv` 中参考和样本的两个值。INS 从 `Ref=0, Alt=1` 变为 `Ref=1, Alt=0`，CNV 从 `Ref=2, Alt=3` 变为 `Ref=3, Alt=2`。保留表头、事件表及输入 GFA。两次均显式传递原始 backbone 前缀，`verify_build_outputs` 仍返回 `passed=True, errors=()`。这是对损坏输出的漏检，原始两次 build 均给出正常调用。

校验器检查整数、声明、直方图和携带数，但交换操作保持这些量全部不变。项目规范为 CNV 的参考列指定了 `k_ref`。建议将按染色体解析的参考单倍型传入事件表校验，按列名分别断言二元事件及 INS 的参考值为 0、CNV 的参考值为 `k_ref`。覆盖正常输出、交换后的输出和多染色体输出。[计数校验入口](panflat/verify_qc.py#L2699) · [项目的分型约定](panflat_v1_final_revised.md#L374)

### 第四轮独立复现

以下代码从仓库根目录运行，使用项目的测试依赖。所有构建及篡改仅涉及新建的临时目录。

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from tests.e2e.helpers import SyntheticInputBuilder, make_complex_seq, run_build
from panflat.verify_qc import verify_build_outputs


def graph(path, nodes, ref, paths):
    g = SyntheticInputBuilder(path)
    for name, bases in nodes.items():
        g.add_node(name, bases)
    g.set_ref_path("Ref#1#Chr01", [x + "+" for x in ref])
    for name, steps in paths.items():
        g.add_path(name, [x + "+" for x in steps])
    return g.write()


with TemporaryDirectory() as temp:
    root = Path(temp)
    nodes = {c: make_complex_seq(80, 50 + i) for i, c in enumerate("ACDLRXY")}
    nodes.update(C="C", D="G")
    for n in (316, 317):
        inputs = graph(root / str(n), nodes, "LXAA" + "CD" * n + "R",
                       {"Alt#1#Chr01": "LYAA" + "DC" * n + "AR"})
        proc, _ = run_build(inputs, check=False)
        print("U1", n, proc.returncode, proc.stderr.splitlines()[-1])

    nodes = {c: make_complex_seq(80, 50 + i) for i, c in enumerate("ADLR")}
    paths = {"F#1#Chr01": "LDAAAR", "H#1#Chr01_c1": "LDAAAR",
             "H#1#Chr01_c2": "LAAR", "P#1#Chr01": "LAAR"}
    _, out = run_build(graph(root / "conflict", nodes, "LDAAR", paths))
    event = next(e for e in out.sv_rows if e["type"] == "CNV")
    print("U2", out.genotypes[event["event_id"]], event["n_carrier"])

    for kind, ref, alt in [("INS", "LR", "LAR"), ("CNV", "LAAR", "LAAAR")]:
        inputs = graph(root / kind, nodes, ref, {"Alt#1#Chr01": alt})
        _, out = run_build(inputs)
        lines = out.genotypes_path.read_text().splitlines()
        fields = lines[-1].split("\t")
        fields[1], fields[2] = fields[2], fields[1]
        lines[-1] = "\t".join(fields)
        out.genotypes_path.write_text("\n".join(lines) + "\n")
        result = verify_build_outputs(out.prefix, inputs.gfa_path, inputs.ref_fa_path,
                                      backbone_prefix=inputs.backbone_prefix, raise_on_error=False)
        print("U3", kind, result.passed, result.errors)
```

## 第三轮修复复审（2026-12-10，历史基线）

**上轮 R1–R4 的原始反例均已通过。新增输入仍能让默认构建输出错误的 DEL 坐标、漏掉可确定的多样本 CNV 拷贝数，以及错误合并长插入等位型。** 这三项均从真实 CLI 复现。另有一项仅影响损坏文件的校验。以下坐标为 0-based 半开区间。

### 已验证的修复

在 `b93588c` 加当前工作区改动上独立运行 `python -m pytest -q --tb=short -p no:cacheprovider`，得到 **660 passed in 148.00s**。同一环境单跑专项文件得到 **36 passed in 13.40s**，这 36 项已包含在全量结果内。下方 T1–T4 是另外执行的复现实验。

| 检查 | 当前工作区实测 |
|---|---|
| R1 共享节点少一份 | 原例得到 `DEL [80,160)`，`Alt#1=1`。专项回归还检查了整数、字符串节点和串并行结果 |
| R2 无短种子命中的近似匹配 | 原例的 1000、1001 bp 两次均只输出一个等位型，`Short#1=1` |
| R3 近似竞争拷贝 | 原 47/50 bp 错配例在 65,536、65,537 bp 均输出两个等位型，`Short#1=2` |
| R4 重复声明 | 在 65,536 bp 的双等位型输出上把编号 2 改为 1，verify 同时报告重复编号 1 和未声明编号 2 |
| 最小循环旋转 | 双指针实现通过仓库的短串穷举对照。对 `A^(n−1)B` 调用完整周期提取，n 为 1,000、2,000、4,000、8,000 时每次分别约 0.232、0.476、0.941、1.943 ms（7 组，每组 5 次，取组中位数） |

本轮采用修复摘要中明确的部分 CNV 归属规则。若额外的 B 已被计入局部扩增，便不能再用同一份 B 抵消邻接 A 的缺失。下列多样本 CNV 反例使用序列不同的 A、D，拷贝数可以直接从路径读出。

### T1 · P1　加入另一个样本会丢掉已经识别的 CNV 携带者

参考 `L D A A R`，每个节点 80 bp。P 为 `L A A A R`，Q 为 `L A A A A R`，两者都少了 D，在同一参考区间 `[160,320)` 分别有 3、4 份 A。加入 F，路径为 `L D A A A R`。三者均来自完整、同向、双侧锚定的单个 contig。

| 构建中的样本 | F 的调用 | P 的调用 | Q 的调用 | CNV 事件 |
|---|---:|---:|---:|---|
| P、Q | — | 3 | 4 | 声明 3 份、4 份两种 ALT |
| F、P、Q | 3 | . | . | 只声明 3 份，`n_carrier=1, n_called=2`（含参考） |
| F、P、Q 的预期 | 3 | 3 | 4 | 3 份有 2 名携带者，4 份有 1 名，`n_carrier=3, n_called=4` |

**原因。** 跟踪第二次构建时，F 先在锚点组 `(1,4)` 生成完整 CNV，事件键 `(2,4,A+)` 随即进入 `emitted_cnv_keys`。处理组 `(0,4)` 时，P 和 Q 的部分 CNV 均得到同一个键，但“已输出”条件使两条观测都被跳过。DEL 行仍正确地将 P 和 Q 标为携带者，构建内置 verify 也通过。[完整 CNV 提前登记](panflat/linearizer.py#L7490) · [字符串路径跳过新证据](panflat/linearizer.py#L7763) · [整数路径对应判断](panflat/linearizer.py#L7679)

**修改与验收。** 按参考区间及周期收集来自完整、部分、边界检测的所有 contig 观测，在所有锚点组处理完后统一解析冲突、生成 ALT 并计数。去重应使同一位点输出一行，同时保留不同样本的证据。验收时比较上表前后两次构建，检查新增 F 不改变 P、Q 旧调用，且两种 ALT 的计数分别为 2 和 1。

### T2 · P1　配对数过限时，DEL 从第一个 A 错移到最后一个 A

令 C 为 1 bp，其余节点均为不同的 80 bp 序列。两条路径分别为 `L A B A C^n B A B R` 和 `L B A C^n B A B Z R`。样本在 C 串左边少了第一个 A，右边完整保留 `B A B`，并在 R 前增加 Z。因此 DEL 应始终为 `[80,160)`。仅给两条路径同步增加一份 C，得到以下结果。

| n | 实际 DEL | 右端 INS | 判读 |
|---:|---|---|---|
| 447 | `[80,160)` | 1007 | 与路径一致 |
| 448 | `[848,928)` | 1008 | 错删右侧 `B A B` 中间的 A |

整数节点和字符串节点的端到端结果一致。两个 A 之间隔着 B 及 C 串，无法通过等价断点平移把右侧缺失解释成同一条样本路径。

**原因与修改。** 剩余配对超过 200,000 后，代码按节点分别将参考和分支出现位置依次配对，忽略不同节点间的先后关系。C 自身的候选配对数就从 199,809 增至 200,704；降级算法用右侧的 A 填补左侧的 A，留下了错误的参考缺口。可先按连续重复串压缩，在两边相同的 C 串上分割子问题，或使用保持全局顺序的内存受限对齐。若只能确定净损失，不能把无序计数推断出的坐标当作已定位缺失。验收须断言两组的精确坐标和从参考重放编辑得到的步骤序列，只比较 DEL 数量与长度无法捕获此错。[降级路径](panflat/linearizer.py#L537)

### T3 · P2　远端含内部插入的第二拷贝仍在 65,537 bp 被合并

用默认参数构造 60 bp 查询 Q。长目标在 100 处含完整 Q，在 10,000 处含第二份 Q，两段各 30 bp 的 Q 之间插入 35 bp。竞争拷贝位于 `[10000,10095)`，35 bp 小于默认 `min_sv_len=50`。在不改动这两个位置的条件下，仅给目标末端增加 1 bp：

| 目标长度 | 竞争拷贝起点 | CLI 等位型数 | Short 基因型 |
|---:|---:|---:|---:|
| 65,536 | 10,000 | 2 | 2 |
| 65,537 | 10,000 | 1 | 1 |
| 65,537 | 420（位置对照） | 2 | 2 |

**原因与修改。** 全目标唯一性算法还有一项专门识别“第二份含短 indel”的双臂检查。分块实现仅在主命中周围运行完整判据，对远端只检查整段探针的编辑距离。60 bp 核的阈值为 12，35 bp 内部插入超出此界，但两侧均是 30 bp 精确匹配。增大分块重叠长度无法补全缺失的判据。建议在远端分块也定位两端短臂并验证候选区间；确保同一候选跨块时只计算一次。验收应同时包含上表三例、只含一个 Q 的阳性合并对照及远端反向拷贝。[远端探针与阈值](panflat/repeat_guard.py#L1567) · [完整唯一性算法的第二拷贝检查](panflat/edlib_similarity.py#L5107)

### T4 · P3　校验器把同一个整数的不同写法当作独立声明

在合法单 ALT 的 INS 上追加 `01:len=80,src=F#1,n=0`，保留原来的编号 1 和所有基因型，verify 返回 `passed=True, errors=()`。CNV 上同样可以保留原 `k_alt=3`，以新的展示编号追加 `n=0,k_alt=03` 对应的完整条目，校验也通过。正常构建会写出规范整数。影响集中在复核经过编辑或由其他程序生成的表时。

解析器接受一串数字，随后按字符串比较编号和拷贝数。建议在解析时统一要求规范十进制写法，或转成整数后再检查唯一性、参考值及基因型引用。保留唯一 ALT 合法的零携带声明。验收时分别覆盖 `1/01`、`3/03` 及合法的不同整数。[编号比较](panflat/verify_qc.py#L699) · [CNV 拷贝数比较](panflat/verify_qc.py#L735)

### 第三轮复现脚本

从仓库根目录使用项目测试环境运行。该脚本使用默认 CLI，所有输入和输出位于临时目录。

```python
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from panflat.verify_qc import verify_build_outputs
from tests.e2e.helpers import SyntheticInputBuilder, make_complex_seq as seq, run_build


def build(path, nodes, ref, samples):
    graph = SyntheticInputBuilder(path)
    for name, bases in nodes.items():
        graph.add_node(name, bases)
    graph.set_ref_path("Ref#1#Chr01", [x + "+" for x in ref])
    for name, steps in samples.items():
        graph.add_path(name + "#1#Chr01", [x + "+" for x in steps])
    inputs = graph.write()
    _, out = run_build(inputs)
    print(path.name, [(e["type"], e["ref_start"], e["ref_end"], e["alleles"],
                       out.genotypes[e["event_id"]]) for e in out.sv_rows])
    return inputs, out


with TemporaryDirectory() as tmp:
    root = Path(tmp)
    nodes = {c: seq(80, 50 + i) for i, c in enumerate("ADLR")}
    carriers = {"P": "LAAAR", "Q": "LAAAAR"}
    build(root / "T1-PQ", nodes, "LDAAR", carriers)
    build(root / "T1-FPQ", nodes, "LDAAR", {"F": "LDAAAR", **carriers})

    nodes = {c: seq(80, 50 + i) for i, c in enumerate("ABCLRZ")}
    nodes["C"] = seq(1, 20)
    for n in (447, 448):
        mid = "ABA" + "C" * n + "BAB"
        build(root / f"T2-{n}", nodes, "L" + mid + "R", {"Alt": "L" + mid[1:] + "ZR"})

    q = seq(60, 110)
    second = q[:30] + seq(35, 305) + q[30:]
    flank = "".join(random.Random(45).choices("ACGT", k=66500))
    for pos, length in [(10000, 65536), (10000, 65537), (420, 65537)]:
        t = flank[:100] + q + flank[160:pos] + second + flank[pos + len(second):]
        nodes = {"A": seq(180, 611), "B": seq(180, 612), "X": t[:length], "Q": q}
        build(root / f"T3-{pos}-{length}", nodes, "AB", {"Long": "AXB", "Short": "AQB"})

    nodes = {c: seq(80, 50 + i) for i, c in enumerate("ALR")}
    for kind, ref, alt in [("INS", "LR", "LAR"), ("CNV", "LAAR", "LAAAR")]:
        inputs, out = build(root / ("T4-" + kind), nodes, ref, {"F": alt})
        orig = out.sv_rows[0]["alleles"]
        dup = orig.replace(",n=1", ",n=0")
        if kind == "INS":
            dup = dup.replace("1:len=", "01:len=")
        else:
            dup = dup.replace("1:len=", "2:len=").replace("k_alt=3", "k_alt=03")
        out.sv_path.write_text(out.sv_path.read_text().replace(orig, orig + ";" + dup))
        rep = verify_build_outputs(out.prefix, inputs.gfa_path, inputs.ref_fa_path,
                                   backbone_prefix=inputs.backbone_prefix, raise_on_error=False)
        print("T4", kind, rep.passed, rep.errors)
```

## 第二轮修复复审（2026-12-10，历史基线）

**上轮五个反例的回归已通过。本轮还确认一项 DEL 漏报、两项会改变基因型的聚类边界问题，以及一项校验漏检。** 审查对象为 `b93588c` 加本地改动。独立运行专项测试得到 **30 passed in 7.31s**，运行完整套件得到 **654 passed in 139.86s**，全量数字包含这 30 项。以下新增反例使用仓库的 GFA 生成器和真实 `panflat build` 入口。它们也解释了为什么通过现有套件后仍能产生错误事件表。

| 上轮修复项 | 当前证据 |
|---|---|
| 共享 B 抵消仅存在于参考的 A | A 放在重复区左端或右端的 80 bp DEL 回归均通过；两侧都含有 A 但拷贝数减少时另见 R1 |
| 复合周期的 1→2 扩增 | AAB、ABA 单份对完整双份的回归通过 |
| 1000/1001 bp 的近似竞争位点 | 200 bp 查询的正向、反向竞争位点回归通过；更短查询的两个独立边界见 R2、R3 |
| 来源名称含分号 | 常规等位型和 CNV 的构建、复核用例通过；等位型编号的完整性另见 R4 |
| 位置参数兼容性 | 旧位置参数构造的 `BuildConfig.sec_backbone` 通过断言；源码中 `ClusterRepresentative.short_aligner` 已排在原有字段之后 |

### R1 · P1　两侧仍有同一节点时，少一份可定位的拷贝会漏报

参考为 `L A B C A C B R`，样本为 `L B C A C B R`。各节点由不同种子生成，均为 80 bp。两侧锚定且方向一致，删除参考的第一个 A 即得到完整样本。保留第二个 A 的位置由 B、C 的顺序确定。默认 CLI 的 `sv.tsv` 没有任何事件，预期为参考 `[80,160)` 的 DEL，`Alt#1=1`。这也出现在 `L A B A B R → L B A B R`，以及 `L A A B B R → L A B B R`，最后一例中被删 A 的两份之间有断点歧义。

**原因与修改落点。** Stage 6c 通过节点 ID 是否在分支中出现来生成原始 DEL 候选。分支中剩余的一个 A 足以把参考的两个 A 都标为共享。两个切片又没有可解释整个变化的共同串联周期，于是既无 DEL 候选也无 CNV。即使只改后面的同源比对，也无法找回未进入候选集的区间。另外，占用区间函数目前会把共享 ID 的全部参考副本加入已用集合。建议在两个代码路径中都先按方向和顺序建立步骤实例的一对一对应，再从未配对的参考实例生成候选并执行同源扣减。对于可由完整周期解释的收缩，仍优先输出已有 CNV。验收时同时检查上述唯一定位的 DEL、`ABAB → AB` 的单条 CNV 和双侧等长等序列替换的零 DEL。[整数路径](panflat/linearizer.py#L7517) · [字符串路径](panflat/linearizer.py#L7619) · [参考副本占用](panflat/linearizer.py#L442)

### R2 · P2　40 bp 单一近似匹配在 1001 bp 被拆成两个等位型

使用 `--min-sv-len 20`，短等位型 Q 长 40 bp，长等位型在 `[100,140)` 含有一份 39/40 匹配。目标仅在远端从 1000 bp 延长至 1001 bp。默认相似度阈值下，前者输出一条等位型、`Short#1=1`，后者输出两条、`Short#1=2`。两个匹配区间的序列完全相同。这个错误会多报一个插入等位型。

**原因与修改落点。** 短目标走 edlib。长目标在 asm20 和短种子均未报告正向命中、同时查询又不完全等于目标子串时，提前返回失败，未进入局部 edlib 验证。建议在这个分支对短查询补充有界编辑距离的候选搜索，并沿用相同的唯一性、方向、覆盖度和局部一致性规则。用同一条 39/40 匹配对比 1000 和 1001 bp，同时保留存在第二个竞争位点时两边均拒绝合并的对照。[无种子命中时的返回](panflat/repeat_guard.py#L1472)

### R3 · P2　65,536 bp 以后的近似第二拷贝可能被忽略

使用默认参数。目标含一份完整的 50 bp Q 和一份相隔 270 bp、匹配 47/50 bp 的竞争拷贝。固定两份序列及左右上下文，仅在远端增加 1 bp。长度为 65,536 时输出两个等位型，`Long#1=1, Short#1=2`；65,537 时输出一个等位型，两个样本均为 1。第二处匹配在两次构建中都位于 `[420,470)`。这个错误会合并带有歧义匹配的等位型，方向与 R2 相反。

**原因与修改落点。** 全目标 edlib 竞争位点校验仅在 `len_r <= 65_536` 时执行。超过上限后，短种子未返回竞争位点就可以接受主匹配。建议保留资源上限，通过带重叠的分块扫描或有界编辑距离搜索核对其余目标区间；应合并跨块的同一命中，并覆盖反向匹配。验收时对 65,535、65,536、65,537 和跨分块的竞争位点做同一组断言，再用只含一个匹配的长目标检验是否过度拒绝。[全目标校验的长度门槛](panflat/repeat_guard.py#L1658)

### R4 · P2　重复等位型编号能让损坏的事件表通过 verify

从 R2 的 1001 bp 构建取得一条有两个等位型的 INS。基因型分别为 0、1、2，两个 ALT 的 `n` 各为 1。在 `sv.tsv` 中仅将第二个条目的编号从 2 改为 1。现在编号 1 声明了两次，样本使用的编号 2 无对应定义。调用 `verify_build_outputs` 实际得到 `passed=True, errors=()`。这项缺陷影响校验器发现错表的能力。

**原因与修改落点。** 校验逐条使用编号查询携带数。两个编号 1 的条目都命中同一个样本，两次累加仍碰巧等于 `n_carrier=2`。建议先验证声明编号唯一，并检查每个非参考、非缺失的样本调用都能解析到一个声明；随后比较每个编号的实际计数。保留已声明但因 contig 冲突而携带数为 0 的合法情况。CNV 的基因型使用拷贝数，应分别核对展示编号唯一及 `k_alt` 到调用的映射。验收时用有效输出、上述单字符篡改、缺少某个已用编号及合法零携带四种输入。[逐条计数与总计](panflat/verify_qc.py#L734)

### 周期提取的复杂度

KMP 前缀计算为 O(n)。完整的 `_extract_primitive_period` 还会调用 `canonical_rotation`。以 `A` 重复 n−1 次后接一个 `B` 为输入，原始单元长度为 n，有 n−1 个并列的最小起点。当前实现为每个起点创建长度 n 的旋转元组，最坏耗时为 Θ(n²)。本机单次调用在 n 为 1,000、2,000、4,000、8,000 时分别约为 0.004、0.018、0.080、0.347 秒，返回的周期均正确。如果要保证完整提取为 O(n)，可以对有向 token 使用线性最小旋转算法，最后只构造一次输出元组。回归可用现有实现作短串穷举对照，并对上述长串测增长趋势。[最小旋转](panflat/normalizer.py#L1709) · [单份复合单元的返回路径](panflat/normalizer.py#L1747)

### 复现本轮四项正确性问题

在仓库根目录、已安装项目测试依赖的 Python 中执行以下代码。所有构建和篡改均位于新建的临时目录。输出中的等位型编号为各次构建实际写出的值。

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from panflat.verify_qc import verify_build_outputs
from tests.e2e.helpers import SyntheticInputBuilder, make_complex_seq as seq, run_build


def build(root, nodes, ref, samples, args=()):
    graph = SyntheticInputBuilder(root)
    for name, bases in nodes.items():
        graph.add_node(name, bases)
    graph.set_ref_path("Ref#1#Chr01", [n + "+" for n in ref])
    for hap, path in samples.items():
        graph.add_path(hap + "#1#Chr01", [n + "+" for n in path])
    inputs = graph.write()
    _, out = run_build(inputs, args)
    return inputs, out


def mutate(q, positions):
    bases = list(q)
    for i in positions:
        bases[i] = "C" if bases[i] == "A" else "A"
    return "".join(bases)


with TemporaryDirectory() as d:
    root = Path(d)
    nodes = {c: seq(80, 50 + i) for i, c in enumerate("ABCLR")}
    _, out = build(root / "deletion", nodes, "LABCACBR", {"Alt": "LBCACBR"})
    print("R1", out.sv_rows)

    for size, edits, lengths, args in [
        (40, [20], [1000, 1001], ["--min-sv-len", "20"]),
        (50, [12, 25, 37], [65536, 65537], []),
    ]:
        q = seq(size, 110)
        second = mutate(q, edits)
        if size == 40:
            target = seq(100, 44) + second + seq(1100, 46)
        else:
            target = seq(100, 44) + q + seq(270, 45) + second + seq(66000, 46)
        for length in lengths:
            data = {"A": seq(180, 611), "B": seq(180, 612), "X": target[:length], "Q": q}
            inputs, out = build(root / str(length), data, "AB",
                                {"Long": "AXB", "Short": "AQB"}, args)
            print(length, out.sv_rows[0]["alleles"], out.genotypes)
            if length == 65_536:
                table = out.sv_path.read_text()
                assert ";2:len=" in table
                out.sv_path.write_text(table.replace(";2:len=", ";1:len="))
                result = verify_build_outputs(
                    out.prefix, inputs.gfa_path, inputs.ref_fa_path,
                    backbone_prefix=inputs.backbone_prefix, raise_on_error=False,
                )
                print("R4", result.passed, result.errors)
```

## 第一轮修复后的工作区复审（历史基线）

2026-12-10，在 `b93588c` 上叠加当前工作区的修复后独立重跑。专项测试 24 项通过（4.86 秒），完整套件 648 项通过（132.50 秒），原附录的复现脚本也已重跑。下列反例来自另外构造的输入。本文从「修复前基线」开始记录的是修改前的观测，原始行号也对应修改前的源码。

### P1　同源序列覆盖可以抵消一份真实缺失

参考路径为 `L A B B R`，样本为 `L B B R`。A 和 B 的节点 ID 不同，二者均为同一段 80 bp 序列。参考在两锚间有三份，样本只有两份。默认 CLI 输出零个事件。将 A 移到最后，参考改成 `L B B A R`，同一样本就得到 80 bp DEL。复制单元长度取 60、80、140、250 bp，均出现同样的方向差异。

样本的两个 B 在节点比较中已经使参考 B 得到保留。后续把整个样本分支与整个参考区间比对，80 bp 例中覆盖函数给出相对区间 `[0,160)`。原始 DEL 候选 A 为 `[0,80)`，相减后消失。比对命中之间虽已限制一对一，节点证据和序列证据之间却重复使用了同一份样本碱基。建议先确定共享步骤的一对一占用，再匹配剩余片段，或统一求有序的一对一映射。回归须同时覆盖 A 在重复区两端的情况，以及原有等长等序列替换。纯序列对相同副本的精确断点存在歧义，但缺失一份的净长度可由输入直接确定。[覆盖计算与扣减](panflat/linearizer.py#L7608)

### P1　单份复合重复单元的串联扩增仍会漏报

用 80 bp 节点构造 `L A A B R → L A A B A A B R`，两侧有唯一外锚，扩增量为 240 bp，默认 CLI 没有生成 CNV。将重复单元循环移位为 ABA 后，CLI 能正确检出 1→2。跟踪边界检测器发现，它确实提取到了完整的参考切片 AAB，但对单份 AAB 调用 `_extract_full_period` 返回空值，因为其中含有局部 AA。多份 AAB 的 KMP 修复在这一分支尚无机会参与。

建议先从多份一侧取得完整原始周期，再按外锚、方向、长度与周期比较单份一侧。保留对混合、不完整尾部的拒绝规则。验收时同时比较 AAB、ABA、BAA 的 1→2 和 2→3，另测不完整第二份的阴性对照。[提前跳过参考切片](panflat/linearizer.py#L3708) · [单份序列的局部串联排除](panflat/normalizer.py#L1774)

### P2　近似第二拷贝会使短查询跨 1000 bp 分界改变等位型

用项目测试函数 `make_complex_seq(200, seed=110)` 构造 Q，复制 Q 后把 0-based 第 100 位改为 A（原为 A 时改为 C）。依次拼接固定种子生成的 100 bp 前缀（44）、Q、270 bp 间隔（45）、带一个错配的 Q、末端序列（46）。同一插入槽分别放入短候选 Q 和长候选的前 1000 或 1001 bp。两个匹配位置均完整保留。实际在 1000 bp 时得到两个等位型，在 1001 bp 时合并成一个。单独运行 asm20，两种长度都只报告了完全匹配的位置 `[100,300)`。

当 asm20 恰好返回一条命中时，长目标分支仅检查另外的完全相同或完全反向互补副本，遗漏了匹配 199/200 个碱基的竞争位置。建议在接受单命中之前也验证竞争性近似位置，并复用短目标分支的唯一性规则。加入正向和反向近似第二拷贝，以及真正只有一个匹配位置的对照。[长目标的唯一性判断](panflat/repeat_guard.py#L1551)

### P2　合法来源名称中的分号导致 build 最后一步失败

将一个正常 DEL 携带样本命名为 `Alt;sp#1#Chr01`。当前 GFA 解析器接受该路径，构建写出产物，内置 verify 在解析 `src=Alt;sp#1` 时沿分号切开来源名，随后报出 `allele '1' missing n=... in sv.tsv` 并返回失败。建议在写入结构化字段时对来源值定义可逆转义，验证和读取端使用同一规则；对原有无特殊字符的文件做兼容测试。增测真实分隔符、转义符本身和同一行含两个等位型的情况。[PanSN 路径解析](panflat/gfa_io.py#L447) · [验证器的字段拆分](panflat/verify_qc.py#L590)

### P2　BuildConfig 旧位置参数绑定到了新字段

旧调用 `BuildConfig('g', 'r', 'Ref', 'o', None, 50, 500000, 0.95, 0.70, 'longest')` 的最后一项表示 `sec_backbone`。当前构造结果为 `cluster_cov='longest'` 和 `sec_backbone='support'`，配置校验抛出类型错误。建议把新增字段追加到原位置参数的末尾，或仅将这个新增字段设为 keyword-only，并增加旧调用签名的回归断言。[字段顺序](panflat/models.py#L411)

## 修复前基线

审计日期为 2026-12-10，代码基线为 `b93588c`。**建议先修复 DEL 的参考覆盖判定，再修复 CNV 的全段周期识别和单拷贝扩增检测。** 在默认参数下，这三处分别造成了 200 bp 假缺失、90 bp 扩增漏报、80 bp 扩增漏报。三个样例的路径和碱基都已知，可以直接写出预期事件与基因型。

本报告依据当前项目源码、测试和合成输入。下表的 P1 表示已复现的事件误报或漏报，P2 表示特定输入或调用方式下的等位型、统计、坐标、注释或接口问题。优先级依据输出影响，真实数据中的发生频率尚未测量。

| 编号 | 优先级 | 触发条件 | 直接可见的影响 |
|---|---|---|---|
| 1 | P1 | 两个节点 ID 不同，序列逐碱基相同 | 样本被标为 200 bp DEL 携带者 |
| 2 | P1 | 唯一参考节点 U 在样本中相邻出现两次 | 80 bp 的 1→2 CNV 消失，反方向构建能检出 |
| 3 | P1 | 完整周期 AAB 自身以 AA 开头 | 两份 AAB 增至三份，CNV 表项缺失 |
| 4 | P2 | 120 bp 短候选唯一匹配长代表，代表末端增加 1 bp | 1000 与 1001 bp 两侧得到不同等位型数 |
| 5 | P2 | 同一单倍型的两条 contig 对 DEL 给出冲突证据 | 同一行同时出现等位型支持数 1、携带数 0 |
| 6 | P2 | 参考 W walk 起点非零，着丝粒使用虚拟边界 | 源区间落到 W walk 范围之外 |
| 7 | P2 | 插入落在无子项的 promoter 内 | 坐标投影正确，功能标签误报内含子插入 |
| 8 | P2 | 串行模式复用已加载的整数节点图 | 第一次运行清空输入路径，第二次运行报错 |
| 9 | P2 | 显式传入合法的 `--cluster-cov` | 参数得到校验，但没有传给聚类代码 |

## 审计方法与判断边界

实测环境为 Python 3.11.15、NumPy 2.4.6、edlib 1.3.9.post1、mappy 2.31、pytest 9.2.0。除特别说明，使用默认 `min_sv_len=50`、`threads=1`、`dedup_mode=off`。文中的参考与源路径区间使用 0-based 半开坐标。GFF3 输入输出保留 1-based 闭区间。路径图例中每个字母代表一个节点，顺序对应访问顺序，默认方向为正。

| 检查 | 实测结果 | 能支持的判断 |
|---|---|---|
| 项目现有测试 | 624 项全部通过，耗时 127.53 秒 | 当前基线满足已编写的断言。端到端测试助手含另一台机器的绝对路径，运行时将其指向本地项目根目录 |
| 加权 LIS 核心 | 2,000 个固定种子的小用例，长度 1–8，每例穷举所有严格递增子序列 | 在这些用例中，Fenwick 实现选出的最大总权重和并列时的索引序列均与穷举一致 |
| 重复屏蔽窗口 | 190 个窗口，对纯 ACGT 的规范化 15-mer 逐个计数 | 这些窗口的状态与单例比例均与独立计数一致 |
| 事件真值与构建不变量 | 对第 1、3、5 项的错误输出另行运行 `verify`，均返回 0 | 参考可重建、插入片段可溯源和坐标链通过检查时，事件表仍可能有错。新增测试须直接核对事件与基因型 |

控制实验定位到了算法层次。例如第 2 项的加权 LIS 可以选出一条符合定义的主链，拷贝数仍会在下一步取锚间开区间时丢失。仅调整 LIS 的并列规则不足以修复该问题。[加权 LIS 实现](panflat/normalizer.py#L921) · [构建后的验证入口](panflat/cli.py#L307) · [测试助手的路径设置](tests/e2e/helpers.py#L25)

## 1　相同序列被调用为整段缺失

**复现与真值。** 参考为 `A B C`，样本为 `A X C`。两端节点各 80 bp，`seq(B) == seq(X)`，均为 200 bp。两条完整路径拼出的 360 bp 逐位相同。按序列定义的结构变异真值为空。

| 实际文件 | 关键字段 |
|---|---|
| `sv.tsv` | `DEL [80,280)`，`1:len=200,src=Alt#1,n=1`，`n_carrier=1` |
| `genotypes.tsv` | `Ref#1=0`，`Alt#1=1` |

**代码因果。** 主链给出相同的 A、C 两端锚点。DEL 调用通过节点 ID 的交集判断中间缺失区间。在字符串分支中，`{B} ∩ {X}` 为空，程序把整个参考区间加入 `del_intervals`。整数快速分支对绝对节点编码做同样的交集。默认流程已有 `rep0_backbone_matched_contigs` 记录候选与当前参考区间的匹配证据，但这一判定没有进入 DEL 分支。字符串与整数 ID 分别在 `off`、`ref`、`pan` 三种去重模式下各跑一次，六次均得到同一假缺失。[参考匹配判定](panflat/linearizer.py#L4166) · [记录匹配结果](panflat/linearizer.py#L4410) · [整数 DEL 分支](panflat/linearizer.py#L7009) · [字符串 DEL 分支](panflat/linearizer.py#L7110)

**修改落点。** 对当前单倍型、当前 contig、当前锚对分别保留“原始分支覆盖了哪些参考碱基”的证据。对于这个最小例，可以用两锚之间原始拼接序列的等长精确相等判定消除整段 DEL，按需计算以控制开销。如果要进一步支持部分替换，须将对齐中实际覆盖的参考区间与待报 DEL 求差，再对连续剩余区间应用长度阈值。全参考去重可能先移除候选，故不能只依赖通过筛选后留下的候选。全基因组其他位置的一次匹配也不足以证明此位点被覆盖。

**回归验收。** 六种组合均无 DEL 或 INS。同一个多样本图中再加入 `A C` 的真实缺失者，必须仍有一条 `[80,280)` DEL，真实缺失者为 1，等序列替换者为 0。另测含一段真实缺失、其余部分仍匹配参考的分支，防止用“见到任一匹配即跳过整组”消除真实事件。现有 rep0 替换测试核对了 pan 序列和 INS 数量，可在同处补上 DEL 断言。[现有替换测试](tests/unit/test_m3_linearizer.py#L1652)

## 2　主链锚点吸收单拷贝扩增的一份

**复现与真值。** L、R 各 100 bp，U 长 80 bp。下面的三个构建仅改变参考和样本的 U 拷贝数。

| 参考 → 样本 | 当前 `build` | 按拷贝数的预期 |
|---|---|---|
| `L U R → L U U R` | 事件表为空 | 一条 CNV，参考区间 `[100,180)`，拷贝数 1→2 |
| `L U U R → L U R` | 一条 CNV，2→1 | 与预期一致 |
| `L U U R → L U U U R` | 一条 CNV，2→3 | 与预期一致 |

**代码因果。** 单份 U 在参考中是唯一锚点。主链选中一个 U 后，另一份 U 位于相邻锚点之间，其对应的参考开区间为空。`if b_slice_steps` 跳过 CNV 检测，而额外的 U 已是参考节点，也不会成为普通新序列插入。现有单元测试直接把单份和多份重复单元传给 CNV 检测器，能验证检测器支持一份，却覆盖不到上游构造区间的这一步。[锚点投影](panflat/normalizer.py#L166) · [CNV 分支入口](panflat/linearizer.py#L6876) · [单份对多份的函数测试](tests/unit/test_m2_normalizer_centromere.py#L1027)

**修改落点。** 在候选偏离区间追踪原始路径位置。若相邻锚点之间重新访问边界上的同向节点或节点串，局部扩展比较区间，把参考中的那一份与样本连续副本一起送入周期检测。要求方向、邻接、外侧锚点和串联区间一致。由跨越整个串联区间的单倍型证据支持事件，按规范化后的参考区间和重复单元去重。单纯去掉 `if b_slice_steps` 仍会把空参考传给检测器。

**回归验收。** 三行表格一起断言事件数、坐标、`k_ref/k_alt` 和样本基因型。将 U 改为 49 bp 时，新增一份低于默认阈值。改为 50 bp 时应检出。另加分散在远端的 U 和反向 U，防止把异位复制或倒位调用为同向串联扩增。

## 3　周期检测在局部短周期处提前退出

**复现与真值。** 两侧唯一锚点各 90 bp，A、B 各 30 bp。参考中间为 `A A B A A B`，样本为 `A A B A A B A A B`。最短完整重复单元为三个有向步骤 `A+ A+ B+`。参考区间为 `[90,270)`，真实拷贝变化 2→3，长度差 90 bp。实际 `sv.tsv` 只有表头。

**代码因果。** `_extract_full_period` 找到满足“前两块一样”的第一个候选周期就停止搜索。开头的 AA 让候选长度变成 1。第三个 token 为 B，长度 1 的周期无法铺满全段，于是函数立即返回 `None`。这个反例有充足的外侧锚点，失败发生在周期函数内部。用于判断是否跳过局部重新锚定的 `_shares_canonical_tandem_unit` 也调用同一函数。[周期选择与提前返回](panflat/normalizer.py#L1745) · [CNV 检测器](panflat/normalizer.py#L1789) · [重新锚定前的判定](panflat/linearizer.py#L320)

**修改落点。** 先在整个有向 token 数组上计算前缀函数 `π`。对长度 `n > 0` 的数组取 `p = n - π[n-1]`。当 `p < n` 且 `n % p == 0` 时，返回前 `p` 个 token 的规范旋转和 `n // p`。该步骤的时间、额外空间均为 O(n)。继续保留原有 partial step 排除规则和正反向区分。没有整段周期时，还需执行项目对单份、混合重复和不完整尾部的判定，直接把所有非周期序列视作一份会改变原语义。这个修改针对 CNV 检测，串联折叠函数有独立的“从左到右贪心保留副本”契约。

**回归验收。** 函数层分别得到 `(AAB,2)`、`(AAB,3)`，CLI 层得到一条 2→3 CNV。同时覆盖循环移位后仍等价的重复单元、同一长度但节点方向不同的单元，以及末尾多一个 A 的不完整单元。优先修复第 3 项再实现第 2 项，可复用同一个完整周期判据。

## 4　1000 bp 分界改变等位型聚类

**复现。** 同一插入位点有长、短两个单倍型。长序列为固定种子生成的 `T`，短序列为 `T[400:520]`。比较长代表取 `T[:1000]` 或 `T[:1001]` 的两次构建。短序列在两个目标中的正向完全匹配都恰好出现一次。

| 长代表 | Short 的 INS 基因型 | 等位型数 | pan 总长 |
|---|---|---|---|
| 1000 bp | 1，与 Long 同组 | 1 | 1360 bp |
| 1001 bp | 2 | 2 | 1581 bp |

**代码因果。** 双方长度均不超过 1000 bp 时调用 edlib。任一方超过阈值即切换为 `mappy.Aligner(preset="asm20")`，要求恰有一个命中。对这个 120 bp 查询单独调用 asm20，在两个目标上都返回零命中。后一次构建因此将短样本分配给另一个等位型，pan 中多出 120 bp 短代表和 100 bp 间隔，加上长代表末端的 1 bp，合计差 221 bp。[分支阈值](panflat/edlib_similarity.py#L13) · [命中计数与聚类判定](panflat/repeat_guard.py#L1395) · [代表间聚类调用者](panflat/linearizer.py#L2666)

**先确定验收语义。** 如果默认聚类接受短候选完全包含于长代表，两侧都应合并。如果产品要求候选和代表长度均得到充分覆盖，两侧都应分开。两种定义都要求这个用例在分界两侧得到一致结果。第 9 项的覆盖率定义会决定这对样本应归入哪一类。

**修改落点与回归。** 将聚类的覆盖率、同一性、方向和唯一性条件与提名候选位置所用的比对器区分开。对短查询、长目标、asm20 零命中的情况，可先处理全长精确包含这一特例，对正向、反向和多个位置执行相同的歧义检查。若再支持带错配的短查询，可对候选局部窗口做有界对齐，并保持全目标的多命中检查。避免把任一短查询直接拿去与整条超长目标做无界动态规划。新增 999/1000/1001 bp 三组对照，再各测唯一正向、两个同向副本、反向竞争、带一个错配四种输入。

## 5　冲突基因型与等位型支持数使用了不同的计数对象

**复现。** 同一单倍型 `Alt#1` 有两条 W contig。一条走 `A C`，另一条走 `A B C`。B 长 70 bp，两条都覆盖外侧锚点。程序将冲突基因型写为 `.`，参考基因型为 `0`。实际 DEL 行还有 `alleles=1:len=70,src=Alt#1,n=1`、`n_carrier=0`、`n_called=1`。

**代码因果。** `_resolve_haplotype_genotypes` 正确地将矛盾调用折叠为缺失值。DEL 分支随后发现已定型携带者集合为空，便从原始 contig 证据重建名单，使用该名单的长度填入 `n`。`n_carrier` 仍按最终基因型计算。INV、LARGE_JUMP、DUP_TRA 及全段和局部 CNV 也存在类似回退，须分别用对应的等位型语义验证。[冲突合并](panflat/linearizer.py#L4578) · [DEL 回退](panflat/linearizer.py#L7220) · [全段 CNV 回退](panflat/linearizer.py#L6933) · [INS 的来源与计数处理](panflat/linearizer.py#L7499)

**修改与验收。** 单独选择能提供序列或事件证据的 `src` 示例。由最终非缺失基因型计算各等位型的 `n`。如果保留仅有冲突证据的事件行，本例应保留 `Alt#1=.`、`n_called=1`，并写 `n=0`、`n_carrier=0`。增加同型两条 contig 后也只计一个单倍型。对 CNV 按每个样本的拷贝数与 `k_ref` 比较，例如参考拷贝数为 2 时，基因型 1 属于变异携带者。建议给 `verify` 增加按事件类型交叉核对 `sv.tsv` 和 `genotypes.tsv` 的检查。

## 6　着丝粒参考 W 路径的源坐标少加了起始偏移

**复现。** 参考为 `Ref#1#Chr01:1000-1280`，三个节点长 100、80、100 bp。输入 BED 为 `[0,80)`，扩大到节点边界后本地参考区间为 `[0,100)`，左侧锚点是 `VIRTUAL_START`。参考单倍型在 `centromere.tsv` 中实际写出 `src_start=0, src_end=100`。对这一条 W walk，正确值为 `1000,1100`。`ref_start/ref_end` 仍应为 `0,100`。

**代码因果与修改。** 参考单倍型在缺任一侧真实锚点时走专用分支。该分支已经取出 `inner_provenance`，填源坐标时却直接使用 `reg.ref_start/end`。正常双锚点分支通过 `_prov_min_start_max_end(inner_prov)` 得到原始路径区间。可复用已有处理，并为允许的空切片显式推导源边界。仅修改源坐标赋值，避免把 W 偏移再加到 BED、参考或 pan 字段。[虚拟锚点参考分支](panflat/centromere.py#L520) · [已有的源区间处理](panflat/centromere.py#L838)

**回归验收。** 同一参考分别用 P、起点为 0 的 W、起点为 1000 的 W 表示。本地参考坐标与区域长度在三种输入中相等，第三种的源区间整体增加 1000。再覆盖右端虚拟锚点和覆盖整条 walk 的 BED。完整参考行应满足 `walk_start ≤ src_start ≤ src_end ≤ walk_end`。

## 7　独立启动子被赋予内含子影响标签

**复现。** 参考轴 100 bp 处插入 80 bp，输入只有一条 1-based 的 `promoter 80..120 ID=p`。实际输出是 `promoter 80..200 ID=p;sv_status=intronic_insertion;sv_id=Chr01_INS_1`。右端坐标增加 80 bp 正确，这条注释没有提供任何内含子证据。

**代码因果与修改。** GFF3 模块遍历所有不属于 exon、CDS、UTR 的特征作为候选容器。对无子项的 promoter，`desc_exons` 为空，`not any(... for e in desc_exons)` 为真，于是添加内含子标签。应仅在具备转录本结构证据的范围内判定内含子，建议按同一转录本相邻已合并外显子之间的区间判定，再汇总到基因层。普通调控区照常映射起止位置，按产品定义保留一般重叠信息。仅补上 `bool(desc_exons)` 可以修复本例，但还需检查单外显子两侧和多转录本之间空隙的语义。[容器筛选](panflat/gff_liftover.py#L614) · [叶容器分类](panflat/gff_liftover.py#L681)

**回归验收。** 独立 promoter 维持 `80..200` 且没有 `intronic_insertion`。成对加入同一转录本两个外显子之间的真实插入，应有内含子标签。保留多转录本场景，允许同一插入在不同转录本上有不同结果。

## 8　串行流水线修改了调用方持有的输入图

**复现。** 使用整数节点 1、2、3，各 80 bp。参考走 `1 2`，样本走 `1 3 2`。一次加载图后，用同一个 graph 和 config 连续调用两次 `run_chromosome_pipeline`。第一次返回 240 bp 的 pan 序列和一个 INS。返回后样本路径的 steps 长度已变为 0，provenance 仍有 3 项。第二次抛出 `InputContractError: branch_steps length (0) != branch_provenance length (3)`。分别启动两个 CLI 进程会重新载入图，无法暴露这个问题。

**代码因果与修改。** 无须翻转或归一化时，工作片段和输入片段可引用同一 `LazyStepTuple`。串行清理分支将其 `_codes` 改为空数组。超过 100,000 个参考步骤时另有直接重置 `graph.alt_fragments` 的逻辑，大图路径也要检查所有权。应释放流水线局部引用。确实新建的临时数组可以提前回收，只读输入保持可再次使用。避免以复制整张图来修复一个共享字段的生命周期问题。[串行清理](panflat/linearizer.py#L4104) · [大图入口](panflat/linearizer.py#L6011) · [组装期还会读取原始路径](panflat/linearizer.py#L2942)

**回归验收。** 对同一图分别运行“同参数两次”和“不同配置各一次”，与每次都重新加载的结果比较 pan 序列、事件、基因型、插入片段来源。首次调用前后核对各样本有向 steps 与 provenance。小图固定使用整数 ID、单线程和无倒位。大图另外覆盖触发清理阈值的情形，并测量峰值内存。

## 9　聚类覆盖率参数只有输入校验

**复现。** 在第 4 项的 1000 bp 用例中，分别传 `--cluster-cov 0.10` 和 `--cluster-cov 0.99`。两次均成功，事件、基因型和 pan 序列完全相同。单凭这一对输出无法证明参数失效。代码中的证据是参数只在 argparse 声明和取值验证中出现。`BuildConfig` 没有对应字段，聚类函数也没有该入参。[参数定义](panflat/cli.py#L79) · [校验与构造配置](panflat/cli.py#L232) · [BuildConfig](panflat/models.py#L399)

**修改前应确定覆盖率分母。** 对这对序列，按查询计算为 `120/120 = 1.00`，按代表计算约为 `120/1000 = 0.12`。选用查询覆盖率时，本例两个阈值按设计都会通过。选用代表覆盖率或要求双向覆盖时，本例可用于区分阈值。若参数仅为兼容旧调用，应在帮助和运行反馈中说明。若正式启用，则应定义按何种对齐列计数、等于阈值是否通过、适用哪些去重模式及是否影响默认聚类。默认参数已显示为 0.90，直接引入双向阈值会改变既有包含关系。

**回归验收。** 启用该参数时，把它从 CLI 传到配置、分组求解与相应聚类入口，记录实际使用的阈值。根据选定分母构造刚低于、恰等于、刚高于阈值的样本，并核对 CLI 与 Python API 结果。兼容方案则测试帮助文本和显式传参时的反馈。现有针对 0 和 1.2 的测试只检查取值域。[已有参数边界测试](tests/unit/test_m4_liftover_writers_verify_cli.py#L598)

## 建议的修复顺序与合并条件

| 批次 | 涉及问题 | 合并前应能回答的问题 |
|---|---|---|
| 第一批 | 1 | 同一组内，能否同时保留真实缺失者并剔除等序列替换者？整数和字符串节点、三种去重模式是否一致？ |
| 第二批 | 3 → 2 | 周期检测器和 CLI 是否都能给出同一拷贝数？改变参考方向、节点单元或 50 bp 阈值时，结果是否符合预期？ |
| 第三批 | 4、9 | 维护者是否已明确单向包含与覆盖率语义？相同匹配是否跨 1000 bp 阈值保持一致？ |
| 可独立修复 | 5、6、7、8 | 基因型能否复算携带数？源区间是否位于所列路径内？影响标签能否追溯到转录本？同一图能否重复使用？ |

对每项先将附录输入缩成一个能在当前版本失败的断言，再修实现。第 1–4 项同时保留函数测试和真实 `build` 调用。第 5–7 项直接解析对外文件。第 8 项直接使用内存图。变更结构类事件后，除重跑现有套件，建议逐单倍型比对 `sv.tsv` 与 `genotypes.tsv`，并检查 `pan.fa` 和 `offsets.tsv` 的变化能否由保留的插入片段解释。

## 附录　从项目根目录复现九项发现

使用安装了本项目依赖与 pytest 的 Python 环境，在项目根目录复制执行下方命令。脚本使用仓库自带构造器和固定种子，在新的系统临时目录中生成 GFA、参考 FASTA、BED、GFF3 及构建产物，第一行标准输出给出目录。每项打印实际结果，修复后仍可使用同一脚本对照上文的验收条件。需要单独调试时，可直接在相应子目录的输入上重跑 `python -m panflat.cli build`。

```sh
python - <<'PY'
from pathlib import Path
from tempfile import mkdtemp

import mappy
from panflat.gfa_io import load_and_validate_inputs
from panflat.linearizer import run_chromosome_pipeline
from panflat.models import BuildConfig, InputContractError
from tests.e2e import helpers as h

h.PROJECT_ROOT = Path.cwd()
root = Path(mkdtemp(prefix="panflat-audit-"))
print("本次输出目录", root)

def fixture(name, lengths):
    folder = root / name
    folder.mkdir()
    builder = h.SyntheticInputBuilder(folder)
    for i, (node, length) in enumerate(lengths.items()):
        builder.add_node(node, h.make_complex_seq(length, seed=300 + i))
    return builder

def build(builder, args=(), label="run"):
    inputs = builder.write()
    prefix = builder.tmp_path / label
    _, out = h.run_build(inputs, extra_args=args, out_prefix=prefix)
    events = [(e["type"], e["ref_start"], e["ref_end"], e["alleles"],
               e["n_carrier"], out.genotypes[e["event_id"]]) for e in out.sv_rows]
    print(builder.tmp_path.name, label, events)
    return out

for tag, (a, b, c, x) in [("names", "ABCX"), ("ints", "1234")]:
    g = fixture("DEL-" + tag, {a: 80, b: 200, c: 80})
    g.add_node(x, g.nodes[b])
    g.set_ref_path("Ref#1#Chr01", [a + "+", b + "+", c + "+"])
    g.add_path("Alt#1#Chr01", [a + "+", x + "+", c + "+"])
    for mode in ("off", "ref", "pan"):
        build(g, ["--dedup-mode", mode], mode)

for ref_copies, alt_copies in [(1, 2), (2, 1), (2, 3)]:
    g = fixture(f"copies-{ref_copies}-{alt_copies}", {"L": 100, "U": 80, "R": 100})
    g.set_ref_path("Ref#1#Chr01", ["L+"] + ["U+"] * ref_copies + ["R+"])
    g.add_path("Alt#1#Chr01", ["L+"] + ["U+"] * alt_copies + ["R+"])
    build(g)

g = fixture("period", {"L": 90, "A": 30, "B": 30, "R": 90})
unit = ["A+", "A+", "B+"]
g.set_ref_path("Ref#1#Chr01", ["L+"] + unit * 2 + ["R+"])
g.add_path("Alt#1#Chr01", ["L+"] + unit * 3 + ["R+"])
build(g)

target = h.make_complex_seq(1001, seed=7)
query = target[400:520]
for n in (1000, 1001):
    g = fixture(f"cluster-{n}", {"A": 180, "B": 180})
    g.add_node("long", target[:n])
    g.add_node("short", query)
    g.set_ref_path("Ref#1#Chr01", ["A+", "B+"])
    g.add_path("Long#1#Chr01", ["A+", "long+", "B+"])
    g.add_path("Short#1#Chr01", ["A+", "short+", "B+"])
    out = build(g)
    hits = list(mappy.Aligner(seq=target[:n], preset="asm20").map(query, cs=True))
    print("目标长度、正向精确出现次数、asm20 命中数、pan 长度",
          n, target[:n].count(query), len(hits), len(out.pan_seq))
    if n == 1000:
        low = build(g, ["--cluster-cov", "0.10"], "cov-low")
        high = build(g, ["--cluster-cov", "0.99"], "cov-high")
        print("两个覆盖率参数下 sv.tsv、genotypes.tsv、pan.fa 是否相同",
              low.sv_rows == high.sv_rows, low.genotypes == high.genotypes,
              low.pan_seq == high.pan_seq)

g = fixture("conflict", {"A": 100, "B": 70, "C": 100})
g.set_ref_path("Ref#1#Chr01", ["A+", "B+", "C+"])
g.add_walk("Alt", "1", "ctg1", 0, None, ["A+", "C+"])
g.add_walk("Alt", "1", "ctg2", 0, None, ["A+", "B+", "C+"])
build(g)

g = fixture("offset", {"A": 100, "B": 80, "C": 100})
g.set_ref_path("Ref#1#Chr01", ["A+", "B+", "C+"], as_w_line=True, w_start=1000)
g.add_path("Alt#1#Chr01", ["A+", "B+", "C+"])
g.add_bed_region(0, 80, "bed1")
out = build(g, ["--centromere-mode", "bypass"])
row = next(r for r in out.centromere_rows if r["hap"] == "Ref#1")
print("参考行", [row[k] for k in ("src_path", "ref_start", "ref_end",
                                   "src_start", "src_end")])

g = fixture("annotation", {"A": 100, "B": 100, "X": 80})
g.set_ref_path("Ref#1#Chr01", ["A+", "B+"])
g.add_path("Alt#1#Chr01", ["A+", "X+", "B+"])
g.add_gff_line("Chr01", "oracle", "promoter", 80, 120, attributes="ID=p")
out = build(g)
print(out.lifted_gff_path.read_text().strip())

g = fixture("reuse", {"1": 80, "2": 80, "3": 80})
g.set_ref_path("Ref#1#Chr01", ["1+", "2+"])
g.add_path("Alt#1#Chr01", ["1+", "3+", "2+"])
inputs = g.write()
cfg = BuildConfig(gfa=str(inputs.gfa_path), ref_fa=str(inputs.ref_fa_path),
                  out_prefix=str(inputs.out_prefix), backbone_prefix=inputs.backbone_prefix)
graph = load_and_validate_inputs(cfg)
for attempt in (1, 2):
    try:
        result = run_chromosome_pipeline(graph, cfg)
    except InputContractError as error:
        print("重复运行", attempt, type(error).__name__, str(error))
        break
    print("重复运行", attempt, "pan 长度", len(result.pan_seq),
          "输入 steps 数", len(graph.alt_fragments[0].steps))
PY
```

## 附录　运行完整回归套件

测试助手通过两个可能的模块名被导入。若当前检出目录与助手中的固定路径不同，可在一个 Python 进程里将两者都指向当前检出目录，然后运行 pytest。以下命令只设置测试进程内的变量。

```sh
python - <<'PY'
import sys
from pathlib import Path
import pytest

root = Path.cwd()
sys.path.insert(0, str(root / "tests"))
from tests.e2e import helpers as qualified_helpers
from e2e import helpers as package_helpers

qualified_helpers.PROJECT_ROOT = package_helpers.PROJECT_ROOT = root
raise SystemExit(pytest.main(["-q", "--tb=short", "-p", "no:cacheprovider"]))
PY
```
