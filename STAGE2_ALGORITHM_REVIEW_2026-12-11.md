# PanFlat 第二步算法复核

2026-12-11。审查范围为原子窗口接管、DEL 分型以及拟在第三步移除的回退逻辑。以下三个问题均通过当前源码的 `panflat build` 复现。第三步依赖实验另用进程内替换，保持磁盘上的实现不变。

## 复核结论

全量测试命令 `python -m pytest -q --tb=short -p no:cacheprovider` 得到 **687 passed in 105.45s**。第一步报告已分别按 830 次可比较构建列出 798 次 CNV + DEL 一致、825 次 CNV 一致。源码会对超过最优路径数预算的窗口返回 `opt_path_limit`，预算内采用完整路径事件集合的交集。此次独立复核未重跑报告中的 183 次语料对照。

第二步还存在一个事件发现问题和两种确定的错误参考型调用。第三步可以整理回退后端的接口，但直接去掉拷贝占用区间或边界检测器都会使当前正确输出的事件消失。

## S1 · P1 · 五个普通节点合并为一个等序列节点，产生 80 bp 伪 DEL

参考为 `L A B C D E R`，样本为 `L X R`。五个中间节点均为独有的正向节点，长度为 80、81、82、83、84 bp，`X` 的序列严格等于五者顺序拼接。两侧各有 90 bp 唯一锚点，区间内无串联变化。CLI 却输出 `DEL [90,170)`，并给该样本调用 `1`。四个中间节点拼成一个的对照无事件。五个中间节点都取 80 bp 时，局部求解器给出删除第一段或末段的并列解释，长度不等时成为确定的误报。

**原因。** 每条 `HOMOLOG_BLOCK` 边在任一侧最多覆盖四个步骤。这个例子中，匹配较长的四段已经消费整个样本步骤 `X`，参考端余下 80 bp，但样本端没有可交给残差匹配的步骤。穷举器与 DAG 复用同一个同源边生成函数，两者得分和输出一致也可同时漏掉五对一的精确匹配。相关实现见 `panflat/local_sv_solver.py` 的 `_compute_homolog_blocks`、`_project_single_path_observables`。

**修复与验收。** 使连续异 ID 段的精确拼接匹配能跨过节点切分边界，保留串联转移既有的更高优先级。预算不足以完整判断时，整窗交给能够核验该同源覆盖的后端。避免仅把常量 4 加一。测试属性应为同一段无串联序列任意重新切分后不产生 SV，并以确实少掉一个 80 bp 节点和已确认的 DEL + CNV 图为反向对照。

## S2 · P1 · 同一收缩证据跨过 DAG 预算边界，重叠 DEL 的调用从缺失值变为参考型

三个单倍型分别为 `L U^n R`、`L U^(n−1) R`、`L R`。每个节点 80 bp。第三个样本定义了整个阵列的 DEL，第二个样本有达标的阵列收缩。按已裁决的重叠事件规则，收缩样本在整段 DEL 行应为 `.`。

| n | 收缩窗口 | 收缩样本的 CNV 调用 | 收缩样本在整段 DEL 上的实际调用 |
|---|---|---|---|
| 64 | DAG 求解 | 63 | `.` |
| 65 | `cell_limit(4290>4225)` | 64 | `0` |
| 129 | `step_limit(129x128>128)` | 128 | `0` |

**原因。** DAG 的达标收缩通过 `sw.non_preserved_ref_bp_ivs` 进入 DEL 冲突检查。回退端发现的同类 CNV 被登记到 CNV 汇总表，DEL 分型查询的每条 contig 的区间表却缺少这条收缩证据。外锚覆盖随后给出 `0`。相关入口为 `panflat/linearizer.py` 的 `_record_cnv_observation`、Stage 6d 的 `for (d_ref_s, d_ref_e), d_loc ...`。

**修复与验收。** 从两个后端共用的 contig 级观测生成达标收缩的冲突区间，再做 DEL 分型。让同一小图在强制 DAG 与强制回退下产生相同的已确定位点及调用，并保留 64/65 的自然边界对照。仅凭回退跨度将整个窗口一律记为缺失会丢掉窗口内真实保留的可调用区段。

## S3 · P1 · 确定倒位的内部仍被分型为参考

参考为 `L P Q A B C R S T`，所有节点均为 100 bp。Inv 样本只把 `A+ B+ C+` 换为 `C− B− A−`，Del 样本只删除 `B`。CLI 正确发出 `INV [300,600)`，Inv 调用为 `1`；但在 `DEL [400,500)` 行给同一 Inv 调用 `0`。该 DEL 完全落在已确认倒位内，按本轮采用的倒位冲突规则应为 `.`。此例没有大重复窗口。

**原因。** 多步倒位在 Stage 4 已归一化，外锚可以通过正向覆盖检查。Stage 6d 的 DEL 分型未检查 `ca.normalized_inv_rank_spans`；窗口内单步反向匹配生成的冲突区间不能覆盖这种先归一化的倒位。参见 `panflat/linearizer.py` 中 `_contig_covers_anchor_pair` 以及 Stage 6d 的 DEL 和 CNV 分型。

**修复与验收。** 把达标倒位的参考跨度纳入同一 contig 的 DEL 冲突区间，先识别确定的同断点 DEL 携带者，再判断其他 contig 的重叠与保留证据。正向对照应覆盖紧贴倒位端点、已经证实保留的 DEL 区间，继续调用 `0`。

## 第三步的两项实际依赖

以下实验使用原预算、默认阈值、80 bp 节点和真实超限窗口。仅在进程内屏蔽待删除接口的一项输出，再对同一个输入运行 `run_chromosome_pipeline`。

| 实验 | 原实现 | 屏蔽后 |
|---|---|---|
| `L A B B R → L B^129 R`，A 与 B 等序列。调用 `_align_shared_step_instances` 时仅把两个 claimed span 置为 `None` | `DEL [80,160)` 和 `CNV [160,320)` | 仅 CNV。镜像 `L B B A R` 同样丢掉 `DEL [240,320)` |
| `L D U R → L U^129 R`，D 与 U 等序列。让 `_detect_boundary_absorbed_cnvs_for_fragment` 返回两张空表 | `DEL [80,160)` 和 `CNV [160,240)`，样本拷贝数 129 | 仅 DEL；在此输入中单独保留检测器的 CNV 观测、清空其 claims 仍能保住两个事件 |

因此可将这两项能力移入显式回退接口。移除旧实现的等价条件是回退后端仍能同时提供边界 CNV 观测和已消费的参考/分支区间。两个实验验证的是不同职责。

## 复现 S1–S3

从仓库根目录，在可运行项目测试的 Python 环境中执行下段代码。它使用项目自己的 GFA 生成器及 CLI，只向临时目录写入数据。

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from tests.e2e.helpers import SyntheticInputBuilder, make_complex_seq, run_build

def forward(ids):
    return [node + "+" for node in ids]

def build(nodes, ref, samples):
    with TemporaryDirectory() as tmp:
        builder = SyntheticInputBuilder(Path(tmp))
        for node, sequence in nodes.items():
            builder.add_node(node, sequence)
        builder.set_ref_path("Ref#1#Chr01", ref)
        for sample, path in samples.items():
            builder.add_path(sample + "#1#Chr01", path)
        _, bundle = run_build(builder.write("review"))
        for row in bundle.sv_rows:
            print(row["type"], row["ref_start"], row["ref_end"],
                  bundle.genotypes[row["event_id"]])

for count in (4, 5):
    middle = "ABCDE"[:count]
    seqs = {node: make_complex_seq(80 + i, 500 + i)
            for i, node in enumerate(middle)}
    seqs["X"] = "".join(seqs[node] for node in middle)
    seqs.update(L=make_complex_seq(90, 601), R=make_complex_seq(90, 602))
    build(seqs, forward("L" + middle + "R"), {"Same": forward("LXR")})

seqs = {node: make_complex_seq(80, 501 + i) for i, node in enumerate("LUR")}
for n in (64, 65, 129):
    build(seqs, forward("L" + "U" * n + "R"),
          {"Con": forward("L" + "U" * (n - 1) + "R"), "Del": forward("LR")})

seqs = {node: make_complex_seq(100, 401 + i) for i, node in enumerate("LPQABCRST")}
build(seqs, forward("LPQABCRST"),
      {"Inv": forward("LPQ") + ["C-", "B-", "A-"] + forward("RST"),
       "Del": forward("LPQACRST")})
```

## S1–S3 修复后的复验与第三步判断

本轮独立运行全量套件得到 **691 passed in 124.93s**，单独运行影子求解器专项得到 **12 passed in 19.55s**。903 次构建的语料统计沿用提交者报告，本轮未重跑。

重新执行上面的原始 CLI 脚本，四段与五段精确重切分均为 0 个 SV，三种阵列长度下 `Con#1` 在整段 DEL 上均为 `.`，归一化倒位样本在内部 DEL 上也为 `.`。另对五段拼一段、含一个 SNP 的输入在生产入口强制同源比对次数上限为 2，实际观察到 `homolog_align_limit(3>2)`，输出与 DAG 求解相同，均为 0 个事件。原 S1–S3 复现项可关闭。第三步的两组行为契约应随回退实现保留。

### S4 · P1 · 合法阈值下，k-mer 过滤移除了达到相似度要求的候选

输入为 `L D R → L X R`，两侧锚点各 90 bp。`D` 由一段缺失前缀及一段 31 bp 的尾部组成。`X` 为同一尾部，仅中间一个碱基不同。30/31 ≈ 96.77%。在 `--cluster-id 0.96` 下，项目的同源覆盖函数接受这 31 bp，Tier A 与生产 DAG 却得到不同结论。

| 前缀 | Tier A 的 DEL | 生产 CLI 的 DEL（样本均调用 1） |
|---|---|---|
| 24 bp | 无，残差小于 50 bp | `[90,145)`，伪报 55 bp |
| 60 bp | `[90,150)` | `[90,181)`，右断点多出 31 bp |

**触发条件。** `panflat/local_sv_solver.py` 中 `_compute_homolog_blocks` 使用 19 bp 最小长度估计最多允许的编辑数。阈值 0.96 时算出 0，故要求至少一个精确的 19-mer。真实比对长度 31 bp 时允许一个替换，居中的替换把精确匹配分成两段各 15 bp，过滤器提前返回空集。默认阈值 0.95 下两条用例的 DAG 和 Tier A 均一致。0.97 下两者都拒绝这一同源匹配。

**修改与验收。** 对缺少共享种子的候选，先用既有同源校验求值或在预算耗尽时回退。若继续以种子缺失作为拒绝条件，需要按实际可能的对齐长度与项目的间隙计分推导必要条件。`_project_single_path_observables` 中残差易位的种子过滤也使用同形公式，应一并核对。将 Tier A 与 Tier B 的属性对照扩展至可配置阈值及不同匹配臂长，并保留 24 bp 与 60 bp 前缀两个 CLI 断言，分别覆盖事件存在性与断点。

**最小 CLI 复现。** 在仓库根目录执行以下 Python 代码。

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from tests.e2e.helpers import SyntheticInputBuilder, make_complex_seq, run_build

arm = make_complex_seq(31, 500)
alternate = arm[:15] + ("C" if arm[15] == "A" else "A") + arm[16:]
for prefix_length in (24, 60):
    with TemporaryDirectory() as tmp:
        graph = SyntheticInputBuilder(Path(tmp))
        graph.add_node("L", make_complex_seq(90, 601))
        graph.add_node("R", make_complex_seq(90, 602))
        graph.add_node("D", make_complex_seq(prefix_length, 800) + arm)
        graph.add_node("X", alternate)
        graph.set_ref_path("Ref#1#Chr01", ["L+", "D+", "R+"])
        graph.add_path("Alt#1#Chr01", ["L+", "X+", "R+"])
        inputs = graph.write("seed_filter")
        for identity in ("0.95", "0.96", "0.97"):
            _, bundle = run_build(inputs, extra_args=["--cluster-id", identity])
            print(prefix_length, identity,
                  [(row["type"], row["ref_start"], row["ref_end"]) for row in bundle.sv_rows])
```

### S5 · 性能 · 比对预算生效前，共享 k-mer 位掩码已产生大额分配

在一个 1×1 窗口，两侧节点 ID 不同且序列完全相同。用 Python 3.11、默认相似度、同源比对次数上限 0、候选对上限 1 调用 `solve_window_dag`。每种长度取 `"".join(random.Random(99).choices("ACGT", k=n))`，在调用前启动 `tracemalloc`，记录单次求解的 Python 分配峰值。四个窗口均正常返回，无回退。

| 每侧 bp | 5,000 | 10,000 | 20,000 | 40,000 |
|---|---:|---:|---:|---:|
| 峰值 MiB | 3.8 | 9.9 | 30.7 | 102.8 |

40,000 bp 的中心再引入一个 SNP，峰值仍为 102.8 MiB，随后才返回 `homolog_align_limit(1>0)`。这直接验证了预算检查与内存分配的先后关系。

**原因与修复。** 对第 i 个不同共享 k-mer 建立 `1 << i`，并在字典中同时保存这些 Python 大整数。对 U 个不同共享 k-mer，仅这些整数的位数之和就为 Θ(U²)。节点步数和比对调用数都无法约束这项预处理。建议给索引按字节设预算，在构建前选择保守回退或使用固定宽度过滤器，让可能碰撞的候选进入真正比对。仅给 1×1 等序列添加快速路径能覆盖此基准，带 SNP 的长同源块也需要同一资源保证。
