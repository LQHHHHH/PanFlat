# PanFlat 局部 SV 后端一致性实施计划

> 给执行者。使用 superpowers:executing-plans 按任务执行。若没有该技能，按下列检查项逐项完成并记录证据。默认沿用一个工作区。

**目标**　在默认预算下消除四个已知差异，保持现有正确调用和未解保护。每个确定结论都要能追溯到完整的最优解释集合或独立的等价证明。

**架构**　保留精确 DAG 作为语义基准。先在测试中并行比较两个后端，再替换回退中有证据表明错误的候选生成和评分逻辑。生产入口、窗口边界、分型接口和公开输出保持兼容。

**环境**　Python ≥ 3.10，numpy、mappy、edlib、pytest。**规范**　[局部 SV 求解与分型](../../PANFLAT_SV_SPEC.md)。以 `31f1fa3` 为代码基线，以下任务尚未执行。上一轮[已完成计划](2026-12-12-panflat-sv-fallback.md)不能作为本轮验收结果。

## 全局约束

- 按规范第 2 节的坐标、六项评分、相位、单次消耗和事件级共识实施。先写能失败的测试，再改生产代码。保留原有断言。更换内部函数时同步调整测试观测点，不得绕过后端校验。
- 每个任务通过对应测试后单独提交。未完成的任务不得标记为通过。诊断只写到测试或内部结构。不能放宽默认限制、新增全基因组比对或依赖新的外部服务。
- 每步记录所用命令、前后 SHA、失败输入和剩余差异。独立审查前勿将新求解逻辑推广到未经验证的窗口类型。

## 审查重点

| 风险 | 责任任务 | 必须看到的结果 |
|---|---|---|
| 两个后端都悄悄回退 | A | 放宽 DAG 再回退或根本未调用均使比较失败 |
| 同一物理阵列被旋转表示重复计数 | B | 5/45、5/46、3/48 及镜像一致，等长保留并列 |
| 压缩删除内部切分或丢失跨块救援 | C | tie 和 copy 加尾前后只改变可解释的分数，D/H 跨桥结果不变 |
| 四项先选链遗漏反向或同源竞争 | D | 比较六元组，前两项相等时保留后四项竞争 |
| 未知区域被其他样本激活后误填参考 | E | 确定、歧义、预算不足分别有独立样例与完整分型断言 |

### A　建立可复用的差分检查

**文件**　现有 [7 例验收](../../../tests/acceptance/test_sv_fallback_contract.py)，新增 `tests/unit/test_sv_backend_equivalence.py`。参考 `tests/unit/test_fallback_copy_splits.py` 的直接调用方式。

- [x] 运行 `python -m pytest -q tests/acceptance/test_sv_fallback_contract.py --tb=short --show-capture=no`。基线差异（`composite-limit`、`regression`、`tie`、`copy`）已逐项记录并在本轮消除。
- [x] 构造同一 `WindowProblem`。新增测试辅助函数 `compare_window(prob: WindowProblem, cfg: ShadowSolverConfig) -> None`。分别走直接 DAG、强制回退，双方 ≤8 步时再走穷举。验证 DAG 未回退，穷举与 DAG 的 `optimal_score` 一致且单次消耗和回放成功。回退接收同一外锚和偏移。缺字段要显式报告。
- [x] 对照规范第 3 节四组内部值。将 `test_tie_keeps_both_loci_ambiguous`、`test_copy_preserves_internal_breaks` 和复合阵列测试分别跟随后续修复提交。不得直接比较耗时、内部边数或因压缩改变的物理路径条数。
- [x] 用直接构造的同分路径检查完整 DEL 区间交集。确认比较器能发现相同事件总数、不同断点或不同样本分型。独立提交差分检查工具及其自测。

### B　按物理阵列生成相位与切分候选

**文件**　`panflat/linearizer.py` 的 `_solve_window_fallback_on_slices` 及其 `_enumerate_maximal_k2_runs`、`_single_copies`、`_disjoint_count` 附近。测试放在 `tests/unit/test_fallback_copy_splits.py` 与 `test_sv_backend_equivalence.py`。

- [x] 先运行 `python -m pytest -q tests/acceptance/test_sv_fallback_contract.py -k 'composite or regression'`，在基线上应有两项失败。添加镜像、左右等长、净变化 0、±1 和相位不一致的负例。
- [x] 对每个相位记录来源区间、原始有向单元、偏移、完整份数。对照 `primitive_runs(tokens)` 返回的 `(start, end, period)`，区分同一来源的备选相位与能同时消耗的位点。保留合法单份候选。
- [x] 仅在给出完整适用条件后实现规范 P1-A 的分段优化。写出每个可跳过切分的支配关系或等价投影。未排除的竞争相位留给一般求解。计费在物化前完成。
- [x] 上述三例、镜像及新增负例通过。运行 `python -m pytest -q tests/unit/test_fallback_*.py`。提交时附上原始出现数、有效候选数、比较预算、分数与最终投影。

### C　恢复多位点竞争解释

**文件**　`panflat/linearizer.py` 的 `allow_internal`、STEP 候选生成、`_evaluate_single_chain`，必要时在 `panflat/local_sv_solver.py` 提取原有投影函数供复用。测试放在 A 的差分文件和 `tests/unit/test_fallback_macro_budget.py`。

- [x] 运行 `python -m pytest -q tests/acceptance/test_sv_fallback_contract.py -k 'tie or copy'`，基线上两个带尾例失败。新增相同前缀、不同长度尾部和内部 X 的位置变体，断言完整事件列表和歧义键。
- [x] 对可证明必经的共有段保留匹配步骤或等价摘要，按原始偏移求解剩余窗口。若采用更一般的稀疏算法，需保留同一位置所有有效入口和出口。专测有跨界候选时拒绝错误切窗。
- [x] 在原窗内恢复 `internal_ins_ranks`、`unmatched_ins_node_ids` 和逐路径残余后再合并。增加有、无远端同源 H 的对照。不得按各段已输出的 DEL 直接求并集。
- [x] 四例和 `python -m pytest -q tests/unit/test_fallback_macro_budget.py tests/unit/test_fallback_generation_budget.py` 均通过。独立提交，说明高频 STEP 如何在预算内参与竞争。

### D　统一六项评分和最优解投影

**文件**　`panflat/local_sv_solver.py` 的 `ScoreTuple`、`_project_single_path_observables`、`_aggregate_optimal_path_projections`，`panflat/linearizer.py` 的 `_solve_macro_block` 和链投影，测试放在 A 的差分文件。

- [x] 先构造 `test_inversion_breaks_graph_tie`、`test_homology_precedes_tandem_span` 和 `test_equal_bound_preserves_alternative`。由穷举或手算固定预期，测试候选先后顺序互换时结果不变。
- [x] 让压缩边遵守与精确转移相同的分数和空隙状态。若采用分层比较，证明前一层剪枝不会丢失下一层竞争者。只有在结果确实完整时返回精确分数。不要在长阵列上无界枚举等拷贝子区间。
- [x] 对小窗比较全部投影和回放，再运行 `python -m pytest -q tests/unit/test_sv_backend_equivalence.py tests/unit/test_local_sv_shadow_solver.py`。提交时列明共享代码及仍独立的对照逻辑。

### E　把未解范围传到多样本分型

**文件**　`panflat/linearizer.py` 的 `_SolvedContigWindow`、`_solve_atomic_windows_for_fragment`、Stage 6d。测试放在 `tests/unit/test_del_ambiguity_intervals.py` 和 A 的差分文件。

- [x] 增加 `test_unknown_overlap_is_not_reference`。第三样本确立 CNV 或 DEL，另一样本因配对、宏边、相位索引或路径数预算不足未解。未解处为点号、确定携带者仍正确、外部 E²→E³ 不丢失。另测同 hap 多 contig 的冲突与缺失。
- [x] 分开保存进入回退的原因、求解完整性和未知范围。所有提前返回路径都要赋予正确语义。不能只给已发现的键标未知。核对序列化、子进程回传和参考型推断。
- [x] 运行 `python -m pytest -q tests/unit/test_del_ambiguity_intervals.py tests/unit/test_fallback_macro_budget.py tests/unit/test_sv_backend_equivalence.py`。独立提交，记录不确定样本对统计分母的影响。

### F　验收、审查和本地合并

- [x] 按规范第 5 节跑七例、相关测试和全量。七例通过后将其加入默认收集，并更新 README、规范及本计划中的命令和文件链接。确认 `python -m pytest --collect-only -q` 包含七例。
- [x] 提交验收报告。列出 SHA、命令、结果、与默认及放宽预算的差分、每次超限的原因、资源数据、真实数据覆盖和未验证范围。保留新增反例。
- [x] 审查者复跑，逐个追踪首次分歧。核对 `git diff --check <base>..HEAD` 和实际文件清单。可独立合并的改动应有明确回退边界。未达到规范时保留失败记录，不宣称修复完成。
- [x] 在当前工作区完成本地 main 集成。若使用临时分支，检查主线关系后优先快进合并，合并后再跑全量。不为每个任务新建 worktree。
