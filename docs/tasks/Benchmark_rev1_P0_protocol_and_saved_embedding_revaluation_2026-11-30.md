# 阶段一执行文档：ADP孪生图谱与ChronoChart保存结果的seed10统一指标复算

- 状态：READY_FOR_GOAL
- 建立日期：2026-11-30
- 更新日期：2026-12-01
- 当前唯一执行文档与唯一恢复检查点

## 1. 这次只做什么

不训练任何模型，只使用已经完成的 seed10 embedding：

1. 为`ADP孪生图谱`和`ChronoChart`生成同一份导师协议评价索引；
2. 分别重新计算完整指标；
3. 分别生成 raw/affine 图谱；
4. 实际检查图谱质量并写一份阶段一报告。

本任务不进行方法排名，不生成统一比较表，不处理测地损失，不讨论或运行多随机种子实验。

## 2. 为什么需要一个小脚本

现有 `methods/adp_shard4_train_test_snlos/evaluate.py`绑定旧 Full/NLoS Train/Test 结构和旧评价方式：部分路径使用全部节点，历史帮助函数使用无放回 20% 抽样，方法标签也不是当前导师表格名称。

为避免修改历史入口和破坏旧结果，本任务新增一个最小脚本：

`tools/evaluate_benchmark_rev1.py`

它只负责：

- 读取两份现有 NPZ；
- 验证节点身份；
- 生成并保存共同 seed10 评价索引；
- 调用现有公共指标和绘图函数；
- 分别写出两个方法的 result、metrics 和图谱。

它不包含训练、模型、比较排名、论文搜索或新的指标实现。

## 3. 固定输入

### ADP孪生图谱

- embedding：`results/benchmark_rev1/seed10/adp_siamese/source/embedding.npz`
- source result：`results/benchmark_rev1/seed10/adp_siamese/source/result.json`
- 源训练 seed：10
- embedding SHA256：`8382214735e441f2b18905c9e6faa490674d7b0837717170ca3489d01d832d8e`

### ChronoChart

- embedding：`results/benchmark_rev1/seed10/chronochart/source/embedding.npz`
- source result：`results/benchmark_rev1/seed10/chronochart/source/result.json`
- 源训练 seed：10
- embedding SHA256：`94885a7fd4a9e06250c2ce516f6173439a86a64c056389c9bd1f799e1434e634`

### 已完成的节点核验

- 两份 NPZ 都包含 `indices, positions, embedding`。
- shape 都是 `(20,997,) / (20,997,2) / (20,997,2)`。
- indices 完全一致，数组 SHA256 为 `58907b6356b29e30a1deed384a570884650e565165211781f3b896404c4ce60e`。
- positions 完全一致，最大绝对差 `0.0`，数组 SHA256 为 `9d56bd1a25c0b1c3929a34b5ff1c98613373da13dfec7e637726f391fbdf2970`。

脚本运行时仍须重新检查这些事实；不重新训练或重新预处理数据。

## 4. 固定环境与工作区处理

- Python：`D:\anaconda3\envs\diffusion_charting\python.exe`
- 已验证 Python 3.11.15，NumPy/SciPy/scikit-learn/Matplotlib/PyTorch及仓库公共模块可正常导入。
- 三个旧 worktree 已按用户要求删除；其未提交内容不可恢复，分支提交仍保留在 Git 中。
- 阶段一在当前 `D:\channel-charting-benchmark` worktree、`codex/benchmark-rev1`分支执行。
- 源 embedding 使用本仓库 `results/benchmark_rev1/seed10/*/source/`中的已核验副本，不依赖原主工作区。

## 5. 固定评价协议

- seed：10。
- 节点数：`N=20,997`。
- 导师协议抽样：

```python
rng = np.random.default_rng(10)
metric_subset = rng.integers(0, 20997, size=20997 // 10, dtype=np.int64)
```

- 有放回抽取 2099 个节点。
- 两个方法共用同一个 `metric_subset_seed10.npy`。
- KS、CT、TW在上述 raw embedding 子集计算。
- CT/TW 使用104近邻；调用 `chart_metrics(..., neighbor_fraction=0.05)`时必须验证返回的 `n_neighbors == 104`。
- Mean、DRMS、Median、P90、P95、Max在全部相同20997节点上独立仿射评价。
- 使用 `common_metrics.chart_metrics`和`common_metrics.localization_error_summary`。
- 使用 `run_adp_siamese.plot_chart`生成 raw/affine 图。
- GT只用于指标、仿射和绘图。

## 6. 允许修改的文件

- `tools/evaluate_benchmark_rev1.py`
- `tests/test_evaluate_benchmark_rev1.py`
- `results/benchmark_rev1/seed10/eval_protocol.json`
- `results/benchmark_rev1/seed10/metric_subset_seed10.npy`
- `results/benchmark_rev1/seed10/adp_siamese/`
- `results/benchmark_rev1/seed10/chronochart/`
- `results/benchmark_rev1/seed10/REPORT.md`
- 本任务文档的恢复检查点
- 阶段一完成后对 `research_state.md`的最小事实更新

不修改其他文件。阶段一不是新训练实验，不更新 experiment log/registry。

## 7. 输出文件及关系

```text
results/benchmark_rev1/seed10/
  eval_protocol.json
  metric_subset_seed10.npy
  adp_siamese/
    result.json
    metrics.csv
    chart_raw.png
    chart_affine.png
  chronochart/
    result.json
    metrics.csv
    chart_raw.png
    chart_affine.png
  REPORT.md
```

派生关系：

```text
源 embedding + metric_subset_seed10.npy + eval_protocol.json
  -> 各自 result.json
  -> 各自 metrics.csv
  -> 各自 raw/affine 图
  -> REPORT.md
```

- result JSON拥有该方法的指标事实。
- metrics CSV只从同目录 result JSON生成，不手工录入。
- 图谱只从源 embedding生成。
- 阶段一报告只引用两个 result JSON，不保存独立数值，不做方法排名。

## 8. 硬性约束

1. 不训练、不微调、不改变embedding。
2. 不重新运行原始数据预处理。
3. 两方法必须共用完全相同的seed10评价索引。
4. 不修改公共指标、绘图函数或历史评价入口。
5. 不生成统一比较表、排名、论文差距表、对齐坐标合集或多方法拼图。
6. 不复制源embedding或checkpoint到新结果目录。
7. 历史result指标不能填入新结果，必须按当前协议重算。
8. 图谱必须实际查看；文件存在不代表质量通过。
9. 不接触完整测地损失、消融或其他Benchmark方法。

## 9. 执行步骤

### Step 1：建立干净worktree

- 从冻结HEAD创建分支和worktree。
- 只带入当前任务文件。
- 报告新worktree的HEAD和`git status`。

### Step 2：只读输入预检

- 重新计算两个embedding文件SHA256。
- 检查NPZ keys、shape、dtype、有限值、indices和positions相等性。
- 未通过立即停止。

### Step 3：实现并测试最小评价脚本

- 新增`tools/evaluate_benchmark_rev1.py`和单个测试文件。
- 测试共同subset生成、104近邻、完整字段、源文件不变和输出派生关系。

### Step 4：生成两个方法的结果

- 生成共同评价索引和协议JSON。
- 分别生成result、metrics和raw/affine图。
- 不生成比较表。

### Step 5：视觉检查与报告

- 实际查看四张图。
- 分别记录L形结构、拐角、连续性、折叠、压缩、离群点和颜色混叠。
- ChronoChart论文结果协议不同，只在报告中说明，不作排名或硬阈值。

## 10. 验收清单

- [ ] 新worktree干净且只包含阶段一文件。
- [ ] 使用固定`diffusion_charting`环境。
- [ ] 两个源embedding哈希与文档一致。
- [ ] keys、shape、dtype、有限值正确。
- [ ] indices和positions仍完全一致。
- [ ] seed10有放回抽取2099点并保存。
- [ ] 两方法读取同一个subset文件。
- [ ] `n_neighbors == 104`。
- [ ] 完整指标字段均为有限值。
- [ ] metrics CSV与result JSON一致。
- [ ] 四张图均由源embedding生成并实际查看。
- [ ] 阶段一报告分别描述两个方法，不排名。
- [ ] 源embedding、checkpoint和历史result哈希未变化。
- [ ] 阶段一测试通过，未修改公共代码。
- [ ] Git diff只包含允许文件。

全部通过才算阶段一完成。

## 11. 停止条件

出现任一情况立即停止：

1. 源embedding缺失或SHA256变化。
2. NPZ结构、shape或有限性不符合要求。
3. 两方法indices或positions不完全一致。
4. 公共`chart_metrics`无法在有放回2099点和104近邻下工作。
5. 必须修改公共指标、历史评价入口或源embedding才能继续。
6. 新指标不能从保存的源embedding直接复算。
7. 图谱出现无法解释的严重异常或与源图明显不一致。
8. 需要手工抄写指标才能完成输出。
9. 新worktree无法隔离主工作区修改。

停止时只保留预检证据，更新本文件检查点并报告。

## 12. 对话汇报

开始前报告：

- 新worktree路径、branch、HEAD和状态；
- 固定Python环境；
- 将新增的两个代码/测试文件和结果目录。

完成时报告：

- ADP孪生图谱完整指标和图谱观察；
- ChronoChart完整指标和图谱观察；
- 四张图及result/metrics/阶段一报告路径；
- 测试、源文件哈希复核和Git diff；
- 阶段一是否通过。

## 13. Git边界

- 只在新worktree修改阶段一允许文件。
- 不提交原始数据、源embedding、checkpoint、缓存或无关结果。
- 未经用户指定远程不push，不直接推主分支。

## 14. 恢复检查点

### 已完成

- 两份embedding节点身份已确认一致。
- 阶段一环境已验证。
- 三个旧worktree已删除。
- 新worktree基准HEAD和分支名已冻结。
- 阶段一范围已缩减为“已有保存结果的统一指标复算”，不再包含统一比较。

### 尚未完成

- 尚未创建新worktree。
- 尚未实现评价脚本和测试。
- 尚未生成seed10评价索引、指标和图谱。

### 唯一下一动作

用户启动阶段一 `/goal`后，创建新worktree并执行Step 1；不讨论或执行后续任务。
