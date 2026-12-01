# 当前研究状态

- 更新日期：2026-11-30。
- 当前目标：按导师 Benchmark 在 DICHASUS rev1 上完成公平复现和统一排名，随后基于最强可复现方法设计`本文方法`。
- 总任务：[Benchmark rev1：完整测地损失及三项消融总任务](../tasks/Benchmark_rev1_geodesic_completion_2026-11-30.md)。
- 当前 active task：[阶段零：Benchmark本地代码整理与GitHub入库](../tasks/Benchmark_code_integration_2026-12-01.md)。
- 当前阶段：新worktree已创建，正在删除旧上下文并复制本地已跑通代码；尚未commit或push。

## 当前冻结决策

- 数据统一使用本地 rev1 / old / DaRUS version 2.0 的 cf02–04。
- 拼接顺序为 cf02→cf03→cf04，全局四取一，`N=20,997`。
- 当前 Benchmark 不是 Full/NLoS × Train/Test 任务；不再把旧泛化协议当作本轮完成条件。
- 对外只使用导师表格中的方法名称。
- 表格信息不重复做无目的的全量搜索；实际使用某个方法、协议或公开数值时才核对原文和代码，发现不一致立即报告。
- 当前阶段一只核验 seed10 保存 embedding 身份并统一复算指标，不训练任何方法；多随机种子/20次重复实验不在阶段一范围。
- 阶段一验收同时要求结果质量：必须检查各自图谱形状和指标可信性，不能只检查脚本成功和文件齐全。训练稳定性与消融趋势属于后续训练任务，不在阶段一中讨论。

## 已完成，不再训练

### ADP孪生图谱

- 保存结果：`results/benchmark_rev1/seed10/adp_siamese/source/`。
- 已有 embedding 和历史指标。
- 当前只按 Benchmark 评价协议重评保存 embedding，不重新训练或覆盖原结果。

### ChronoChart

- 保存结果：`results/benchmark_rev1/seed10/chronochart/source/`。
- 当前 Benchmark 使用与 rev1 `N=20,997` 对应的保存 embedding；旧 Test/NLoS 结果是历史资产，不是本轮强制交付。
- 不重新训练或覆盖 checkpoint。

## 当前未完成

### 完整测地损失

- 已整理代码：`methods/geodesic_uncertainty_loss/`。
- 已在 rev1 上完成过一次 3000-batch Notebook 运行。
- 已知 Notebook 指标：Train `CT/TW/KS=0.9939/0.9936/0.0986`，Test `0.9951/0.9951/0.0928`。
- 缺少独立保存的 embedding、checkpoint、完整误差指标、配置、日志、图谱、result JSON 和报告，因此不能登记为 Benchmark 完成结果。

### 测地损失消融

- `仅测地损失`、`测地＋加速度`、`测地＋不确定性`尚未形成 rev1 正式结果。
- 正式实现前必须核对作者 `ablation-study` 分支，不能按名称猜 loss 开关。

## 明确排除的混淆

- 本机 Triplet 对应 Ferrand 等人的 Triplet 论文，不是`即时三元组图谱`，不进入当前任务。
- 旧 Stage-2、G1、P2、Full/NLoS Train/Test、trainable diffusion 等结果只保留历史记录，不是当前任务路线，也不能自动决定`本文方法`。
- 已完成项不因新会话、上下文压缩或文档重写而重跑。

## 当前下一动作

1. 完成阶段零目录清理和本地已跑通代码复制。
2. 逐文件核验复制代码与本地源哈希一致。
3. 核验seed10 source结果哈希。
4. 运行保留测试和最小导入检查。
5. commit并push到`github/codex/benchmark-rev1`。
6. 阶段零通过后，active task切换回阶段一。

## 明确待办

- `TODO-BENCH-MULTISEED-001`：后续各训练方法的 seed10 质量通过后，为正式排名方法建立统一多随机种子/20次重复实验任务；该待办不属于当前阶段一。
- 多 seed 不在当前任务中自动启动，也不能在 seed10 质量问题未解释时提前运行。

## 默认读取顺序

1. `docs/research/Research_Context.md`
2. 本文件
3. 当前 active task
4. 与当前方法直接相关的 Benchmark 表、论文、作者代码和源结果
5. 仅为核对已完成事实读取 `experiment_log.md`、`experiment_registry.md`

不要从旧任务、旧 idea、archive、旧 README、历史 next step 或聊天摘要恢复研究方向。
