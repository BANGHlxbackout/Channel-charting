# Channel Charting Benchmark 研究背景

更新日期：2026-12-01。

## 长期目标

本仓库当前只围绕两件事推进：

1. 在导师 Benchmark 的统一协议下，把表中方法的分数做到尽可能高；
2. 在完成可复现基线和公平比较后，提出并验证`本文方法`，形成足够支撑毕业论文的方法创新、主结果和消融证据。

Benchmark 表是当前方法清单、公开结果和实验协议的工作依据，但不是无需核验的绝对事实。使用某个方法或数值时，才核对对应论文、作者代码、数据版本和评价实现；发现与表格不一致必须立即向用户报告，不能静默修改或自行解释。

## 当前统一数据与 Benchmark 协议

- 当前导师与用户最新决定（2026-12-01）：统一采用 **DICHASUS cf02–04 的 `rev2`（DaRUS version 3.0，`doi:10.18419/darus-2854`）**。
- 按 `cf02 → cf03 → cf04` 顺序拼接并全局四取一（`global_idx % 4 == 0`），标准样本数为 `N=20,851`（原始帧 `83,403`）；统一预处理入口为 `preprocess_rev2_shard.py`（包含官方 `rev2` 全局 STO 相位斜率归一化 `normalize_global_sto` 与 `reftx-offsets` 校准）。
- 历史上 `rev1`（`N=20,997`）保存的 embedding 与结果仅作历史参考（`reference_only`），不得混入 `rev2` 表 3 正式排名。
- 当前 Benchmark 的原图指标为 KS、CT、TW；采用导师协议：每个 seed 有放回抽取 1/10 节点（`2,085` 点）、`104` 近邻，同一 seed 下所有方法共用同一评价索引。
- 仿射距离指标在相同全部节点上计算，至少交付 Mean、DRMS、Median、P90、P95、Max，单位为米。
- 先用 `seed10` 跑通和验收；稳定后为所有正式排名方法补充同一 20 次多 seed 列表。每个 seed 内训练、方法采样和评价索引使用相同 seed；最终如实聚合，记录未收敛剔除次数与判据，不能用单次结果冒充 20 次均值。
- GT 只用于离线评价、仿射对齐和绘图，禁止进入输入、采样、图、权重、loss、target、checkpoint 选择或推理规则。

Full/NLoS × Train/Test 是此前另一套泛化实验协议，不是当前 Benchmark 的默认强制要求。只有后续明确任务或具体论文需要时才单独立项，不能再用它阻塞当前 Benchmark。

## 表格方法名称

对外报告、图标题和比较表必须使用导师表格中的名称，不另创表达：

1. `ADP孪生图谱`
2. `完整测地损失`
3. `仅测地损失`
4. `测地＋加速度`
5. `测地＋不确定性`
6. `ChronoChart`
7. `N2D-CC`
8. `即时三元组图谱`
9. `双记忆流式图谱`
10. `核心记忆流式图谱`
11. `本文方法`

## 当前资产事实

- `ADP孪生图谱`：seed10 训练结果、embedding 和历史评价已存在；P0 不重训，只按当前 Benchmark 协议重评保存 embedding。未来多 seed 由 P3 统一决定。
- `ChronoChart`：seed10 训练结果、checkpoint 和评价已存在；P0 不重训，只取与 `N=20,997` 对应的保存 embedding 进入 Benchmark。未来多 seed 由 P3 统一决定。
- `完整测地损失`：本机作者代码已在 rev1 上运行过一次，但只保留 Notebook 状态和部分指标，没有形成独立 embedding、checkpoint、完整 result JSON、图谱和报告，因此尚未完成 Benchmark 交付。
- `仅测地损失`、`测地＋加速度`、`测地＋不确定性`：需从作者 ablation 代码核准配置后执行。
- 本机 Triplet 对应 Ferrand 等人的 *Triplet-Based Wireless Channel Charting: Architecture and Experiments*，不是表中的`即时三元组图谱`，不得混用名称或结果。
- `N2D-CC`和`即时三元组图谱`的原论文不是 DICHASUS Benchmark；`核心记忆流式图谱`有公开实现；`双记忆流式图谱`暂未确认公开实现。这些方法不在当前测地损失任务中。

## 当前执行顺序

1. 复用保存 embedding，统一重评`ADP孪生图谱`和`ChronoChart`。
2. 把`完整测地损失`补成命令行可复现、产物完整的 rev1 Benchmark 结果。
3. 在同预算下完成三项测地损失消融。
4. 审核 seed10 结果、资源和协议后，再决定是否启动 20 次重复运行。
5. 后续另立任务处理其余表格方法。
6. 基线排名稳定后再设计`本文方法`，不得把参数搜索或协议差异包装成创新。

## 每日汇报

- 早上：当天唯一主目标、方法/对照、配置、预算、预计修改文件、交付物、成功/失败判据和停止条件。
- 晚上：实际完成阶段、运行配置和次数、完整指标、相对变化、图谱观察、代码/方法设计、问题、关键产物和下一动作。
- 没有新结果时，具体报告完成的代码、验证或阻塞事实，不用空泛表述。

## 当前来源优先级

1. 用户最新指令；
2. 本文件；
3. `docs/research/research_state.md`；
4. state 指向的 active task；
5. 导师 Benchmark 表、对应论文和作者代码；
6. `experiment_log.md`、`experiment_registry.md`及真实源结果，用于核对已经完成的事实。

旧任务、旧 idea、archive、旧 README、历史 next step、聊天摘要和已失效的 Full/NLoS/Stage-2 路线均不自动生效。
