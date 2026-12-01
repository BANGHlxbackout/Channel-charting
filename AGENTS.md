# Research Agent Rules

## 1. 当前目标与来源顺序

- 当前主线只有两项：在导师 Benchmark 上提高分数；在最强可复现方法上提出并验证`本文方法`。
- 数据统一采用 **DICHASUS cf02–04 的 `rev2`（DaRUS version 3.0）**（2026-12-01 按导师最新要求从 `rev1` 切换至 `rev2`）。
- 当前细节依次读取：
  1. `docs/research/Research_Context.md`
  2. `docs/research/research_state.md`
  3. state 链接的 active task
  4. 对应论文、作者代码和真实结果
  5. `experiment_log.md`、`experiment_registry.md`仅用于核对历史事实
- 用户最新指令优先。旧 task、旧 idea、archive、旧 README、聊天摘要和历史 next step 不自动生效。
- Benchmark 表是工作清单，但可能有错漏；实际使用某项数据、协议或公开分数时核对原文和代码，发现不一致立即报告。

## 2. 固定 Benchmark 协议

- 原始数据：DICHASUS `cf02–04` `rev2`（通过环境变量 `DICHASUS_DATASET_DIR` 指定），统一预处理入口为 `scripts/prepare_dichasus_rev2.py`（含官方 `rev2` 全局 STO 相位斜率归一化），输出目录由 `DICHASUS_REV2_DIR` / `DICHASUS_NPY_DIR` 指定（默认 `datasets/dichasus_rev2_shard4`）。
- 拼接顺序：cf02→cf03→cf04；全局四取一；`N=20,851`。
- 原图指标：KS、CT、TW；采用导师协议。对每个 seed，使用 `np.random.default_rng(seed).integers(0, N, size=N//10, dtype=np.int64)`有放回抽取评价节点，CT/TW 使用 104 近邻。同一 seed 下所有方法必须共用同一个 `metric_subset_seed<seed>.npy`。
- 仿射距离：在相同全部节点上分别拟合和评价，输出 Mean、DRMS、Median、P90、P95、Max，单位米。
- 使用 `common_metrics.chart_metrics`、`common_metrics.localization_error_summary`、`common_metrics.plot_chart` 与 `common_metrics.evaluate_and_save`（`run_adp_siamese.plot_chart` 保留重导出以兼容旧脚本），不得另写近似版本。
- GT 只用于离线评价、仿射对齐和绘图，禁止进入输入、采样、图、权重、loss、target、checkpoint 选择或推理规则。
- 当前 Benchmark 不是 Full/NLoS × Train/Test 任务。历史协议不得阻塞或混入当前排名。
- 先用 `seed10` 跑通全部当前方法的代码、指标、训练稳定性和图谱质量验收；通过后再使用统一的多 seed 列表补充 20 次重复运行。每个 seed 内训练随机种子、方法采样种子和评价索引种子统一为该 seed；不同方法不得使用不同 seed 列表。单次结果不得冒充 20 次均值；最终如实记录未收敛剔除次数与判据。

## 3. 方法、论文与代码对应关系

对外名称必须使用下表，不得自行改名。

正式文档和汇报中的方法名称、实验名称与技术结论必须来自导师表格、论文原文或作者代码。仅使用明确的标准术语，例如随机种子、有放回抽样、近邻数、原始图谱、仿射对齐图谱、完整指标、训练稳定性、消融实验、未收敛剔除次数和 20 次重复运行均值。不得创造新的方法简称、方法家族名称或含义不明确的评价表达。`阶段 0`、`阶段 1` 等编号和脚本文件名只用于工程索引，不是方法名称。

| Benchmark 方法 | 对应论文 | 代码与本地位置 | 当前状态 |
|---|---|---|---|
| `ADP孪生图谱` | Stephan, Euchner, ten Brink, *Angle-Delay Profile-Based and Timestamp-Aided Dissimilarity Metrics for Channel Charting*, IEEE TCOM 2024 | `run_adp_fused.py`、`run_adp_siamese.py` | 早期 `rev1` seed10 仅作历史参考；阶段 1 在 `rev2` (`N=20,851`) 重跑并验收 |
| `完整测地损失` | Euchner, Stephan, ten Brink, *Uncertainty-Aware Dimensionality Reduction for Channel Charting with Geodesic Loss*, Asilomar 2024 | `methods/geodesic_uncertainty_loss/run_geodesic.py` | 原生 `rev2` (`N=20,851`)；阶段 1 从 Notebook 脚本化并在 Colab 验收 `seed10` |
| `仅测地损失` | 同上，论文消融 | `methods/geodesic_uncertainty_loss/run_geodesic.py --variant geodesic_only`（核对自作者 `ablation-study`） | 阶段 3 消融执行 |
| `测地＋加速度` | 同上，论文消融 | `methods/geodesic_uncertainty_loss/run_geodesic.py --variant geodesic_acc`（核对自作者 `ablation-study`） | 阶段 3 消融执行 |
| `测地＋不确定性` | 同上，论文消融 | `methods/geodesic_uncertainty_loss/run_geodesic.py --variant geodesic_unc`（核对自作者 `ablation-study`） | 阶段 3 消融执行 |
| `ChronoChart` | Foroushani et al., *ChronoChart: Setup-Agnostic Channel Charting for Label-Free Indoor Localization*, IPIN 2026 | `methods/chronochart/run_chronochart.py` | 原文旧版全量 15 次中位单列对照；补齐 `data/` 并改接 `rev2` (`N=20,851`) 跑 `seed10` |
| `N2D-CC` | Agostini et al., *Not-Too-Deep Channel Charting (N2D-CC)*, WCNC 2022 | 待实现 | 阶段 2 适配 `rev2` (`N=20,851`) |
| `即时三元组图谱` | Yassine et al., *Leveraging Triplet Loss and Nonlinear Dimensionality Reduction for On-the-Fly Channel Charting*, SPAWC 2022 | 待实现 | 阶段 2 适配 `rev2` (`N=20,851`) |
| `核心记忆流式图谱` | Taner et al., *Channel Charting for Streaming CSI Data*, Asilomar 2023 | 参考官方 `IIP-Group/ChannelCharting_StreamingCSI` | 阶段 2 适配 `rev2` 时序流 (`N=20,851`) |
| `双记忆流式图谱` | Vindas, Guillaud, *Dynamic Channel Charting: Integrating Online Sample Selection with Continual Learning for Streaming CSI Data*, ICC 2025 | 待实现 | 阶段 2 适配 `rev2` 时序流 (`N=20,851`) |
| `本文方法` | 本项目后续创新 | 尚未确定 | 必须在基线排名稳定后设计 |

### Triplet 防混淆

- 本机 Ferrand 等人的 *Triplet-Based Wireless Channel Charting: Architecture and Experiments*及历史 `run_triplet.py` 是表外资产。
- 它不是`即时三元组图谱`，不得以该名称进入 Benchmark。

## 4. 已完成与当前任务

- 2026-12-01 起主线分支已切换为 `benchmark-rev2`（保留原 `codex/benchmark-rev1` 分支不动）。
- 历史 `rev1`（`N=20,997`）在 `results/benchmark_rev1/` 下的产物仅作历史参考，不混入 `rev2` 正式排名。
- 总任务：`docs/tasks/Benchmark_rev2_pipeline_and_phase1_2026-12-02.md`（覆盖 7 个基线与 `本文方法` 的 `rev2` 推进路线；其中 `完整测地损失` 因 Jeija 主分支修复了加速度损失 bug，跑出 MAE ~`0.295 m` 左右属正常现象）。
- 当前阶段（阶段 0 & 阶段 1）：统一 `rev2` 预处理与公共评价/绘图底座，在 Google Colab（挂载 Google Drive `/content/drive/MyDrive/channel-charting-rev2/`）完成 `rev2` 数据准备（`N=20,851`），并依次完成 `完整测地损失`、`ADP孪生图谱`、`ChronoChart` 三个基线的 `seed10` 单种子复现与图谱验收；稳定后再推进阶段 2 其余 4 个方法与 `TODO-BENCH-MULTISEED-001`（20 次重复均值）。

## 5. 质量与交付

- 产物齐全不等于复现合格。每个方法同时检查：论文指标差距、raw/affine 图谱形状、训练稳定性和消融趋势。
- 论文与当前 `rev2` 协议不一致时标 `reference_only`，报告差距但不硬排名；无法由协议解释的明显差距先停止后续运行。
- 正式结果至少保存：`result.json`、含 indices/positions/embedding 的 `embedding.npz`、配置、日志、raw/affine 图、训练时间/显存及真实 checkpoint（若训练产生）。
- 完整指标字段固定为：`method, ct, tw, ks, mean_m, drms_m, median_m, p90_m, p95_m, max_m, source_json`。
- 完成前实际查看图片，并核对 JSON、CSV、Markdown、图标题和来源一致。

## 6. 代码与记录

- 一次只执行 active task 中的一个有界问题；维护 task 内唯一恢复检查点。
- 优先复用现有入口；新增代码放 `methods/<method>/`，诊断放 `diagnostics/<question>/`，结果放 `results/<experiment>/`。
- 不覆盖 baseline，不删除负结果，不移动历史资产，不清理无关文件，不修改当前任务之外的代码。
- 完成实验后更新 `docs/research/experiment_log.md`；需保留结果登记到 `experiment_registry.md`；当前事实同步到 `research_state.md`。
- 当前主工作区很脏。提交时只包含任务范围文件；原始数据、大型矩阵、缓存、外部仓库副本和无关修改不得 commit/push。
- 未经用户指定远程，不 push；不直接推主分支。

## 7. 对话汇报

- 开始前：报告目标、实际修改文件、协议预检、资源估计、分支和工作区隔离方式。
- 运行后：报告完整 CT/TW/KS、Mean/P95、论文差距、图谱观察、训练稳定性和来源路径。
- 发现表格、论文、作者代码或本地实现不一致时立即报告。
- 晚间总结：完成阶段、配置和次数、完整指标、提升/退化、图谱、代码或方法设计、问题、产物和下一动作。
- 次日计划：当天唯一主目标、方法/对照/种子/预算、修改文件、产物、成功/失败判据和停止条件。
