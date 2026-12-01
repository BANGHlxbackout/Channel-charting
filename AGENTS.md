# Research Agent Rules

## 1. 当前主线

- 统一使用DICHASUS cf02–04 rev2复现导师表3方法。
- 表3方法必须在同一数据版本、同一节点和同一评价协议下运行。
- 首先复现`完整测地损失`并核对论文MAE `0.330 m`；随后处理其他方法；最后研究`本文方法`。
- rev1历史结果仅作旧版参考，不参与rev2直接排名。

读取顺序：`Research_Context.md` → `research_state.md` → active task → 论文/作者代码/真实结果。旧任务和旧研究路线不自动生效。

## 2. rev2数据协议

- rev2原因：官方按时间排序并修复rev1少量CSI随机坏点；`完整测地损失`论文也使用rev2。
- 官方rev2处理：频域fftshift → 全局STO相位斜率补偿 → REFTX CPO/STO补偿 → 阵列重排 → IFFT → taps 507:520。
- 主实验不采用同轨迹`%4==0/%4==2`作为Train/Test。
- 官网记录数为cf02 18,602、cf03 22,643、cf04 42,158，共83,403点。
- 表3节点按作者代码从拼接流取索引0、4、8……，得到20,851点；这只是统一节点选择，不创建`shard(4,2)`测试集。
- 同一20,851点用于方法输入和离线评价。
- 仿射对齐和距离指标在这20,851点上拟合并评价；KS、CT、TW也使用同一20,851点，不再随机抽取1/10评价子集。CT/TW近邻数按导师表3固定为104。
- GT只用于仿射对齐、距离指标、KS/CT/TW和绘图，禁止进入训练输入、采样、loss或模型选择。
- 每个方法先完成seed10；稳定后所有正式方法使用同一20个随机种子并取均值。
- 轨迹留出泛化实验后续单独增加，不混入表3主排名。

## 3. 方法、论文与代码

| Benchmark方法 | 对应论文 | 代码位置 | 当前状态 |
|---|---|---|---|
| `ADP孪生图谱` | Stephan, Euchner, ten Brink, *Angle-Delay Profile-Based and Timestamp-Aided Dissimilarity Metrics for Channel Charting*, IEEE TCOM 2024 | `run_adp_fused.py`、`run_adp_siamese.py` | rev1 seed10已保存；rev2待重跑 |
| `完整测地损失` | Euchner, Stephan, ten Brink, *Uncertainty-Aware Dimensionality Reduction for Channel Charting with Geodesic Loss*, Asilomar 2024 | `methods/geodesic_uncertainty_loss/` | 本地rev1初步跑通；rev2为首个复现方法 |
| `仅测地损失` | 同上，论文消融 | 同上，作者`ablation-study`配置 | 待rev2消融 |
| `测地＋加速度` | 同上，论文消融 | 同上，作者`ablation-study`配置 | 待rev2消融 |
| `测地＋不确定性` | 同上，论文消融 | 同上，作者`ablation-study`配置 | 待rev2消融 |
| `ChronoChart` | Foroushani et al., *ChronoChart: Setup-Agnostic Channel Charting for Label-Free Indoor Localization*, IPIN 2026 | `methods/chronochart/` | rev1 seed10已保存；rev2待重跑 |
| `N2D-CC` | Agostini et al., *Not-Too-Deep Channel Charting (N2D-CC)*, WCNC 2022 | 尚无论文专用本地实现 | 待适配rev2 |
| `即时三元组图谱` | Yassine et al., *Leveraging Triplet Loss and Nonlinear Dimensionality Reduction for On-the-Fly Channel Charting*, SPAWC 2022 | 尚无论文专用本地实现 | 待适配rev2 |
| `核心记忆流式图谱` | Taner et al., *Channel Charting for Streaming CSI Data*, Asilomar 2023 | 后续导入官方代码 | 待适配rev2 |
| `双记忆流式图谱` | Vindas, Guillaud, *Dynamic Channel Charting: Integrating Online Sample Selection with Continual Learning for Streaming CSI Data*, ICC 2025 | 后续按论文实现 | 待适配rev2 |
| `本文方法` | 本项目后续创新 | 尚未确定 | 基线完成后立项 |

本机Ferrand Triplet不是`即时三元组图谱`，不得混用名称或结果。

## 4. 当前任务

- 总任务：`docs/tasks/Benchmark_rev2_total_2026-12-01.md`。
- active task：`docs/tasks/Benchmark_rev2_preprocessing_2026-12-01.md`。
- 当前只实现并验证rev2低内存预处理及表3索引，不训练方法、不生成排名。
- rev1已有结果保存在`results/benchmark_rev1/`并由SOURCE文件明确标记旧版。

## 5. 代码与结果规则

- rev2预处理入口：`preprocess_dichasus_rev2.py`。
- rev1旧预处理代码保留作参考，不作为当前主入口。
- 公共指标：`common_metrics.py`；统一绘图：`run_adp_siamese.plot_chart`。
- 新方法代码放`methods/<method>/`，结果放`results/<experiment>/`。
- 不覆盖基线，不删除负结果，不手工抄写指标。
- 正式结果保存完整指标、embedding、图谱、配置、日志和可用checkpoint。
- 完整指标字段为`method, ct, tw, ks, mean_m, drms_m, median_m, p90_m, p95_m, max_m, source_json`。

## 6. 质量与Git

- 运行成功不等于质量通过；必须核对论文指标、图谱结构、训练稳定性和消融趋势。
- 每个任务完成后测试、commit并push到`github/codex/benchmark-rev2`，报告commit SHA。
- 原始TFRecord、数据缓存、大型checkpoint和临时日志不进入Git。
- 当前worktree：`D:\channel-charting-benchmark`。
