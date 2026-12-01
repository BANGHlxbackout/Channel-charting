# Benchmark rev2：7 基线复现与本文方法总任务

- 建立日期：2026-12-02
- 分支：`benchmark-rev2`
- 对齐依据：导师《无监督信道图谱定位》Benchmark 进度表（表 1 / 表 2 / 表 3 / 表 3 续）
- 数据基准：DICHASUS `cf02–04` `rev2`（DaRUS v3.0，全局四取一 `shard(4, 0)`，`N=20,851`）

## 1. 表格方法、已发表参考值与复现口径

| 序号 | 方法名称 | 类型 | 官方/参考代码 | 表 2 已发表参考值 | 复现与适配要点 |
|---|---|---|---|---|---|
| 1 | `完整测地损失` | 离线 | `methods/geodesic_uncertainty_loss/run_geodesic.py --variant full` | 论文：`0.330 / 0.719 / 0.069`；CT/TW `0.998/0.998`（Jeija `main` 修复加速度损失 bug 后 README 报 `0.295 m`） | 原生 `rev2`（`N=20,851`）；已将 `1_AllAntennas.ipynb` 脚本化，含 `ablation-study` 三项消融开关 |
| 2 | `仅测地损失` | 消融 | `run_geodesic.py --variant geodesic_only` | `0.340 m`（表 2） | `DeterministicDissimilarityMetric` + `realization_count=1` + `max_hoplength=1500` + `acc=0` |
| 3 | `测地＋加速度` | 消融 | `run_geodesic.py --variant geodesic_acc` | `0.318 m`（表 2） | `DeterministicDissimilarityMetric` + `realization_count=1` + `max_hoplength=1500` + `acc=1e-4` |
| 4 | `测地＋不确定性` | 消融 | `run_geodesic.py --variant geodesic_unc` | `0.339 m`（表 2） | `ADPDissimilarityMetric + VelocityDissimilarityMetric` + `realization_count=8` + `acc=0` |
| 5 | `ADP孪生图谱` | 离线 | `run_adp_fused.py` + `run_adp_siamese.py` | 论文原用 `rev1` 五取一（16,797 点） | 接入 `common_dichasus.load_rev2_dataset`（`N=20,851`）与统一 `common_metrics.evaluate_and_save` |
| 6 | `ChronoChart` | 离线 | `methods/chronochart/run_chronochart.py` | `0.264 / 0.633 / 0.0546`；CT/TW `0.998/0.998`（旧版全量 15 次中位，表 3 单列） | 已补齐 `src/localization/data/`，接入统一 `rev2` `N=20,851` 缓存并执行全量 `20,851` 点无掩码推理 |
| 7 | `N2D-CC` | 离线 | 待建（WCNC 2022） | 原论文用 QuaDRiGa 仿真 | 实现 2D-DFT 2 阶矩 + CAE + UMAP 并适配 DICHASUS `rev2` |
| 8 | `即时三元组图谱` | 离线 | 待建（SPAWC 2022） | 原论文用 DeepMIMO O1 | 实现 Isomap 初始化 + 稀疏编码器 + 时间三元组损失（区分于 Ferrand Triplet） |
| 9 | `核心记忆流式图谱` | 流式 | 参考 `IIP-Group/ChannelCharting_StreamingCSI` | 原论文用 `rev1` `cf02/cf03` | 在 `rev2` `cf02→cf03→cf04` 时序流（`N=20,851`）上重跑 |
| 10 | `双记忆流式图谱` | 流式 | 待建（ICC 2025） | 原论文用 `rev1` `cf-02-R / cf-03` | 按 ICC 2025 实现双记忆回放与在线样本选择，同流重跑 |
| 11 | `本文方法` | 创新 | 待建 | — | 在基线排名稳定、最强可复现基线确立后提出并验证 |

## 2. 分阶段执行路线

### 阶段 0：`rev2` 底座重构、公共模块统一与 Colab 数据准备（当前）
1. 在 `benchmark-rev2` 分支统一公共函数：`common_metrics.py`（`load_or_create_metric_subset`、`plot_chart`、`evaluate_and_save`）与 `common_dichasus.py`（`load_rev2_dataset`，解耦旧 P2 划分）。
2. 统一预处理脚本 `scripts/prepare_dichasus_rev2.py`（支持 DaRUS 3.0 下载与字节校验、全局 STO 相位斜率归零、导出 `H.npy`/`UE_pos.npy`/`timestamps.npy`/`snr.npy`/`indices.npy`/`metadata.json`、`metric_subset_seed10.npy`、内置 `--verify-tf` 对拍）。
3. 补齐 `methods/chronochart/src/localization/data/`，将三个首批基线转换为无头 `.py` CLI 脚本，产物直接保存至 Google Drive。
4. 在 Colab 挂载 Google Drive（`/content/drive/MyDrive/channel-charting-rev2/`），拉取 `rev2`（~21.9 GB 存 `raw/`）并生成共享 `processed_shard4/`（`N=20,851`，~70 MB）。

### 阶段 1：首批 3 个基线单种子（`seed10`）复现与质量验收
1. 在 Colab GPU 上依次运行：`完整测地损失`（`run_geodesic.py --variant full --seed 10`，预期 MAE 若在 `0.295–0.330 m` 区间均属正常）、`ADP孪生图谱`（`run_adp_fused.py` + `run_adp_siamese.py`）、`ChronoChart`（`run_chronochart.py --seed 10`）。
2. 所有权重、日志、`embedding.npz`、`result.json`、`metrics.csv` 和图谱实时持久化至 Google Drive；拉回结果逐张目视检查 `chart_raw.png` / `chart_affine.png`。

### 阶段 2：补齐剩余 4 个基线单种子（`seed10`）
按 `核心记忆流式图谱` → `双记忆流式图谱` → `N2D-CC` → `即时三元组图谱` 顺序在同协议 `rev2`（`N=20,851`）上完成 `seed10` 复现与验收。

### 阶段 3：测地损失消融与 20 次重复运行统计
1. 完成`仅测地损失`、`测地＋加速度`、`测地＋不确定性`三项消融。
2. 统一 20 次随机种子列表与未收敛剔除判据（如发散/NaN/异常高 loss 剔除阈值，参照作者 `ablation-study` 取最低 loss 思路并如实登记剔除次数），填入表 3 与表 3（续）。

### 阶段 4：`本文方法`设计与验证
基于阶段 3 确立的最强可复现基线与全量误差分布定位瓶颈，设计原创方法并完成同协议 20 次重复实验与消融。
