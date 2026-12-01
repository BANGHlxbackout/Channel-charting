# 当前研究状态

- 更新日期：2026-12-02。
- 当前目标：按导师《智能无线感知研究小组 Benchmark 进度表》在 **DICHASUS `rev2`** 上完成 7 个基线方法复现与统一排名，并在其上完成`本文方法`创新。
- 总任务：[Benchmark rev2：7 基线复现与本文方法总任务](../tasks/Benchmark_rev2_pipeline_and_phase1_2026-12-02.md)。
- 当前阶段：阶段 0 代码与底座改造已完成，准备在 Google Colab（挂载 Google Drive）拉取 `rev2` 数据生成统一 `N=20,851` 共享缓存，并推进阶段 1 首批 3 个基线（`完整测地损失`、`ADP孪生图谱`、`ChronoChart`）的 `seed10` 实验。

## 当前冻结决策（对齐导师 Benchmark 进度表）

- **数据集版本**：统一使用 **DICHASUS `cf02–04` `rev2`（DaRUS v3.0，`doi:10.18419/darus-2854`）**。
- **拼接与抽样**：按 `cf02 → cf03 → cf04` 顺序拼接，全局四取一（`global_idx % 4 == 0`），标准样本量 `N=20,851`（原始帧数 `18,602 + 22,643 + 42,158 = 83,403`）。
- **统一预处理入口**：`scripts/prepare_dichasus_rev2.py`（包含官方 `rev2` 全局 STO 相位斜率归一化 `normalize_global_sto`、`reftx-offsets` 校准、13 taps 提取，输出至共享 `processed_shard4/`）。
- **论文 vs 修复版预期参考**：`完整测地损失` 论文表 I 报 MAE `0.330 m`；因作者 Jeija 主分支修复了加速度损失 bug，跑出 MAE 在 **`0.295 m`** 左右属正常现象。
- **统一评测协议**：
  - 重复次数：最终表 3 报告 **20 次重复运行均值**（单种子 `seed10` 仅用于先期跑通与质量验证，不得冒充 20 次均值）。
  - 未收敛处理：记录各方法未收敛剔除次数与判据（待与导师确认统一阈值）。
  - 距离指标（MAE ↓ / P95 ↓）：在全部节点上做**全图最优仿射对齐**后计算。
  - 原图质量（KS ↓，CT / TW ↑）：在原图上有放回抽 `1/10` 点（`2,085` 点，**104 近邻**）计算，各方法共用输入点、抽样点与仿射对齐函数。
  - 流式与离线同台：流式法随时间更新，离线法输入同批 CSI；真实坐标仅用于评测时的仿射拟合。

## 历史 rev1 资产边界（不混入 rev2 排名）

- `results/benchmark_rev1/seed10/adp_siamese/source/` 与 `results/benchmark_rev1/seed10/chronochart/source/` 为早期 `rev1`（`N=20,997`）历史产物，**仅作历史参考**，不得直接填入 `rev2` 表 3。
- `methods/chronochart/scripts/generate_cache.py` 原为全量读取且未做 `rev2` 全局 STO 补偿，迁移至 `rev2` 时通过 `methods/chronochart/run_chronochart.py` 与 `TripletDatasetWithADP` 直接加载 `scripts/prepare_dichasus_rev2.py` 产出的共享缓存。

## 当前下一动作

1. 在 Google Colab（挂载 Google Drive 至 `/content/drive/MyDrive/channel-charting-rev2/`）下载并运行 `scripts/prepare_dichasus_rev2.py`，核验 `N=20,851` 与 TF 对拍误差，并生成共享 `metric_subset_seed10.npy`。
2. 依次在 Colab GPU 上运行 `完整测地损失`、`ADP孪生图谱`、`ChronoChart` 的 `seed10` 单种子实验，拉回结果核验完整指标与 raw/affine 图谱质量。
