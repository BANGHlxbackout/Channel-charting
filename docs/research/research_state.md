# 当前研究状态

- 更新日期：2026-12-01。
- 当前目标：按导师《智能无线感知研究小组 Benchmark 进度表》在 **DICHASUS `rev2`** 上完成 7 个基线方法复现与统一排名，并在其上完成`本文方法`创新。
- 总任务：[Benchmark rev2：7 基线复现与本文方法总任务](../tasks/Benchmark_rev2_progress_2026-12-01.md)。
- 当前阶段：已从 `rev1`（`N=20,997`）切换至 **`rev2`（`N=20,851`）**，已完成 `rev2` 预处理脚本（`preprocess_rev2_shard.py`）与路径兼容改造；准备在 Colab/GPU 环境拉取 `rev2` 原始数据并跑通首个单种子验证（`完整测地损失`）。

## 当前冻结决策（对齐导师 Benchmark 进度表）

- **数据集版本**：统一使用 **DICHASUS `cf02–04` `rev2`（DaRUS v3.0，`doi:10.18419/darus-2854`）**。
- **拼接与抽样**：按 `cf02 → cf03 → cf04` 顺序拼接，全局四取一（`global_idx % 4 == 0`），标准样本量 `N=20,851`（原始帧数 `18,602 + 22,643 + 42,158 = 83,403`）。
- **统一预处理入口**：`preprocess_rev2_shard.py`（包含官方 `rev2` 全局 STO 相位斜率归一化 `normalize_global_sto`、`reftx-offsets` 校准、13 taps 提取，输出至 `datasets/dichasus_rev2_shard4/`）。
- **统一评测协议**：
  - 重复次数：最终表 3 报告 **20 次重复运行均值**（单种子 `seed10` 仅用于先期跑通与质量验证，不得冒充 20 次均值）。
  - 未收敛处理：记录各方法未收敛剔除次数与判据（待与导师确认统一阈值）。
  - 距离指标（MAE ↓ / P95 ↓）：在全部节点上做**全图最优仿射对齐**后计算。
  - 原图质量（KS ↓，CT / TW ↑）：在原图上有放回抽 `1/10` 点（`2,085` 点，**104 近邻**）计算，各方法共用输入点、抽样点与仿射对齐函数。
  - 流式与离线同台：流式法随时间更新，离线法输入同批 CSI；真实坐标仅用于评测时的仿射拟合。

## 历史 rev1 资产边界（不混入 rev2 排名）

- `results/benchmark_rev1/seed10/adp_siamese/source/` 与 `results/benchmark_rev1/seed10/chronochart/source/` 为早期 `rev1`（`N=20,997`）历史产物，**仅作历史参考**，不得直接填入 `rev2` 表 3。
- `methods/chronochart/scripts/generate_cache.py` 原为全量读取且未做 `rev2` 全局 STO 补偿，迁移至 `rev2` 时需直接使用 `preprocess_rev2_shard.py` 输出转换或补齐全局 STO 补偿与四取一。

## 当前下一动作

1. 将本地 `rev2` 改造提交并推送至 GitHub `codex/benchmark-rev1`。
2. 在 Google Colab（GPU 运行时）挂载 Google Drive，下载 `rev2` `cf02–04` 与 `spec.json`，运行 `preprocess_rev2_shard.py` 验证样本数为 `20,851`。
3. 跑通 `完整测地损失`（`methods/geodesic_uncertainty_loss/1_AllAntennas.ipynb`）单种子，核对与论文（MAE `0.330 m`）/ 官方 GitHub 修复版（MAE `0.295 m`）的差距，并向导师确认基准口径与未收敛判据。
