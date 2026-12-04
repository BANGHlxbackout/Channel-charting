# Channel Charting Benchmark

本仓库用于在统一 DICHASUS rev2 协议下复现导师 Benchmark 方法、完成公平评价，并在基线稳定后研究`本文方法`。

## 当前数据

- rev1数据：DICHASUS cf02、cf03、cf04，rev1 / old / DaRUS version 2.0。
- rev2数据：rev2_data
- 默认rev1原始数据Windows目录：`D:\Download\dichasus`。
- rev1数据预处理入口：`scripts/preprocess_adp_old_shard.py`。
- rev1数据拼接和抽样：cf02→cf03→cf04，全局四取一，`N=20,997`。
- rev2数据拼接和抽样：cf02→cf03→cf04，全局四取一，`N=20,851`。

## 代码入口

- `run_adp_fused.py`：ADP/时间戳融合距离和测地距离。
- `run_adp_siamese.py`：`ADP孪生图谱`及统一图谱绘制。
- `methods/chronochart/`：已初步跑通的 ChronoChart 作者代码快照。
- `methods/geodesic_uncertainty_loss/`：已初步跑通的`完整测地损失`作者代码快照。
- `common_dichasus.py`：统一加载预处理后的 DICHASUS 数组。
- `common_metrics.py`：统一 CT、TW、KS 和仿射距离指标。

## 当前任务

先完成代码整理并推送 GitHub；随后按 `docs/research/research_state.md`指向的执行文档开展实验。

checkpoint、TensorBoard 日志和大型缓存不进入 Git。
