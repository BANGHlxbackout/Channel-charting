# Channel Charting Benchmark

本仓库用于在统一 DICHASUS rev2 协议下复现导师 Benchmark 方法、完成公平评价，并在基线稳定后研究`本文方法`。

## 当前数据

- 原始数据：DICHASUS cf02、cf03、cf04，rev2 / DaRUS version 3.0。
- rev2预处理入口：`preprocess_dichasus_rev2.py`。
- 官方处理包含全局STO相位斜率补偿和REFTX天线级offset补偿。
- 预处理输出cf02→cf03→cf04全量83,403点，不创建同轨迹Train/Test划分。
- 同时保存`table3_indices.npy`：从拼接流取索引0、4、8……，得到表3使用的20,851点；这些点整体用于方法输入和离线评价。

## 代码入口

- `run_adp_fused.py`：ADP/时间戳融合距离和测地距离。
- `run_adp_siamese.py`：`ADP孪生图谱`及统一图谱绘制。
- `methods/chronochart/`：已初步跑通的 ChronoChart 作者代码快照。
- `methods/geodesic_uncertainty_loss/`：已初步跑通的`完整测地损失`作者代码快照。
- `common_dichasus.py`：统一加载预处理后的 DICHASUS 数组。
- `common_metrics.py`：统一 CT、TW、KS 和仿射距离指标。

## 当前任务

当前先在另一台电脑运行rev2低内存预处理；随后按 `docs/research/research_state.md`进入`完整测地损失`复现。

原始数据、checkpoint、TensorBoard 日志和大型缓存不进入 Git。
