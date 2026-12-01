# 当前研究状态

- 更新日期：2026-12-01。
- 数据版本：DICHASUS cf02–04 rev2 / DaRUS version 3.0。
- 总任务：[Benchmark rev2总任务](../tasks/Benchmark_rev2_total_2026-12-01.md)。
- 当前active task：[rev2低内存预处理](../tasks/Benchmark_rev2_preprocessing_2026-12-01.md)。
- 当前阶段：预处理脚本已实现并通过单元测试，尚未在真实rev2数据上运行。

## 已完成

- 新Benchmark worktree已整理；rev1代码整理历史提交保留，当前工作分支切换为`github/codex/benchmark-rev2`。
- ChronoChart与完整测地损失本地已跑通源码已入库。
- ADP与ChronoChart rev1 seed10小型结果已入库并标记旧版。
- 官方rev2全局STO补偿公式、REFTX补偿关系和时间排序说明已核对。
- `preprocess_dichasus_rev2.py`已实现低内存两遍处理及内存映射输出。
- rev2预处理4项单元测试通过；仓库共12项测试通过。

## 当前协议

- 不使用同轨迹`%4` Train/Test划分。
- 预处理先生成cf02–04全量rev2规范数组，不采样、不划分。
- 全量rev2共83,403点；表3索引为拼接流的0、4、8……，共20,851点。
- 不创建`shard(4,2)`测试集；20,851点整体用于方法输入和离线评价。

## 当前下一动作

1. 将预处理脚本和文档commit/push到GitHub。
2. 在另一台电脑下载rev2 cf02–04、offset JSON和spec.json。
3. 运行预处理并回传`preprocess_manifest.json`与控制台日志。
4. 核对全量记录数、时间顺序、插值年龄分布和表3索引。
5. 通过预处理质量验收后进入`完整测地损失`rev2 seed10复现。

## rev1历史结果

- `results/benchmark_rev1/seed10/adp_siamese/source/`
- `results/benchmark_rev1/seed10/chronochart/source/`

这些结果保留为旧版参考，不进入rev2直接排名。
