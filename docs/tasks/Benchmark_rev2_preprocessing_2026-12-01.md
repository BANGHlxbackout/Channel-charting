# 当前任务：DICHASUS cf02–04 rev2低内存预处理

- 状态：IMPLEMENTED_PENDING_REAL_DATA_RUN
- 日期：2026-12-01
- 脚本：`preprocess_dichasus_rev2.py`
- 测试：`tests/test_preprocess_dichasus_rev2.py`

## 作用范围

- 按官方rev2教程处理cf02、cf03、cf04。
- 逐记录处理并使用`.npy`内存映射写盘，避免把全部CSI保存在内存。
- 保存全量rev2数组、原始全局索引、来源文件、文件内索引、位置插值年龄和全局STO估计。
- 保存表3统一使用的20,851个节点索引，不创建Train/Test。
- 验证rev2文件MD5、时间顺序和输出形状。

## 官方处理顺序

1. 解析频域CSI并执行fftshift。
2. 按官方相邻子载波相位斜率公式补偿全局STO。
3. 应用REFTX天线级CPO/STO offset补偿。
4. 按rev2 `spec.json`重排四个阵列。
5. IFFT到时域。
6. 截取tap `[507:520]`并整理为`(N,32,13)`。
7. 保持rev2原始时间顺序，不重新排序。

## 输入

`--raw-dir`目录需要：

- `dichasus-cf02.tfrecords`
- `dichasus-cf03.tfrecords`
- `dichasus-cf04.tfrecords`
- 三个对应的`reftx-offsets-*.json`
- rev2 `spec.json`

## 输出

- `H.npy`
- `UE_pos.npy`
- `timestamps.npy`
- `AP_pos.npy`
- `gt_interp_age_tachy.npy`
- `raw_global_indices.npy`
- `source_file.npy`
- `source_local_indices.npy`
- `global_sto_increment.npy`
- `table3_indices.npy`
- `preprocess_manifest.json`

## 明确不做

- 不执行`%4` Train/Test划分。
- 不创建相邻的`shard(4,2)`测试集。
- 不训练任何方法。
- 不使用GT筛选或调参。

## 运行命令

```powershell
python preprocess_dichasus_rev2.py `
  --raw-dir "<rev2数据目录>" `
  --out-dir "<输出目录>"
```

默认执行官方文件MD5校验。只有已在外部完成哈希核验时才允许使用`--skip-md5`。

## 验收清单

- [ ] 输入文件MD5与rev2官方元数据一致。
- [ ] 三个TFRecord计数成功并写入manifest。
- [ ] 记录数分别为18,602、22,643、42,158，全量为83,403。
- [ ] `table3_indices.npy`为0、4、8……、83,400，共20,851个索引。
- [ ] 输出shape/dtype与manifest一致。
- [ ] `negative_timestamp_differences == 0`；否则停止。
- [ ] 所有输出有限，无NaN/Inf。
- [ ] 不发生内存中全量CSI堆积。
- [ ] 表3索引只用于统一节点选择，不被描述为独立Train/Test划分。
- [ ] 真实数据运行日志和manifest回传主仓库。

## 停止条件

- rev2 MD5不匹配。
- spec阵列数量或天线数量不等于4/32。
- TFRecord计数不等于18,602、22,643、42,158，或在两次遍历间变化。
- 时间戳不是非递减顺序。
- 输出存在NaN/Inf或数量不一致。
- 另一台电脑内存/磁盘不足以完成内存映射输出。

## 当前检查点

- 官方rev2处理顺序已核对。
- 低内存预处理脚本已实现。
- 3项单元测试通过。
- 尚未在真实rev2文件上运行。
- 20851来源已确认：83,403点拼接流取索引0、4、8……，不创建测试集。
- 下一动作：将脚本push到GitHub，由另一台电脑下载rev2并运行，回传manifest和日志。
