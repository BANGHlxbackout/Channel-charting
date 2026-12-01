# DICHASUS 数据版本核验

日期：2026-11-30

## 结论

`D:\Download\dichasus\` 不是导师 Benchmark 页面当前指向的 `rev2` 数据，而是 DaRUS `10.18419/DARUS-2854` 的 **version 2.0**。两者不是同一文件版本，不能把已有本地结果直接标为 Benchmark 页面对应的 rev2 结果。

## 可复核证据

本地文件与 DaRUS version 2.0 的官方 API 元数据完全匹配：

| 文件 | 本地大小 | 本地 MD5 | DaRUS 2.0 官方 MD5 |
|---|---:|---|---|
| `dichasus-cf02.tfrecords` | 4,862,708,952 | `95ab14e40536089b2365f76d72345403` | `95ab14e40536089b2365f76d72345403` |
| `dichasus-cf03.tfrecords` | 6,165,839,316 | `12e8d8458809400ef1e0524a0254c61c` | `12e8d8458809400ef1e0524a0254c61c` |
| `dichasus-cf04.tfrecords` | 11,027,760,402 | `847efb9caef7d3d997d9e23c68db375f` | `847efb9caef7d3d997d9e23c68db375f` |
| `specv2.0.json` | 3,736 | `cce58edb6d40998b929488a204ec4415` | `cce58edb6d40998b929488a204ec4415` |

DaRUS version 2.0 的文件 ID 为 cf02/cf03/cf04 = `119485/119486/119487`，spec = `119464`。

导师提供的 `dichasus-cf0x` 页面明确标记为 `rev2`，其页面下载项指向另一版数据。DaRUS version 3.0 API 的 cf02/cf03/cf04 文件 ID 为 `290198/290199/290200`，spec = `290317`，对应元数据为：

| 文件 | DaRUS 3.0 大小 | DaRUS 3.0 MD5 |
|---|---:|---|
| `dichasus-cf02.tfrecords` | 4,885,294,444 | `916e6a8a7358fdf8e17e50e9e923d1da` |
| `dichasus-cf03.tfrecords` | 5,946,549,946 | `fc78ef39b0626071b1740c325536ac6e` |
| `dichasus-cf04.tfrecords` | 11,071,618,276 | `834ba2b6dbb1bae5c60f4bb7d1fd3a2a` |
| `spec.json` | 4,231 | `6dbfe1a5f81e7db4742d7455ebecee37` |

因此，版本差异由文件大小、MD5、spec 大小和文件 ID 同时确认，不是命名差异。

## 20,851 与 20,997 的协议问题

Benchmark 表将 rev2 cf02–04 写成“全局四取一”，并记录 `20,851` 个点。这个数字不是表格自行编写的：测地损失论文第 II 节明确把完整训练集写为 `L=20,851`，表 I 给出的完整方法指标也是 MAE `0.330 m`、R95 `0.719 m`、KS `0.069`、CT/TW `0.998/0.998`。

但作者当前公开代码的 `dichasus_cf0x.py` 是把 rev2 cf02→cf03→cf04 直接拼接，再取 `shard(4, 0)` 作为训练集、`shard(4, 2)` 作为测试集，没有公开额外过滤。当前 DICHASUS 页面列出的三个 rev2 文件共有 `83,985` 条记录，直接四取一应得到 Train `20,997`、Test `20,996`。当前仓库的本地 V2 预处理入口 [preprocess_adp_old_shard.py](../../preprocess_adp_old_shard.py) 同样按 cf02→cf03→cf04 全局 `global_idx % 4 == 0` 取样，产物和仓库记录也是 `N=20,997`。

所以目前能确认的是：

1. 本地 V2 的实际研究资产是 `N=20,997`，不是论文的 `20,851`。
2. `20,851` 是论文原文数字，不应直接改成 `20,997`；但它不能由当前公开 rev2 文件和公开代码中的直接 `shard(4, 0)` 复现。
3. 差异可能来自论文时使用的数据快照、未公开过滤或论文/代码漂移；现有公开材料不足以确认原因。因此样本索引规则仍应标记为 `verification_required`，并向导师或作者询问论文所用索引清单/过滤规则。

## 官方教程怎样使用 rev2

需要区分两套官方材料：

- 通用 DICHASUS Channel Charting 与 ADP/时间戳不相似度教程使用旧版文件永久号 `/8`、`/9`、`/10`。不相似度教程还明确写明使用 `old` 数据而不是 `rev2`，对应 DaRUS version 2.0。
- 官方 rev2 说明页指出：rev2 来自同一批原始 I/Q 测量，但重新后处理；数据按时间排序，修复少量坏点，暴露规则测量间隔，并保留跨样本的全局时间/相位偏移以支持 Doppler-domain coherence。硬编码旧下载链接的教程仍会得到旧版。

rev2 不再像旧版一样把全局 sampling time offset（STO）归一为零。若旧 Channel Charting/ToA 代码假设整体时延接近零，官方给出的兼容步骤是：从频域 CSI 的相邻子载波相位斜率估计全局 offset，再乘相反的线性相位项消除它。参考发射机造成的天线特定 CPO/STO offset 仍须照常补偿，且官方说明这些 offset 在旧版和 rev2 间不变。

测地损失作者代码正是这样使用 rev2：下载文件永久号 `/14`、`/15`、`/16` 和 spec `/19`；读取 CSI 后先执行“Convert from rev2 back to rev1 format (normalize STO)”，再做参考信道 offset 补偿、IFFT、截取 13 个 CIR taps、阵列重排，最后拼接 cf02–cf04 并做 Train/Test shard。

## Benchmark 论文版本对应

| 表中项目 | 原文/官方代码使用版本 | 证据与执行含义 |
|---|---|---|
| ADP 孪生图谱/官方不相似度教程 | 旧版，DaRUS 2.0（可称 rev1/old） | 教程明确写 `old`，下载 `/8 /9 /10`。若统一刷 rev2，必须加入上述 global STO 兼容处理，不能直接沿用旧版预处理。 |
| 完整测地损失及其消融 | rev2，DaRUS 3.0 | 作者下载 notebook 明写 rev2，下载 `/14 /15 /16 /19`；论文写 `L=20,851`。这是表中已发表结果的版本。 |
| ChronoChart 的 DICHASUS 论文复现 | 旧版，DaRUS 2.0 | 官方 `examples/train_dichasus.ipynb` 下载 `/8 /9 /10`；因此表中“作者旧版全量、15 次中位”与代码方向一致。若统一迁移到 rev2，应作为新重评结果，不能冒充原文数值。 |
| N2D-CC、即时三元组、两种流式方法 | 原论文版本不能由当前表格直接认定 | 表中把它们列为待适配方法，而非给出同一 DICHASUS 协议下的已发表分数；需要逐篇确认原始数据集，再统一适配 rev2。 |

另有一个结果口径差异需要保留：测地损失论文表 I 是 MAE `0.330 m`，与 Benchmark 一致；作者仓库 README 当前展示的是 MAE `0.295 m`，而 R95/KS/CT/TW 仍为 `0.719/0.069/0.998/0.998`。在复现出运行聚合方式前，应以论文表 I 的 `0.330 m` 作为“已发表结果”，README 的 `0.295 m` 单独标注，不能混成同一条基准。

## 对 Benchmark 执行的直接影响

2026-11-30 当前用户决策：后续向导师说明并申请统一采用 **rev1 / old / DaRUS version 2.0** 推进 Benchmark；本地 V2 数据、预处理结果和历史结果继续作为执行基础，不下载 rev2 来替换当前主线。

- 固定 rev1 文件 MD5、cf02→cf03→cf04 拼接顺序、全局四取一索引和实际 `N=20,997`。
- 表中 rev2 的“完整测地损失”已发表数值保留为文献参考，不与 rev1 重跑结果冒充同协议直接排名。
- “ChronoChart”原文使用旧版数据，其已发表数值仍需核对运行次数、聚合方式和评价实现后才能作为 rev1 复现目标。
- 所有待复现方法统一使用相同 rev1 输入点、评测抽样点、仿射对齐函数和完整指标字段。

## 官方来源

- DaRUS version 2.0：<https://darus.uni-stuttgart.de/dataset.xhtml?persistentId=doi:10.18419/DARUS-2854&version=2.0>
- DaRUS version 2.0 API：<https://darus.uni-stuttgart.de/api/datasets/:persistentId/versions/2.0?persistentId=doi:10.18419/DARUS-2854>
- DICHASUS `dichasus-cf0x` rev2 页面：<https://dichasus.github.io/datasets/data/dichasus-cf0x/>
- DICHASUS rev2 使用说明：<https://dichasus.github.io/tutorials/tutorial/rev2-datasets/>
- DICHASUS 旧版不相似度教程 notebook：<https://dichasus.github.io/tutorials/tutorial/dissimilarity-metric-channelcharting/DissimilarityChannelCharting.ipynb>
- DaRUS version 3.0 API：<https://darus.uni-stuttgart.de/api/datasets/:persistentId/versions/3.0?persistentId=doi:10.18419/DARUS-2854>
- 测地损失论文与作者代码：<https://arxiv.org/abs/2412.01715>；<https://github.com/Jeija/Geodesic-Uncertainty-Loss-ChannelCharting>
- ChronoChart 官方代码：<https://github.com/Fraunhofer-IIS/ChronoChart>
