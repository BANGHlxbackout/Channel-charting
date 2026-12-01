# Google Colab + Google Drive 运行手册（DICHASUS rev2）

本手册记录使用本地 `colab` CLI 在 Colab GPU 上推进 `benchmark-rev2` 阶段 0 / 阶段 1 的标准流程。

## 目录约定（Google Drive）

挂载路径：`/content/drive/MyDrive/channel-charting-rev2/`

- `raw/`：DaRUS 3.0 原始文件（`dichasus-cf02~04.tfrecords`、`spec.json`、`reftx-offsets-*.json`，约 21.9 GB）
- `processed_shard4/`：统一 `N=20,851` 共享缓存（`H.npy`、`UE_pos.npy`、`timestamps.npy`、`snr.npy`、`indices.npy`、`metadata.json`、`metric_subset_seed10.npy`，约 70 MB）
- `results/seed10/`：
  - `full_geodesic_loss/`（`完整测地损失`）
  - `adp_fused/` & `adp_siamese/`（`ADP孪生图谱`）
  - `chronochart/`（`ChronoChart`）

## 标准执行步骤

1. **创建 Colab GPU 会话并挂载 Drive**：
   ```bash
   colab new --gpu T4 -s rev2-bench
   colab drivemount -s rev2-bench /content/drive
   ```
2. **同步仓库代码至 Colab VM 并安装缺失依赖**：
   - 将仓库打包上传或 `git clone` 对应 `benchmark-rev2` 分支到 `/content/Channel-charting`
   - 安装补充包与中文字体：`apt-get update && apt-get install -y fonts-noto-cjk` + `pip install -q tfrecord tensorboard protobuf torchjd[full]==0.8.0 pytorch-metric-learning pot lightning omegaconf`
3. **阶段 0：下载并预处理 `rev2`（含 TF 对拍校验）**：
   ```bash
   python3 scripts/prepare_dichasus_rev2.py --download \
     --raw-dir /content/drive/MyDrive/channel-charting-rev2/raw \
     --out-dir /content/drive/MyDrive/channel-charting-rev2/processed_shard4 \
     --subset-seed 10 \
     --verify-tf 100
   ```
4. **阶段 1-A：`完整测地损失`（seed10）**：
   ```bash
   python3 methods/geodesic_uncertainty_loss/run_geodesic.py \
     --data-dir /content/drive/MyDrive/channel-charting-rev2/processed_shard4 \
     --subset-path /content/drive/MyDrive/channel-charting-rev2/processed_shard4/metric_subset_seed10.npy \
     --variant full --seed 10 \
     --out-dir /content/drive/MyDrive/channel-charting-rev2/results/seed10/full_geodesic_loss
   ```
5. **阶段 1-B：`ADP孪生图谱`（seed10）**：
   ```bash
   python3 run_adp_fused.py --rev2 \
     --data-path /content/drive/MyDrive/channel-charting-rev2/processed_shard4 \
     --stride 1 --seed 10 --distance-only --flat-out-dir \
     --out-dir /content/drive/MyDrive/channel-charting-rev2/results/seed10/adp_fused

   python3 run_adp_siamese.py --rev2 \
     --data-path /content/drive/MyDrive/channel-charting-rev2/processed_shard4 \
     --distance-run /content/drive/MyDrive/channel-charting-rev2/results/seed10/adp_fused \
     --subset-path /content/drive/MyDrive/channel-charting-rev2/processed_shard4/metric_subset_seed10.npy \
     --stride 1 --seed 10 --flat-out-dir \
     --out-dir /content/drive/MyDrive/channel-charting-rev2/results/seed10/adp_siamese
   ```
6. **阶段 1-C：`ChronoChart`（seed10）**：
   ```bash
   python3 methods/chronochart/run_chronochart.py \
     --data-dir /content/drive/MyDrive/channel-charting-rev2/processed_shard4 \
     --subset-path /content/drive/MyDrive/channel-charting-rev2/processed_shard4/metric_subset_seed10.npy \
     --seed 10 \
     --out-dir /content/drive/MyDrive/channel-charting-rev2/results/seed10/chronochart
   ```
