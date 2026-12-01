# 阶段零执行文档：Benchmark 本地代码整理与 GitHub 入库

- 状态：COMPLETE
- 说明：这是rev1代码整理的历史任务；当前执行入口已切换为`Benchmark_rev2_preprocessing_2026-12-01.md`，不得从本文末尾恢复旧阶段一。
- 日期：2026-12-01
- 工作区：`D:\channel-charting-benchmark`
- 分支：`codex/benchmark-rev1`
- 远程：`github`

## 作用范围

- 清理新分支继承的旧研究目录、旧方法、旧结果和旧任务。
- 保留 ADP 核心代码、唯一 rev1 预处理入口、公共数据加载、公共指标和绘图。
- 将本地已初步跑通的 ChronoChart 与完整测地损失必要源码整理到 `methods/`。
- 整理 ADP 与 ChronoChart seed10 小型已有结果到 `results/benchmark_rev1/seed10/*/source/`。
- 完成导入测试、commit并推送 GitHub。

## 不在范围

- 不训练模型。
- 不重新计算 Benchmark 指标。
- 不修改方法算法和超参数。
- 不启动阶段一或后续实验。

## 验收清单

- [x] 顶层只保留当前 Benchmark 必要目录和文件。
- [x] `preprocess_adp_old_shard.py`是该历史任务当时的rev1预处理入口。
- [x] 当前 rev1 预处理代码与主工作区已跑通版本逐文件一致。
- [x] ChronoChart 与完整测地损失代码可从主仓库路径导入。
- [x] ChronoChart和完整测地损失选定源码与本地已跑通文件哈希一致。
- [x] seed10 source 结果已整理且哈希可追溯。
- [x] 目标测试通过。
- [x] Git diff逐文件审查完成；作者源码保留原有空白格式，不对复制代码做格式化改写。
- [x] 根提交 `02f95b246d105254a43311e26f105f367b321ed6`已成功push到`github/codex/benchmark-rev1`。

## 停止条件

- 复制代码缺少运行所需模块。
- 必须修改算法才能完成导入。
- 源结果哈希与原目录不一致。
- 清理会影响原主工作区或原外部目录。
- push需要覆盖远程已有历史。

## 当前检查点

- 新worktree已创建。
- 旧worktree已删除。
- 旧研究目录、旧方法、旧结果和旧测试已从新分支删除。
- 两份方法源码和seed10 source结果已复制，并与本地源逐文件核验一致。
- 当前预处理文件已恢复为主工作区已跑通版本，本阶段不做重构。
- Python源码编译和三组导入检查通过；保留的8项单元测试通过。
- 阶段零已完成。原“复算rev1保存结果”下一动作已由导师最新rev2协议取消；当前下一动作以`docs/research/research_state.md`为准。
