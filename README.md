# CIST

完整实现手稿当前的联合图正则残差模型。项目名和主方法名均为 CIST，版本标识为
`CIST-graph-joint-v1`；旧方法及其结果存放在服务器 `legacy/` 和 `results/legacy/`。

本地完整文件索引见 [INDEX.md](INDEX.md)。LaTeX 项目位于 `manuscript/cvpr2026/`，
旧工程位于 `legacy/GraphTopicQwen/`，历次方案与实验记录位于 `research_proposals/`。

## 模型

1. 将图对称化、去重并加自环，构建归一化拉普拉斯 L。
2. 固定的三个 Bernstein 窗口对文本和图像特征分别滤波。每个模态使用跨频带共享的
   可学习线性投影（256 维），连接后送入 LayerNorm、512 维 GELU MLP 与 softmax。
   投影与分类器共同训练，不使用 PCA。
3. 对每个参照分支联合拟合 `Z = T B + S A`，目标包括允许标签位置上的平方残差、
   `beta/(2N) tr(Z^T L Z)`、`eta/2 ||B||²` 和 `mu/2 ||A||²`。
4. 用 float64 Gram 和 Cholesky 求解精确 Schur 系统。条件创新曲率包含
   `E^T Q E + eta D^T D + mu I`，同时保留跨频带协方差。
5. 四个半折/模态分支平均，修正后投影到单纯形；在三外折候选上拟合唯一标量 a，
   输出 `(1-a) p_base + a p_proposed`。校准直接优化最终概率的 Brier 或 NLL。
6. 每次训练使用 16 个单模态网络。最终重拟合与折外监督均严格分离标签。

`cist/data.py` 负责数据检查、哈希和谱缓存，`network.py` 负责可学习投影与训练，
`residual.py` 负责联合目标与解析分解，`calibration.py` 负责最终概率校准，
`pipeline.py` 负责折划分、保存和完整训练，`tuning.py` 负责验证选择。
`inference.py` 可从保存的四分支检查点重新预测全部节点。

## 服务器结构

```text
/data/CIST/
  cist/                 新版模型包与统一 CLI
  configs/              调参计划
  scripts/              启动与迁移工具
  tests/                解析、标签隔离与完整流程检查
  data/Movies,Arts       指向保留原始文件的数据入口
  data_sources/         原有 original、clip、magb 数据
  cache/bernstein-v1/    不含监督拟合的谱缓存
  results/graph_joint_v1/ 新版调参与正式结果
  results/legacy/       原实验结果与原始元数据
  legacy/               原代码、旧模型与运行工具
  logs/,reports/        日志、迁移记录与验证报告
```

服务器环境为 `/data/MMGraphConflict/.venv-motivation/bin/python`（Python 3.11）。
不将 `.arts_deps` 加入该环境的 PYTHONPATH：那是历史 Python 3.10 扩展。

## 运行

在项目根目录运行；CUDA 严格确定性矩阵乘法需要环境变量。

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=/data/MMGraphConflict/.venv-motivation/bin/python
$PY -m unittest discover -s tests -v
$PY -m cist prepare --dataset Movies
$PY -m cist tune --dataset Movies --seeds 11 --device cuda:0
$PY -m cist evaluate --dataset Movies --split-seed 61 --seeds 11 22 33 --device cuda:0
$PY -m cist summarize
$PY -m cist predict --dataset Movies --run-dir results/graph_joint_v1/runs/Movies/split61_seed11
```

`scripts/run_dataset.sh DATASET GPU` 执行开发调参和三个划分的正式训练；
`scripts/launch.py DATASET GPU` 启动持久后台任务并打印 PID 和日志路径。
只有检查点、预测和指标全部写完后才生成 `metrics.json`，重复启动会跳过相同配置的完成运行。

## 实验协议

使用匹配的 768 维 CLIP 商品图 Movies 和 Arts，生成 60/20/20 节点划分。
split 60 用于调参；split 61、62、63 配合 seeds 11、22、33 冻结验证。
`configs/search.json` 预先定义六个基础网络候选，并将前两名送入完整嵌套残差搜索。
搜索包含 beta=0。选择依据是验证 accuracy，其次 Brier 和 NLL；无测试集调参。
基础网络按验证 Brier 早停。均值/SD 以三个划分的种子均值为统计单位。

理论保证仅针对正则化拟合目标和固定折外候选的经验校准损失，不保证重训后的测试改善。
现阶段验证主模型，不运行外部基线和架构消融。

## MAGB Reddit 验证

`Reddit-S` 和 `Reddit-M` 使用 MAGB 的 RoBERTa 文本特征、CLIP ViT-L 图像特征及原图。
节点分类沿用上述 CIST 模型，开发划分 60 调参，划分 61–63 各运行种子 11、22、33。
两项任务的输入来源相同，但链接预测单独生成边划分和谱缓存。

链接预测先从去重无向图移除 2,000 条验证正边及 1,000 条测试正边，
随后仅用剩余训练图计算三个 Bernstein 频带。每个划分抽取 3,000 条可见训练正边，
训练、验证、测试各配等量且互不重叠的真实非边。每个单模态分支学习共享线性投影，
按频带连接端点绝对差与逐元素积，并以 MLP 预测边概率。四分支、三外折校准与
Schur 联合残差拟合沿用 CIST；链接任务的残差图惩罚固定为 `beta=0`，
图信息通过训练图谱滤波进入边表示。开发划分 60 按验证 AUROC、AP、NLL 选配置。
另报告共享端点且匹配另一端度数的真实非边附加测试，并记录其中实际两跳非边的比例。

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
PY=/data/MMGraphConflict/.venv-motivation/bin/python
bash scripts/run_reddit_node.sh Reddit-S 0
bash scripts/run_reddit_link.sh Reddit-S 2
$PY -m cist summarize --output-root results/reddit_node_v1
$PY -m cist.link_cli summarize --output-root results/reddit_link_v1
```

逐次检查点、预测、配置和审计报告分别位于 `results/reddit_node_v1/` 与
`results/reddit_link_v1/`。链接任务的 `results/reddit_link_smoke/` 只是短训练集成检查，
不得与冻结测试混用。
