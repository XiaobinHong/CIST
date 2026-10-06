"""Combine audited frozen Reddit node and link experiments."""
from pathlib import Path
import json
import numpy as np


root = Path('results')
node = json.loads((root / 'reddit_node_v1/summary.json').read_text())
link = json.loads((root / 'reddit_link_v1/summary.json').read_text())
for name, summary in (('node', node), ('link', link)):
    for dataset in ('Reddit-S', 'Reddit-M'):
        if dataset not in summary or not summary[dataset]['complete_3x3']:
            raise ValueError(f'Incomplete {name} frozen evaluation: {dataset}')


def fmt(value, scale=100):
    precision = 2 if scale == 100 else 4
    return (f"{value['mean'] * scale:.{precision}f} ± "
            f"{value['sd'] * scale:.{precision}f}")


lines = ['# CIST 在 MAGB Reddit 数据集上的实测结果', '',
         '两个任务分别用开发划分 60 选择配置，冻结配置后在划分 61–63 各运行种子 '
         '11、22、33。表中均值和样本标准差以三个划分的种子均值为单位；'
         '所有指标均从保存的测试预测重新计算。', '',
         '## 节点分类', '',
         '| 数据集 | 节点 / 类别 | 运行 | Accuracy (%) | Macro-F1 (%) | Brier | NLL |',
         '|---|---:|---:|---:|---:|---:|---:|']
for dataset, count, classes in (('Reddit-S', 15894, 20), ('Reddit-M', 99638, 50)):
    item = node[dataset]
    m = item['metrics']
    lines.append(f"| {dataset} | {count:,} / {classes} | {item['runs']} | "
                 f"{fmt(m['accuracy'])} | {fmt(m['macro_f1'])} | "
                 f"{fmt(m['brier'], 1)} | {fmt(m['nll'], 1)} |")

lines += ['', '节点任务采用转导设置：原图、全节点文本/图像特征参与谱滤波，'
          '只有训练节点标签进入拟合。split 60 用于调参，验证节点用于早停。', '',
          '## 链接预测', '',
          '| 数据集 | 运行 | AUROC (%) | AP (%) | F1 (%) | Accuracy (%) | Brier | NLL |',
          '|---|---:|---:|---:|---:|---:|---:|---:|']
for dataset in ('Reddit-S', 'Reddit-M'):
    item = link[dataset]
    m = item['metrics']
    lines.append(f"| {dataset} | {item['runs']} | {fmt(m['test_auroc'])} | "
                 f"{fmt(m['test_average_precision'])} | {fmt(m['test_f1'])} | "
                 f"{fmt(m['test_accuracy'])} | {fmt(m['test_brier'], 1)} | "
                 f"{fmt(m['test_nll'], 1)} |")

for dataset in ('Reddit-S', 'Reddit-M'):
    m = link[dataset]['metrics']
    auc_gain = 100 * (m['test_auroc']['mean'] - m['anchor_test_auroc']['mean'])
    nll_change = m['test_nll']['mean'] - m['anchor_test_nll']['mean']
    lines.append(f"{dataset} 相对相同四分支的基础概率均值，AUROC 变化 "
                 f"{auc_gain:+.2f} 个百分点，NLL 变化 {nll_change:+.4f}。")

lines += ['', '每个边划分先从传播图移除 2,000 条验证正边和 1,000 条测试正边，'
          '再计算谱窗口；训练使用 3,000 条可见正边。三组均搭配等量、互不重复的原图真实非边。'
          '链接模型使用跨频带可学习投影、边端点差与乘积表示和联合残差校准。'
          '其 `beta=0`，没有显式边残差图平滑。', '',
          '## 端点匹配负边测试', '',
          '| 数据集 | AUROC (%) | AP (%) | F1 (%) | 每次测试样本 | 两跳负边比例 |',
          '|---|---:|---:|---:|---:|---:|']
for dataset in ('Reddit-S', 'Reddit-M'):
    item = link[dataset]
    m = item['metrics']
    run_files = sorted((root / 'reddit_link_v1/runs' / dataset).glob('*/metrics.json'))
    fractions = [json.loads(path.read_text())['hard_negative_protocol']['two_hop_fraction']
                 for path in run_files]
    lines.append(f"| {dataset} | {fmt(m['hard_test_auroc'])} | "
                 f"{fmt(m['hard_test_average_precision'])} | {fmt(m['hard_test_f1'])} | "
                 f"{int(m['hard_pairs']['mean'])} | {np.mean(fractions) * 100:.2f}% |")

lines += ['', '附加测试为每条测试正边选择一个共享端点的真实非边，'
          '在 256 个候选中尽量匹配另一端的训练图度数；不参与模型选择。'
          '两跳比例是观测值，不能把整个附加测试解释成两跳非边测试。', '',
          '## 冻结配置与复核', '']
for dataset in ('Reddit-S', 'Reddit-M'):
    n = json.loads((root / 'reddit_node_v1/tuning' / dataset / 'selected.json').read_text())
    l = json.loads((root / 'reddit_link_v1/tuning' / dataset / 'selected.json').read_text())
    lines += [f'### {dataset}', '',
              f"节点网络：`{json.dumps(n['selected']['network'], ensure_ascii=False)}`", '',
              f"节点残差：`{json.dumps(n['selected']['residual'], ensure_ascii=False)}`", '',
              f"链接网络：`{json.dumps(l['selected']['network'], ensure_ascii=False)}`", '',
              f"链接残差：`{json.dumps(l['selected']['residual'], ensure_ascii=False)}`", '']
lines += ['逐次结果、划分、检查点、预测、源码快照和审核记录分别保存在 '
          '`results/reddit_node_v1/` 与 `results/reddit_link_v1/`。'
          '这些是 CIST 自身结果；本文未在这两个任务上重跑外部基线。', '']
destination = root / 'REDDIT_RESULTS.md'
destination.write_text('\n'.join(lines), encoding='utf-8')
print(destination)
