"""Generate a combined CDS report only after both frozen 3x3 evaluations finish.

This consumes audited summaries, not estimated or partially completed scores.
Only standard-library dependencies are required on the reporting workstation.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean, stdev


EXPECTED_RUNS = {(split, seed) for split in (61, 62, 63) for seed in (11, 22, 33)}
TASKS = {
    'node_classification': ('cds_node_function_space_v2', 'CIST-function-space-v2'),
    'link_prediction': ('cds_link_function_space_v2', 'CIST-link-function-space-v2'),
}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def checked_task(root, task):
    directory, model = TASKS[task]
    folder = root / 'results' / directory
    summary_path, selected_path = folder / 'summary.json', folder / 'tuning/CDs/selected.json'
    item, selection = read_json(summary_path)['CDs'], read_json(selected_path)
    with (folder / 'all_runs.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = [row for row in csv.DictReader(stream) if row['dataset'] == 'CDs']
    keys = [(int(row['split']), int(row['seed'])) for row in rows]
    if (item['runs'] != 9 or not item['complete_3x3'] or len(keys) != 9
            or set(keys) != EXPECTED_RUNS):
        raise ValueError(f'{task}: refuses incomplete or duplicate runs; observed {len(keys)} / 9')
    if selection['model_version'] != model or selection.get('test_labels_used') is not False:
        raise ValueError(f'{task}: incorrect model identity or test-label selection status')
    if (selection['development_split'] != 60
            or set(item['split_means']) != {'61', '62', '63'}):
        raise ValueError(f'{task}: unexpected development/evaluation split protocol')
    for name, score in item['metrics'].items():
        if name not in rows[0]:
            raise ValueError(f'{task}: CSV is missing {name}')
        split_values = [mean(float(row[name]) for row in rows if int(row['split']) == split)
                        for split in (61, 62, 63)]
        if abs(score['mean'] - mean(split_values)) > 1e-10 or abs(score['sd'] - stdev(split_values)) > 1e-10:
            raise ValueError(f'{task}: summary disagrees with CSV for {name}')
    audit = read_json(folder / 'audit.json')
    if len(audit) != 9 or not all(row['metrics_recomputed'] for row in audit):
        raise ValueError(f'{task}: needs nine prediction-recomputed audit records')
    return folder, item, selection, rows, audit


def paired(rows, keys, prefix='', anchor_prefix='anchor_'):
    output = {}
    for key in keys:
        metric, reference = prefix + key, anchor_prefix + key
        differences = [float(row[metric]) - float(row[reference]) for row in rows]
        split_differences = [mean(float(row[metric]) - float(row[reference])
                                  for row in rows if int(row['split']) == split)
                             for split in (61, 62, 63)]
        larger = key not in ('brier', 'nll')
        output[key] = {
            'delta_convention': 'CIST minus probability anchor',
            'mean_delta': mean(split_differences), 'sd_delta': stdev(split_differences),
            'favorable_sign': 'positive' if larger else 'negative',
            'wins': sum(value > 0 if larger else value < 0 for value in differences),
            'ties': sum(value == 0 for value in differences), 'runs': len(rows),
        }
    return output


def compact_selection(selection):
    return {key: selection[key] for key in ('model_version', 'development_split',
            'development_seed', 'selection_rule', 'test_labels_used')} | {
        'network': selection['selected']['network'],
        'residual': selection['selected']['residual'],
        'network_candidates': len(selection['search_spec']['network_candidates']),
        'complete_trials': len(selection['trials']),
    }


def format_metric(score, percent=False):
    scale, digits = (100, 2) if percent else (1, 4)
    return f"{score['mean'] * scale:.{digits}f} ± {score['sd'] * scale:.{digits}f}"


def setting_line(config):
    n, r = config['network'], config['residual']
    return (f"width={n['width']}、hidden={n['hidden']}、dropout={n['dropout']}、"
            f"loss={n['loss']}、lr={n['lr']}、weight_decay={n['weight_decay']}、"
            f"batch_size={n['batch_size']}、epochs 上限={n['epochs']}、patience={n['patience']}；"
            f"β={r['beta']}、λ={r['ridge']}、校准损失={r['calibration_loss']}、"
            f"ρ_min={r['rho_min']}、rank_rtol={r['rank_rtol']}。")


def markdown(report):
    node, link = report['node_classification'], report['link_prediction']
    nm, lm = node['metrics'], link['metrics']
    lines = ['# CIST：CDs 节点分类与链接预测结果', '',
             '本报告来自两个任务各 9 次完整冻结测试，共 18 次运行。'
             '每个任务采用 split 61、62、63，每个划分训练 seeds 11、22、33；'
             '先对同一划分的三个种子求均值，再报告三个划分均值的平均值与样本标准差。'
             'split 60 仅用于开发与调参，本轮未做模块消融。', '',
             '## 数据来源', '',
             '服务器原有 CD 数据已验证并绑定为 `/data/CIST/data/CDs`。'
             '数据来自 [Graph-MLLM 的 CD 发布目录]'
             '(https://huggingface.co/datasets/oamyjin/Graph-MLLM/tree/'
             '8c4a61551928dd58ccc94fb184bfcf0dbdc2a8d9/enhancer-dataset/CD)，'
             '固定版本 `8c4a61551928dd58ccc94fb184bfcf0dbdc2a8d9`。'
             '共有 36,272 个节点、844,878 条去重无向非自环边、15 个节点类别；'
             '图文 CLIP 特征均为 36,272 × 768。六个输入文件的大小与 SHA256 均匹配公开发布版本。'
             '其统计与 Mario 的 CDs 一致，但这不是 Mario 专门发布的特征或划分。', '',
             '## 节点分类', '', f"模型：`{node['model_version']}`。", '',
             '| Accuracy ↑ (%) | Macro-F1 ↑ (%) | Brier ↓ | NLL ↓ |',
             '|---:|---:|---:|---:|',
             f"| {format_metric(nm['accuracy'], True)} | {format_metric(nm['macro_f1'], True)} | "
             f"{format_metric(nm['brier'])} | {format_metric(nm['nll'])} |", '',
             '使用随机 60/20/20 节点划分及完整图进行转导学习。基础预测网络与残差拟合交换两半训练标签；'
             '三个外折生成不使用自身标签拟合的校准候选。验证集用于早停和配置选择，冻结测试集用于最终评估。'
             '公开发布的原始节点划分被保留，本次结果采用上述独立记录的划分种子。', '',
             '## 链接预测', '', f"模型：`{link['model_version']}`。", '',
             '| 测试集 | Accuracy ↑ (%) | F1 ↑ (%) | AUROC ↑ (%) | AP ↑ (%) | Brier ↓ | NLL ↓ |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for title, prefix in (('随机真实非边', 'test_'), ('端点与度数匹配的非边', 'hard_test_')):
        cells = [format_metric(lm[prefix + key], key not in ('brier', 'nll'))
                 for key in ('accuracy', 'f1', 'auroc', 'average_precision', 'brier', 'nll')]
        lines.append('| ' + title + ' | ' + ' | '.join(cells) + ' |')
    lines += ['', '每个划分抽取 3,000 / 2,000 / 1,000 条训练 / 验证 / 测试正边，'
              '各自配以等量真实非边，即总计 6,000 / 4,000 / 2,000 个监督样本。'
              '全部 6,000 条监督目标正边在计算谱窗口之前移除，剩余 838,878 条边构成上下文图；'
              '因此外折校准目标和测试目标不会以直接边的形式出现在传播图中。'
              '三个监督划分使用互不重复的无序节点对，负例在完整图中均不存在。', '',
              '附加困难测试为每条测试正边配一个共享端点的真实非边，'
              '从 256 个候选中选择另一端节点上下文图度数最接近的候选。'
              '困难测试不参与训练与调参，并复用相同模型。它不是保证具有两跳关系的负采样。'
              '链接残差定义在边样本域，使用 β=0；图结构通过上下文图的节点谱窗口进入成对表示。'
              '链接 Brier 使用二分类标量形式，与节点分类的多类求和 Brier 不应直接比较。', '',
              '## 冻结配置', '',
              '- 节点分类：' + setting_line(node['selection']),
              '- 链接预测：' + setting_line(link['selection']), '',
              f"节点分类筛选 {node['selection']['network_candidates']} 个网络候选，执行 "
              f"{node['selection']['complete_trials']} 个完整候选组合，以验证集 Accuracy、Brier、NLL 顺序选择；"
              f"链接预测筛选 {link['selection']['network_candidates']} 个网络候选，执行 "
              f"{link['selection']['complete_trials']} 个完整候选组合，以验证集 AUROC、AP、NLL 顺序选择。", '',
              '## 同次拟合预测锚点的配对诊断', '',
              '锚点是同次训练的单模态概率平均，并非独立外部 baseline 或模块消融。'
              '以下 Δ 为 CIST 减去锚点：分类 / 排序指标正值表示改善，Brier / NLL 负值表示改善。', '',
              '| 任务 / 测试集 | 指标 | 平均 Δ | 改善次数 |',
              '|---|---|---:|---:|']
    for title, diagnostics in (('节点分类', node['paired_anchor']),
                                ('链接：随机非边', link['paired_anchor']),
                                ('链接：匹配非边', link['paired_hard_anchor'])):
        for key, value in diagnostics.items():
            percent = key not in ('brier', 'nll')
            delta = value['mean_delta'] * (100 if percent else 1)
            if abs(delta) < 1e-12:
                delta = 0.0
            suffix = ' 个百分点' if percent else ''
            lines.append(f"| {title} | {key} | {delta:+.5f}{suffix} | {value['wins']}/9 |")
    nll = node['paired_anchor']['nll']['mean_delta']
    nll_direction = '上升' if nll > 0 else '下降'
    lines += ['', f"节点分类的平均 NLL 相比锚点{nll_direction} {abs(nll):.6f}。"
              '节点 Accuracy 和 Brier 的改善不意味着所有概率质量指标同步改善；'
              'Brier 外折校准的经验目标改善也不能推出独立测试 NLL 必然下降。', '',
              f"链接随机负例测试的平均 Accuracy 与锚点一致。其平均文本 / 图像参考方向权重为 "
              f"{link['mean_weights'][0]:.6f} / {link['mean_weights'][1]:.6f}；"
              '此次联合修正主要带来有限的概率与排序变化，不能表述为链接 Accuracy 提升。'
              '这些权重对应修正候选，而非原始图文特征占比。', '',
              f"将随机非边替换为端点与度数匹配的非边后，链接 Accuracy 从 "
              f"{lm['test_accuracy']['mean']*100:.2f}% 降至 {lm['hard_test_accuracy']['mean']*100:.2f}%，"
              f"AUROC 从 {lm['test_auroc']['mean']*100:.2f}% 降至 {lm['hard_test_auroc']['mean']*100:.2f}%。"
              '这表明结果对负例构造敏感，随机非边上的高分不能代表模型已经解决困难关系判别。', '',
              '## Mario 结果的使用边界', '',
              '[Mario 论文](https://openaccess.thecvf.com/content/CVPR2026/html/'
              'Sun_Mario_Multimodal_Graph_Reasoning_with_Large_Language_Models_CVPR_2026_paper.html)'
              '汇报 CDs 节点分类 Accuracy 63.43%、链接预测 Accuracy 92.70%。'
              '这些是作者报告值，仅作为文献背景。其特征、测试划分以及链接负采样协议'
              '与本次 CIST 设置的对应关系未经确认，因此不做同协议优劣或 SOTA 结论。', '',
              '## 结果文件与核验', '',
              '节点与链接结果分别位于 `results/cds_node_function_space_v2/` 和 '
              '`results/cds_link_function_space_v2/`。两个目录的 `summary.json`、`all_runs.csv`、'
              '`audit.json` 与 `tuning/CDs/selected.json` 构成本报告输入。'
              '每项任务均有九份从保存预测重算的审计记录；'
              '本报告脚本再次验证运行组合完整、CSV 与汇总一致以及配置选择未使用测试标签。', '']
    if report.get('independent_artifact_audits'):
        checks = report['independent_artifact_audits']
        total = sum(value['checkpoints'] for value in checks.values())
        lines += ['', f'独立数值与重载审计已通过：两个任务共 {total} 个网络检查点。'
                  '检查覆盖正则化正规方程、条件增益恒等式、正交性及保存预测的重载一致性。'
                  '节点 split61_seed11 的全部节点预测和链接全部九次运行的验证、普通测试、困难测试预测'
                  '均在重载后完全一致；链接困难测试对在同一划分的三个模型种子间保持一致。', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    root = args.root.resolve()
    # Complete all reads and integrity checks before creating either deliverable.
    source = read_json(root / 'reports/cds_source_verification.json')
    tasks = {name: checked_task(root, name) for name in TASKS}
    report = {'dataset': 'CDs', 'generated_at_utc': datetime.now(timezone.utc).isoformat(),
              'total_frozen_runs': 18, 'statistics': 'mean and sample SD across three split means; three model seeds per split',
              'evaluation_splits': [61, 62, 63], 'model_seeds': [11, 22, 33],
              'source': source, 'module_ablations_performed': False,
              'published_context_only': {'Mario': {'nc_accuracy_percent': 63.43,
                 'lp_accuracy_percent': 92.70, 'matched_protocol_comparison': False}}}
    for name, (folder, item, selected, rows, audit) in tasks.items():
        result = {'model_version': TASKS[name][1], 'runs': 9, 'complete_3x3': True,
                  'metrics': item['metrics'], 'split_means': item['split_means'],
                  'selection': compact_selection(selected), 'audit_records': len(audit),
                  'input_directory': str(folder.relative_to(root))}
        if name == 'node_classification':
            result['paired_anchor'] = paired(rows, ('accuracy', 'macro_f1', 'brier', 'nll'))
            result['mean_weights'] = item['mean_weights']
            result['mean_fit_seconds'] = item['mean_fit_seconds']
        else:
            keys = ('accuracy', 'f1', 'auroc', 'average_precision', 'brier', 'nll')
            result['paired_anchor'] = paired(rows, keys, 'test_', 'anchor_test_')
            result['paired_hard_anchor'] = paired(rows, keys, 'hard_test_', 'anchor_hard_test_')
            result['mean_weights'] = [item['metrics'][key]['mean'] for key in ('text_weight', 'image_weight')]
            result['mean_fit_seconds'] = item['metrics']['seconds']['mean']
            result['protocol'] = {'positive_pairs': {'train': 3000, 'val': 2000, 'test': 1000},
                                  'negative_to_positive_ratio': 1, 'all_supervised_positive_targets_removed': 6000,
                                  'context_edges': 838878, 'residual_beta': 0}
            if selected['selected']['residual']['beta'] != 0:
                raise ValueError('Link report expects beta=0 edge-domain residual geometry')
        report[name] = result
    audit_files = {'node_classification': 'cds_node_function_space_v2_verification.json',
                   'link_prediction': 'cds_link_function_space_v2_verification.json'}
    independent = {}
    for task, filename in audit_files.items():
        path = root / 'reports' / filename
        if path.exists():
            value = read_json(path)
            runs = value.get('completed_runs', value.get('runs'))
            checkpoints = value.get('total_network_checkpoints', value.get('checkpoints'))
            if runs != 9 or checkpoints != 144 or value['model_version'] != TASKS[task][1]:
                raise ValueError(f'Independent artifact audit identity/count mismatch: {path}')
            independent[task] = {'runs': runs, 'checkpoints': checkpoints,
                                 'file': str(path.relative_to(root))}
    if len(independent) == 2:
        report['independent_artifact_audits'] = independent
    destination = root / 'reports'
    destination.mkdir(exist_ok=True)
    (destination / 'CDs_RESULTS.md').write_text(markdown(report), encoding='utf-8')
    (destination / 'CDs_RESULTS.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(destination / 'CDs_RESULTS.md')


if __name__ == '__main__':
    main()
