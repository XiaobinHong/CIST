from collections import defaultdict
from pathlib import Path
import csv
import json
import numpy as np
from .calibration import metrics
from .data import file_hash
from .pipeline import write_json, emit


def summarize(output_root):
    root = Path(output_root)
    rows, grouped, audits, metadata = [], defaultdict(list), [], {}
    for path in sorted((root / 'runs').glob('*/*/metrics.json')):
        record = json.loads(path.read_text())
        if record.get('model_version') != 'CIST-function-space-v2':
            raise ValueError(f'v2 report cannot merge a historical model run: {path}')
        metadata[record['dataset']] = record
        run = path.parent
        predictions = np.load(run / 'test_predictions.npz')
        checked = metrics(predictions['probabilities'], predictions['labels'])
        for metric, value in checked.items():
            if abs(value - record['test'][metric]) > 1e-10:
                raise ValueError(f'Reported metric disagrees with predictions: {path} {metric}')
        split = np.load(run / 'split.npz')
        outer = np.load(run / 'outer_folds.npz')
        train_ids = split['train']
        excluded = np.r_[split['val'], split['test']]
        if np.intersect1d(train_ids, excluded).size or np.intersect1d(split['val'], split['test']).size:
            raise ValueError('Saved train/validation/test partitions overlap')
        for path_ids in (run / 'checkpoints').glob('*_ids.npz'):
            ids = np.load(path_ids)
            fitted = np.r_[ids['base'], ids['residual']]
            if np.intersect1d(excluded, fitted).size or not np.isin(fitted, train_ids).all():
                raise ValueError('Validation or test labels entered a supervised fit')
            if np.intersect1d(ids['base'], ids['residual']).size:
                raise ValueError('Base and residual labels overlap in saved artifacts')
            if path_ids.name.startswith('final') and not np.array_equal(np.sort(fitted), np.sort(train_ids)):
                raise ValueError('Final halves do not partition all training labels')
        for i in range(3):
            cal, fit = outer[f'cal_{i}'], outer[f'fit_{i}']
            if np.intersect1d(cal, fit).size or not np.array_equal(np.sort(np.r_[cal, fit]), np.sort(split['train'])):
                raise ValueError('Invalid saved outer partition')
            for half in range(2):
                for target in range(2):
                    ids = np.load(run / 'checkpoints' / f'outer{i}_half{half}_target{target}_ids.npz')
                    if np.intersect1d(cal, np.r_[ids['base'], ids['residual']]).size:
                        raise ValueError('Saved candidate used its calibration labels')
        oof = np.load(run / 'oof_predictions.npz')
        if not np.array_equal(oof['ids'], train_ids):
            raise ValueError('Saved OOF predictions do not align with training IDs')
        cal = record['calibration']
        if cal['calibrated_loss'] > cal['anchor_loss'] + 1e-10:
            raise ValueError('Empirical calibration audit failed')
        row = {'dataset': record['dataset'], 'split': record['split_seed'], 'seed': record['seed'],
               **record['test'], 'weight_text': record['weights'][0],
               'weight_image': record['weights'][1], 'seconds': record['fit_seconds'],
               **{f'anchor_{k}': v for k, v in record['anchor_test'].items()},
               **{f'gain_{k}': record['test'][k] - record['anchor_test'][k] for k in checked}}
        rows.append(row)
        grouped[record['dataset']].append(row)
        audits.append({'run': str(run.relative_to(root)), 'prediction_sha256': file_hash(run / 'test_predictions.npz'),
                       'metrics_recomputed': True, 'outer_label_isolation': True,
                       'base_residual_label_separation': True,
                       'no_validation_test_labels_in_gradient_or_residual_fit': True,
                       'calibration_loss_nonincrease': True,
                       'max_normal_equation_error': max(b['residual']['normal_equation_relative_error'] for b in record['branches'])})
    if not rows:
        raise ValueError('No completed runs')
    with (root / 'all_runs.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for dataset, values in grouped.items():
        split_groups = defaultdict(list)
        for row in values:
            split_groups[row['split']].append(row)
        split_means = {str(s): {metric: float(np.mean([r[metric] for r in group]))
                               for metric in ('accuracy', 'macro_f1', 'brier', 'nll',
                                              'anchor_accuracy', 'anchor_macro_f1', 'anchor_brier', 'anchor_nll')}
                       for s, group in sorted(split_groups.items())}
        metric_summary = {metric: {'mean': float(np.mean([v[metric] for v in split_means.values()])),
                                  'sd': float(np.std([v[metric] for v in split_means.values()], ddof=1))
                                  if len(split_means) > 1 else None}
                          for metric in next(iter(split_means.values()))}
        complete = {(r['split'], r['seed']) for r in values} == {(s, t) for s in (61, 62, 63) for t in (11, 22, 33)}
        summary[dataset] = {'runs': len(values), 'complete_3x3': complete, 'split_means': split_means,
                            'metrics': metric_summary,
                            'mean_weights': [float(np.mean([r[key] for r in values]))
                                             for key in ('weight_text', 'weight_image')],
                            'mean_fit_seconds': float(np.mean([r['seconds'] for r in values])),
                            'accuracy_gain_pp': 100 * (metric_summary['accuracy']['mean'] - metric_summary['anchor_accuracy']['mean']),
                            'brier_reduction': metric_summary['anchor_brier']['mean'] - metric_summary['brier']['mean'],
                            'nll_change': metric_summary['nll']['mean'] - metric_summary['anchor_nll']['mean'],
                            'accuracy_wins_over_anchor': sum(r['gain_accuracy'] > 0 for r in values),
                            'brier_wins_over_anchor': sum(r['gain_brier'] < 0 for r in values)}
    write_json(root / 'summary.json', summary)
    write_json(root / 'audit.json', audits)
    title = '、'.join(summary)
    dataset_description = '\n\n'.join(
        f"{dataset}：{record['nodes']:,} 个节点、{record['edges']:,} 条去重无向边、"
        f"{record['classes']} 类；{record['feature_family']}，输入维度 {record['input_dim']}。"
        for dataset,record in metadata.items())
    text = [f'# CIST function-space v2：{title}', '',
            '以下结果均由新版 CIST 的保存预测重新计算。均值与样本标准差以三个划分的种子均值为单位；'
            '每个划分运行 seeds 11、22、33。历史版本的结果未纳入本报告。', '',
            '| 数据集 | 次数 | Accuracy (%) | Macro-F1 (%) | Brier ↓ | NLL ↓ |',
            '|---|---:|---:|---:|---:|---:|']
    def fmt(values, scale=1):
        return f"{values['mean'] * scale:.4f} ± {values['sd'] * scale:.4f}" if values['sd'] is not None else f"{values['mean'] * scale:.4f}"
    for dataset, value in summary.items():
        m = value['metrics']
        text.append(f"| {dataset} | {value['runs']} | {fmt(m['accuracy'],100)} | {fmt(m['macro_f1'],100)} | {fmt(m['brier'])} | {fmt(m['nll'])} |")
    text += ['', '## 数据与协议', '',
             dataset_description, '',
             '生成 60/20/20 节点划分，split 60 用于调参，split 61–63 用于冻结测试。'
             '各运行使用三外折、两内半：基础网络与残差拟合标签互斥，外折标签仅用于其固定候选的校准。'
             '验证标签用于早停和配置选择，图与全节点特征可用于转导计算。', '',
             '网络候选先按验证集性能筛选，再对前两名执行完整联合残差搜索。'
             '最终按验证 accuracy 最大、Brier 最小、NLL 最小的顺序选择；测试标签不参与该选择。'
             '搜索范围和全部候选保存在 tuning/*/selected.json、screening.json 和 trials.json。', '',
             '## 冻结配置与模型内诊断', '']
    for dataset, value in summary.items():
        selected = json.loads((root / 'tuning' / dataset / 'selected.json').read_text())['selected']
        text += [f'### {dataset}', '',
                 f"网络：`{json.dumps(selected['network'], ensure_ascii=False)}`。", '',
                 f"残差与校准：`{json.dumps(selected['residual'], ensure_ascii=False)}`。", '',
                 f"平均方向校准权重 (text,image)=({value['mean_weights'][0]:.4f},{value['mean_weights'][1]:.4f})；"
                 f"每次完整训练平均 {value['mean_fit_seconds']:.1f} 秒。"
                 f"相对同一组分支的基础概率平均，accuracy 变化 {value['accuracy_gain_pp']:+.3f} 个百分点，"
                 f"Brier 减少 {value['brier_reduction']:+.6f}。"
                 f"NLL 变化 {value['nll_change']:+.6f}（负值表示改善）。"
                 f"{value['accuracy_wins_over_anchor']}/{value['runs']} 次 accuracy 改善，"
                 f"{value['brier_wins_over_anchor']}/{value['runs']} 次 Brier 改善。", '']
        if selected['residual']['beta'] == 0:
            text += ['验证集选择关闭残差图平滑项（beta=0），图结构仍通过三个谱窗口进入两个模态表示。'
                     '这一结果不能支持“显式残差平滑在该数据集上必要”的结论。', '']
    text += ['这是对自身基础概率的诊断，不是外部基线比较，也不能单独证明各模块的必要性。'
             '解析理论保证的是正则化拟合目标下降，以及固定折外候选的校准经验损失不增；'
             '重训后的测试性能由真实结果判断。', '',
             '## 可复核产物', '',
             '- `all_runs.csv`：逐次结果与基础概率诊断。',
             '- `summary.json`：逐划分和跨划分汇总。',
             '- `audit.json`：预测文件哈希、指标重算、外折标签隔离和数值误差。',
             '- `runs/*/*/`：划分、16 个网络检查点、解析系数、折外与验证/测试预测、训练历史。',
             '- `tuning/*/`：搜索计划、全部验证候选与冻结配置。', '']
    (root / 'RESULTS.md').write_text('\n'.join(text), encoding='utf-8')
    emit('summarized', file=str(root / 'RESULTS.md'), datasets=summary)
