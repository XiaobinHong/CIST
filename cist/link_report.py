"""Recompute v2 link metrics and audit saved target-masked split artifacts."""
from collections import defaultdict
from pathlib import Path
import csv
import json
import numpy as np
from .data import file_hash
from .link_calibration import metrics, fit_weights, mix
from .config import ResidualConfig
from .link_data import assert_split
from .pipeline import emit, write_json


KEYS = ('accuracy', 'f1', 'auroc', 'average_precision', 'brier', 'nll')


def summarize(output_root):
    root = Path(output_root)
    rows, audit = [], []
    for path in sorted((root / 'runs').glob('*/*/metrics.json')):
        record = json.loads(path.read_text())
        run = path.parent
        archive = np.load(run / 'split.npz')
        split = {key: archive[key] for key in archive.files}
        if [len(split[key]) for key in ('train', 'val', 'test')] != [6000, 4000, 2000]:
            raise ValueError(f'Unexpected edge split size: {run}')
        all_positive = np.concatenate([split['graph_edges']] +
                                      [split[name][split[name][:, 2] == 1, :2]
                                       for name in ('train', 'val', 'test')])
        assert_split(split, all_positive)
        for name in ('validation', 'test', 'hard_test'):
            prediction = np.load(run / f'{name}_predictions.npz')
            checked = metrics(prediction['probabilities'], prediction['labels'])
            if any(abs(checked[k] - record[name][k]) > 1e-10 for k in KEYS):
                raise ValueError(f'Metric mismatch: {run} {name}')
            if name == 'test' and not np.array_equal(prediction['pairs'], split['test'][:, :2]):
                raise ValueError(f'Saved test predictions do not match split: {run}')
            if name == 'hard_test':
                positives = {tuple(pair) for pair in split['test'][split['test'][:, 2] == 1, :2]}
                full = {tuple(pair) for pair in all_positive}
                negative = {tuple(pair) for pair in prediction['pairs'][prediction['labels'] == 0]}
                hard_positive = {tuple(pair) for pair in prediction['pairs'][prediction['labels'] == 1]}
                if negative & full or not hard_positive <= positives or len(negative) != len(hard_positive):
                    raise ValueError(f'Invalid hard-negative test pairs: {run}')
        outer = np.load(run / 'outer_folds.npz')
        observed = np.zeros(6000, dtype=int)
        for fold in range(3):
            cal, fit = outer[f'cal_{fold}'], outer[f'fit_{fold}']
            if np.intersect1d(cal, fit).size or len(np.union1d(cal, fit)) != 6000:
                raise ValueError(f'Outer fit/calibration overlap: {run}')
            observed[cal] += 1
            for half in range(2):
                for target in range(2):
                    ids = np.load(run / 'checkpoints' /
                                  f'outer{fold}_half{half}_target{target}_ids.npz')
                    if np.intersect1d(cal, np.r_[ids['base'], ids['residual']]).size:
                        raise ValueError(f'Calibration pair trained on itself: {run}')
        if not np.all(observed == 1):
            raise ValueError(f'Incomplete outer folds: {run}')
        if record['calibration']['calibrated_loss'] > record['calibration']['anchor_loss'] + 1e-10:
            raise ValueError(f'Calibrated training loss increased: {run}')
        oof = np.load(run / 'oof_predictions.npz')
        import torch
        weights, calibration = fit_weights(torch.from_numpy(oof['base']),
                                           torch.from_numpy(oof['proposed']), oof['labels'],
                                           ResidualConfig(**record['residual']))
        if not np.allclose(weights, record['weights'], atol=1e-10):
            raise ValueError(f'OOF weights not reproducible: {run}')
        recalibrated = mix(torch.from_numpy(oof['base']), torch.from_numpy(oof['proposed']), weights).numpy()
        if not np.allclose(recalibrated, oof['probabilities'], atol=1e-12):
            raise ValueError(f'OOF mixture not reproducible: {run}')
        row = {'dataset': record['dataset'], 'split': record['split_seed'],
               'seed': record['run_seed'], 'hard_pairs': record['hard_test_pairs'],
               'text_weight': record['weights'][0], 'image_weight': record['weights'][1],
               'seconds': record['fit_seconds']}
        for group in ('test', 'anchor_test', 'hard_test', 'anchor_hard_test'):
            row.update({f'{group}_{key}': record[group][key] for key in KEYS})
        rows.append(row)
        audit.append({'run': str(run.relative_to(root)),
                      'test_prediction_sha256': file_hash(run / 'test_predictions.npz'),
                      'metrics_recomputed': True, 'edge_disjoint': True,
                      'heldout_edges_absent_from_propagation_graph': True,
                      'all_sampled_training_positives_absent_from_propagation_graph': True,
                      'outer_label_isolation': True,
                      'calibration_loss_nonincrease': True,
                      'oof_weights_recomputed': True,
                      'convex_first_order_gap': calibration['convex_first_order_gap'],
                      'max_normal_equation_error': max(
                          b['residual']['normal_equation_relative_error']
                          for b in record['branches'])})
    if not rows:
        raise ValueError('No completed link runs')
    with (root / 'all_runs.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for dataset in sorted({r['dataset'] for r in rows}):
        group = [r for r in rows if r['dataset'] == dataset]
        split_means = {}
        for split in sorted({r['split'] for r in group}):
            entries = [r for r in group if r['split'] == split]
            split_means[str(split)] = {
                key: float(np.mean([r[key] for r in entries]))
                for key in group[0] if key not in ('dataset', 'split', 'seed')}
        summary[dataset] = {'runs': len(group),
                            'complete_3x3': {(r['split'], r['seed']) for r in group} ==
                                {(s, t) for s in (61, 62, 63) for t in (11, 22, 33)},
                            'split_means': split_means, 'metrics': {key: {
                                'mean': float(np.mean([r[key] for r in split_means.values()])),
                                'sd': float(np.std([r[key] for r in split_means.values()], ddof=1))
                                if len(split_means) > 1 else None}
                                for key in next(iter(split_means.values()))}}
    write_json(root / 'summary.json', summary)
    write_json(root / 'audit.json', audit)
    lines = ['# CIST function-space-v2 链接预测', '',
             '测试采用 3 个冻结边划分，每个划分 3 个训练种子。均值与样本标准差以划分内种子均值为单位。', '',
             '| Dataset | Runs | AUROC (%) | AP (%) | F1 (%) | Hard AUROC (%) | Hard AP (%) |',
             '|---|---:|---:|---:|---:|---:|---:|']
    def show(value):
        return (f"{value['mean'] * 100:.2f} ± {value['sd'] * 100:.2f}"
                if value['sd'] is not None else f"{value['mean'] * 100:.2f}")
    for dataset, item in summary.items():
        m = item['metrics']
        lines.append(f"| {dataset} | {item['runs']} | {show(m['test_auroc'])} | "
                     f"{show(m['test_average_precision'])} | {show(m['test_f1'])} | "
                     f"{show(m['hard_test_auroc'])} | {show(m['hard_test_average_precision'])} |")
    lines += ['', '每个划分先从图中移除全部监督目标正边：3,000 条训练、2,000 条验证和 1,000 条测试正边，再计算谱窗口。'
              '因此训练目标和外层校准目标均不会作为直接边出现在传播图中。'
              '训练使用 3,000 条正边与等量真实非边；验证和测试各有等量真实非边。'
              '附加困难测试为每条测试正边选择一个共享端点的真实非边，并在 256 个候选中匹配另一端的训练图度数。'
              '实际两跳比例和平均度数差保存在逐次 metrics.json 中。', '',
              'split 60 仅用于配置选择；61–63 的测试标签从未进入调参。'
              '报告中的各项指标由保存的预测重算。链接扩展使用 beta=0，'
              '图结构通过上下文图谱窗口进入边表示，没有显式边残差图平滑。'
              'Brier报告二分类标量形式；共同二类校准目标为其两倍。', '']
    (root / 'RESULTS.md').write_text('\n'.join(lines), encoding='utf-8')
    emit('summarized_link', file=str(root / 'RESULTS.md'), datasets=summary)
