"""Write a combined CDs report from independently verified completed artifacts."""
from pathlib import Path
import argparse
import json
import csv

def formatted(value,percent=True):
    scale=100 if percent else 1
    digits=2 if percent else 4
    return f"{value['mean']*scale:.{digits}f} ± {value['sd']*scale:.{digits}f}"

p=argparse.ArgumentParser();p.add_argument('--root',default='results/cds65_frozen')
p.add_argument('--link-root',default='results/cds_link_function_space_v2')
p.add_argument('--output',default='reports/CDs65_RESULTS');a=p.parse_args()
root=Path(a.root);audit=json.loads((root/'audit.json').read_text())
frozen=json.loads((root/'frozen.json').read_text())
if audit['runs']!=9 or not audit['passed'] or not audit['independent_reload']:
    raise ValueError('Only complete independently verified acceptance results can be reported')
link_root=Path(a.link_root);link=json.loads((link_root/'summary.json').read_text())['CDs']
link_audit=json.loads((link_root/'audit.json').read_text())
if link['runs']!=9 or not link['complete_3x3'] or len(link_audit)!=9 or not all(
    r['metrics_recomputed'] for r in link_audit):raise ValueError('Link results are incomplete or unaudited')
node=audit['metrics'];lm=link['metrics'];spec=frozen['spec'];diff=frozen['diffusion'];graph=frozen['graph']
lines=['# CIST：CDs 训练与测试结果','',
    '节点分类为本轮优化的 `CIST-semantic-boundary-v3`，采用新 splits71/72/73 × seeds11/22/33；'
    '链接预测为此前完整冻结的 `CIST-link-function-space-v2`，采用 splits61/62/63 × 相同模型种子。'
    '两项任务各九次运行，先平均同一划分的三个模型种子，再报告三个划分均值的平均与样本标准差。','',
    '## 数据','',
    '服务器路径 `/data/CIST/data/CDs` 绑定到公开 Graph-MLLM CD 发布版。36,272 个节点、'
    '844,878 条唯一无向非自环边、15 个类别，图文 CLIP 特征均为 768 维。六个输入文件通过'
    '固定发布版本的大小和 SHA256 校验；节点映射覆盖所有特征行。其统计与 Mario 的 CDs 一致，'
    '但未声称使用 Mario 专有特征或相同任务划分。','',
    '## 节点分类','',
    '| Accuracy (%) | Macro-F1 (%) | Brier | NLL |','|---:|---:|---:|---:|',
    '| '+ ' | '.join(formatted(node[k],k in ('accuracy','macro_f1')) for k in
                     ('accuracy','macro_f1','brier','nll'))+' |','',
    '采用 60/20/20 随机节点划分及转导学习。图文特征定义共同的非负对称语义图；'
    '原图边与中心化图文近邻边融合后构造三个二阶 Bernstein 谱窗口。'
    '两个模态均使用可学习投影，保留两个条件残差方向、联合分类锚点、五折内层交叉拟合、'
    '训练标签边界传播及三折外层 OOF 联合校准。原始谱候选与传播候选采用 log-opinion pool，'
    '逆温度和类别偏置只由 OOF 训练预测拟合。','',
    '验证集用于早停；开发 split60 选择配置，冻结源文件和超参数后执行全部九次测试。'
    '外层校准节点不进入骨干训练、残差拟合或传播标签边界，测试标签只用于最终评价。','',
    '| 划分 | 三个模型种子的平均 Accuracy (%) |','|---|---:|',
    *[f"| {s} | {v['accuracy']*100:.4f} |" for s,v in audit['split_means'].items()],'',
    '## 链接预测','',
    '| 测试负例 | Accuracy (%) | F1 (%) | AUROC (%) | AP (%) |',
    '|---|---:|---:|---:|---:|',
    '| 随机真实非边 | '+' | '.join(formatted(lm['test_'+k]) for k in
                                 ('accuracy','f1','auroc','average_precision'))+' |',
    '| 端点与度数匹配非边 | '+' | '.join(formatted(lm['hard_test_'+k]) for k in
                                       ('accuracy','f1','auroc','average_precision'))+' |','',
    '每个划分使用 3,000/2,000/1,000 条训练/验证/测试正边，各配等量真实非边。'
    '全部 6,000 条监督目标正边在计算谱窗口之前从上下文图移除；负例在完整图中均不存在，'
    '三个监督划分无重复无序节点对。困难测试负例共享一个端点，并匹配另一端点的上下文度数，'
    '不参与训练与调参。该难例构造不保证两跳关系。','',
    '随机非边上的高分依赖负例难度；困难负例上的明显下降表明仍需优化关系判别。'
    '本轮节点 v3 的语义图和监督边界传播尚未扩展到链接任务，不能将 v2 链接结果标成 v3 结果。','',
    '## 冻结配置与核验','',
    f"节点骨干：width={spec['width']}、hidden={spec['hidden']}、depth={spec['depth']}、"
    f"dropout={spec['dropout']}、lr={spec['lr']}、weight_decay={spec['weight_decay']}。",
    f"语义图：text_mix={graph['text_mix']}、k={graph['k']}、original_mix={graph['original_mix']}、"
    f"original_temperature={graph['original_temperature']}、center_metric={graph['center_metric']}。",
    f"传播：alpha={diff['alpha']}、steps={diff['steps']}、{diff['normalization']}；"
    f"候选={diff['proposal_mode']}，log_anchor_mix={diff['log_anchor_mix']}，"
    f"OOF 概率校准 ridge={diff['postcalibration_ridge']}。",'',
    f"冻结配置 SHA256：`{audit['frozen_sha256']}`。",
    '九次节点测试均从保存预测重新计算指标，检查内外层标签划分和解析条件增益恒等式，'
    '重新拟合 OOF 校准，并重载全部最终骨干与残差系数重建测试预测。'
    '完整权重和训练产物保存在服务器；本地保存审计、冻结配置和结果记录。','',
    f'节点结果：`{root}`；链接结果：`{link_root}`。']
target=Path(a.output);target.parent.mkdir(parents=True,exist_ok=True)
target.with_suffix('.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
target.with_suffix('.json').write_text(json.dumps({'node':audit,'link':link,'frozen':frozen},indent=2),encoding='utf-8')
with (root/'all_runs.csv').open('w',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=['split','seed',*node]);writer.writeheader()
    for r in audit['audits']:writer.writerow({'split':r['split'],'seed':r['seed'],**r['metrics']})
print(str(target.with_suffix('.md')),flush=True)
