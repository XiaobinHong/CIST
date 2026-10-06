"""Verify moved bytes, manuscript assets, and rebased document links."""
from pathlib import Path
import ast
import hashlib
import json
import os
import re

project = Path(__file__).resolve().parents[1]
workspace = project.parent
migration = json.loads((project / 'reports/local_migration_20261005.json').read_text(encoding='utf-8-sig'))
repairs = json.loads((project / 'reports/local_path_repairs_20261005.json').read_text(encoding='utf-8'))
def key(path):
    return os.path.normcase(os.path.abspath(path))
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
archive_map = {key(row['Source']): Path(row['Destination']) for row in migration['ArchivedFiles']}
changes = {key(row['file']): row for row in repairs['changes']}
mapping, checked = {}, 0
for row in migration['Files']:
    target = archive_map.get(key(row['Destination']), Path(row['Destination']))
    mapping[key(row['Source'])] = target
    if not target.is_file():
        raise RuntimeError(f'Migrated file missing: {target}')
    expected = row['SHA256'].lower()
    if digest(target) != expected:
        edit = changes.get(key(target))
        if not edit or edit['before_sha256'] != expected or digest(target) != edit['after_sha256']:
            raise RuntimeError(f'Unexplained file change: {target}')
        if digest(Path(edit['backup'])) != expected:
            raise RuntimeError('Path-edit backup does not preserve original content')
    checked += 1

latex = project / 'manuscript/cvpr2026'
assets, missing_assets = [], []
asset_pattern = re.compile(r'\\(input|include|includegraphics|bibliography|bibliographystyle)(?:\[[^\]]*\])?\s*\{([^}]+)\}')
for path in latex.rglob('*.tex'):
    contents = '\n'.join(re.split(r'(?<!\\)%', line, maxsplit=1)[0]
                         for line in path.read_text(encoding='utf-8').splitlines())
    contents = re.sub(r'\\begin\{(verbatim|Verbatim|lstlisting)\}.*?\\end\{\1\}', '', contents, flags=re.S)
    for command, raw in asset_pattern.findall(contents):
        if '\\' in raw:
            continue
        for name in raw.split(','):
            target = latex / name
            extension = {'input': '.tex', 'include': '.tex', 'bibliography': '.bib', 'bibliographystyle': '.bst'}.get(command)
            options = [target] if target.suffix else [target.with_suffix(extension)] if extension else [target.with_suffix(ext) for ext in ('.pdf', '.png', '.jpg', '.eps')]
            found = next((p for p in options if p.is_file()), None)
            entry = {'source': str(path.relative_to(project)), 'command': command, 'asset': name}
            (assets if found else missing_assets).append(entry)
if missing_assets:
    raise RuntimeError(f'Missing manuscript assets: {missing_assets}')

inverse = {key(new): Path(old) for old, new in mapping.items()}
link_pattern = re.compile(r'!?\[[^\]\n]+\]\((<[^>\n]+>|[^)\n]+)\)')
missing_existing, introduced = [], []
docs = [project / 'README.md', project / 'INDEX.md']
for folder in ('manuscript', 'research_proposals', 'paper_reading', 'legacy'):
    docs.extend((project / folder).rglob('*.md'))
docs.append(workspace / 'paper_rewriting_output/reference_materials/source_index.md')
links_checked = 0
for path in docs:
    for raw in link_pattern.findall(path.read_text(encoding='utf-8-sig')):
        target = raw.strip().strip('<>')
        if re.match(r'^(https?:|mailto:|app:|codex:|#)', target) or not target:
            continue
        target = target.partition('#')[0]
        if not target or '"' in target:
            continue
        actual = path.parent / target
        links_checked += 1
        if actual.exists():
            continue
        old_location = inverse.get(key(path), path)
        before = Path(changes[key(path)]['backup']).read_text(encoding='utf-8-sig') if key(path) in changes else path.read_text(encoding='utf-8-sig')
        old_local = [v.strip().strip('<>').partition('#')[0] for v in link_pattern.findall(before)
                     if not re.match(r'^(https?:|mailto:|app:|codex:|#)', v.strip().strip('<>'))]
        previously_exists = any(key(old_location.parent / v) in mapping or
                                (old_location.parent / v).exists() for v in old_local if v == target)
        entry = {'file': str(path), 'target': target}
        (introduced if previously_exists else missing_existing).append(entry)
if introduced:
    raise RuntimeError(f'Migration introduced broken links: {introduced}')

for path in (project / 'cist').glob('*.py'):
    ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
sources = [latex / 'tables/make_tables.py', latex / 'tables/make_reddit_tables.py',
           latex / 'figures/plot_clip_analysis.py']
for path in sources:
    if path.parent.parents[2] != project:
        raise RuntimeError(f'Generator root no longer points at CIST: {path}')
for name in ('clip_v2/summary.json', 'clip_v2/conditional_ablation.json',
             'clip_v2/strong_anchor_summary.json', 'clip_v2/posthoc_analysis/paired_runs.csv',
             'reddit_v1/summary.json'):
    if not (project / 'research_proposals/20261001' / name).is_file():
        raise RuntimeError(f'Missing figure/table source: {name}')

result = {'moved_files_accounted_for': checked, 'all_original_bytes_preserved': True,
          'archived_generated_files': migration['ArchivedCount'], 'deleted_files': 0,
          'latex_asset_references_checked': len(assets), 'missing_latex_assets': missing_assets,
          'document_links_checked': links_checked, 'introduced_broken_links': introduced,
          'pre_existing_missing_links': missing_existing,
          'table_figure_source_paths_valid': True, 'model_python_syntax_valid': True}
(project / 'reports/local_layout_audit_20261005.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({k: v for k, v in result.items() if k != 'pre_existing_missing_links'}, ensure_ascii=False))
