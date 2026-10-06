"""Rebase local document links after the recorded PowerShell migration."""
from pathlib import Path
import hashlib
import json
import os
import re

project = Path(__file__).resolve().parents[1]
workspace = project.parent
record = json.loads((project / 'reports/local_migration_20261005.json').read_text(encoding='utf-8-sig'))
def key(path):
    return os.path.normcase(os.path.abspath(path))

mapping = {key(row['Source']): Path(row['Destination']) for row in record['Files']}
archive_map = {key(row['Source']): Path(row['Destination']) for row in record['ArchivedFiles']}
for old, new in list(mapping.items()):
    mapping[old] = archive_map.get(key(new), new)
original_locations = {key(new): Path(old) for old, new in mapping.items()}
backup_root = project / 'archive/20261005/path_backups'
changes = []

def save_change(path, before, after):
    if before == after:
        return
    backup = backup_root / path.relative_to(workspace)
    if backup.exists():
        raise RuntimeError(f'Original backup already exists: {backup}')
    backup.parent.mkdir(parents=True, exist_ok=True)
    backup.write_bytes(before)
    path.write_bytes(after)
    changes.append({'file': str(path), 'backup': str(backup),
                    'before_sha256': hashlib.sha256(before).hexdigest(),
                    'after_sha256': hashlib.sha256(after).hexdigest()})

pattern = re.compile(r'(?P<head>!?\[[^\]\n]+\]\()(?P<target><[^>\n]+>|[^)\n]+)(?P<tail>\))')
docs = []
for folder in ('research_proposals', 'paper_reading', 'manuscript', 'legacy'):
    docs.extend((project / folder).rglob('*.md'))
docs.extend((workspace / 'research_proposals').rglob('*.md'))
docs.extend((workspace / 'paper_rewriting_output').rglob('*.md'))
for path in docs:
    before = path.read_bytes()
    value = before.decode('utf-8-sig')
    old_location = original_locations.get(key(path), path)
    def rebase(match):
        target = match['target'].strip()
        angled = target.startswith('<') and target.endswith('>')
        target = target[1:-1] if angled else target
        if re.match(r'^(https?:|mailto:|app:|codex:|#)', target) or not target:
            return match.group(0)
        raw, sep, fragment = target.partition('#')
        if not raw or '"' in raw:
            return match.group(0)
        original_target = Path(raw) if Path(raw).is_absolute() else old_location.parent / raw
        new_target = mapping.get(key(original_target), original_target.resolve())
        if not new_target.exists():
            return match.group(0)
        new_raw = os.path.relpath(new_target, path.parent).replace('\\', '/')
        new_raw += sep + fragment
        if angled or ' ' in new_raw:
            new_raw = '<' + new_raw + '>'
        return match['head'] + new_raw + match['tail']
    value = pattern.sub(rebase, value)
    if path.is_relative_to(project) and 'research_proposals' in path.relative_to(project).parts:
        value = value.replace('`../../GraphTopicQwen/', '`../../legacy/GraphTopicQwen/')
        value = re.sub(r'(?<![\w/])GraphTopicQwen/', 'legacy/GraphTopicQwen/', value)
    after = value.encode('utf-8')
    # Keep the original bytes (including BOM/newlines) when no textual edit is needed.
    if value == before.decode('utf-8-sig'):
        continue
    save_change(path, before, after)

for path in (project / 'paper_reading').rglob('*.json'):
    before = path.read_bytes()
    data = json.loads(before.decode('utf-8-sig'))
    def walk(value):
        if isinstance(value, dict):
            return {k: walk(v) for k, v in value.items()}
        if isinstance(value, list):
            return [walk(v) for v in value]
        if isinstance(value, str) and value.startswith(str(workspace)):
            return str(mapping.get(key(value), Path(value)))
        return value
    updated = walk(data)
    if updated != data:
        save_change(path, before, (json.dumps(updated, ensure_ascii=False, indent=2) + '\n').encode('utf-8'))

result = {'changed_files': len(changes), 'changes': changes,
          'historical_experiment_result_json_modified': False}
(project / 'reports/local_path_repairs_20261005.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({'repaired_files': len(changes)}, ensure_ascii=False))
