"""One-time, non-destructive migration of the existing server project."""
from pathlib import Path
import json
import shutil
import tarfile
from datetime import datetime, timezone

old, root = Path('/data/GraphTopicQwen'), Path('/data/CIST')
if root.exists():
    raise SystemExit('Destination exists; inspect it before re-running migration.')
if not old.is_dir():
    raise SystemExit('Original project is missing.')
# Check active Python processes before changing any paths.
for proc in Path('/proc').glob('[0-9]*/cmdline'):
    try:
        cmd = proc.read_bytes().replace(b'\0', b' ').decode(errors='replace')
    except (OSError, PermissionError):
        continue
    if '/data/GraphTopicQwen' in cmd and ('python' in cmd.split(' ')[0]):
        raise SystemExit(f'Active project process: {proc.parent.name} {cmd}')
snapshot = Path('/data/CIST_legacy_source_20261005.tar.gz')
with tarfile.open(snapshot, 'w:gz') as archive:
    for item in old.iterdir():
        if item.is_file() or item.name in ('graph_topic_qwen', 'tests'):
            archive.add(item, arcname=item.name)
old.rename(root)
for name in ('legacy', 'data_sources', 'data', 'results', 'cache', 'logs', 'reports'):
    (root / name).mkdir(exist_ok=True)
mapping = {'data': 'data_sources/original', 'data_clip': 'data_sources/clip',
           'data_magb': 'data_sources/magb', 'runs': 'results/legacy'}
# The old data directory already exists; move its contents as a directory first.
for source, destination in mapping.items():
    if source == 'data':
        (root / source).rename(root / destination)
        (root / 'data').mkdir()
    else:
        (root / source).rename(root / destination)
for item in list(root.iterdir()):
    if item.suffix in ('.py', '.sh') or item.name in ('graph_topic_qwen', 'tests', 'models',
                                                   'README.md', 'EXPERIMENTS.md', '__pycache__'):
        shutil.move(str(item), str(root / 'legacy' / item.name))
for name, source in [('Movies', '../data_sources/clip/Movies'),
                     ('Arts', '../data_sources/original/Arts')]:
    (root / 'data' / name).symlink_to(source, target_is_directory=True)
# Update executable historical sources; historical result metadata stays intact.
replacements = [('/data/GraphTopicQwen/data_clip', '/data/CIST/data_sources/clip'),
                ('/data/GraphTopicQwen/data_magb', '/data/CIST/data_sources/magb'),
                ('/data/GraphTopicQwen/data', '/data/CIST/data_sources/original'),
                ('/data/GraphTopicQwen/runs', '/data/CIST/results/legacy'),
                ('/data/GraphTopicQwen', '/data/CIST')]
for item in (root / 'legacy').rglob('*'):
    if item.suffix in ('.py', '.sh', '.md'):
        value = item.read_text(encoding='utf-8')
        for a, b in replacements:
            value = value.replace(a, b)
        if item.suffix == '.sh':
            value = value.replace('cd "$root"', 'cd "$root/legacy"')
        item.write_text(value, encoding='utf-8')
record = {'timestamp_utc': datetime.now(timezone.utc).isoformat(), 'from': str(old),
          'to': str(root), 'source_snapshot': str(snapshot), 'mapping': mapping,
          'historical_results': 'results/legacy', 'data_aliases': ['Movies', 'Arts']}
(root / 'reports' / 'migration.json').write_text(json.dumps(record, indent=2))
print(json.dumps(record, indent=2))
