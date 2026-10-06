from pathlib import Path
import json

root = Path('/data/CIST')
changed = []
for path in (root / 'legacy').glob('*.sh'):
    old = path.read_text()
    new = old.replace('$root/runs', '$root/results/legacy').replace('$root/data_clip', '$root/data_sources/clip')
    new = new.replace('$root/data_magb', '$root/data_sources/magb')
    if new != old:
        path.write_text(new)
        changed.append(str(path))
record = {'legacy_shell_scripts_fixed': changed,
          'legacy_working_directory': '/data/CIST/legacy',
          'historical_result_metadata_preserved': True}
(root / 'reports' / 'legacy_path_repairs.json').write_text(json.dumps(record, indent=2))
print(json.dumps(record))
