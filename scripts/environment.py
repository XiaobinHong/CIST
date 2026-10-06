from pathlib import Path
import hashlib
import json
import platform
import subprocess
import tarfile
import torch
import numpy
import scipy
import sklearn

root = Path(__file__).resolve().parents[1]
report = root / 'reports'
report.mkdir(exist_ok=True)
sources = [p for folder in ('cist', 'configs', 'scripts', 'tests')
           for p in (root / folder).rglob('*') if p.suffix in ('.py', '.json', '.sh')]
sources += [root / 'README.md', root / 'MODEL.md', root / 'pyproject.toml', root / '.gitignore']
record = {'python': platform.python_version(), 'platform': platform.platform(),
          'torch': torch.__version__, 'numpy': numpy.__version__, 'scipy': scipy.__version__,
          'sklearn': sklearn.__version__, 'cuda': torch.version.cuda,
          'gpus': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
          'source_sha256': {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
(report / 'environment.json').write_text(json.dumps(record, indent=2))
with tarfile.open(report / 'CIST_source_v1.tar.gz', 'w:gz') as archive:
    for p in sources:
        archive.add(p, arcname=str(p.relative_to(root)))
freeze = subprocess.run([__import__('sys').executable, '-m', 'pip', 'freeze'], capture_output=True, text=True)
(report / 'requirements-lock.txt').write_text(freeze.stdout)
print(json.dumps({key: value for key, value in record.items() if key != 'source_sha256'}))
