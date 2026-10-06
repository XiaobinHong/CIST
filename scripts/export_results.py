"""Bundle auditable outputs for local review; large model checkpoints remain on server."""
from pathlib import Path
import tarfile

root = Path('/data/CIST')
target = root / 'reports' / 'CIST_movies_arts_results.tar.gz'
with tarfile.open(target, 'w:gz') as archive:
    for folder in ('results/graph_joint_v1', 'reports'):
        for path in (root / folder).rglob('*'):
            if not path.is_file() or path == target or 'source' in path.relative_to(root).parts:
                continue
            if path.suffix in ('.json', '.md', '.csv', '.log', '.npz', '.txt'):
                archive.add(path, arcname=str(path.relative_to(root)))
    for path in (root / 'cache' / 'bernstein-v1').glob('*/metadata.json'):
        archive.add(path, arcname=str(path.relative_to(root)))
    for path in (root / 'logs').glob('*.log'):
        archive.add(path, arcname=str(path.relative_to(root)))
print(str(target))
