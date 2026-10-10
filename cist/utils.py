"""Atomic records and supervised-label partition checks."""
from pathlib import Path
import json
import numpy as np


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


def emit(event, **values):
    print(json.dumps({'event': event, **values}), flush=True)


def audit_partition(pool, base_ids, residual_ids, forbidden):
    if np.intersect1d(base_ids, residual_ids).size:
        raise ValueError('Base and residual labels overlap')
    if not np.array_equal(np.sort(np.concatenate((base_ids, residual_ids))), np.sort(pool)):
        raise ValueError('Inner halves do not partition fit pool')
    if np.intersect1d(pool, forbidden).size:
        raise ValueError('Calibration labels enter candidate supervised fit')
