"""Release contracts: installed presets, safe resume and isolated reference caches."""
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from cist import MODEL_VERSION, __version__
from cist.cli import DATASETS, read_config, reference_directory, verify_existing
from cist.config import NetworkConfig


class ReleaseTests(unittest.TestCase):
    def test_all_presets_are_v4_and_have_measured_adapter_settings(self):
        import cist
        self.assertEqual(__version__, '4.0.0')
        for dataset in DATASETS:
            path = Path(cist.__file__).parent / 'presets' / f'{dataset}.json'
            value = read_config(path, dataset)
            self.assertEqual(value['model_version'], MODEL_VERSION)
            self.assertEqual(value['adapter']['width'], 32 if dataset == 'Arts' else 64)
            self.assertTrue(value['data_sha256'])

    def test_reference_cache_is_specific_to_network_data_and_split(self):
        config = {'network': asdict(NetworkConfig())}
        meta = {'sha256': {'features': 'a'}}
        split = {'train': np.arange(6), 'val': np.arange(6, 8), 'test': np.arange(8, 10)}
        with tempfile.TemporaryDirectory() as root:
            a = reference_directory(root, 'Movies', 61, 11, config, meta, split)
            self.assertEqual(a, reference_directory(root, 'Movies', 61, 11, config, meta, split))
            other_data = reference_directory(root, 'Movies', 61, 11, config, {'sha256': {'features': 'b'}}, split)
            other_network = reference_directory(root, 'Movies', 61, 11,
                {'network': {**config['network'], 'dropout': .2}}, meta, split)
            self.assertEqual(len({a, other_data, other_network}), 3)
            (a / 'identity.json').write_text('{}', encoding='utf-8')
            with self.assertRaises(ValueError):
                reference_directory(root, 'Movies', 61, 11, config, meta, split)

    def test_resume_rejects_different_adapter(self):
        config = {'network': {}, 'residual': {}, 'adapter': {'width': 64}}
        meta = {'dataset': 'Movies', 'sha256': {'features': 'a'}}
        record = {**config, **meta, 'model_version': MODEL_VERSION, 'split_seed': 61, 'seed': 11}
        verify_existing(record, config, meta, 61, 11)
        with self.assertRaises(ValueError):
            verify_existing(record, {**config, 'adapter': {'width': 32}}, meta, 61, 11)
        with self.assertRaises(ValueError):
            verify_existing(record, config, meta, 62, 11)


if __name__ == '__main__':
    unittest.main()
