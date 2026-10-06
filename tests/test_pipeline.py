import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from cist.config import NetworkConfig, ResidualConfig
from cist.data import normalized_laplacian, spectral_windows, split_nodes
from cist.pipeline import evaluate_run
from cist.inference import predict_from_checkpoints


class EndToEndTest(unittest.TestCase):
    def test_nested_training_saving_and_label_isolation(self):
        torch.set_num_threads(2)
        rng = np.random.default_rng(9)
        n, classes = 180, 3
        labels = np.arange(n) % classes
        edges = np.column_stack((np.arange(n-1), np.arange(1, n)))
        lap = normalized_laplacian(edges, n)
        bands = [torch.from_numpy(spectral_windows(rng.normal(size=(n, 12)), lap)) for _ in range(2)]
        problem = (bands, labels, torch.from_numpy(lap.toarray()).double().to_sparse(),
                   {'dataset': 'synthetic', 'classes': classes, 'nodes': n})
        split = split_nodes(labels, 60)
        with tempfile.TemporaryDirectory() as folder:
            result = evaluate_run(problem, split, NetworkConfig(width=6, hidden=12, epochs=2, patience=2),
                                  ResidualConfig(beta=.1), 11, folder, {'split_seed': 60})
            root = Path(folder)
            self.assertEqual(len(list((root / 'checkpoints').glob('*.pt'))), 16)
            self.assertTrue((root / 'metrics.json').exists())
            for fold in range(3):
                ids = np.load(root / 'outer_folds.npz')[f'cal_{fold}']
                for half in range(2):
                    for target in range(2):
                        fit = np.load(root / 'checkpoints' / f'outer{fold}_half{half}_target{target}_ids.npz')
                        self.assertEqual(np.intersect1d(ids, fit['base']).size, 0)
                        self.assertEqual(np.intersect1d(ids, fit['residual']).size, 0)
            saved = np.load(root / 'test_predictions.npz')
            np.testing.assert_allclose(saved['probabilities'].sum(1), 1, atol=1e-7)
            self.assertEqual(saved['proposed'].shape,(2,len(split['test']),classes))
            reloaded=predict_from_checkpoints(root,bands,12,classes,'cpu')
            np.testing.assert_allclose(reloaded[split['test']],saved['probabilities'],atol=1e-12,rtol=1e-12)
            self.assertEqual(result['model_version'],'CIST-function-space-v2')
            self.assertLessEqual(result['calibration']['calibrated_loss'],
                                 result['calibration']['anchor_loss'] + 1e-12)


if __name__ == '__main__':
    unittest.main()
