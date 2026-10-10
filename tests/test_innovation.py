import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from cist.config import NetworkConfig, ResidualConfig
from cist.data import normalized_laplacian, spectral_windows, split_nodes
from cist.innovation import ConditionalGeometry, fit_five_calibration, AdapterConfig, mix_five
from cist.innovation_pipeline import run_innovation, predict_checkpoint_candidates
from cist.evaluation import audit_run


class InnovationTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(5)

    def test_differentiable_solve_and_invariances(self):
        n = 24
        ref = torch.randn(n, 3, dtype=torch.double)
        source = torch.randn(n, 2, dtype=torch.double, requires_grad=True)
        lap = torch.eye(n, dtype=torch.double).to_sparse()
        labels = np.arange(n) % 3
        p = torch.randn(n, 3, dtype=torch.double).softmax(1)
        ids = np.arange(12)
        geom = ConditionalGeometry(ref, lap, ids, labels, p, ResidualConfig(beta=.2, ridge=.01))
        # Includes the reference projection AND analytic coefficient dependence.
        self.assertTrue(torch.autograd.gradcheck(lambda s: geom.solve(s)[0][12:], (source,),
                                                eps=1e-6, atol=2e-5, rtol=2e-4))
        z, _, info = geom.solve(source, diagnose=True)
        changed = source @ torch.tensor([[2., .3], [.1, 1.]], dtype=torch.double)
        changed = changed + ref @ torch.randn(3, 2, dtype=torch.double)
        z2, _, _ = geom.solve(changed)
        torch.testing.assert_close(z, z2, atol=1e-10, rtol=1e-10)
        other_labels = labels.copy()
        other_labels[12:] = -999
        other = ConditionalGeometry(ref, lap, ids, other_labels, p, ResidualConfig(beta=.2, ridge=.01))
        torch.testing.assert_close(z, other.solve(source)[0])
        self.assertLess(info['gain_identity_absolute_error'], 1e-10)

    def test_five_candidate_degeneracy(self):
        labels = np.arange(30) % 3
        q = torch.randn(5, 30, 3, dtype=torch.double).softmax(2)
        q[2] = q[1]
        weights, info = fit_five_calibration(q, labels)
        self.assertGreaterEqual(weights[0], .03 - 1e-12)
        self.assertAlmostEqual(sum(weights), 1.)
        self.assertLessEqual(info['calibrated_loss'], info['anchor_loss'] + 1e-12)
        identical = q[0:1].repeat(5, 1, 1)
        self.assertEqual(fit_five_calibration(identical, labels)[0], [1., 0., 0., 0., 0.])

    def test_nested_pipeline_and_label_free_reload(self):
        rng = np.random.default_rng(9)
        n, classes = 180, 3
        labels = np.arange(n) % classes
        edges = np.column_stack((np.arange(n-1), np.arange(1, n)))
        lap = normalized_laplacian(edges, n)
        bands = [torch.from_numpy(spectral_windows(rng.normal(size=(n, 10)), lap)) for _ in range(2)]
        problem = bands, labels, torch.from_numpy(lap.toarray()).double().to_sparse(), {
            'dataset': 'synthetic', 'nodes': n, 'classes': classes, 'input_dim': 10,
            'sha256': {'fixture': 'synthetic-v1'}}
        split = split_nodes(labels, 60)
        network = NetworkConfig(width=3, hidden=8, epochs=2, patience=2)
        adapter = AdapterConfig(width=2, hidden=5, epochs=2, eval_every=1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = run_innovation(problem, split, network, ResidualConfig(beta=.1), adapter,
                                    11, root / 'run', root / 'references', {}, train_references=True)
            saved = np.load(root / 'run/test_predictions.npz')
            reloaded = predict_checkpoint_candidates(root / 'run', bands, network, adapter, classes)
            p = mix_five(reloaded, result['weights']).numpy()
            np.testing.assert_allclose(p[split['test']], saved['probabilities'], atol=1e-10, rtol=1e-10)
            self.assertGreater(result['adapter_min_parameter_displacement'], 0.)
            self.assertEqual(audit_run(root / 'run', problem)['checkpoints_reloaded'], 16)
            folds = np.load(root / 'run/outer_folds.npz')
            for fold in range(3):
                for half in range(2):
                    for target in range(2):
                        ids = np.load(root / f'run/checkpoints/outer{fold}_half{half}_target{target}_ids.npz')
                        for key in ids.files:
                            self.assertEqual(np.intersect1d(ids[key], folds[f'cal_{fold}']).size, 0)
                        for episode in range(2):
                            a, b = ids[f'support_{episode}'], ids[f'query_{episode}']
                            self.assertEqual(np.intersect1d(a, b).size, 0)
                            np.testing.assert_array_equal(np.sort(np.r_[a, b]), np.sort(ids['residual']))


if __name__ == '__main__':
    unittest.main()
