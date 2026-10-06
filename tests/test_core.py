import unittest
import numpy as np
import torch
from cist.config import NetworkConfig, ResidualConfig
from cist.data import normalized_laplacian, spectral_windows, split_nodes
from cist.residual import make_moments, fit_residual, solve_spd, correction
from cist.calibration import project_simplex, fit_calibration, mixture
from cist.pipeline import audit_partition
from cist.network import SpectralPredictor


class CISTTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(27)
        self.n, self.k, self.c = 31, 9, 4
        edges = np.column_stack((np.arange(self.n - 1), np.arange(1, self.n)))
        self.l = normalized_laplacian(edges, self.n)
        self.lt = torch.from_numpy(self.l.toarray()).double().to_sparse()
        self.t = torch.randn(self.n, self.k, dtype=torch.float64)
        self.s = self.t @ torch.randn(self.k, self.k, dtype=torch.float64) + .3 * torch.randn_like(self.t)
        self.ids = np.arange(17)
        self.y = np.arange(self.n) % self.c
        self.p = torch.randn(self.n, self.c, dtype=torch.float64).softmax(1)
        self.config = ResidualConfig(beta=1.3, eta=.2, mu=.07)
        self.m = make_moments(torch.cat((self.t, self.s), 1), self.lt, self.ids, self.y, self.p)

    def test_schur_equals_direct_and_gain(self):
        solution = fit_residual(self.m, self.config, compute_band_gains=True)
        normal = self.m.fit_gram + self.config.beta * self.m.graph_gram
        normal += torch.diag(torch.tensor([self.config.eta] * self.k + [self.config.mu] * self.k, dtype=torch.float64))
        direct = torch.linalg.solve(normal, self.m.cross)
        torch.testing.assert_close(torch.cat((solution.reference, solution.source)), direct, atol=1e-10, rtol=1e-10)
        z = correction(self.t, self.s, solution)
        decomposed = self.t @ solution.reference_only + (self.s - self.t @ solution.conditioning) @ solution.source
        torch.testing.assert_close(z, decomposed, atol=1e-10, rtol=1e-10)
        self.assertLess(float(z.sum(1).abs().max()), 1e-10)
        info = solution.diagnostics
        self.assertAlmostEqual(info['reference_only_objective'] - info['joint_objective'], info['conditional_objective_gain'], places=11)
        self.assertTrue(all(g >= -1e-10 for g in info['source_band_conditional_gains']))

    def test_regularized_innovation_identity(self):
        solution = fit_residual(self.m, self.config)
        d, e = solution.conditioning, self.s - self.t @ solution.conditioning
        q = torch.diag(torch.tensor([1 / len(self.ids) if i in self.ids else 0 for i in range(self.n)], dtype=torch.float64))
        q += self.config.beta * self.lt.to_dense() / self.n
        gram = e.T @ q @ e + self.config.eta * d.T @ d + self.config.mu * torch.eye(self.k, dtype=torch.float64)
        torch.testing.assert_close(gram, solution.conditional_gram, atol=1e-10, rtol=1e-10)
        missing_term = e.T @ q @ e + self.config.mu * torch.eye(self.k, dtype=torch.float64)
        self.assertGreater(float((gram - missing_term).norm()), 1e-3)

    def test_residual_labels_are_masked(self):
        changed = self.y.copy()
        changed[17:] = (changed[17:] + 1) % self.c
        m = make_moments(torch.cat((self.t, self.s), 1), self.lt, self.ids, changed, self.p)
        torch.testing.assert_close(m.cross, self.m.cross, atol=0, rtol=0)

    def test_graph_windows(self):
        eigen = np.linalg.eigvalsh(self.l.toarray())
        self.assertGreaterEqual(eigen.min(), -1e-12)
        self.assertLessEqual(eigen.max(), 2 + 1e-12)
        x = self.t.numpy()
        bands = spectral_windows(x, self.l)
        np.testing.assert_allclose(bands.sum(1), x, atol=2e-6, rtol=2e-6)
        for b, polynomial in enumerate(((1-eigen/2)**2, eigen*(1-eigen/2), (eigen/2)**2)):
            values, vectors = np.linalg.eigh(self.l.toarray())
            np.testing.assert_allclose(bands[:, b], vectors @ np.diag(polynomial) @ vectors.T @ x,
                                       atol=2e-6, rtol=2e-6)

    def test_calibration_and_simplex(self):
        q = project_simplex(self.p + torch.randn_like(self.p))
        self.assertGreaterEqual(float(q.min()), 0)
        torch.testing.assert_close(q.sum(1), torch.ones(self.n, dtype=torch.float64))
        for loss in ('brier', 'nll'):
            config = ResidualConfig(calibration_loss=loss)
            alpha, info = fit_calibration(self.p, q, self.y, config)
            self.assertLessEqual(info['calibrated_loss'], info['anchor_loss'] + 1e-12)
            self.assertTrue(0 <= alpha <= 1 - config.rho_min)
            self.assertGreater(float(mixture(self.p, q, alpha).min()), 0)
        alpha, _ = fit_calibration(self.p, self.p, self.y, ResidualConfig())
        self.assertEqual(alpha, 0)

    def test_partition(self):
        audit_partition(np.arange(10), np.arange(5), np.arange(5, 10), np.arange(10, 14))
        with self.assertRaises(ValueError):
            audit_partition(np.arange(10), np.arange(6), np.arange(5, 10), [])
        with self.assertRaises(ValueError):
            audit_partition(np.arange(10), np.arange(5), np.arange(5, 10), [3])
        split = split_nodes(np.array([0, 1] * 30 + [-1] * 5), 60)
        self.assertEqual(len(np.unique(np.concatenate(list(split.values())))), 60)

    def test_shared_projection_and_gradient(self):
        model = SpectralPredictor(12, 4, NetworkConfig(width=7, hidden=13, dropout=0))
        x = torch.randn(5, 3, 12)
        model(x).square().sum().backward()
        self.assertGreater(float(model.projection.weight.grad.norm()), 0)
        self.assertEqual(model.projection.weight.shape, (7, 12))


if __name__ == '__main__':
    unittest.main()
