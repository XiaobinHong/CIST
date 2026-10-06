import unittest
import numpy as np
import torch
from cist.config import NetworkConfig, ResidualConfig
from cist.data import normalized_laplacian, spectral_windows, split_nodes
from cist.residual import make_moments, fit_residual, correction
from cist.calibration import project_simplex, fit_calibration, mixture
from cist.pipeline import audit_partition
from cist.network import SpectralPredictor


class CISTTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(27)
        self.n, self.k, self.c = 41, 9, 4
        edges = np.column_stack((np.arange(self.n - 1), np.arange(1, self.n)))
        self.l = normalized_laplacian(edges, self.n)
        self.lt = torch.from_numpy(self.l.toarray()).double().to_sparse()
        self.t = torch.randn(self.n, self.k, dtype=torch.float64)
        self.s = self.t @ torch.randn(self.k, self.k, dtype=torch.float64) + .3 * torch.randn_like(self.t)
        self.ids = np.arange(23)
        self.y = np.arange(self.n) % self.c
        self.p = torch.randn(self.n, self.c, dtype=torch.float64).softmax(1)
        self.config = ResidualConfig(beta=1.3, ridge=.2)
        self.h = torch.cat((self.t, self.s), 1)
        self.m = self.moments(self.h)

    def moments(self, h):
        return make_moments(h, self.lt, self.ids, self.y, self.p)

    def test_function_space_equals_direct_and_nested_gain(self):
        solution = fit_residual(self.m, self.config)
        g = self.m.geometry
        normal = g.fit_gram + self.config.beta * g.graph_gram + self.config.ridge * g.total_gram
        direct = torch.linalg.solve(normal, self.m.cross)
        coefficients = torch.cat((solution.reference, solution.source))
        torch.testing.assert_close(coefficients, direct, atol=2e-10, rtol=2e-10)
        z = correction(self.t, self.s, solution)
        zref = self.h @ solution.reference_only
        zin = self.h @ solution.innovation
        torch.testing.assert_close(z, zref+zin, atol=1e-11, rtol=1e-11)
        q = torch.zeros(self.n, self.n, dtype=torch.float64)
        q[self.ids, self.ids] = 1/len(self.ids)
        q += (self.config.beta*self.lt.to_dense()+self.config.ridge*torch.eye(self.n,dtype=torch.float64))/self.n
        self.assertLess(float((self.t.T @ q @ zin).norm()), 1e-9)
        info = solution.diagnostics
        self.assertAlmostEqual(info['conditional_objective_gain'], float((zin*(q@zin)).sum()/2), places=10)
        self.assertLess(float(z.sum(1).abs().max()), 1e-10)
        self.assertGreaterEqual(info['conditional_objective_gain'], 0)

    def test_duplicate_features_have_zero_conditional_gain(self):
        transform = torch.randn(self.k,self.k,dtype=torch.float64)+5*torch.eye(self.k)
        h = torch.cat((self.t,self.t@transform),1)
        solution = fit_residual(self.moments(h),self.config)
        self.assertEqual(solution.diagnostics['joint_numerical_space']['rank'],self.k)
        self.assertLess(abs(solution.diagnostics['conditional_objective_gain']),1e-11)
        self.assertLess(float((h@solution.innovation).norm()),1e-10)
        torch.testing.assert_close(h@torch.cat((solution.reference,solution.source)),
                                   h@solution.reference_only,atol=1e-11,rtol=1e-11)

    def test_invertible_coordinates_preserve_prediction_and_gain(self):
        transforms=[torch.randn(self.k,self.k,dtype=torch.float64)+5*torch.eye(self.k) for _ in range(2)]
        h=torch.cat((self.t@transforms[0],self.s@transforms[1]),1)
        before,after=fit_residual(self.m,self.config),fit_residual(self.moments(h),self.config)
        torch.testing.assert_close(self.h@torch.cat((before.reference,before.source)),
                                   h@torch.cat((after.reference,after.source)),atol=1e-10,rtol=1e-10)
        self.assertAlmostEqual(before.diagnostics['conditional_objective_gain'],
                               after.diagnostics['conditional_objective_gain'],places=10)

    def test_rank_deficient_and_zero_spaces(self):
        t=torch.cat((self.t[:,:3],self.t[:,:3],torch.zeros(self.n,3,dtype=torch.float64)),1)
        s=torch.cat((self.s[:,:2],self.s[:,:2],torch.zeros(self.n,5,dtype=torch.float64)),1)
        solution=fit_residual(self.moments(torch.cat((t,s),1)),self.config)
        self.assertEqual(solution.diagnostics['joint_numerical_space']['rank'],5)
        self.assertLess(solution.diagnostics['normal_equation_relative_error'],1e-10)
        zero=fit_residual(self.moments(torch.zeros_like(self.h)),self.config)
        self.assertEqual(zero.diagnostics['joint_numerical_space']['rank'],0)
        self.assertEqual(zero.diagnostics['conditional_objective_gain'],0)

    def test_residual_labels_are_masked_and_geometry_cached(self):
        changed = self.y.copy()
        changed[23:] = (changed[23:] + 1) % self.c
        m=make_moments(self.h,self.lt,self.ids,changed,self.p)
        torch.testing.assert_close(m.cross,self.m.cross,atol=0,rtol=0)
        fit_residual(self.m,self.config)
        cached=self.m.geometry.prepare(self.config.rank_rtol)
        fit_residual(self.m,ResidualConfig(beta=0,ridge=.01))
        self.assertIs(cached,self.m.geometry.prepare(self.config.rank_rtol))

    def test_graph_windows_and_frame_energy(self):
        eigen = np.linalg.eigvalsh(self.l.toarray())
        self.assertGreaterEqual(eigen.min(), -1e-12)
        self.assertLessEqual(eigen.max(), 2 + 1e-12)
        x = self.t.numpy()
        bands = spectral_windows(x, self.l)
        np.testing.assert_allclose(bands.sum(1), x, atol=2e-6, rtol=2e-6)
        values,vectors=np.linalg.eigh(self.l.toarray())
        for b, polynomial in enumerate(((1-eigen/2)**2,eigen*(1-eigen/2),(eigen/2)**2)):
            np.testing.assert_allclose(bands[:,b],vectors@np.diag(polynomial)@vectors.T@x,atol=2e-6,rtol=2e-6)
        energy=float((bands**2).sum())
        self.assertGreaterEqual(energy,.375*(x**2).sum()-1e-5)
        self.assertLessEqual(energy,(x**2).sum()+1e-5)

    def test_two_direction_calibration_and_simplex(self):
        q=torch.stack([project_simplex(self.p+torch.randn_like(self.p)) for _ in range(2)])
        torch.testing.assert_close(q.sum(2),torch.ones(2,self.n,dtype=torch.float64))
        for loss in ('brier','nll'):
            config=ResidualConfig(calibration_loss=loss)
            weights,info=fit_calibration(self.p,q,self.y,config)
            self.assertLessEqual(info['calibrated_loss'],info['anchor_loss']+1e-12)
            self.assertGreaterEqual(min(weights),0)
            self.assertLessEqual(sum(weights),1-config.rho_min+1e-12)
            mixed=mixture(self.p,q,weights)
            self.assertGreater(float(mixed.min()),0)
            torch.testing.assert_close(mixed.sum(1),torch.ones(self.n,dtype=torch.float64))
        weights,_=fit_calibration(self.p,torch.stack([self.p,self.p]),self.y,ResidualConfig())
        self.assertEqual(weights,[0.,0.])
        same=torch.stack([q[0],q[0]])
        weights,info=fit_calibration(self.p,same,self.y,ResidualConfig())
        self.assertLessEqual(info['calibrated_loss'],info['anchor_loss']+1e-12)

    def test_partition(self):
        audit_partition(np.arange(10),np.arange(5),np.arange(5,10),np.arange(10,14))
        with self.assertRaises(ValueError):
            audit_partition(np.arange(10),np.arange(6),np.arange(5,10),[])
        with self.assertRaises(ValueError):
            audit_partition(np.arange(10),np.arange(5),np.arange(5,10),[3])
        split=split_nodes(np.array([0,1]*30+[-1]*5),60)
        self.assertEqual(len(np.unique(np.concatenate(list(split.values())))),60)

    def test_shared_projection_and_gradient(self):
        model=SpectralPredictor(12,4,NetworkConfig(width=7,hidden=13,dropout=0))
        model(torch.randn(5,3,12)).square().sum().backward()
        self.assertGreater(float(model.projection.weight.grad.norm()),0)
        self.assertEqual(model.projection.weight.shape,(7,12))


if __name__ == '__main__':
    unittest.main()
