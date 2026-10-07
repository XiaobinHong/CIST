"""Check the new graph operator and boundary-label isolation."""
import unittest
import numpy as np
import scipy.sparse as sp
import tempfile
from pathlib import Path
import torch
from cist.semantic_graph import knn_adjacency, normalize_adjacency
from cist.graph_refined import propagate, DiffusionSpec
from cist.data import spectral_windows
from cist.probability_calibration import fit_probability_calibration, apply_probability_calibration


class SemanticGraphTests(unittest.TestCase):
    def test_oof_class_calibration_is_a_proper_probability(self):
        p=np.array([[.6,.4],[.8,.2],[.55,.45],[.7,.3]])
        y=np.array([0,1,1,1])
        calibration=fit_probability_calibration(p,y,.001)
        q=apply_probability_calibration(p,calibration)
        np.testing.assert_allclose(q.sum(1),1)
        self.assertGreaterEqual(q.min(),0)
        self.assertLess(-np.log(q[np.arange(4),y]).mean(),-np.log(p[np.arange(4),y]).mean())

    def test_complete_innovation_pipeline_reload(self):
        from cist.cds65_model import BackboneSpec
        from cist.config import ResidualConfig
        from cist.graph_refined import frozen_run,reload_final
        torch.set_num_threads(1)
        rng=np.random.default_rng(12);n=120
        adjacency=sp.eye(n,format='csr')+sp.coo_matrix((np.ones(2*n),
            (np.r_[np.arange(n),np.arange(n)],np.r_[(np.arange(n)+1)%n,(np.arange(n)-1)%n])),shape=(n,n)).tocsr()
        degree=np.asarray(adjacency.sum(1)).ravel();prop=sp.diags(1/np.sqrt(degree))@adjacency@sp.diags(1/np.sqrt(degree))
        lap=sp.eye(n,format='csr')-prop
        bands=[torch.from_numpy(spectral_windows(rng.normal(size=(n,4)).astype(np.float32),lap)) for _ in range(2)]
        labels=np.arange(n)%3;coo=lap.tocoo()
        tlap=torch.sparse_coo_tensor(torch.tensor(np.stack([coo.row,coo.col])),torch.tensor(coo.data),lap.shape).coalesce()
        problem=(bands,labels,tlap,{'classes':3})
        split={'train':np.arange(72),'val':np.arange(72,96),'test':np.arange(96,120)}
        spec=BackboneSpec(width=2,hidden=8,epochs=2,patience=1,depth=1,batch_size=24,dropout=.1)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);cache=root/'cache';cache.mkdir()
            sp.save_npz(cache/'propagation.npz',prop);np.save(cache/'degree.npy',degree)
            run=root/'run'
            frozen_run(problem,split,spec,ResidualConfig(beta=.1,ridge=.1),
                DiffusionSpec(alpha=.8,steps=2,normalization='symmetric',proposal_mode='joint-innovation',
                              postcalibration_ridge=.001,log_anchor_mix=.1),11,71,run,cache,2,'test-placeholder')
            predicted=reload_final(problem,run)
            saved=np.load(run/'test_predictions.npz')
            np.testing.assert_array_equal(predicted[saved['ids']],saved['probabilities'])

    def test_common_laplacian_and_partition(self):
        ids=np.array([[1,2],[0,2],[1,0]])
        similarity=np.array([[.9,.5],[.9,.8],[.8,.5]])
        adjacency=knn_adjacency(ids,similarity,2,10.)
        self.assertEqual((adjacency-adjacency.T).nnz,0)
        self.assertEqual(adjacency.diagonal().sum(),0)
        prop=normalize_adjacency(adjacency)
        lap=sp.eye(3)-prop
        eigen=np.linalg.eigvalsh(lap.toarray())
        self.assertGreaterEqual(eigen.min(),-1e-12)
        self.assertLessEqual(eigen.max(),2+1e-12)
        x=np.arange(12,dtype=np.float32).reshape(3,4)
        np.testing.assert_allclose(spectral_windows(x,lap).sum(1),x,atol=1e-6)

    def test_boundary_ignores_all_nonfit_labels(self):
        adjacency=sp.csr_matrix([[1.,2.,0.],[2.,1.,3.],[0.,3.,1.]])
        degree=np.asarray(adjacency.sum(1)).ravel()
        inv=sp.diags(1/np.sqrt(degree));prop=inv@adjacency@inv
        p=np.array([[.5,.5],[.6,.4],[.2,.8]])
        fit=np.array([0])
        for norm in ('symmetric','random-walk'):
            spec=DiffusionSpec(alpha=.9,steps=5,normalization=norm)
            first=propagate(p,prop,degree,np.array([1,0,0]),fit,spec)
            changed=propagate(p,prop,degree,np.array([1,1,1]),fit,spec)
            np.testing.assert_array_equal(first,changed)
            np.testing.assert_allclose(first.sum(1),1)
        # The coordinate transformation reproduces the row-stochastic operator.
        sqrt=np.sqrt(degree)[:,None]
        np.testing.assert_allclose((prop@(p*sqrt))/sqrt,sp.diags(1/degree)@adjacency@p)


if __name__=='__main__':unittest.main()
