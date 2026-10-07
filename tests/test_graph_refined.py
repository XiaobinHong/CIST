"""Check the new graph operator and boundary-label isolation."""
import unittest
import numpy as np
import scipy.sparse as sp
from cist.semantic_graph import knn_adjacency, normalize_adjacency
from cist.graph_refined import propagate, DiffusionSpec
from cist.data import spectral_windows


class SemanticGraphTests(unittest.TestCase):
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
