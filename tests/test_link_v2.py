"""Changed-path checks for the complete target-masked v2 link pipeline."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from cist.config import NetworkConfig, ResidualConfig
from cist.link_data import edge_split, assert_split, hard_test_pairs
from cist.link_calibration import fit_weights, mix, binary_distribution, metrics
from cist.link_network import SpectralLinkPredictor
from cist.link_pipeline import (fit_outer, fit_branches, solutions, components,
                                oof_components, save_branches, reload_predict, evaluate_run)


class LinkV2Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(47)
        self.nodes = 45
        self.bands = [torch.randn(self.nodes, 3, 7) for _ in range(2)]
        pairs = np.array([(u, v) for u in range(self.nodes) for v in range(u+1, self.nodes)])
        chosen = np.random.default_rng(47).choice(len(pairs), 96, replace=False)
        self.records = np.c_[pairs[chosen], np.tile([0, 1], 48)]
        self.train, self.val, self.test = np.arange(60), np.arange(60, 84), np.arange(84, 96)
        self.network = NetworkConfig(width=3, hidden=7, dropout=0, epochs=2, patience=1, batch_size=64)
        self.residual = ResidualConfig(beta=0, ridge=.1)

    def test_all_target_positives_masked_and_true_nonedges_distinct(self):
        nodes = 180
        edges = np.array([(u, v) for u in range(nodes) for v in range(u+1, nodes)])
        selected = np.random.default_rng(7).choice(len(edges), 8500, replace=False)
        edges = edges[selected]
        split = edge_split(edges, nodes, 61)
        self.assertEqual(len(split['graph_edges']), 2500)
        self.assertEqual([len(split[k]) for k in ('train', 'val', 'test')], [6000, 4000, 2000])
        assert_split(split, edges)
        leaked = {key: value.copy() for key, value in split.items()}
        positive = split['train'][split['train'][:, 2] == 1, :2][0]
        leaked['graph_edges'] = np.r_[leaked['graph_edges'], positive[None]]
        with self.assertRaises(ValueError):
            assert_split(leaked, edges)
        hard, _ = hard_test_pairs(split, edges, nodes, 70)
        self.assertEqual(len(hard), 2000)
        full = set(map(tuple, edges))
        negative = set(map(tuple, hard[hard[:, 2] == 0, :2]))
        self.assertFalse(full & negative)

    def test_unordered_pair_invariance_with_gradients(self):
        model = SpectralLinkPredictor(7, self.network)
        pairs = torch.as_tensor(self.records[:6, :2]).long()
        prediction = model(self.bands[0], pairs)
        torch.testing.assert_close(prediction, model(self.bands[0], pairs.flip(1)), atol=0, rtol=0)
        prediction.square().sum().backward()
        self.assertGreater(float(model.projection.weight.grad.norm()), 0)

    def test_full_crossfit_fusion_save_reload_and_label_isolation(self):
        folds = fit_outer(self.bands, self.records, self.train, self.val, self.network, 11)
        for _, cal, branches in folds:
            for branch in branches:
                self.assertFalse(np.intersect1d(branch.base_ids, branch.residual_ids).size)
                self.assertFalse(np.intersect1d(cal, np.r_[branch.base_ids, branch.residual_ids]).size)
        base, proposed, _ = oof_components(folds, len(self.train), self.residual)
        self.assertEqual(proposed.shape, (2, 60, 2))
        for loss in ('brier', 'nll'):
            weights, info = fit_weights(base, proposed, self.records[self.train, 2],
                                       ResidualConfig(calibration_loss=loss, ridge=.1))
            self.assertLessEqual(info['calibrated_loss'], info['anchor_loss']+1e-12)
            self.assertLessEqual(info['convex_first_order_gap'], 1e-7)
            self.assertLessEqual(sum(weights), .97+1e-12)
        final = fit_branches(self.bands, self.records, self.train, self.val, self.network, 7012)
        fitted = solutions(final, self.residual)
        fb, fq, _ = components(final, fitted, self.test)
        expected = mix(fb, fq, weights)
        with tempfile.TemporaryDirectory() as directory:
            save_branches(directory, final, fitted, 'final')
            actual = reload_predict(self.bands, self.records[self.test], self.network, directory, weights)
            torch.testing.assert_close(expected, actual, atol=0, rtol=0)
            self.assertEqual(len(list(Path(directory).glob('*.pt'))), 4)
        for branch, fit in zip(final, fitted):
            self.assertLess(fit.diagnostics['nested_gain_identity_absolute_error'], 1e-10)
            self.assertLess(fit.diagnostics['reference_q_orthogonality_relative_error'], 1e-10)
            self.assertEqual(float(branch.moments.geometry.graph_gram.abs().sum()), 0)

    def test_heldout_labels_do_not_enter_fit(self):
        branches = fit_branches(self.bands, self.records, self.train, self.val, self.network, 17)
        altered = self.records.copy()
        altered[self.test, 2] = 1-altered[self.test, 2]
        other = fit_branches(self.bands, altered, self.train, self.val, self.network, 17)
        for before, after in zip(branches, other):
            torch.testing.assert_close(before.moments.cross, after.moments.cross, atol=0, rtol=0)
            torch.testing.assert_close(before.base, after.base, atol=0, rtol=0)
            for key in before.state:
                torch.testing.assert_close(before.state[key], after.state[key], atol=0, rtol=0)

    def test_binary_reporting_and_common_calibration_convention(self):
        y = np.array([0, 1, 0, 1])
        p = torch.tensor([.2, .7, .4, .6], dtype=torch.float64)
        q = binary_distribution(p)
        measured = metrics(q.numpy(), y)
        self.assertAlmostEqual(measured['brier'], float(np.mean((p.numpy()-y)**2)))
        weights, info = fit_weights(q, torch.stack([q, q]), y, self.residual)
        self.assertEqual(weights, [0, 0])
        self.assertAlmostEqual(info['anchor_loss'], 2*measured['brier'])

    def test_complete_evaluation_uses_resolved_raw_alias(self):
        # CDs is the canonical name; real raw directory is CD. This exercises
        # the full result/negative-sampling path missed by branch-only checks.
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)/'raw'/'CD'
            folder.mkdir(parents=True)
            positive = self.records[self.records[:, 2] == 1, :2]
            used = set(map(tuple, self.records[:, :2]))
            context = np.array([(u,v) for u in range(10) for v in range(u+1,10)
                                if (u,v) not in used], dtype=np.int64)
            full_edges = np.r_[positive, context]
            for name, value in [('cliptext_feat.pt', torch.randn(self.nodes,7)),
                                ('clipimage_feat.pt', torch.randn(self.nodes,7)),
                                ('labels-w-missing.pt', torch.zeros(self.nodes,dtype=torch.long)),
                                ('nc_edges-nodeid.pt', torch.from_numpy(full_edges))]:
                torch.save(value, folder/name)
            split = {'train': self.records[self.train], 'val': self.records[self.val],
                     'test': self.records[self.test], 'graph_edges': context}
            assert_split(split, full_edges)
            meta = {'dataset':'CDs','data_path':str(folder),'nodes':self.nodes,'seed':61}
            run = Path(directory)/'result'
            result = evaluate_run((self.bands,split,meta),11,self.network,self.residual,run,
                                  {'split_seed':61})
            self.assertTrue((run/'metrics.json').exists())
            self.assertEqual(result['hard_test_pairs'],12)
            saved = np.load(run/'test_predictions.npz')
            actual = reload_predict(self.bands,split['test'],self.network,
                                    run/'checkpoints',result['weights'])
            np.testing.assert_array_equal(actual.numpy(),saved['probabilities'])


if __name__ == '__main__':
    unittest.main()
