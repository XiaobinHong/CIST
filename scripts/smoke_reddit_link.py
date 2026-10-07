"""Optional short v2 integration check on the real Reddit-S target-masked split."""
from pathlib import Path
import json
import numpy as np
import torch
from cist.config import NetworkConfig, ResidualConfig
from cist.link_calibration import metrics
from cist.link_data import load_link
from cist.link_pipeline import evaluate_run, reload_predict


torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
problem = load_link('data_sources/magb', 'cache/link-function-space-v2',
                    'Reddit-S', 60, 'cuda:2')
network = NetworkConfig(width=8, hidden=16, dropout=.2, epochs=2,
                        patience=2, batch_size=1024)
residual = ResidualConfig(beta=0, ridge=.05)
run = Path('results/reddit_link_v2_smoke/Reddit-S/split60_seed7')
record = evaluate_run(problem, 7, network, residual, run,
                      {'split_seed': 60, 'integration_check': True})
saved = np.load(run / 'test_predictions.npz')
assert all(abs(record['test'][key] - value) < 1e-10 for key, value in
           metrics(saved['probabilities'], saved['labels']).items())
for item in record['branches']:
    assert item['residual']['normal_equation_relative_error'] < 1e-7
checkpoint = torch.load(run / 'checkpoints/final_half0_target0.pt',
                        map_location='cpu', weights_only=True)
k = checkpoint['reference_coefficient'].shape[0]
for item in record['branches']:
    assert item['residual']['nested_gain_identity_absolute_error'] < 1e-8
    assert item['residual']['reference_q_orthogonality_relative_error'] < 1e-7
records = problem[1]['test']
reloaded = reload_predict(problem[0], records, network, run/'checkpoints', record['weights'])
assert np.array_equal(reloaded.cpu().numpy(), saved['probabilities'])
assert k == 6 * network.width
print(json.dumps({'event': 'link_smoke_passed', 'test': record['test'],
                  'hard_test': record['hard_test'], 'hard_pairs': record['hard_test_pairs']}))
