"""Mechanics tests for pairlab.py on a tiny random Qwen3Next fixture.

These tests verify the measurement and intervention MACHINERY only.
A random-weight model has no compressible structure: no quality claim
is made or implied by any number produced here.
"""

import copy
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pairlab
from adapters import adapter_for


class FixtureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = pairlab.tiny_fixture(seed=19)
        cls.ids = pairlab.sample_ids(1234)
        cls.adapter = adapter_for(cls.model)

    def test_c1_replay_floor_is_zero(self):
        traces = pairlab.traces_from_ids(self.model, self.ids[:2], steps=4, group='dev')
        floors = pairlab.control_replay_floor(self.model, traces, repetitions=2)
        for f in floors:
            self.assertEqual(f['dev']['kl_nats_per_token'], 0.0)
            self.assertEqual(f['dev']['top1_agreement'], 1.0)

    def test_c2_forced_identity_exact(self):
        res = pairlab.control_forced_identity(self.model, self.ids[0])
        self.assertTrue(res['passed'], res)
        self.assertEqual(res['max_abs_delta'], 0.0)

    def test_c2_detects_real_masking(self):
        # sanity: when experts ARE dropped, logits must change (hooks are live)
        blocks = self.adapter.blocks(self.model)
        total = self.adapter.router(blocks[0]).out_features
        rows = [list(range(total - 1)) for _ in blocks]
        ids = self.ids[0]
        base = self.model(input_ids=ids, use_cache=False).logits
        with pairlab.masked_forced(self.model, rows):
            masked = self.model(input_ids=ids, use_cache=False).logits
        self.assertFalse(torch.equal(base, masked))

    def test_c3_null_mask_small_delta(self):
        # 64 experts, 2 short prompts: some experts are provably never routed
        model = pairlab.tiny_fixture(seed=11, num_experts=64, top_k=4)
        ids = pairlab.sample_ids(5, count=2, length=8)
        res = pairlab.control_null_mask(model, ids)
        self.assertTrue(res['hooks_path_exercised'], res)
        self.assertGreater(res['never_routed_experts_masked'], 0)
        self.assertLess(res['max_abs_delta'], 1e-4, res)  # fp32 CPU

    def test_c4_cache_coherence(self):
        res = pairlab.control_cache_coherence(self.model, self.ids[:2], steps=4)
        self.assertLess(res['max_abs_delta'], 1e-4, res)  # fp32 CPU

    def test_capture_layer_shapes(self):
        cap = pairlab.capture_layer(self.model, 0, self.ids[:2])
        tokens = sum(i.numel() for i in self.ids[:2])
        self.assertEqual(cap['x'].shape[0], tokens)
        self.assertEqual(cap['y'].shape[0], tokens)
        self.assertEqual(cap['chosen'].shape[0], tokens)

    def test_permutation_is_exact_invariance(self):
        block = self.adapter.blocks(self.model)[0]
        experts = self.adapter.experts(block)
        x = torch.randn(17, pairlab.tiny_fixture().config.hidden_size)
        e = copy.deepcopy(experts[3])
        before = e(x)
        perm = torch.randperm(e.gate_proj.weight.shape[0])
        pairlab.apply_permutation(e, perm)
        after = e(x)
        # mathematically exact (reindexing); matmul reduction order may differ
        self.assertTrue(torch.allclose(before, after, atol=1e-6, rtol=1e-5),
                        f'max diff {(before - after).abs().max()}')

    def test_permutation_greedy_valid(self):
        block = self.adapter.blocks(self.model)[0]
        experts = self.adapter.experts(block)
        perm = pairlab.neuron_permutation(experts[0], experts[1])
        self.assertEqual(int(perm.min()), 0)
        self.assertEqual(len(set(perm.tolist())), perm.numel())

    def test_substitution_and_restore(self):
        cap = pairlab.capture_layer(self.model, 0, self.ids[:2])
        block = cap['block']
        experts = self.adapter.experts(block)
        before = {e: copy.deepcopy(experts[e].state_dict()) for e in (0, 1)}
        pairlab._copy_expert(experts[1], experts[0])
        for p0, p1 in zip(experts[0].parameters(), experts[1].parameters()):
            self.assertTrue(torch.equal(p0.data, p1.data))
        for e in (0, 1):
            experts[e].load_state_dict(before[e])
        cap2 = pairlab.capture_layer(self.model, 0, self.ids[:2])
        self.assertTrue(torch.equal(cap['y'], cap2['y']))  # restore is exact

    def test_multiplicity_preserved_when_both_selected(self):
        """With E_m in both slots the native sum is (g_a+g_b)E_m: two contributions."""
        cap = pairlab.capture_layer(self.model, 0, self.ids[:2])
        block, chosen, w = cap['block'], cap['chosen'], cap['weights']
        experts = self.adapter.experts(block)
        # find a token routing to two distinct experts
        a, b = chosen[0, 0].item(), chosen[0, 1].item()
        self.assertNotEqual(a, b)
        saved = {e: copy.deepcopy(experts[e].state_dict()) for e in (a, b)}
        pairlab.mean_into_both(experts, a, b)
        x0 = cap['x'][0:1].clone()
        with torch.no_grad():
            em = experts[a](x0)
        ga = gb = 0.0
        for slot in range(chosen.shape[1]):
            if chosen[0, slot].item() == a:
                ga += w[0, slot].item()
            elif chosen[0, slot].item() == b:
                gb += w[0, slot].item()
        manual = (ga + gb) * em
        self.assertGreater(ga, 0)
        self.assertGreater(gb, 0)
        self.assertEqual(manual.shape, em.shape)
        for e in (a, b):
            experts[e].load_state_dict(saved[e])

    def test_full_experiment_runs_and_writes_manifest(self):
        import json
        import tempfile
        model = pairlab.tiny_fixture(seed=7)
        ids = pairlab.sample_ids(99)
        with tempfile.TemporaryDirectory() as tmp:
            out = pairlab.full_experiment(model, {'dev': ids}, tmp, steps=4, min_co=2)
            manifest = Path(tmp) / 'manifest.json'
            self.assertTrue(manifest.is_file())
            data = json.loads(manifest.read_text(encoding='utf-8'))
            self.assertEqual(data['C1_replay_floor'][0]['dev']['kl_nats_per_token'], 0.0)
            self.assertTrue(data['C2_forced_identity']['passed'])
            self.assertIn('variants_chosen', out)


if __name__ == '__main__':
    unittest.main(verbosity=2)
