"""Gradient steps on a GPU (agents/recorded.py) and the random choices they use (agents/common.py).

The references are the ordinary step on the GPU, bit for bit, and the step on the CPU, up to rounding. The tests that
need a GPU are skipped without one.
"""

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch as th

import agents.hybrid_sac
import agents.st_mhsac
import agents.taac
from agents.common import draw, pick
from pipeline.config import resolve
from pipeline.train import build_env, learning_device, make_model

th.set_num_threads(1)
GPU = unittest.skipUnless(th.cuda.is_available(), 'needs a GPU')
RUNS = (('st_mhsac', None), ('st_mhsac', 0.0), ('independent_commands', None), ('propose_then_filter', None),
        ('fixed_15', None), ('hybrid_sac', 0.03), ('every_step_sac', None), ('trigger_sac', 0.03), ('taac', None))
SMALL = {'warmup_steps': 300, 'batch_size': 64, 'buffer_size': 2000}


def make(method, delta, device):
    run = resolve(method, 0, delta)
    return make_model(run, build_env(run, 'train'), device=device, **SMALL)


def batches(model, count):
    if hasattr(model, 'sequence_transitions'):
        return [model.replay_buffer.sample_sequences(64, model.sequence_transitions) for _ in range(count)]
    return [model.replay_buffer.sample(64) for _ in range(count)]


def tensors(model) -> dict:
    """All parameters, targets and optimizer states."""
    result = {f'policy.{name}': value for name, value in model.policy.state_dict().items()}
    for number, optimizer in enumerate(model.optimizers()):
        for i, p in enumerate(optimizer.param_groups[0]['params']):
            result |= {f'{number}.{i}': p.detach(), **{f'{number}.{i}.{k}': v for k, v in optimizer.state[p].items()}}
    return result


class ChoiceTest(unittest.TestCase):
    P = th.tensor([[.2, 0., .5, .3], [0., 0., 1., 0.]], dtype=th.float64)

    def test_a_point_selects_the_choice_that_holds_it(self):
        for point, expected in ((1e-9, 0), (.199, 0), (.201, 2), (.699, 2), (.701, 3), (1 - 2 ** -53, 3)):
            points = th.full((2, 1), point, dtype=th.float64)
            self.assertEqual(pick(self.P, points).tolist(), [expected, 2], point)
            self.assertEqual(pick(7 * self.P[None], points[None]).tolist(), [[expected, 2]], point)   # any total

    def test_the_frequencies_are_the_probabilities(self):
        n = 100_000
        for found in (draw(self.P[:1].expand(n, -1)), pick(self.P[:1].expand(n, -1), th.rand((n, 1), dtype=th.float64))):
            np.testing.assert_allclose(np.bincount(found, minlength=4) / n, self.P[0], atol=.008)

    def test_only_algorithms_that_can_be_recorded_learn_on_a_gpu(self):
        with mock.patch('torch.cuda.is_available', return_value=True):
            for method, device in (('st_mhsac', 'cuda'), ('hybrid_sac', 'cuda'), ('taac', 'cuda'), ('trigger_sac', 'cuda'),
                                   ('every_step_sac', 'cuda'), ('da_ac', 'cpu')):
                self.assertEqual(learning_device(type(make(method, None, 'cpu'))), device, method)
        with mock.patch('torch.cuda.is_available', return_value=False):
            self.assertEqual(learning_device(type(make('st_mhsac', None, 'cpu'))), 'cpu')


@GPU
class RecordedStepTest(unittest.TestCase):
    def test_replayed_steps_equal_ordinary_ones(self):
        """From the same state, with the same batches and random numbers: every tensor bit for bit."""
        for method, delta in RUNS:
            with self.subTest(method=method, delta=delta):
                model = make(method, delta, 'cuda')
                model.learn(300 if method != 'st_mhsac' else 150)
                step, data = model.recorded, batches(model, 12)
                for k in range(step.ORDINARY + 2):
                    step(data[k % 12])
                self.assertIsNotNone(step.graph)

                def results():
                    logged = [step(batch) for batch in data]
                    return logged, {k: v.clone() for k, v in tensors(model).items()}, [p.clone() for p in step.copies]
                generators = step.generators
                start = {k: v.clone() for k, v in tensors(model).items()}
                numbers = th.cuda.get_rng_state(), [g.get_state() for g in generators]
                replayed = results()
                after = th.cuda.get_rng_state(), [g.get_state() for g in generators]
                with th.no_grad():
                    for k, v in tensors(model).items():
                        v.copy_(start[k])
                th.cuda.set_rng_state(numbers[0])
                for g, state in zip(generators, numbers[1]):
                    g.set_state(state)
                step.graph, step.calls = None, -100
                ordinary = results()
                th.testing.assert_close(replayed, ordinary, rtol=0, atol=0)
                self.assertTrue(th.equal(after[0], th.cuda.get_rng_state()))
                for g, state in zip(generators, after[1]):
                    self.assertTrue(th.equal(g.get_state(), state))
                moved = sum(not th.equal(start[k], v) for k, v in ordinary[1].items())
                self.assertGreater(moved, .9 * len(start))

    def test_a_step_on_the_gpu_equals_the_step_on_the_cpu(self):
        """The same networks, batch and random numbers; the difference is rounding."""
        source = None

        def numbers(kind):
            def generate(shape, *, dtype=None, device=None, generator=None):
                x = source.random(tuple(shape)) if kind == 'rand' else source.standard_normal(tuple(shape))
                return th.as_tensor(x).to(dtype or th.float32).to(device or 'cpu')
            return generate

        def given(p, generator=None):
            return pick(p, numbers('rand')((len(p), 1), dtype=th.float64, device=p.device))
        normal = numbers('randn')
        patches = [mock.patch('torch.rand', numbers('rand')), mock.patch('torch.randn', normal),
                   mock.patch('torch.randint', lambda n, shape, *, device=None: th.as_tensor(
                       source.integers(n, size=shape)).to(device or 'cpu')),
                   mock.patch('torch.distributions.normal._standard_normal',
                              lambda shape, dtype, device: normal(shape, dtype=dtype, device=device)),
                   *(mock.patch.object(module, 'draw', given) for module in (agents.st_mhsac, agents.hybrid_sac, agents.taac)
                     if hasattr(module, 'draw'))]
        for method, delta in RUNS:
            with self.subTest(method=method, delta=delta):
                cpu, gpu = make(method, delta, 'cpu'), make(method, delta, 'cuda')
                cpu.learn(400 if method != 'st_mhsac' else 200)
                batch, = batches(cpu, 1)
                with th.no_grad():
                    for a, b in zip(gpu.policy.state_dict().values(), cpu.policy.state_dict().values(), strict=True):
                        a.copy_(b)
                    for a, b in zip(gpu.optimizers(), cpu.optimizers(), strict=True):
                        for p, q in zip(a.param_groups[0]['params'], b.param_groups[0]['params'], strict=True):
                            p.copy_(q)
                        a.load_state_dict(b.state_dict())
                        a.param_groups[0].update(capturable=True, fused=True)
                        a.load_state_dict(a.state_dict())       # moves the step counts to the GPU
                for patch in patches:
                    patch.start()
                try:
                    source = np.random.default_rng(1)
                    first = cpu._gradient_step(batch)
                    source = np.random.default_rng(1)
                    second = gpu._gradient_step(type(batch)(*(x.to('cuda') for x in batch))).cpu()
                finally:
                    for patch in patches:
                        patch.stop()
                th.testing.assert_close(second, first, rtol=2e-5, atol=2e-5)
                for name in ('actor', 'critic'):
                    a, b = (th.cat([p.grad.flatten().double().cpu() for p in getattr(m, name).parameters()]) for m in (gpu, cpu))
                    self.assertLess((a - b).norm().item(), 2e-4 * b.norm().item(), name)

    def test_the_policy_acts_on_the_cpu_with_the_newest_parameters(self):
        for method in ('st_mhsac', 'taac'):
            model = make(method, None, 'cuda')
            model.learn(500)
            self.assertIsNotNone(model.recorded.graph)
            self.assertEqual({p.device.type for p in model.recorded.acting.parameters()}, {'cpu'})
            self.assertEqual(model.replay_buffer.device.type, 'cpu')
            rows = model.replay_buffer.observations[:100, 0]
            with tempfile.TemporaryDirectory() as folder:
                model.save(Path(folder) / 'model')
                loaded = type(model).load(Path(folder) / 'model', device='cpu')
            self.assertIsNone(loaded.recorded)
            for a, b in zip(loaded.policy.state_dict().values(), model.policy.state_dict().values(), strict=True):
                self.assertTrue(th.equal(a, b.cpu()))
            for _ in range(2):      # after training, then with other parameters
                np.testing.assert_array_equal(model.predict(rows, deterministic=True)[0],
                                              loaded.predict(rows, deterministic=True)[0])
                parameters, learned = loaded.get_parameters(), dict(loaded.policy.named_parameters())
                parameters['policy'] = {k: v * .9 if k in learned else v for k, v in parameters['policy'].items()}
                loaded.set_parameters(parameters)
                model.set_parameters(parameters)

    def test_a_step_that_is_not_finite_stops_the_training(self):
        model = make('st_mhsac', None, 'cuda')
        model.learn(100)
        batch, = batches(model, 1)
        batch = batch._replace(rewards=th.full_like(batch.rewards, th.nan))
        with self.assertRaises(FloatingPointError):
            model.learn_from(batch)


if __name__ == '__main__':
    unittest.main()
