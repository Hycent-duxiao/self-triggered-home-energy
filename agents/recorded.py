"""Gradient steps on a GPU, recorded once and replayed.

Python launches the several hundred to two thousand small operations of a gradient step one by one, which takes much
longer than the GPU needs to compute them. Here the operations of one step are recorded as a CUDA graph and replayed
with every new batch. They are those of the ordinary code, in the same order and with the same random numbers, so the
results are the same. The policy acts on the CPU, with a copy of its networks that is renewed after every step.
"""

from __future__ import annotations

import copy
import gc
import math

import torch as th


class RecordedLearning:
    """Mixin of an algorithm whose ``_gradient_step(batch)`` returns the values to log in one tensor.

    On the CPU this is the ordinary step. On a GPU it is recorded. The learning rate must be constant.
    """

    ACTS_WITH = ('actor.',)   # beginnings of the names of the parameters that the policy needs to act

    def _setup_model(self) -> None:
        super()._setup_model()
        self.recorded = None
        if self.device.type == 'cuda':
            self.replay_buffer.device = th.device('cpu')
            generators = [value for value in vars(self).values() if isinstance(value, th.Generator)]
            for optimizer in self.optimizers():
                for group in optimizer.param_groups:
                    group.update(capturable=True, fused=True)   # Adam as one operation
            self.recorded = RecordedStep(self._gradient_step, self.policy, self.ACTS_WITH, generators)

    def optimizers(self) -> list[th.optim.Optimizer]:
        return [self.actor.optimizer, self.critic.optimizer]

    def learn_from(self, batch) -> list[float]:
        """One gradient step; returns the values to log."""
        values = (self.recorded or self._gradient_step)(batch).tolist()
        if not all(map(math.isfinite, values)):
            raise FloatingPointError(f'a gradient step gave {values}')
        return values

    def predict(self, *args, **kwargs):
        return (self.recorded.acting if self.recorded else self.policy).predict(*args, **kwargs)

    def set_parameters(self, *args, **kwargs) -> None:
        super().set_parameters(*args, **kwargs)
        if self.recorded:
            self.recorded.renew()

    def _excluded_save_params(self) -> list[str]:
        return [*super()._excluded_save_params(), 'recorded']


class RecordedStep:
    """``step(batch) -> values`` of an algorithm on the GPU; the ``batch``, a named tuple, comes from the CPU.

    :param step: ordinary gradient step; no operation in it may wait for the GPU.
    :param policy: its parameters with a name that starts with one of ``acts_with`` are copied to ``acting``, on the
        CPU, after every step.
    :param generators: random generators that the step uses besides the default one of the GPU.
    """

    ORDINARY = 10   # steps before the recording; they create the state of the optimizers and all constants

    def __init__(self, step, policy, acts_with: tuple[str, ...], generators=()):
        # Its checks of every distribution wait for the GPU; ``learn_from`` checks the results instead.
        th.distributions.Distribution.set_default_validate_args(False)
        self.step, self.generators = step, generators
        self.acting = copy.deepcopy(policy).to('cpu')
        self.acting.set_training_mode(False)
        self.source, self.copies = ([p for name, p in network.named_parameters() if name.startswith(acts_with)]
                                    for network in (policy, self.acting))
        self.sizes = [p.numel() for p in self.source]
        self.calls, self.graph, self.input, self.output = 0, None, None, None
        self.renew()

    def renew(self) -> None:
        """Copy the parameters to the policy that acts."""
        self._receive(th.cat([p.detach().flatten() for p in self.source]).cpu())

    def _receive(self, parameters) -> None:
        with th.no_grad():
            for p, value in zip(self.copies, parameters.split(self.sizes)):
                p.copy_(value.view_as(p))

    def _run(self, flat):
        """The step for a batch in one tensor; returns the values and the new parameters in one tensor."""
        fields = [part.view(len(flat), *shape) for part, shape in zip(flat.split(self.widths, 1), self.shapes)]
        values = self.step(self.kind(*fields))
        with th.no_grad():
            return th.cat([values.float(), *(p.detach().flatten() for p in self.source)])

    def __call__(self, batch):
        if self.input is None:
            self.kind = type(batch)
            self.shapes, self.widths = [x.shape[1:] for x in batch], [x[0].numel() for x in batch]
            self.host = th.empty((len(batch[0]), sum(self.widths)), pin_memory=True)
            self.input = self.host.to('cuda')
        th.cat([x.reshape(len(x), -1) for x in batch], 1, out=self.host)
        self.input.copy_(self.host, non_blocking=True)
        if self.graph is None and self.calls >= self.ORDINARY:
            self._record()
        self.calls += 1
        if self.graph is None:
            output = self._run(self.input)
        else:
            self.graph.replay()
            output = self.output
        output = output.cpu()
        count = len(output) - sum(self.sizes)
        self._receive(output[count:])
        return output[:count]

    def _record(self) -> None:
        th.cuda.synchronize()
        gc.collect()
        self.graph = th.cuda.CUDAGraph()
        for generator in self.generators:
            self.graph.register_generator_state(generator)
        with th.cuda.graph(self.graph):
            self.output = self._run(self.input)
