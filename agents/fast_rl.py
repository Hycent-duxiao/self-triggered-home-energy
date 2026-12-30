"""Faster building blocks for reinforcement-learning updates in PyTorch (CPU, small MLPs).

The formulas are those of the plain code; results differ only by rounding (tests/test_fast_rl.py).
"""
from __future__ import annotations

import torch as th
from torch import nn
from torch.nn import functional as F


def polyak_update(params, target_params, tau: float) -> None:
    """target <- (1 - tau) * target + tau * param. Replaces the slow Stable-Baselines3 function."""
    params, targets = [p.detach() for p in params], [t.detach() for t in target_params]
    if len(params) != len(targets):
        raise ValueError('parameter lists have different lengths')
    if any(p.shape != t.shape for p, t in zip(params, targets)):
        raise ValueError('parameter shapes differ')
    if params:
        with th.no_grad():
            th._foreach_lerp_(targets, params, float(tau))


def flat_layers(network: nn.Module) -> list[nn.Module]:
    """Layers of nested ``nn.Sequential`` modules, in order."""
    if isinstance(network, nn.Sequential):
        return [layer for child in network for layer in flat_layers(child)]
    return [network]


def _first_linear(network, n_features, n_actions):
    layers = flat_layers(network)
    if not isinstance(layers[0], nn.Linear):
        raise TypeError('the network must start with nn.Linear')
    if layers[0].in_features != n_features + n_actions:
        raise ValueError('the first layer must take cat(features, actions)')
    return layers


def _relu_mlp(network, n_features, n_actions):
    layers = _first_linear(network, n_features, n_actions)
    ok = len(layers) >= 3 and len(layers) % 2 == 1 and layers[-1].out_features == 1 if isinstance(
        layers[-1], nn.Linear) else False
    ok = ok and all(type(x) is (nn.Linear if i % 2 == 0 else nn.ReLU) for i, x in enumerate(layers))
    if not ok or any(x.bias is None for x in layers[::2]):
        raise TypeError('min_q_candidates needs Linear-ReLU-...-Linear with biases and one output')
    if any(x._forward_hooks or x._forward_pre_hooks for x in layers):
        raise TypeError('forward hooks would be skipped')
    return layers[::2]


class _MinQ(th.autograd.Function):
    @staticmethod
    def forward(ctx, actions, features, state_rows, grad_rows, grad_cols, critics, chunk):
        n, k = len(actions), features.shape[1]
        values, bases = [], []
        for linears in critics:
            first, last = linears[0], linears[-1]
            base = F.linear(features, first.weight[:, :k], first.bias)
            bases.append(base)
            out = actions.new_empty(n, 1)
            # One set of buffers per call, reused by all chunks.
            buffers = [actions.new_empty(min(chunk, n), x.out_features) for x in linears[:-1]]
            weights = [x.weight.t() for x in linears]
            action_weight = first.weight[:, k:].t()
            for i in range(0, n, chunk):
                j = min(i + chunk, n)
                h = buffers[0][:j - i]
                th.index_select(base, 0, state_rows[i:j], out=h)
                h.addmm_(actions[i:j], action_weight).clamp_(min=0)
                for linear, weight, buffer in zip(linears[1:-1], weights[1:-1], buffers[1:]):
                    g = buffer[:j - i]
                    th.mm(h, weight, out=g)
                    h = g.add_(linear.bias).clamp_(min=0)
                out[i:j] = th.addmm(last.bias, h, weights[-1])
            values.append(out)
        value, which = th.cat(values, dim=1).min(dim=1, keepdim=True)

        grad = th.zeros_like(actions)
        if ctx.needs_input_grad[0]:
            lowest = which[grad_rows, 0]
            for index, linears in enumerate(critics):
                rows = grad_rows[lowest == index]
                if not len(rows):
                    continue
                first = linears[0]
                h = th.addmm(bases[index][state_rows[rows]], actions[rows], first.weight[:, k:].t())
                masks = [h > 0]
                for linear in linears[1:-1]:
                    h = th.addmm(linear.bias, h.clamp_(min=0), linear.weight.t())
                    masks.append(h > 0)
                g = linears[-1].weight * masks[-1]
                for linear, mask in zip(reversed(linears[1:-1]), reversed(masks[:-1])):
                    g = (g @ linear.weight) * mask
                grad[rows[:, None], grad_cols] = g @ first.weight[:, k + grad_cols]
        ctx.save_for_backward(grad)
        return value

    @staticmethod
    @th.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        return (ctx.saved_tensors[0] * grad_output,) + (None,) * 6


def min_q_candidates(networks, features, state_rows, actions, grad_rows=None, grad_cols=None,
                     chunk: int = 512):
    """Minimum over critics of Q(state, action) for many candidate actions per state.

    For the ACTOR loss only: gradients reach ``actions`` and nothing else, neither the critic
    parameters nor ``features``. ``grad_rows`` and ``grad_cols`` (long tensors) name the only
    entries of ``actions`` that get a gradient; None means all. Every entry left out must be
    constant or detached in the plain code, otherwise its gradient is lost without an error.
    Only the lowest critic gets a gradient, as with ``torch.min``; do not use this for a mean
    over critics. On a tie one critic is used, where ``torch.min(q1, q2)`` splits the gradient.
    Returns [N, 1].
    """
    if th.is_grad_enabled() and features.requires_grad:
        raise ValueError('features must be detached: their gradient would be lost')
    if len(state_rows) != len(actions):
        raise ValueError('state_rows needs one entry per candidate')
    if features.dtype != actions.dtype:
        raise TypeError('features and actions need the same dtype')
    device = actions.device
    if device.type == 'cuda':    # the plain formula: there the time goes into the number of operations
        for p in (parameters := [p for x in networks for p in x.parameters()]):
            p.requires_grad_(False)
        rows = th.cat([features[state_rows], actions], 1)
        value = th.cat([x(rows) for x in networks], 1).min(1, keepdim=True).values
        for p in parameters:
            p.requires_grad_(True)
        return value
    critics = [_relu_mlp(x, features.shape[1], actions.shape[1]) for x in networks]
    if grad_rows is None:
        grad_rows = th.arange(len(actions), device=device)
    if grad_cols is None:
        grad_cols = th.arange(actions.shape[1], device=device)
    return _MinQ.apply(actions, features, state_rows, grad_rows, grad_cols, critics, int(chunk))
