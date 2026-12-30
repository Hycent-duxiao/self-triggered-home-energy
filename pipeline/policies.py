"""Trained policies as plain arrays: ``runs/<run_id>/policy.npz``.

Only the networks that choose the action are stored. :func:`load_policy` builds the algorithm of the run and fills them
in; the critics of the loaded model are untrained, so it can act but not continue the training.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def acting(model) -> dict[str, torch.Tensor]:
    """Parameters and buffers of ``model`` that its action depends on."""
    parts = getattr(model, 'ACTS_WITH', ('actor.',))
    return {name: value for name, value in model.policy.state_dict().items() if name.startswith(tuple(parts))}


def save_policy(model, path: Path) -> None:
    path = Path(path)
    temporary = path.with_name(f'partial_{path.name}')
    np.savez_compressed(temporary, **{name: value.detach().cpu().numpy() for name, value in acting(model).items()})
    temporary.replace(path)


def load_policy(model, path: Path):
    """Fill the acting networks of ``model`` with those of ``path`` and return it."""
    with np.load(path) as arrays:
        state = {name: torch.from_numpy(arrays[name]) for name in arrays.files}
    if set(state) != set(acting(model)):
        raise ValueError(f'{path} holds the policy of another method')
    model.policy.load_state_dict({**model.policy.state_dict(), **state})
    model.policy.set_training_mode(False)
    return model
