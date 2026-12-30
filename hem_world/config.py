"""Configuration of the homes: ``configs/homes/<name>.yaml`` and the input files of ``configs/inputs.yaml``."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_household(name: str) -> dict:
    """Configuration of the home ``name`` (``home1`` is the main home), with absolute data paths."""
    config = yaml.safe_load((ROOT / 'configs' / 'homes' / f'{name}.yaml').read_text())
    inputs = yaml.safe_load((ROOT / 'configs' / 'inputs.yaml').read_text())
    config['DATA_ATTRIBUTES'] = {
        **{key: str(ROOT / value) if key.endswith('_path') else value for key, value in inputs.items()},
        'home': config.pop('HOME')}
    return config
