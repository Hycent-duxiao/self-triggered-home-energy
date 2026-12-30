"""Shared builders for the tests."""

from __future__ import annotations

import copy

import numpy as np

from hem.layout import LAYOUT
from hem_world import load_household
from hem_world.devices import HeatPump, IndivisibleDevice, Photovoltaic, WaterHeater
from pipeline.config import EXPERIMENT, action_interface, environment_settings, load_yaml, make_env, resolve

CONFIG = load_household('home1')          # the main home
MINUTES = CONFIG['MINUTES_PER_TIME_STEP']
# Plain devices and a plain house for the tests of single components: no ducts, no capacity limit, no ground, round numbers.
PLAIN = {
    'AC_ATTRIBUTES': {'name': 'AC', 'nominal_power': 3, 'standby_power': 0.01, 'carnot_efficiency': 0.45,
                      'indoor_coil_approach': 17, 'outdoor_coil_approach': 10, 'max_cop': 6.0},
    'BUILDING_ATTRIBUTES': {
        'floor_area_m2': 160, 'volume_m3': 420, 'envelope_area_m2': 266, 'window_area_m2': 16, 'opaque_u_w_per_m2k': 0.93,
        'window_u_w_per_m2k': 2.8, 'air_changes_per_hour': 0.7, 'window_shgc': 0.3, 'window_solar_factor': 0.5,
        'opaque_solar_absorptance': 0.6, 'opaque_solar_factor': 0.5, 'mass_kj_per_m2k': 165, 'mass_area_factor': 2.5,
        'furniture_factor': 3, 'solar_to_air_fraction': 0.5, 'occupant_gain_kw': 0.2},
    'EWH_ATTRIBUTES': {'name': 'EWH', 'volume_l': 150, 'nominal_power': 3, 'efficiency': 0.98, 'loss_kw_per_k': 0.002,
                       'inlet_temperature': 15, 'ambient_temperature': 20, 'service_temperature': 45, 'max_temperature': 65,
                       'initial_temperature': 50},
    'PV_ATTRIBUTES': {'name': 'PV', 'panel_area': 10, 'module_efficiency': 0.23, 'rated_irradiance_w_per_m2': 1000,
                      'min_solar_radiation': 10, 'performance_ratio': 0.85},
    'WM_ATTRIBUTES': {'name': 'WM', 'nominal_power': 1.2, 'standby_power': 0.01, 'cycle_duration_minutes': 45}}
HOURS = MINUTES / 60
HOLD = np.array([-1.0] * LAYOUT.n_factors + [0.0] * LAYOUT.n_slots, dtype=np.float32)


def household_config() -> dict:
    return copy.deepcopy(CONFIG)


def water_heater(**overrides) -> WaterHeater:
    return WaterHeater(minutes_per_time_step=MINUTES, **{**PLAIN['EWH_ATTRIBUTES'], **overrides})


def photovoltaic(**overrides) -> Photovoltaic:
    return Photovoltaic(**{**PLAIN['PV_ATTRIBUTES'], **overrides})


def heat_pump(**overrides) -> HeatPump:
    return HeatPump(**{**PLAIN['AC_ATTRIBUTES'], **overrides})


def washing_machine(**overrides) -> IndivisibleDevice:
    return IndivisibleDevice(minutes_per_time_step=MINUTES, **{**PLAIN['WM_ATTRIBUTES'], **overrides})


def command(mode: int, power: float = 0.0) -> dict:
    return {'state_expectation': mode, 'power_expectation': power}


def household_env(method: str | None = None, split: str = 'val', *, seed: int = 0,
                  delta: float | None = None, interface: dict | None = None, household: str | None = None):
    """Environment of a method, optionally with a changed interface.

    Without ``method``: the masked hybrid household itself, a decision every base step, with the default
    deadband (or ``delta``) in the policy and in the interface.
    """
    if method is None:
        experiment = load_yaml(EXPERIMENT)
        experiment['household'] = household or experiment['household']
        width = experiment['study']['delta'] if delta is None else delta
        environment = environment_settings(experiment, 'masked_hybrid',
                                           action_interface('masked_hybrid', 'policy_and_runtime', width))
    else:
        environment = resolve(method, seed, delta, household=household)['environment']
    environment['action_interface'].update(interface or {})
    return make_env(environment, split, seed=seed)


def hybrid_action(branches: dict[str, int] | None = None, powers: dict[str, float] | None = None):
    """Masked-hybrid action: ``branches`` per device (default HOLD), unit powers per device."""
    action = HOLD.copy()
    for name, branch in (branches or {}).items():
        index = LAYOUT.index[name]
        action[index] = LAYOUT.branch_code(branch, LAYOUT.branch_sizes[index])
    for name, value in (powers or {}).items():
        action[LAYOUT.n_factors + LAYOUT.slot_of[LAYOUT.index[name]]] = value
    return action


class ScriptedMaskedPolicy:
    """Random feasible branches with frequent commands, for audit coverage."""

    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)

    def predict(self, observation, deterministic=True):
        tail = observation[-LAYOUT.mask_dim:]
        action = np.empty(LAYOUT.action_dim, dtype=np.float32)
        for index, device in enumerate(LAYOUT.factors):
            allowed = np.flatnonzero(tail[LAYOUT.mask_slices[device.name]] > 0.5)
            explore = {'EWH': 0.05}.get(device.name, 0.02)
            branch = 0 if allowed[0] == 0 and self.rng.random() > explore else self.rng.choice(allowed)
            action[index] = LAYOUT.branch_code(int(branch), len(device.branches))
        action[LAYOUT.n_factors:] = self.rng.uniform(-1, 1, LAYOUT.n_slots)
        return action, None
