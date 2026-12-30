"""Household reward: grid cost, device services, command cost and terminal settlement.

Per step, with the state at the end of the interval (all terms are rewards, so costs
enter with a negative sign):

* grid:         -lambda_g * cost of the energy imported over the interval (cents)
* settlement:   -lambda_g * cost of restoring the initial heat of the tank, charged on
                the last step of an episode (see :class:`hem_world.ami.AMI`)
* comfort:      -lambda_A * occupied * (1 - exp(-[|T_in - T_target| - band]_+))
* laundry:      lambda_W * (exp(-delay) - 1), delay of the oldest task in steps beyond
                its allowed waiting time
* hot water:    -lambda_H * draw energy delivered below the service temperature (kWh)
* availability: -lambda_T * tank deficit below the service temperature (K h)
* command:      -lambda_c * number of command packets sent (any device)

The step reward is the sum of these components; it has no shaping, so the episode
return is the control objective itself.
"""

from __future__ import annotations

import math

DEVICES = ('AC', 'WM', 'EWH')


class HouseholdReward:
    """Reward of :class:`hem.gym_env.HouseholdEnv`.

    Every parameter comes from the ``reward`` section of ``configs/experiment.yaml``;
    there are no defaults, so that file is the only place the values are set.
    """

    PARAMETERS = ('COMFORT_TARGET_BAND_C', 'COMFORT_WEIGHT', 'GRID_WEIGHT', 'HOT_WATER_WEIGHT',
                  'WATER_AVAILABILITY_WEIGHT', 'SERVICE_WEIGHT', 'DISPATCH_WEIGHT')

    def __init__(self, config: dict, params: dict):
        missing = set(self.PARAMETERS) - set(params)
        unknown = set(params) - set(self.PARAMETERS)
        if missing or unknown:
            raise ValueError(f'reward parameters: missing {sorted(missing)}, unknown {sorted(unknown)}')
        for name in self.PARAMETERS:
            setattr(self, name, float(params[name]))
        self.hours_per_step = config['MINUTES_PER_TIME_STEP'] / 60.0
        self.service_temperature = float(config['EWH_ATTRIBUTES']['service_temperature'])

    def params(self) -> dict[str, float]:
        return {name: getattr(self, name) for name in self.PARAMETERS}

    def components(self, state: dict) -> dict[str, float]:
        """Reward components of the step that ended at the last entry of ``state``."""
        def last(name: str) -> float:
            return float(state[f'{name}_history'][-1])

        error = abs(last('indoor_temperature') - last('target_temperature'))
        comfort = last('occupancy') * (math.exp(min(0.0, self.COMFORT_TARGET_BAND_C - error)) - 1.0)
        water_deficit = max(0.0, self.service_temperature - last('EWH_temperature')) * self.hours_per_step
        commands = sum(last(f'{device}_control') for device in DEVICES)
        return {
            'grid': -self.GRID_WEIGHT * last('home_electrical_cost'),
            'settlement': -self.GRID_WEIGHT * last('EWH_settlement_cost'),
            'comfort': self.COMFORT_WEIGHT * comfort,
            'laundry': self.SERVICE_WEIGHT * (math.exp(-last('delayed_duration')) - 1.0),
            'hot_water': -self.HOT_WATER_WEIGHT * last('EWH_unserved_energy'),
            'availability': -self.WATER_AVAILABILITY_WEIGHT * water_deficit,
            'command': -self.DISPATCH_WEIGHT * commands,
        }
