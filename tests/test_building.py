"""2R2C building: exact discretization, steady state and physical ranges."""

import unittest

import numpy as np
from scipy.integrate import solve_ivp

from hem_world.building import Building
from tests.support import HOURS, MINUTES, PLAIN


def building(**overrides) -> Building:
    return Building(minutes_per_time_step=MINUTES,
                    **{**PLAIN['BUILDING_ATTRIBUTES'], **overrides})


class BuildingTest(unittest.TestCase):
    def test_step_matches_numerical_integration_of_the_two_nodes(self):
        house = building()
        c_a, c_m = house.air_capacity_wh_per_k, house.mass_capacity_wh_per_k
        k_ao, k_mo, k_am = house.air_outdoor_w_per_k, house.mass_outdoor_w_per_k, house.air_mass_w_per_k
        for outdoor, solar, gain, hvac in ((35.0, 800.0, 0.6, -6.0), (2.0, 0.0, 0.3, 7.0), (20.0, 300.0, 0.0, 0.0)):
            house.reset(23.0, 25.0)
            air, mass = house.heat_inputs_w(solar, gain, hvac)

            def rhs(_, x):
                return [(k_ao * (outdoor - x[0]) + k_am * (x[1] - x[0]) + air) / c_a,
                        (k_mo * (outdoor - x[1]) + k_am * (x[0] - x[1]) + mass) / c_m]

            expected = solve_ivp(rhs, (0, HOURS), [23.0, 25.0], method='Radau', rtol=1e-11, atol=1e-11).y[:, -1]
            house.update(outdoor, solar, gain, hvac)
            np.testing.assert_allclose([house.indoor_temperature, house.mass_temperature], expected, atol=1e-8)

    def test_steady_state_heat_flow_equals_the_total_conductance(self):
        house = building()
        house.reset(30.0, 30.0)
        for _ in range(int(400 / HOURS)):  # many slow time constants
            house.update(0.0, 0.0, 0.0, 5.0)
        # 5 kW holds the house at 5000 / UA above the outdoor temperature.
        self.assertAlmostEqual(house.indoor_temperature, 5000.0 / house.total_conductance_w_per_k(), places=6)

    def test_affine_prediction_matches_the_update(self):
        house = building()
        house.reset(24.0, 26.0)
        intercept, slope = house.indoor_temperature_affine(38.0, 700.0, 0.8)
        house.update(38.0, 700.0, 0.8, -5.0)
        self.assertAlmostEqual(house.indoor_temperature, intercept + slope * -5.0, places=10)

    def test_parameters_are_within_the_ranges_of_real_houses(self):
        house = building()
        fast, slow = house.time_constants_hours()
        floor = PLAIN['BUILDING_ATTRIBUTES']['floor_area_m2']
        self.assertTrue(0.05 < fast < 1.0)          # air and furniture: minutes
        self.assertTrue(10.0 < slow < 60.0)         # construction mass: about a day
        self.assertTrue(1.0 < house.total_conductance_w_per_k() / floor < 4.0)  # W/(m2 K)

    def test_internal_gain_adds_occupants_to_the_appliance_load(self):
        house = building()
        self.assertAlmostEqual(house.internal_gain_kw(0.5, 1), 0.5 + PLAIN['BUILDING_ATTRIBUTES']['occupant_gain_kw'])
        self.assertAlmostEqual(house.internal_gain_kw(0.5, 0), 0.5)

    def test_invalid_parameters_fail(self):
        for overrides in ({'floor_area_m2': 0}, {'window_area_m2': 300}, {'window_shgc': 1.5},
                          {'air_changes_per_hour': -1}):
            with self.assertRaises(ValueError, msg=overrides):
                building(**overrides)


if __name__ == '__main__':
    unittest.main()
