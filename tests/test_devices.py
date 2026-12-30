"""Device models against analytic limits, independent integration and conservation."""

import math
import unittest

import numpy as np
from scipy.integrate import quad, solve_ivp

from tests.support import HOURS, command, heat_pump, photovoltaic, washing_machine, water_heater


class WaterHeaterTest(unittest.TestCase):
    def test_lossless_heating_matches_electric_input(self):
        tank = water_heater(loss_kw_per_k=0)
        before = tank.thermal_energy
        tank.update(command(1, 3))
        self.assertAlmostEqual(tank.thermal_energy - before, 3 * HOURS * tank.efficiency, places=12)
        self.assertEqual(tank.draw_energy, 0)
        self.assertAlmostEqual(tank.heat_loss, 0, places=12)

    def test_draw_and_loss_match_numerical_integration(self):
        tank = water_heater()
        draw = 23.0
        mixed = solve_ivp(lambda v, t: [(tank.inlet_temperature - t[0]) / tank.volume_l],
                          (0, draw), [tank.temperature], rtol=1e-11, atol=1e-12).y[0, -1]
        final = solve_ivp(lambda h, t: [(tank.efficiency * 2 - tank.loss_kw_per_k
                                         * (t[0] - tank.ambient_temperature)) / tank.heat_capacity],
                          (0, HOURS), [mixed], rtol=1e-11, atol=1e-12).y[0, -1]
        tank.update(command(1, 2), draw)
        self.assertAlmostEqual(tank.temperature, final, places=9)

    def test_unserved_energy_integrates_only_below_service_temperature(self):
        for temperature in (20.0, 45.0, 50.0, 65.0):
            for volume in (0.0, 1.0, 40.0, 300.0):
                tank = water_heater(initial_temperature=temperature)
                _, _, extracted, missing = tank.thermal_transition(temperature, volume)

                def outlet(v):
                    return 15 + (temperature - 15) * math.exp(-v / 150)

                crossing = 150 * math.log((temperature - 15) / 30) if temperature > 45 else 0
                points = [crossing] if 0 < crossing < volume else None
                expected = quad(lambda v: max(0, 45 - outlet(v)), 0, volume, epsabs=1e-12,
                                epsrel=1e-12, points=points)[0] * tank.WATER_KWH_PER_L_K
                self.assertAlmostEqual(missing, expected, places=8)
                heat = quad(lambda v: outlet(v) - 15, 0, volume)[0] * tank.WATER_KWH_PER_L_K
                self.assertAlmostEqual(extracted, heat, places=10)

    def test_high_limit_keeps_the_command_and_resumes_after_a_draw(self):
        tank = water_heater(loss_kw_per_k=0, initial_temperature=65)
        tank.update(command(1, 3))
        self.assertEqual((tank.command_power, tank.power, tank.high_limit_active), (3, 0, 1))
        tank.update(None, 30)
        self.assertEqual((tank.command_power, tank.power), (3, 3))
        self.assertLess(tank.temperature, 65)

    def test_random_trajectory_conserves_energy_and_stays_in_bounds(self):
        rng = np.random.default_rng(46)
        tank = water_heater()
        before = tank.thermal_energy
        supplied = drawn = lost = 0.0
        for _ in range(2000):
            signal = None if rng.random() < 0.5 else command(int(rng.integers(2)), rng.uniform(0, 3))
            tank.update(signal, rng.uniform(0, 10))
            supplied += tank.power * tank.efficiency * HOURS
            drawn += tank.draw_energy
            lost += tank.heat_loss
            self.assertTrue(15 - 1e-10 <= tank.temperature <= 65 + 1e-10)
            self.assertTrue(0 <= tank.power <= 3)
        self.assertAlmostEqual(tank.thermal_energy - before, supplied - drawn - lost, places=10)

    def test_invalid_commands_and_parameters_fail(self):
        for overrides in ({'efficiency': 2}, {'volume_l': 0}, {'loss_kw_per_k': -1},
                          {'initial_temperature': 100}):
            with self.assertRaises(ValueError):
                water_heater(**overrides)
        tank = water_heater()
        for mode, power in ((-1, 1), (1, -1), (1, float('nan')), (1, 4)):
            with self.assertRaises(ValueError):
                tank.update(command(mode, power))
        with self.assertRaises(ValueError):
            tank.update(None, -1)


class HeatPumpTest(unittest.TestCase):
    def test_cop_at_the_rating_points(self):
        pump = heat_pump()
        # AHRI A (35 C outdoor, 26.7 C indoor): EER 12.2 is COP 3.58.
        self.assertAlmostEqual(pump.coefficient_of_performance(-1, 26.7, 35.0), 3.61, places=2)
        # AHRI H1 (8.3 C outdoor, 21.1 C indoor): typical HSPF-8 units reach COP 3.3-3.7.
        self.assertAlmostEqual(pump.coefficient_of_performance(1, 21.1, 8.3), 3.52, places=2)

    def test_cop_falls_with_the_temperature_lift_and_is_capped(self):
        pump = heat_pump()
        cooling = [pump.coefficient_of_performance(-1, 24.0, outdoor) for outdoor in (25, 30, 35, 40, 45)]
        heating = [pump.coefficient_of_performance(1, 21.0, outdoor) for outdoor in (15, 8, 0, -8)]
        self.assertTrue(np.all(np.diff(cooling) < 0) and np.all(np.diff(heating) < 0))
        self.assertEqual(pump.coefficient_of_performance(-1, 30.0, 0.0), pump.max_cop)
        self.assertEqual(pump.coefficient_of_performance(0, 21.0, 8.0), 0.0)

    def test_heat_output_has_the_sign_of_the_mode(self):
        pump = heat_pump()
        pump.reset(24.0, 35.0)
        self.assertEqual((pump.power, pump.output_heat_power()), (pump.standby_power, 0.0))
        pump.update(command(-1, 2.0), 24.0, 35.0)
        self.assertAlmostEqual(pump.output_heat_power(), -2.0 * pump.cop)
        pump.update(None, 24.0, 35.0)  # HOLD keeps mode and power
        self.assertEqual((pump.state, pump.power), (-1, 2.0))
        pump.update(command(1, 9.0), 20.0, 5.0)  # power is capped at the rating
        self.assertEqual(pump.power, pump.nominal_power)
        self.assertGreater(pump.output_heat_power(), 0.0)


class PhotovoltaicTest(unittest.TestCase):
    def test_output_scales_with_irradiance_and_performance_ratio(self):
        pv = photovoltaic()
        pv.reset(500.0)
        self.assertAlmostEqual(pv.power, 500 * 0.23 * 10 / 1000 * 0.85)
        self.assertAlmostEqual(pv.nominal_power, 2.3)

    def test_output_is_capped_at_the_rating_and_zero_below_the_threshold(self):
        pv = photovoltaic()
        pv.reset(1400.0)
        self.assertAlmostEqual(pv.power, 2.3 * 0.85)
        pv.reset(9.0)
        self.assertEqual(pv.power, 0.0)

    def test_invalid_parameters_fail(self):
        for field, value in (('module_efficiency', 0.0), ('module_efficiency', 1.01),
                             ('rated_irradiance_w_per_m2', 0.0), ('panel_area', 0.0),
                             ('min_solar_radiation', -1.0), ('performance_ratio', 0.0)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                photovoltaic(**{field: value})


class WashingMachineTest(unittest.TestCase):
    def test_cycle_runs_its_fixed_duration_and_stops_by_itself(self):
        wm = washing_machine()
        steps = int(wm.cycle_duration_minutes / wm.minutes_per_time_step)
        self.assertTrue(wm.update(command(1)))
        powers = [wm.interval_power]
        for _ in range(steps + 1):
            wm.update(command(0))  # an off command cannot interrupt the cycle
            powers.append(wm.interval_power)
        self.assertEqual(powers[:steps], [wm.nominal_power] * steps)
        self.assertEqual(powers[steps:], [wm.standby_power] * 2)
        self.assertEqual((wm.state, wm.remaining_cycle_minutes), (0, 0.0))

    def test_a_start_during_a_cycle_is_ignored_and_back_to_back_starts_count(self):
        wm = washing_machine()
        steps = int(wm.cycle_duration_minutes / wm.minutes_per_time_step)
        starts = [wm.update(command(1)) for _ in range(steps + 1)]
        self.assertEqual(starts, [True] + [False] * (steps - 1) + [True])

    def test_cycle_length_must_be_a_whole_number_of_steps(self):
        with self.assertRaises(ValueError):
            washing_machine(cycle_duration_minutes=43)


if __name__ == '__main__':
    unittest.main()
