"""KPI definitions, pooling, and the independent trace audit."""

import unittest

import numpy as np

from hem.kpi import setting_changes, small_update_counts, summarize
from hem_world import load_household
from pipeline.audit import AuditError, audit_trace
from pipeline.evaluation import evaluate_policy
from tests.support import ScriptedMaskedPolicy, household_env


def totals(**values):
    base = {key: 0.0 for key in (
        'episodes', 'steps', 'hours', 'return', 'import_cost', 'settlement_cost', 'grid_import_kwh',
        'grid_export_kwh', 'occupied_steps', 'discomfort_steps', 'hot_water_unserved_kwh',
        'hot_water_required_kwh', 'AC_energy_kwh', 'EWH_energy_kwh', 'PV_energy_kwh',
        'EWH_temperature_change', 'pv_surplus_kwh', 'pv_surplus_absorbed_kwh',
        'laundry_requested', 'laundry_served', 'laundry_resolved', 'laundry_on_time', 'laundry_delay_minutes',
        'powered_commands', 'small_updates_0', 'small_updates_1', 'small_updates_2',
        *[f'{d}_{k}' for d in ('AC', 'WM', 'EWH')
          for k in ('commands', 'setting_changes', 'shield_safety', 'shield_filter')])}
    return {**base, 'episodes': 1.0, 'hours': 24.0, 'steps': 288.0, **values}


class KpiTest(unittest.TestCase):
    def test_small_updates_compare_with_the_held_command(self):
        # Entry 0 is the reset command (off). Then: heat 1.0 kW, hold, heat 1.03 kW, cool 1.03 kW.
        dispatches, small = small_update_counts([1, 1, 0, 1, 1], [0, 1, 0, 1, -1], [0, 1.0, 0, 1.03, 1.03],
                                                rated_power=3.0, thresholds=(0.005, 0.01, 0.02))
        self.assertEqual(dispatches, 3)
        self.assertEqual(small, [0, 0, 1])  # only the same-mode change of 1 % of the rating

    def test_setting_changes_ignore_resent_identical_commands(self):
        # Reset off; heat 1.0 kW, resend heat 1.0 kW, hold, heat 1.2 kW, resend 1.2 kW, off.
        changes = setting_changes([1, 1, 1, 0, 1, 1, 1], [0, 1, 1, 0, 1, 1, 0], [0, 1.0, 1.0, 0, 1.2, 1.2, 0])
        self.assertEqual(changes, 3)

    def test_ratios_are_pooled_over_episodes(self):
        a = totals(occupied_steps=10, discomfort_steps=5, AC_commands=288)
        b = totals(occupied_steps=90, discomfort_steps=0, AC_commands=0)
        kpis = summarize([a, b])
        self.assertAlmostEqual(kpis['discomfort_rate'], 0.05)  # not the mean of 0.5 and 0
        self.assertAlmostEqual(kpis['AC_command_rate'], 0.5)
        self.assertAlmostEqual(kpis['command_rate'], 288 / (2 * 288 * 3))

    def test_undefined_ratios_are_nan(self):
        kpis = summarize([totals()])
        self.assertTrue(np.isnan(kpis['laundry_on_time_rate']))
        self.assertTrue(np.isnan(kpis['pv_surplus_absorption_rate']))


class AuditTest(unittest.TestCase):
    HOUSEHOLDS = ('home1', 'home3')

    @classmethod
    def setUpClass(cls):
        cls.cases = {}
        for household in cls.HOUSEHOLDS:
            env = household_env(household=household)
            result = evaluate_policy(ScriptedMaskedPolicy(5), env, seed=42, trace=True)
            cls.cases[household] = result, load_household(household), env.reward_function.params()

    def audit(self, household, **changes):
        result, config, reward = self.cases[household]
        case = {'trace': result['trace'], 'config': config, 'kpis': result['kpis'], **changes}
        return audit_trace(case['trace'], case['config'], reward, 2.0, case['kpis'])

    def test_the_audit_reconstructs_every_validation_week(self):
        for household in self.HOUSEHOLDS:
            with self.subTest(household=household):
                report = self.audit(household)
                self.assertEqual((report['episodes'], report['transitions']), (4, 4 * 2016))
                self.assertLess(report['max_errors']['indoor_temperature'], 1e-9)
                kpis = self.cases[household][0]['kpis']
                self.assertGreater(kpis['AC_energy_kwh_per_day'], 1.0)  # the trace exercises every device
                self.assertGreater(kpis['EWH_energy_kwh_per_day'], 1.0)
                if household == 'home1':
                    self.assertGreater(kpis['hot_water_unserved_fraction'], 0.0)
                self.assertGreater(kpis['laundry_service_rate'], 0.5)

    def test_the_trace_exercises_the_capacity_limit(self):
        trace = self.cases['home1'][0]['trace']
        limited = (trace['AC_state'] == -1) & (trace['AC_power'] < trace['AC_command_power'] - 0.01)
        self.assertGreater(limited.sum(), 20)

    def test_the_audit_detects_a_corrupted_state(self):
        for household in self.HOUSEHOLDS:
            trace = self.cases[household][0]['trace'].copy()
            trace.loc[100, 'indoor_temperature'] += 0.01
            with self.assertRaises(AuditError):
                self.audit(household, trace=trace)

    def test_the_audit_uses_every_parameter_of_the_household(self):
        config = self.cases['home1'][1]
        for section, names in {
                'AC_ATTRIBUTES': ('distribution_efficiency', 'cooling_capacity', 'heating_carnot_efficiency',
                                  'heating_distribution_efficiency'),
                'BUILDING_ATTRIBUTES': ('front_azimuth', 'ground_u_w_per_m2k', 'ground_temperature_mean',
                                        'ground_temperature_amplitude', 'ground_coldest_day', 'appliance_gain_share'),
                'PV_ATTRIBUTES': ('tilt', 'azimuth', 'performance_ratio')}.items():
            for name in names:
                changed = {**config, section: {**config[section], name: 0.9 * config[section][name]}}
                with self.subTest(parameter=name), self.assertRaises(AuditError):
                    self.audit('home1', config=changed)

    def test_the_audit_detects_a_wrong_reported_kpi(self):
        for household in self.HOUSEHOLDS:
            kpis = self.cases[household][0]['kpis']
            with self.assertRaises(AuditError):
                self.audit(household, kpis=dict(kpis, command_rate=kpis['command_rate'] + 1e-4))


if __name__ == '__main__':
    unittest.main()
