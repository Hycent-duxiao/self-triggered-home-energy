"""Input data: calendar alignment, data split, tariff structure and weather ranges."""

import gzip
import hashlib
import unittest

import numpy as np
import pandas as pd

from hem_world.data import Data, validated_minute_index
from pipeline.config import ROOT, check_weeks, evaluation_start_dates, load_yaml
from tests.support import CONFIG, household_env

EXPERIMENT = load_yaml(ROOT / 'configs' / 'experiment.yaml')


def frame(minutes=(0, 1), day_types=(5, 5)) -> pd.DataFrame:
    return pd.DataFrame({'Year': [2016, 2016], 'Month': [1, 1], 'Day': [1, 1], 'Hour': [0, 0],
                         'Minute': list(minutes), 'Day Type': list(day_types)})


def data(mode: str) -> Data:
    window = EXPERIMENT['data']
    start, days = window['start_day'] * 1440, window['duration_days'] * 1440
    split = {key: window[key] for key in ('edge_validation_days', 'test_days')}
    return Data((start, start + days), CONFIG['MINUTES_PER_TIME_STEP'], mode,
                split_config=split, **CONFIG['DATA_ATTRIBUTES'])


class CalendarTest(unittest.TestCase):
    def test_a_complete_minute_index_is_accepted(self):
        index = validated_minute_index(frame(), 'source.csv')
        self.assertEqual((str(index[0]), str(index[-1])), ('2016-01-01 00:00:00', '2016-01-01 00:01:00'))

    def test_a_gap_is_rejected_instead_of_aligned_by_row(self):
        with self.assertRaisesRegex(ValueError, 'gap-free'):
            validated_minute_index(frame(minutes=(0, 2)), 'source.csv')

    def test_a_wrong_weekday_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Day Type'):
            validated_minute_index(frame(day_types=(4, 4)), 'source.csv')


class SplitTest(unittest.TestCase):
    def test_blocks_have_the_declared_lengths_and_dates(self):
        steps_per_day = 1440 // CONFIG['MINUTES_PER_TIME_STEP']
        train, val, test = data('train'), data('val'), data('test')
        self.assertEqual(train.length - 1, 92 * steps_per_day)
        self.assertEqual(val.segments, [(0, 14 * steps_per_day), (14 * steps_per_day + 1, 28 * steps_per_day + 1)])
        self.assertEqual(test.length - 1, 28 * steps_per_day)
        self.assertEqual((train.month[0], train.day[0]), (5, 16))
        self.assertEqual((test.month[0], test.day[0]), (8, 30))

    def test_evaluation_weeks_match_the_configuration(self):
        evaluation = EXPERIMENT['evaluation']
        self.assertEqual(evaluation_start_dates(household_env(split='val')), evaluation['validation_weeks'])
        self.assertEqual(evaluation_start_dates(household_env(split='test')), evaluation['test_weeks'])

    def test_a_wrong_declared_week_is_rejected(self):
        with self.assertRaises(ValueError):
            check_weeks(household_env(split='test'), ['2016-08-31', '2016-09-06', '2016-09-13', '2016-09-20'])


class InputDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.blocks = [data(mode) for mode in ('train', 'val', 'test')]
        cls.train = cls.blocks[0]

    def test_weather_and_tariff_are_the_files_of_the_data_set(self):
        for name, expected in (('weather_merced_2016_1min', 'f901da40eda3dfddc1192b352d54f0cd6f71232e0d525762e12b8be7d3f79ae1'),
                               ('tariff_pge_etou_b_2016_1min', '590f45b57126fe7ed883d8ce956f5db35b36e795f3e48c7cd006adca8baa1ae2')):
            content = gzip.decompress((ROOT / 'data' / f'{name}.csv.gz').read_bytes())
            self.assertEqual(hashlib.sha256(content).hexdigest(), expected, name)

    def test_tariff_follows_pge_e_tou_option_b(self):
        d = self.train
        price = np.asarray(d.electrical_price)
        weekday = np.asarray(d.day_type) <= 5
        peak_hours = (np.asarray(d.hour) >= 16) & (np.asarray(d.hour) < 21)
        month, day = np.asarray(d.month), np.asarray(d.day)
        july = month == 7
        self.assertTrue(np.allclose(price[weekday & peak_hours & july & (day == 5)], 35.641))   # Tuesday after the holiday
        self.assertTrue(np.allclose(price[july & (day == 4)], 25.335))                          # holiday: off-peak all day
        self.assertTrue(np.allclose(price[july & ~weekday], 25.335))
        self.assertTrue(np.allclose(price[(month == 8) & ~weekday], 25.326))

    def test_weather_is_physically_plausible(self):
        for d in self.blocks:
            temperature, solar = np.asarray(d.outdoor_temperature), np.asarray(d.solar_radiation)
            self.assertFalse(np.isnan(temperature).any() or np.isnan(solar).any())
            self.assertTrue(0 < temperature.min() and 30 < temperature.max() < 46)
            self.assertTrue(0 <= solar.min() and solar.max() < 1361)       # below the solar constant

    def test_every_laundry_task_is_seen_at_the_control_step(self):
        table = pd.read_csv(CONFIG['DATA_ATTRIBUTES']['human_behavior_path'])
        table = table[(table['Home [-]'] == 1) & table['Date [-]'].between('2016-05-16', '2016-08-15')]
        sampled = np.asarray(self.train.laundry_demand)[:-1]
        self.assertEqual(np.count_nonzero(np.diff(np.r_[0, sampled]) == 1), (table['Laundry Start [min]'] >= 0).sum())

    def test_a_changed_input_file_is_refused(self):
        attributes = dict(CONFIG['DATA_ATTRIBUTES'], sha256=dict(CONFIG['DATA_ATTRIBUTES']['sha256'], price='0' * 64))
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            Data((122 * 1440, 270 * 1440), 5, 'train', split_config={'edge_validation_days': 14, 'test_days': 28}, **attributes)

    def test_settlement_price_is_the_mean_training_price(self):
        mean = float(np.mean(np.asarray(self.train.electrical_price)[:-1]))
        self.assertAlmostEqual(CONFIG['EWH_SETTLEMENT_PRICE_PER_KWH'], mean, places=2)

    def test_hot_water_volume_is_summed_over_the_control_step(self):
        table = pd.read_csv(CONFIG['DATA_ATTRIBUTES']['hot_water_path'])
        table = table[table['Home [-]'] == 1]
        minutes = np.zeros(366 * 1440)
        minutes[table['Minute of the Year [-]']] = table['Volume [L]']
        start = 136 * 1440                                                 # 16 May; a split keeps the alignment
        np.testing.assert_allclose(self.train.hot_water_draw, minutes[start:start + 92 * 1440 + 5].reshape(-1, 5).sum(axis=1), rtol=1e-6)

    def test_hot_water_is_drawn_while_somebody_is_at_home(self):
        for d in self.blocks:
            draw, home = np.asarray(d.hot_water_draw), np.asarray(d.occupancy)
            starts = np.flatnonzero((draw > 0) & (np.r_[0.0, draw[:-1]] == 0))
            self.assertGreater((home[starts] > 0).mean(), .97)             # a draw may begin within the step of a departure or arrival


if __name__ == '__main__':
    unittest.main()
