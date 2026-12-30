"""The stored runs: complete, those of configs/, and with the tables of the paper as their result (after ``python unpack.py``)."""

import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import numpy as np

from paper import household, results
from pipeline.config import ROOT, RUNS, load_yaml, EXPERIMENT
from pipeline.evaluate import evaluate_run
from pipeline.study import study_runs


@unittest.skipUnless((RUNS / 'home1-thermostat').exists(), 'run "python unpack.py" first')
class StoredRunsTest(unittest.TestCase):
    def test_every_run_of_the_paper_is_stored_with_its_configuration(self):
        runs, waiting = study_runs()
        self.assertEqual((len(runs), waiting), (310, []))
        for run in runs:
            folder = RUNS / run['run_id']
            self.assertEqual(json.loads((folder / 'run.json').read_text()), run)
            record = json.loads((folder / 'validation.json').read_text())
            self.assertEqual((record['finished'], len(record['returns']), max(record['returns'])), (True, 121, record['best_return']))
            self.assertTrue((folder / 'policy.npz').exists() and (folder / 'test_metrics.json').exists())
        for name, homes in load_yaml(EXPERIMENT)['study']['references'].items():
            for home in homes:
                self.assertTrue((RUNS / f'{home}-{name}' / 'test_metrics.json').exists())

    def test_the_tables_are_those_of_the_paper(self):
        with tempfile.TemporaryDirectory() as tmp:
            for program in (results, household):
                with unittest.mock.patch('sys.argv', ['program', '--out', tmp]):
                    program.main()
            for path in Path(tmp).iterdir():
                self.assertEqual(path.read_text(), (ROOT / 'paper' / 'results' / path.name).read_text(), path.name)

    def test_a_stored_policy_gives_the_stored_result(self):
        """Up to rounding, which depends on the processor."""
        folder = RUNS / 'home1-st_mhsac-d0.03-s0'
        stored = json.loads((folder / 'test_metrics.json').read_text())
        with tempfile.TemporaryDirectory() as tmp:
            again = evaluate_run(folder, output=Path(tmp))
        np.testing.assert_allclose(again['returns'], stored['returns'], rtol=1e-3)
        self.assertAlmostEqual(again['decision_rate'], stored['decision_rate'], places=3)


if __name__ == '__main__':
    unittest.main()
