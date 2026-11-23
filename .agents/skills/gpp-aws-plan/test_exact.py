import unittest
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from fractions import Fraction

from exact import SearchLimitError, optimize
from plan import plan


def candidate(name, times, **overrides):
    result = {'id': name, 'market': 'on_demand', 'slots_per_instance': 1,
              'max_instances': 1, 'price_per_hour': 1, 'seconds_per_job': times}
    result.update(overrides)
    return result


class ExactPlannerTests(unittest.TestCase):
    def test_non_lpt_slot_witness(self):
        data = {'deadline_hours': Fraction(6, 3600),
                'jobs': [{'name': 'three', 'count': 2}, {'name': 'two', 'count': 3}],
                'candidates': [candidate('vm', {'three': 3, 'two': 2}, slots_per_instance=2)]}
        result = optimize(data)
        self.assertEqual(result['status'], 'optimal')
        instance = result['recommendation']['instances'][0]
        lanes = instance['slots']
        self.assertCountEqual([job for lane in lanes for job in lane],
                              ['three', 'three', 'two', 'two', 'two'])
        self.assertEqual([sum({'three': 3, 'two': 2}[job] for job in lane) for lane in lanes], [6, 6])
        self.assertEqual(instance['elapsed_seconds'], 6)

    def test_early_release(self):
        data = {'deadline_hours': 1, 'jobs': [{'name': 'long', 'count': 1}, {'name': 'short', 'count': 1}],
                'candidates': [candidate('vm', {'long': 3600, 'short': 1800}, max_instances=2)]}
        result = optimize(data)
        self.assertEqual(result['status'], 'optimal')
        self.assertEqual(result['recommendation']['estimated_cost'], Fraction(3, 2))
        self.assertCountEqual([i['billable_seconds'] for i in result['recommendation']['instances']], [1800, 3600])

    def test_decimal_deadline_and_billing_boundary(self):
        data = {'deadline_hours': Fraction(1, 36000), 'jobs': [{'name': 'job', 'count': 1}],
                'candidates': [candidate('vm', {'job': Fraction(1, 10)},
                                         billing_quantum_seconds=Fraction(1, 10))]}
        result = optimize(data)
        self.assertEqual(result['status'], 'optimal')
        self.assertEqual(result['recommendation']['instances'][0]['billable_seconds'], Fraction(1, 10))
        data['deadline_hours'] = Fraction(999, 36000000)
        self.assertEqual(optimize(data)['status'], 'infeasible')

    def test_shared_quota_mixed_only(self):
        data = {'deadline_hours': 1, 'jobs': [{'name': 'a', 'count': 1}, {'name': 'b', 'count': 1}],
                'quotas': {'vcpu': 2}, 'candidates': [
                    candidate('a-fast', {'a': 3600, 'b': 7200}, max_instances=2, quota_usage={'vcpu': 1}),
                    candidate('b-fast', {'a': 7200, 'b': 3600}, max_instances=2, quota_usage={'vcpu': 1})]}
        result = optimize(data)
        self.assertEqual(result['status'], 'optimal')
        self.assertEqual(result['recommendation']['estimated_cost'], 2)
        self.assertCountEqual([i['candidate'] for i in result['recommendation']['instances']], ['a-fast', 'b-fast'])
        data['quotas']['vcpu'] = 1
        self.assertEqual(optimize(data)['status'], 'infeasible')

    def test_no_work(self):
        result = optimize({'deadline_hours': 1, 'jobs': [], 'candidates': []})
        self.assertEqual(result['status'], 'optimal')
        self.assertEqual(result['recommendation']['estimated_cost'], 0)
        self.assertEqual(result['recommendation']['instances'], [])

    def test_missing_required_jobs_and_cap(self):
        with self.assertRaises(KeyError):
            optimize({'deadline_hours': 1, 'candidates': []})
        vm = candidate('vm', {'job': 1})
        del vm['max_instances']
        with self.assertRaises(KeyError):
            optimize({'deadline_hours': 1, 'jobs': [{'name': 'job', 'count': 1}], 'candidates': [vm]})
    def test_search_limit_is_not_infeasible(self):
        data = {'deadline_hours': 1, 'jobs': [{'name': 'job', 'count': 1000000}],
                'candidates': [candidate('vm', {'job': 1})]}
        with self.assertRaises(SearchLimitError):
            optimize(data)
        result = self.run_cli('exact.py', data)
        self.assertEqual(result.returncode, 2)
        self.assertIn('Unknown:', result.stderr)

    def test_heuristic_decimal_boundary_and_quota_rejection(self):
        data = {'deadline_hours': Fraction(1, 36000), 'jobs': [{'name': 'job', 'count': 1}],
                'candidates': [candidate('vm', {'job': Fraction(1, 10)},
                                         billing_quantum_seconds=Fraction(1, 10))]}
        result = plan(data)
        self.assertTrue(result['recommendation']['feasible'])
        self.assertEqual(result['recommendation']['billable_seconds_per_instance'], Fraction(1, 10))
        data['quotas'] = {'vcpu': 1}
        with self.assertRaises(ValueError):
            plan(data)

    def test_malformed_top_level_inputs_exit_two(self):
        for script in ('exact.py', 'plan.py'):
            with self.subTest(script=script):
                result = self.run_cli(script, [])
                self.assertEqual(result.returncode, 2)
                self.assertNotIn('Traceback', result.stderr)

    def run_cli(self, script, data):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'input.json'
            source.write_text(json.dumps(data), encoding='utf-8')
            return subprocess.run([sys.executable, '-B', str(Path(__file__).with_name(script)), str(source)],
                                  capture_output=True, text=True, check=False)


if __name__ == '__main__':
    unittest.main()
