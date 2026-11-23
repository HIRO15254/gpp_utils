import copy
import json
from fractions import Fraction
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

from exact import optimize
from plan import plan


def mode_data():
    return {'deadline_hours': Fraction(6, 3600),
            'jobs': [{'name': 'a', 'count': 1}, {'name': 'b', 'count': 1}],
            'candidates': [{'id': 'vm', 'market': 'on_demand', 'max_instances': 1,
                            'price_per_hour': 1, 'worker_scaling': {
                                'workers': [1, 2],
                                'samples': {'a': {'1': [5], '2': [9]},
                                            'b': {'1': [9], '2': [5]}}}}]}


class WorkerModeTests(unittest.TestCase):
    def test_physical_cap_shared_across_modes(self):
        data = mode_data()
        self.assertEqual(optimize(data)['status'], 'infeasible')
        data['candidates'][0]['max_instances'] = 2
        result = optimize(data)
        self.assertEqual(result['status'], 'optimal')
        self.assertEqual({i['workers'] for i in result['recommendation']['instances']}, {1, 2})
        self.assertTrue(all(len(i['slots']) == 1 for i in result['recommendation']['instances']))
        data['quotas'] = {'vm': 1}
        data['candidates'][0]['quota_usage'] = {'vm': 1}
        self.assertEqual(optimize(data)['status'], 'infeasible')

    def test_per_shard_switches_worker_count_on_one_vm(self):
        data = mode_data()
        data['deadline_hours'] = Fraction(10, 3600)
        self.assertEqual(optimize(data)['status'], 'infeasible')
        self.assertIsNone(plan(data)['recommendation'])
        data['candidates'][0]['worker_scaling']['policy'] = 'per_shard'
        exact = optimize(data)
        heuristic = plan(data)
        self.assertEqual(exact['status'], 'optimal')
        instance = exact['recommendation']['instances'][0]
        self.assertEqual(instance['workers_by_class'], {'a': 1, 'b': 2})
        self.assertEqual(instance['elapsed_seconds'], 10)
        self.assertEqual(len(instance['slots']), 1)
        self.assertEqual(heuristic['recommendation']['workers_by_class'], {'a': 1, 'b': 2})
        self.assertEqual(heuristic['recommendation']['elapsed_seconds'], 10)

    def test_example_and_diagnostics(self):
        path = Path(__file__).with_name('modes-example.json')
        data = json.loads(path.read_text(), parse_float=Fraction)
        exact, heuristic = optimize(data), plan(data)
        for output, row in ((exact, exact['recommendation']['instances'][0]),
                            (heuristic, heuristic['recommendation'])):
            self.assertEqual(row['workers'], 1)
            self.assertNotIn('worker_scaling_diagnostics', row)
            self.assertEqual(output['worker_scaling_diagnostics']['illustrative-vm']['shard']['counts']['1']['source'], 'measured')
        for script in ('exact.py', 'plan.py'):
            completed = subprocess.run([sys.executable, str(path.with_name(script)), str(path)],
                                       capture_output=True, text=True, check=False)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn('"workers": 1', completed.stdout)

    def test_invalid_modes_fail_closed(self):
        original = mode_data()
        bad = []
        for workers in ([], [1, 1], [True], [3]):
            data = copy.deepcopy(original)
            data['candidates'][0]['worker_scaling']['workers'] = workers
            bad.append(data)
        data = copy.deepcopy(original)
        data['candidates'][0]['slots_per_instance'] = 2
        bad.append(data)
        data = copy.deepcopy(original)
        del data['candidates'][0]['worker_scaling']['samples']['a']
        bad.append(data)
        data = copy.deepcopy(original)
        data['candidates'].append(copy.deepcopy(data['candidates'][0]))
        bad.append(data)
        data = copy.deepcopy(original)
        data['candidates'][0]['worker_scaling']['samples'] = {
            name: {'1': [5], '3': [5]} for name in ('a', 'b')}
        bad.append(data)
        data = copy.deepcopy(original)
        data['candidates'][0]['worker_scaling']['policy'] = 'unknown'
        bad.append(data)
        data = copy.deepcopy(original)
        data['candidates'][0]['worker_scaling']['policy'] = 'per_shard'
        data['candidates'][0]['worker_scaling']['workers'] = list(range(1, 130))
        bad.append(data)
        for data in bad:
            for planner in (optimize, plan):
                with self.subTest(data=data, planner=planner.__name__):
                    with self.assertRaises(ValueError):
                        planner(data)

    def test_search_limits_precede_fitting(self):
        for planner, count, maximum in ((optimize, 101, 1), (plan, 2001, 1000)):
            data = mode_data()
            data['candidates'][0]['worker_scaling']['workers'] = list(range(1, count + 1))
            data['candidates'][0]['max_instances'] = maximum
            with patch('plan.estimate', side_effect=AssertionError('fit should not run')):
                with self.assertRaises(Exception) as raised:
                    planner(data)
            self.assertEqual(type(raised.exception).__name__, 'SearchLimitError')


if __name__ == '__main__':
    unittest.main()
