import json
import unittest
from decimal import Decimal
from fractions import Fraction

from scaling import estimate


class ScalingTests(unittest.TestCase):
    def test_exact_three_term_model_and_interpolation(self):
        # T = 10 + 12/p + 2*(p-1).
        samples = {'1': [22], '2': [18], '4': [19], '8': [25.5]}
        times, diagnostics = estimate(samples, [1, 3, 8])
        self.assertEqual(times, {1: Fraction(22), 3: Fraction(18), 8: Fraction(51, 2)})
        self.assertEqual(diagnostics['model'], {'a': '10', 'b': '12', 'c': '2'})
        self.assertEqual(diagnostics['counts']['3']['source'], 'interpolated')
        self.assertEqual(diagnostics['counts']['1']['source'], 'measured')
        json.dumps(diagnostics)

    def test_constant_and_linear_models(self):
        times, diagnostics = estimate({'1': [5, 5], '3': [5], '5': [5], '7': [5]}, [1, 2, 5])
        self.assertEqual(times, {1: Fraction(5), 2: Fraction(5), 5: Fraction(5)})
        self.assertEqual(diagnostics['model'], {'a': '5', 'b': '0', 'c': '0'})
        times, diagnostics = estimate({'1': [2], '2': [3], '4': [5], '5': [6]}, [3])
        self.assertEqual(times[3], 4)
        self.assertEqual(diagnostics['model'], {'a': '2', 'b': '0', 'c': '1'})

    def test_noise_and_exact_decimal_median(self):
        times, diagnostics = estimate({'1': [Decimal('0.1'), Decimal('0.2'), Decimal('0.3')]}, [1])
        self.assertEqual(times[1], Fraction(3, 10))
        self.assertEqual(diagnostics['allowance'], '1/10')
        self.assertIsNone(diagnostics['model'])
        self.assertEqual(diagnostics['counts']['1']['median'], '1/5')

    def test_noisy_observations_and_held_out_error_are_conservative(self):
        samples = {'1': [20, 22, 24], '2': [12], '3': [16], '4': [8]}
        times, diagnostics = estimate(samples, [1, 2, 3, 4])
        self.assertGreaterEqual(Fraction(diagnostics['allowance']), 2)
        self.assertEqual(times, {1: 24, 2: 12, 3: 16, 4: 8})
        self.assertEqual(Fraction(diagnostics['noise']), 2)
        self.assertEqual(Fraction(diagnostics['allowance']),
                         2 + max(Fraction(diagnostics['residual']),
                                 Fraction(diagnostics['held_out'])))
        self.assertGreater(Fraction(diagnostics['held_out']), 0)

    def test_extrapolation_and_underdetermined_interpolation_rejected(self):
        for samples, requested in [({'2': [1]}, [1]), ({'2': [1]}, [3]),
                                   ({'2': [1], '4': [1]}, [1]),
                                   ({'2': [1], '4': [1]}, [3]),
                                   ({'1': [1], '2': [1], '4': [1]}, [3]),
                                   ({'2': [1], '4': [1], '6': [1], '8': [1]}, [9])]:
            with self.subTest(samples=samples, requested=requested), self.assertRaises(ValueError):
                estimate(samples, requested)

    def test_observed_maximum_is_not_penalized_by_other_counts(self):
        times, diagnostics = estimate({'1': [10, 11], '2': [100],
                                       '4': [8], '8': [7]}, [1, 2, 4, 8])
        self.assertEqual(times, {1: 11, 2: 100, 4: 8, 8: 7})
        self.assertGreater(Fraction(diagnostics['allowance']), 0)

    def test_calibration_size_limits(self):
        with self.assertRaises(ValueError):
            estimate({str(i): [1] for i in range(1, 34)}, [1])
        with self.assertRaises(ValueError):
            estimate({'1': [1] * 4097}, [1])
        times, _ = estimate({'1': [1] * 4096}, [1])
        self.assertEqual(times[1], 1)

    def test_invalid_inputs(self):
        cases = [({}, [1]), ({'0': [1]}, [1]), ({'01': [1]}, [1]),
                 ({1: [1]}, [1]), ({'1': []}, [1]), ({'1': [0]}, [1]),
                 ({'1': [-1]}, [1]), ({'1': [float('nan')]}, [1]),
                 ({'1': [float('inf')]}, [1]), ({'1': [True]}, [1]),
                 ({'1': ['1']}, [1]), ({'1': [1]}, []),
                 ({'1': [1]}, [True]), ({'1': [1]}, [1, 1]),
                 ({'1': [1]}, [1.0])]
        for samples, requested in cases:
            with self.subTest(samples=samples, requested=requested), self.assertRaises(ValueError):
                estimate(samples, requested)


if __name__ == '__main__':
    unittest.main()
