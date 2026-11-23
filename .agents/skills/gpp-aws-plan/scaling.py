"""Conservative, rational estimates for fixed-size shard worker scaling."""

from fractions import Fraction
from itertools import combinations
from numbers import Number


def _median(values):
    values = sorted(values)
    middle = len(values) // 2
    if len(values) % 2:
        return values[middle]
    return (values[middle - 1] + values[middle]) / 2


def _features(workers):
    return (Fraction(1), Fraction(1, workers), Fraction(workers - 1))


def _solve(matrix, rhs):
    """Solve a small exact linear system, or return None if singular."""
    rows = [list(row) + [value] for row, value in zip(matrix, rhs)]
    size = len(rows)
    for col in range(size):
        pivot = next((i for i in range(col, size) if rows[i][col]), None)
        if pivot is None:
            return None
        rows[col], rows[pivot] = rows[pivot], rows[col]
        divisor = rows[col][col]
        rows[col] = [x / divisor for x in rows[col]]
        for i in range(size):
            if i != col:
                factor = rows[i][col]
                rows[i] = [x - factor * y for x, y in zip(rows[i], rows[col])]
    return [row[-1] for row in rows]


def _predict(coefficients, workers):
    return sum((a * b for a, b in zip(coefficients, _features(workers))), Fraction())


def _fit(medians):
    """Fit all faces of the nonnegative least-squares cone exactly."""
    points = [(p, _features(p), value) for p, value in sorted(medians.items())]
    best = None
    for size in range(1, min(3, len(points)) + 1):
        for columns in combinations(range(3), size):
            matrix = [[sum((x[i] * x[j] for _, x, _ in points), Fraction())
                       for j in columns] for i in columns]
            rhs = [sum((x[i] * value for _, x, value in points), Fraction())
                   for i in columns]
            solution = _solve(matrix, rhs)
            if solution is None or any(value < 0 for value in solution):
                continue
            coefficients = [Fraction()] * 3
            for column, value in zip(columns, solution):
                coefficients[column] = value
            error = sum(((_predict(coefficients, p) - value) ** 2
                         for p, _, value in points), Fraction())
            # Prefer the simplest model on ties, then a stable coefficient order.
            rank = (error, sum(value != 0 for value in coefficients), columns)
            if best is None or rank < best[0]:
                best = (rank, coefficients)
    return best[1]


def estimate(samples, workers):
    """Return empirical planning seconds and JSON-safe fit diagnostics.

    Times are positive numeric observations in seconds, grouped by positive
    integer worker count (as a canonical decimal string). Measured counts use
    their observed maximum. Interpolation requires four distinct counts and is
    only permitted inside their range. Its sample-based buffer is not a bound
    on future runtimes.
    """
    if not isinstance(samples, dict) or not samples or len(samples) > 32:
        raise ValueError('samples must contain between 1 and 32 worker counts')
    observations = {}
    total_samples = 0
    for key, values in samples.items():
        if not isinstance(key, str) or not key.isascii() or not key.isdecimal():
            raise ValueError('sample worker counts must be positive integer strings')
        p = int(key)
        if p <= 0 or str(p) != key or not isinstance(values, list) or not values:
            raise ValueError('invalid sample worker count or empty observations')
        total_samples += len(values)
        if total_samples > 4096:
            raise ValueError('samples cannot contain more than 4096 observations')
        converted = []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, Number):
                raise ValueError('sample times must be positive finite numbers')
            try:
                number = Fraction(str(value))
            except (ValueError, TypeError, ZeroDivisionError, OverflowError):
                raise ValueError('sample times must be positive finite numbers') from None
            if number <= 0:
                raise ValueError('sample times must be positive finite numbers')
            converted.append(number)
        observations[p] = converted
    try:
        requested = list(workers)
    except TypeError:
        raise ValueError('workers must be a nonempty iterable of positive integers') from None
    if (not requested or any(isinstance(p, bool) or not isinstance(p, int) or p <= 0
                             for p in requested) or len(set(requested)) != len(requested)):
        raise ValueError('workers must be distinct positive integers')
    medians = {p: _median(values) for p, values in observations.items()}
    for p in requested:
        if p not in medians and (len(medians) < 4 or p < min(medians) or p > max(medians)):
            raise ValueError('interpolation requires four measured counts and a worker count inside their range')
    coefficients = _fit(medians) if len(medians) >= 3 else None
    noise = max(abs(value - medians[p]) for p, values in observations.items() for value in values)
    residual = max((abs(_predict(coefficients, p) - value) for p, value in medians.items()),
                   default=Fraction()) if coefficients is not None else Fraction()
    held_out = Fraction()
    if len(medians) >= 4:
        for p, value in medians.items():
            if p == min(medians) or p == max(medians):
                continue
            subset = {q: v for q, v in medians.items() if q != p}
            held_out = max(held_out, abs(_predict(_fit(subset), p) - value))
    allowance = noise + max(residual, held_out)
    result = {}
    counts = {}
    for p in requested:
        measured = medians.get(p)
        if measured is not None:
            result[p] = max(observations[p])
        else:
            result[p] = _predict(coefficients, p) + allowance
        counts[str(p)] = {'source': 'measured' if measured is not None else 'interpolated',
                          'median': str(measured) if measured is not None else None,
                          'estimate': str(result[p])}
    diagnostics = {'model': (dict(zip(('a', 'b', 'c'), map(str, coefficients)))
                             if coefficients is not None else None),
                   'noise': str(noise), 'residual': str(residual),
                   'held_out': str(held_out), 'allowance': str(allowance),
                   'counts': counts}
    return result, diagnostics
