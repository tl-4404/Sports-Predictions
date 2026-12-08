"""Return fair probabilities in outcome order for a complete market."""
import math


def _implied(odds, odds_format):
    values = tuple(float(odd) for odd in odds)
    if len(values) < 2 or not all(math.isfinite(value) for value in values):
        raise ValueError("At least two finite prices are required")
    if odds_format == "auto":
        if all(abs(value) >= 100 for value in values):
            odds_format = "american"
        elif all(value > 1 for value in values):
            odds_format = "decimal"
        else:
            odds_format = "probability"
    if odds_format == "american" and all(abs(value) >= 100 for value in values):
        return tuple(100 / (100 + v) if v > 0 else 1 / (1 - 100 / v) for v in values)
    if odds_format == "decimal" and all(v > 1 for v in values):
        return tuple(1 / v for v in values)
    if odds_format == "probability" and all(0 < v < 1 for v in values):
        return values
    raise ValueError("Prices must be valid American odds, decimal odds, or probabilities")


def _root(function, lower, upper):
    """Bisect a decreasing function with a nonnegative left endpoint."""
    for _ in range(64):
        middle = (lower + upper) / 2
        if middle == lower or middle == upper:
            break
        if function(middle) > 0:
            lower = middle
        else:
            upper = middle
    return (lower + upper) / 2


def multiplicative_devig(odds, *, odds_format="auto"):
    implied = _implied(odds, odds_format)
    total = math.fsum(implied)
    return tuple(p / total for p in implied)


def power_devig(odds, *, odds_format="auto"):
    implied = _implied(odds, odds_format)

    def residual(power):
        return math.fsum(p ** power for p in implied) - 1

    lower, upper = 0.0, 1.0
    while residual(upper) > 0:
        upper *= 2
    power = _root(residual, lower, upper)
    return tuple(p ** power for p in implied)


def shin_devig(odds, *, odds_format="auto", return_z=False):
    """Solve the Shin probability normalization equation for z in [0, 1).

    Auto-detection supports ordinary American and decimal odds and raw prices.
    Pass odds_format explicitly for decimal prices of 100 or greater on all sides.
    Underrounds have no Shin root and raise ValueError. Price callers can
    handle crossed or incomplete markets without assigning invented vig.
    """
    implied = _implied(odds, odds_format)
    total = math.fsum(implied)
    if total < 1 and not math.isclose(total, 1, rel_tol=0, abs_tol=1e-14):
        raise ValueError("Shin devigging requires a fair or overround market")
    squares = tuple(p * (p / total) for p in implied)

    def probabilities(z):
        # Rationalized form avoids cancellation and is defined at the z=1 limit.
        return tuple(2 * a / (math.sqrt(z*z + 4 * (1-z) * a) + z)
                     for a in squares)

    if math.isclose(total, 1, rel_tol=0, abs_tol=1e-14):
        result, z = tuple(p / total for p in implied), 0.0
    else:
        z = _root(lambda z: math.fsum(probabilities(z)) - 1, 0.0, 1.0)
        result = probabilities(z)
    return (result, z) if return_z else result
