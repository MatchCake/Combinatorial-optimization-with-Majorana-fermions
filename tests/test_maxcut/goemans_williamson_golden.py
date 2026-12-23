GOLDEN_CASES = [
    {
        "n_nodes": 12,
        "seed": 0,
        "kwargs": {"n_roundings": 1000, "batch_size": 128, "rounding_checkpoints": [1, 10, 100, 500, 1000]},
        "solution": {
            "energy_per_node": -0.7736594373714922,
            "eps_per_node": -0.7736594373714922,
            "cut_size": 20.948936729865032,
            "eps_per_node_1opt": -0.7736594373714921,
            "cut_size_1opt": 20.948936729865032,
            "n_1opt_flips": 0,
        },
        "diagnostics": {
            "sdp_bound_per_node": -0.8172460727989703,
            "sdp_sweeps": 117.0,
            "sdp_converged": 1.0,
            "n_roundings_spent": 1000.0,
            "rounding_marginal": 0.0,
        },
        "cut_at_budget": {
            "1": 20.948936729865032,
            "10": 20.948936729865032,
            "100": 20.948936729865032,
            "500": 20.948936729865032,
            "1000": 20.948936729865032,
        },
        "cut_1opt_at_budget": {
            "1": 20.948936729865032,
            "10": 20.948936729865032,
            "100": 20.948936729865032,
            "500": 20.948936729865032,
            "1000": 20.948936729865032,
        },
    },
    {
        "n_nodes": 24,
        "seed": 2,
        "kwargs": {"n_roundings": 777, "batch_size": 100, "rounding_checkpoints": [1, 2, 64, 100, 700, 777]},
        "solution": {
            "energy_per_node": -1.1560368993323296,
            "eps_per_node": -1.1560368993323296,
            "cut_size": 80.22824360752587,
            "eps_per_node_1opt": -1.1560368993323296,
            "cut_size_1opt": 80.22824360752587,
            "n_1opt_flips": 0,
        },
        "diagnostics": {
            "sdp_bound_per_node": -1.257502220831949,
            "sdp_sweeps": 56.0,
            "sdp_converged": 1.0,
            "n_roundings_spent": 777.0,
            "rounding_marginal": 0.0,
        },
        "cut_at_budget": {
            "1": 76.88815097458145,
            "2": 79.5415581024536,
            "64": 80.22824360752587,
            "100": 80.22824360752587,
            "700": 80.22824360752587,
            "777": 80.22824360752587,
        },
        "cut_1opt_at_budget": {
            "1": 80.22824360752587,
            "2": 79.85479598478729,
            "64": 80.22824360752587,
            "100": 80.22824360752587,
            "700": 80.22824360752587,
            "777": 80.22824360752587,
        },
    },
    {
        "n_nodes": 40,
        "seed": 3,
        "kwargs": {
            "max_sweeps": 7,
            "n_roundings": 3000,
            "batch_size": 500,
            "rounding_checkpoints": [1, 8, 64, 512, 3000],
        },
        "solution": {
            "energy_per_node": -1.4138964222727897,
            "eps_per_node": -1.4138964222727897,
            "cut_size": 221.63157718544818,
            "eps_per_node_1opt": -1.4138964222727899,
            "cut_size_1opt": 221.63157718544818,
            "n_1opt_flips": 0,
        },
        "diagnostics": {
            "sdp_bound_per_node": -1.605156907230371,
            "sdp_sweeps": 7.0,
            "sdp_converged": 0.0,
            "n_roundings_spent": 3000.0,
            "rounding_marginal": 0.0,
        },
        "cut_at_budget": {
            "1": 216.52042528530424,
            "8": 221.27490047586738,
            "64": 221.4481423674648,
            "512": 221.63157718544818,
            "3000": 221.63157718544818,
        },
        "cut_1opt_at_budget": {
            "1": 221.63157718544818,
            "8": 221.27490047586738,
            "64": 221.4481423674648,
            "512": 221.63157718544818,
            "3000": 221.63157718544818,
        },
    },
    {
        "n_nodes": 60,
        "seed": 5,
        "kwargs": {
            "max_sweeps": 3,
            "n_roundings": 2500,
            "batch_size": 400,
            "rounding_checkpoints": [1, 4, 400, 1000, 2500],
        },
        "solution": {
            "energy_per_node": -1.6837047996773071,
            "eps_per_node": -1.6837047996773071,
            "cut_size": 502.4273292025113,
            "eps_per_node_1opt": -1.7607069011213556,
            "cut_size_1opt": 504.7373922458328,
            "n_1opt_flips": 2,
        },
        "diagnostics": {
            "sdp_bound_per_node": -1.8953302683932265,
            "sdp_sweeps": 3.0,
            "sdp_converged": 0.0,
            "n_roundings_spent": 2500.0,
            "rounding_marginal": 0.005529910001869125,
        },
        "cut_at_budget": {
            "1": 492.3647475649919,
            "4": 492.3647475649919,
            "400": 502.1495432534515,
            "1000": 502.1495432534515,
            "2500": 502.4273292025113,
        },
        "cut_1opt_at_budget": {
            "1": 499.25010143471195,
            "4": 499.25010143471195,
            "400": 504.0024821797593,
            "1000": 504.0024821797593,
            "2500": 504.7373922458328,
        },
    },
]


def golden_equal(actual: object, expected: object) -> bool:
    """Whether a value reproduces its golden literal: bit for bit, or within a few ulps on a CI runner.

    :param actual: the computed value (a float, a dict or list of them, or anything comparable).
    :param expected: the golden literal.
    :return: whether they agree.
    :rtype: bool
    """
    import math
    import os
    import sys

    if isinstance(expected, dict):
        return (
            isinstance(actual, dict)
            and actual.keys() == expected.keys()
            and all(golden_equal(actual[key], expected[key]) for key in expected)
        )
    if isinstance(expected, (list, tuple)):
        return (
            isinstance(actual, (list, tuple))
            and len(actual) == len(expected)
            and all(golden_equal(a, e) for a, e in zip(actual, expected))
        )
    if isinstance(expected, float) and isinstance(actual, (int, float)) and os.environ.get("CI"):
        if math.isnan(expected):
            return math.isnan(actual)
        scale = max(abs(float(actual)), abs(expected), sys.float_info.min)
        return abs(float(actual) - expected) <= 8 * sys.float_info.epsilon * scale
    return bool(actual == expected)
