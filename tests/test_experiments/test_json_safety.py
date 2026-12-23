import json
import math

import numpy as np
import pytest

from majorana_optimization.experiments.json_safety import json_safe


class TestJsonSafe:
    """The write-boundary guarantee: no non-finite value can reach a result.json."""

    @pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
    def test_a_bare_non_finite_becomes_null(self, value):
        sanitized, replaced = json_safe(value)
        assert sanitized is None
        assert replaced == ["<root>"]

    def test_finite_floats_are_untouched(self):
        for value in (0.0, -1.5, 1e308, -1e308, 5e-324):
            assert json_safe(value) == (value, [])

    def test_nested_paths_are_reported(self):
        payload = {"result": {"rows": [{"value": float("inf")}, {"value": 3.0}]}}
        sanitized, replaced = json_safe(payload)
        assert sanitized["result"]["rows"][0]["value"] is None
        assert sanitized["result"]["rows"][1]["value"] == 3.0
        assert replaced == ["result.rows[0].value"]

    def test_every_offender_is_reported_not_just_the_first(self):
        payload = {"a": float("nan"), "b": [float("inf"), 1.0], "c": {"d": float("-inf")}}
        _, replaced = json_safe(payload)
        assert sorted(replaced) == ["a", "b[0]", "c.d"]

    def test_numpy_non_finite_is_caught(self):
        sanitized, replaced = json_safe({"value": np.float64("inf")})
        assert sanitized["value"] is None
        assert replaced == ["value"]

    def test_finite_numpy_scalars_are_converted_to_python_scalars(self):
        sanitized, replaced = json_safe({"x": np.float64(2.5), "n": np.int64(7)})
        assert sanitized == {"x": 2.5, "n": 7}
        assert isinstance(sanitized["x"], float) and isinstance(sanitized["n"], int)
        assert replaced == []
        json.dumps(sanitized, allow_nan=False)

    def test_booleans_survive_as_booleans(self):
        sanitized, _ = json_safe({"finished": True, "failed": False})
        assert sanitized == {"finished": True, "failed": False}
        assert all(isinstance(v, bool) for v in sanitized.values())

    def test_tuples_become_lists_and_are_scanned(self):
        sanitized, replaced = json_safe({"pair": (1.0, float("inf"))})
        assert sanitized["pair"] == [1.0, None]
        assert replaced == ["pair[1]"]

    def test_strings_and_none_pass_through(self):
        payload = {"method": "gammaQAOA-truncation@QAOA (rounding)", "values": None, "empty": []}
        assert json_safe(payload) == (payload, [])

    def test_the_sanitized_payload_always_survives_a_strict_dump(self):
        payload = {
            "experiment": "qaoa_transfer",
            "result": {
                "rows": [
                    {"value": float("inf"), "energy": np.float64("nan"), "values": [1.0, float("inf")]},
                    {"value": 4096.0, "ok": True, "label": "x"},
                ]
            },
        }
        sanitized, replaced = json_safe(payload)
        assert len(replaced) == 3
        text = json.dumps(sanitized, allow_nan=False)
        assert "Infinity" not in text and "NaN" not in text
        assert json.loads(text)["result"]["rows"][1]["value"] == 4096.0

    def test_an_overflowing_value_is_recorded_as_null(self):
        assert math.isinf(float("inf"))
        sanitized, replaced = json_safe({"value": math.inf, "log_value": 842.0})
        assert sanitized == {"value": None, "log_value": 842.0}
        assert replaced == ["value"]
