"""FEAT-085: nnx._json_depth.loads_within, the shared depth-guarded JSON loader."""

import json
import math

import pytest

from nnx._json_depth import MAX_JSON_DEPTH, loads_within


class Deep(Exception):
    pass


def test_loads_within_is_as_lax_as_json():
    value = loads_within('{"a": NaN, "b": 1e999, "c": 1, "c": 2}', Deep)
    assert math.isnan(value["a"]) and value["b"] == math.inf and value["c"] == 2


def test_loads_within_refuses_a_value_past_the_bound_and_past_the_parser():
    assert loads_within("[" * MAX_JSON_DEPTH + "]" * MAX_JSON_DEPTH, Deep) is not None
    with pytest.raises(Deep):
        loads_within("[" * (MAX_JSON_DEPTH + 1) + "]" * (MAX_JSON_DEPTH + 1), Deep)
    with pytest.raises(Deep) as refused:
        loads_within("[" * 200_000 + "]" * 200_000, Deep)
    assert refused.value.__cause__ is None and refused.value.__suppress_context__


def test_loads_within_leaves_malformed_text_to_json():
    with pytest.raises(json.JSONDecodeError):
        loads_within("{", Deep)
