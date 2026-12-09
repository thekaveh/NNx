"""One thaw function for every frozen JSON-like value (nnx._frozen)."""

from nnx._config import _freeze_config, _thaw_config
from nnx._frozen import thaw_json
from nnx.provenance import _thaw
from nnx.transforms import _plain


def test_the_thaw_functions_are_one_function():
    assert _thaw_config is thaw_json and _thaw is thaw_json and _plain is thaw_json


def test_thaw_json_returns_dicts_and_lists_at_every_depth():
    frozen = _freeze_config({"b": [1, {"c": (2, 3)}], "a": None}, "")
    plain = thaw_json(frozen)
    assert plain == {"a": None, "b": [1, {"c": [2, 3]}]}
    assert type(plain) is dict and type(plain["b"]) is list and type(plain["b"][1]["c"]) is list
    assert thaw_json("text") == "text" and thaw_json([1, (2,)]) == [1, (2,)]  # a list is left as it is
