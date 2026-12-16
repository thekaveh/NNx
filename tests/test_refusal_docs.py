"""FIX-203: the docs and docstrings that describe a refusal name what the code refuses."""

from __future__ import annotations

import inspect
import re

import pytest

from nnx import (
    Devices,
    GenerativeNNModel,
    Losses,
    Nets,
    NNModelParams,
    NNTransformerParams,
    PrefixTuner,
    TransformerNN,
    dpo_objective,
    grpo_objective,
    kto_objective,
    onpolicy_distill_objective,
)
from nnx.interop.gguf.tensor_name_map import map_tensors
from nnx.interop.gguf.writer import _NEEDS_LLAMA_QUANTIZE, SUPPORTED_QUANTIZATIONS, _validate_quantization, write_gguf
from tests._repo_files import repo_file

# Every NNTransformerParams option away from its default, as one keyword each.
_OPTIONS = [
    ("causal", False),
    ("qk_norm", True),
    ("attn_gate", "elementwise"),
    ("attn_gate", "headwise"),
    ("n_kv_heads", 2),
    ("norm", "dyt"),
    ("activation_checkpointing", True),
]


def _params(**option) -> NNTransformerParams:
    return NNTransformerParams(
        input_dim=32,
        output_dim=32,
        dropout_prob=0.0,
        vocab_size=32,
        n_layers=1,
        n_heads=4,
        d_model=32,
        max_seq_len=8,
        **option,
    )


def _raises(target) -> str:
    """The ``Raises:`` section of ``target``'s docstring, to its end."""
    doc = inspect.getdoc(target) or ""
    return doc[doc.index("Raises:") :]


def _refuses(consume, net) -> bool:
    try:
        consume(net)
    except (TypeError, ValueError):
        return True
    return False


def _page(name: str) -> str:
    return " ".join(repo_file("docs", name).read_text(encoding="utf-8").split())


@pytest.mark.parametrize(("option", "value"), _OPTIONS)
def test_each_refusal_docstring_names_an_option_exactly_when_the_code_refuses_it(option, value):
    gguf_refuses = _refuses(map_tensors, TransformerNN(_params(**{option: value})))
    assert (f"``{option}" in _raises(write_gguf)) is gguf_refuses
    assert (f"``{option}" in _raises(map_tensors)) is gguf_refuses
    prefix_refuses = _refuses(lambda net: PrefixTuner(net, n_prefix=2), TransformerNN(_params(**{option: value})))
    assert (f"``{option}" in _raises(PrefixTuner)) is prefix_refuses


def test_gguf_md_names_the_labels_that_raise_import_error_and_value_error():
    page = _page("gguf.md")
    start = page.index("`write_gguf` never invokes an external binary.")
    paragraph = page[start : page.index("## 5.", start)]
    import_part, value_part = paragraph.split("Any other label")
    assert set(re.findall(r"\bI?Q\d[A-Z0-9_]*\b", import_part)) == set(_NEEDS_LLAMA_QUANTIZE)
    value_labels = [label for label in re.findall(r'`"?(\w+)"?`', value_part) if re.fullmatch(r"(?i)q\d\w*", label)]
    assert value_labels == ["Q5_0", "Q5_1", "q8_0"]
    for label in value_labels:
        assert label not in SUPPORTED_QUANTIZATIONS
        with pytest.raises(ValueError, match="Unknown quantization"):
            _validate_quantization(label)
    for label in _NEEDS_LLAMA_QUANTIZE:
        with pytest.raises(ImportError, match="llama-quantize"):
            _validate_quantization(label)


def test_concepts_names_the_component_each_objective_registers():
    model = GenerativeNNModel(
        net_params=_params(),
        params=NNModelParams(net=Nets.TRANSFORMER, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
    )
    objectives = [
        dpo_objective(model),
        kto_objective(model),
        grpo_objective(lambda samples, batch: samples.logprobs.sum(-1), model, beta=0.04),
        onpolicy_distill_objective(model),
    ]
    page = _page("concepts.md")
    sentence = page[page.index("`train` registers them right after the object.") :]
    sentence = sentence[: sentence.index(". ", sentence.index("teacher")) + 1]
    for objective in objectives:
        (component,) = objective.__nnx_components__
        assert f"`{component.name}`" in sentence
    assert dpo_objective(loss_type="simpo").__nnx_components__ == ()
    assert "`simpo`" in sentence and "`orpo`" in sentence


def test_dpo_md_says_which_prompt_packing_mode_refuses_an_empty_prompt():
    page = _page("dpo.md")
    assert "In this mode, a prompt with no valid token is refused." not in page
    assert "With packing, a prompt with no valid token is refused; `prompt_packing=False` trains on such rows." in page


def test_lm_md_scopes_the_is_causal_fast_path_to_calls_without_an_attention_mask():
    page = _page("lm.md")
    assert "Without `attention_mask`, a full forward and a prefill pass `is_causal=True` and no mask tensor" in page
    assert "With `attention_mask` (**Left-padded batches** below), every call passes the padded causal mask" in page
