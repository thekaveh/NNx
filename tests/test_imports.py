"""Smoke tests: each subpackage and a sample of modules import without error.

This catches broken imports early — most common rot when restructuring.
The list is a sample, not every module in nnx.

Each test asserts one named symbol per module rather than `module is
not None` (Python guarantees the latter on successful import — the
assertion was tautological). The named-symbol check additionally
catches a regression that empties `__all__` or drops a public export.
"""

import json
import subprocess
import sys


def test_top_level_imports():
    import nnx
    from nnx import diffusion, finetune, paradigms, peft, seeding, trainer, utils, vis_utils, viz

    # One probe per subpackage to verify the public surface stayed intact.
    assert hasattr(nnx, "NNModel")
    assert hasattr(utils, "print_tree")
    assert hasattr(vis_utils, "VisUtils")
    assert hasattr(seeding, "set_seed")
    assert hasattr(finetune, "freeze")
    assert hasattr(trainer, "Trainer")
    assert hasattr(diffusion, "DiffusionMLP")
    assert hasattr(paradigms, "kd_train_step_factory")
    assert hasattr(paradigms, "feature_kd_train_step_factory")
    assert hasattr(peft, "LoRALinear")
    assert hasattr(viz, "summary")
    assert hasattr(viz, "weight_histogram")


def test_lm_exports_fail_clearly_without_tokenizers():
    code = r"""
import importlib.abc
import sys

class BlockTokenizers(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "tokenizers" or fullname.startswith("tokenizers."):
            raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)
        return None

sys.meta_path.insert(0, BlockTokenizers())
import nnx
assert "train_bpe" in nnx.__all__
try:
    nnx.train_bpe(vocab_size=32)
except ImportError as exc:
    assert "thekaveh-nnx[lm]" in str(exc)
else:
    raise AssertionError("missing optional LM dependency did not raise ImportError")
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_a_broken_tokenizers_install_keeps_its_own_error():
    """FIX-186: an installed tokenizers whose own import fails is not reported as missing: the error
    propagates with its name, and no install command replaces it."""
    code = r"""
import importlib.abc
import sys

class BrokenTokenizers(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "tokenizers":
            raise ModuleNotFoundError("No module named 'tokenizers_inner_dep'", name="tokenizers_inner_dep")
        return None

sys.meta_path.insert(0, BrokenTokenizers())
import nnx
for call in (
    lambda: nnx.train_bpe(texts=["hello world"], vocab_size=32),
    lambda: nnx.NNTokenizerParams.from_state({"path": "tokenizer.json"}),
):
    try:
        call()
    except ModuleNotFoundError as exc:
        assert exc.name == "tokenizers_inner_dep", exc
        assert "thekaveh-nnx" not in str(exc), exc
    else:
        raise AssertionError("a broken tokenizers install did not raise")
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_import_nnx_does_not_import_tokenizers():
    """FIX-186: tokenizers is imported when a tokenizer feature runs, like every other optional package."""
    code = r"""
import importlib.util
import sys
import nnx
assert "tokenizers" not in sys.modules, "import nnx imported tokenizers"
if importlib.util.find_spec("tokenizers") is not None:  # the floor-deps lane installs no lm extra
    tokenizer = nnx.train_bpe(texts=["hello world", "the cat sat"] * 4, vocab_size=32)
    assert "tokenizers" in sys.modules
    assert tokenizer.get_vocab_size() > 0
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_jev_provider_fails_clearly_without_the_typesafe_sdk():
    """FEAT-010: without the ``jev`` extra, ``import nnx`` and the decision
    API work and never import the SDK; building a provider that would need
    it names the extra. An injected client needs no SDK."""
    code = r"""
import importlib.abc
import sys

class BlockSDK(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "typesafe_sdk" or fullname.startswith("typesafe_sdk."):
            raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)
        return None

sys.meta_path.insert(0, BlockSDK())
import nnx
import nnx.nn.nn_model as nn_model
hub_available = nn_model._HUB_AVAILABLE
from nnx.decisions import Boolean, JevProvider
assert "JevProvider" in nnx.decisions.__all__
assert "typesafe_sdk" not in sys.modules
try:
    JevProvider()
except ImportError as exc:
    assert "thekaveh-nnx[jev]" in str(exc), exc
else:
    raise AssertionError("missing typesafe-sdk did not raise ImportError")


class Fake:
    def system_one(self, state, questions, **kwargs):
        raise RuntimeError("offline")

try:
    JevProvider(Fake()).decide(Boolean("Spam?"), ["x"])
except RuntimeError as exc:
    assert str(exc) == "offline"
else:
    raise AssertionError("the injected client was not called")
assert nn_model._HUB_AVAILABLE == hub_available  # the jev extra is all that is missing
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_subpackages_attribute_accessible_after_plain_import():
    """README §1.2 advertises dotted-submodule access (e.g.
    ``nnx.interop.write_gguf(...)``) after a plain ``import nnx``.
    For that to work, every advertised subpackage must be bound as
    an attribute of the top-level package — i.e. ``__init__.py``
    must perform either ``from .X import ...`` (which side-effects
    the attribute) or an explicit ``from . import X``.

    Regression: ``nnx.interop`` was previously omitted from the
    explicit ``from . import ...`` line, so ``hasattr(nnx, 'interop')``
    returned False after a plain ``import nnx`` despite the README
    advertising ``nnx.interop.write_gguf``."""
    import nnx

    for name in (
        "diffusion",
        "embeddings",
        "finetune",
        "generation",
        "interop",
        "paradigms",
        "peft",
        "prune",
        "quantize",
        "surgery",
        "trainer",
        "viz",
    ):
        assert hasattr(nnx, name), f"nnx.{name} must be attribute-accessible after plain `import nnx`"


def test_packagenotfounderror_is_not_a_public_nnx_symbol():
    """Regression for PR #51: `importlib.metadata.PackageNotFoundError`
    is used inside the `__version__` try/except in `src/nnx/__init__.py`
    and must be underscore-aliased so it doesn't leak as a public
    `nnx.PackageNotFoundError` attribute. Pre-fix the unaliased import
    accidentally exposed the importlib exception as part of the nnx
    public surface — confusing for downstream readers / autocomplete
    consumers and not part of NNx's API. The same pattern applies to any
    future implementation-detail import that lives in the top-level
    `nnx/__init__.py` — alias with a leading underscore."""
    import nnx

    assert not hasattr(nnx, "PackageNotFoundError"), (
        "nnx.PackageNotFoundError leaked into the public namespace — "
        "ensure the importlib.metadata import in src/nnx/__init__.py is "
        "underscore-aliased (e.g. `as _PackageNotFoundError`)."
    )


def test_finetune_submodules_import():
    from nnx.finetune import freezing, loading, param_groups

    assert hasattr(freezing, "freeze")
    assert hasattr(loading, "load_pretrained")
    assert hasattr(param_groups, "NNParamGroupSpec")


def test_trainer_submodules_import():
    from nnx.trainer import params, trainer

    assert hasattr(params, "NNTrainerParams")
    assert hasattr(trainer, "Trainer")


def test_nn_trainer_params_builder_importable_from_subpackage():
    """``from nnx.trainer import NNTrainerParamsBuilder`` must work
    just like ``from nnx.peft import LoRALinear`` does. Pre-fix the
    subpackage ``__init__.py`` re-exported ``NNTrainerParams`` /
    ``Trainer`` / ``TrainerStepContext`` / ``TrainerStepFn`` but
    silently omitted the Builder — even though the top-level
    ``nnx.NNTrainerParamsBuilder`` worked because the top-level
    ``__init__.py`` imports it from ``trainer.params_builder``
    directly, bypassing the subpackage's ``__all__``. Two access
    paths, one missing — a small asymmetry that confuses users who
    follow the ``from <subpackage> import <class>`` convention every
    other builder supports."""
    from nnx.trainer import NNTrainerParams, NNTrainerParamsBuilder

    builder = NNTrainerParams.builder()
    assert isinstance(builder, NNTrainerParamsBuilder)


def test_every_name_in_top_level_all_is_attribute_accessible():
    """The inverse of ``test_subpackages_appear_in_top_level_all``: every
    name listed in ``nnx.__all__`` must actually be bound on the package.
    Catches the regression where a symbol lands in ``__all__`` (typed by
    the author, or pasted from a sibling list) but the corresponding
    ``from .X import Y`` line is missing — ``import nnx`` succeeds, but
    ``from nnx import Y`` and ``nnx.Y`` both fail.

    The existing per-module probes only check 13 named symbols + the
    train-step-factory AST sweep, so a typo'd new entry in ``__all__``
    (or a renamed symbol whose ``__all__`` entry didn't track) would
    silently pass CI."""
    import nnx

    missing = sorted(name for name in nnx.__all__ if not hasattr(nnx, name))
    assert not missing, (
        f"{len(missing)} name(s) in nnx.__all__ are not bound on nnx: {missing}. "
        "Either add the missing `from .X import Y` to src/nnx/__init__.py, "
        "or remove the entry from `__all__`."
    )


def test_subpackages_appear_in_top_level_all():
    """Every subpackage that's attribute-accessible after a plain
    ``import nnx`` (per ``test_subpackages_attribute_accessible_after_plain_import``)
    must also appear in ``nnx.__all__``. ``__all__`` is the
    documented public surface — IDEs, doc generators, Sphinx
    autosummary, and ``from nnx import *`` all read it. Pre-fix only
    four (viz / embeddings / interop / prune) were listed; the other
    eight specialization subpackages (peft / diffusion / finetune /
    generation / paradigms / quantize / surgery / trainer) were
    attribute-accessible but absent from ``__all__``."""
    import nnx

    public_all = set(nnx.__all__)
    for name in (
        "diffusion",
        "embeddings",
        "finetune",
        "generation",
        "interop",
        "paradigms",
        "peft",
        "prune",
        "quantize",
        "surgery",
        "trainer",
        "viz",
    ):
        assert name in public_all, (
            f"nnx.{name} is attribute-accessible but missing from nnx.__all__; "
            "add it to the appropriate section in src/nnx/__init__.py"
        )


def test_diffusion_submodules_import():
    from nnx.diffusion import nets, sampling, schedules, training

    assert hasattr(nets, "DiffusionMLP")
    assert hasattr(sampling, "sample")
    assert hasattr(schedules, "NoiseSchedulers")
    assert hasattr(training, "diffusion_train_step_factory")


def test_paradigms_submodules_import():
    from nnx.paradigms import augmentation, contrastive, distillation

    assert hasattr(augmentation, "mixup_train_step_factory")
    assert hasattr(contrastive, "simclr_train_step_factory")
    assert hasattr(distillation, "kd_train_step_factory")
    assert hasattr(distillation, "feature_kd_train_step_factory")


def test_peft_submodules_import():
    from nnx.peft import adapters, lora

    assert hasattr(adapters, "AdapterLayer")
    assert hasattr(lora, "LoRALinear")


def test_viz_submodules_import():
    # The `summary` / `weight_histogram` re-exports in `nnx.viz.__init__`
    # shadow the same-named submodules under `from nnx.viz import ...`,
    # so probe the dotted-path import directly.
    import importlib

    summary_mod = importlib.import_module("nnx.viz.summary")
    weight_histogram_mod = importlib.import_module("nnx.viz.weight_histogram")
    assert callable(summary_mod.summary)
    assert callable(weight_histogram_mod.weight_histogram)


def test_nn_subpackage_imports():
    from nnx.nn import callbacks, nn_model

    assert hasattr(nn_model, "NNModel")
    assert hasattr(callbacks, "Callback")


def test_net_modules_import():
    from nnx.nn.net import (
        feed_fwd_nn,
        graph_att_nn,
        graph_conv_nn,
        graph_nn_base,
        graph_sage_nn,
        transformer_layers,
        transformer_nn,
    )

    assert hasattr(feed_fwd_nn, "FeedFwdNN")
    assert hasattr(graph_conv_nn, "GraphConvNN")
    assert hasattr(graph_sage_nn, "GraphSageNN")
    assert hasattr(graph_att_nn, "GraphAttNN")
    assert hasattr(graph_nn_base, "GraphNNBase")
    assert hasattr(transformer_layers, "TransformerBlock")
    assert hasattr(transformer_nn, "TransformerNN")


def test_interop_subpackage_imports():
    """``nnx.interop`` is the experimental GGUF export surface. The top-level
    package import must succeed even when the optional ``gguf`` dep is
    missing (the writer imports it lazily inside the function body)."""
    from nnx import interop
    from nnx.interop import ollama
    from nnx.interop.gguf import tensor_name_map, writer

    assert hasattr(interop, "write_gguf")
    assert hasattr(interop, "export_ollama_modelfile")
    assert hasattr(interop, "write_hf_llama")
    assert hasattr(ollama, "export_ollama_modelfile")
    assert hasattr(writer, "write_gguf")
    assert hasattr(tensor_name_map, "map_tensors")


def test_generation_subpackage_imports():
    """LogitsProcessor chain — pure-torch, no optional deps. Should
    import without `tokenizers` available."""
    from nnx import generation
    from nnx.generation import logits_processors, sampling

    assert hasattr(generation, "TemperatureScaling")
    assert hasattr(logits_processors, "apply_chain")
    assert hasattr(sampling, "sample_next_token")


def test_transformer_public_surface():
    """Top-level re-exports for the LM-path surface."""
    import nnx

    assert hasattr(nnx, "TransformerNN")
    assert hasattr(nnx, "NNTransformerParams")
    assert hasattr(nnx, "GenerativeNNModel")
    assert hasattr(nnx, "TemperatureScaling")
    assert hasattr(nnx, "TopKFilter")
    assert hasattr(nnx, "TopPFilter")
    assert hasattr(nnx, "RepetitionPenalty")
    assert hasattr(nnx, "apply_chain")
    assert hasattr(nnx, "sample_next_token")
    # The Nets enum gained the new variant.
    assert nnx.Nets.TRANSFORMER.value == "transformer"


def test_dataset_modules_import():
    from nnx.nn.dataset import (
        nn_dataset,
        nn_dataset_base,
        nn_graph_dataset,
        nn_tabular_dataset,
    )

    assert hasattr(nn_dataset_base, "NNDatasetBase")
    assert hasattr(nn_dataset, "NNDataset")
    assert hasattr(nn_graph_dataset, "NNGraphDataset")
    assert hasattr(nn_tabular_dataset, "NNTabularDataset")


def test_enum_modules_import():
    from nnx.nn.enum import (
        activations,
        checkpoints,
        devices,
        losses,
        nets,
        optims,
        schedulers,
    )

    assert hasattr(activations, "Activations")
    assert hasattr(checkpoints, "Checkpoints")
    assert hasattr(devices, "Devices")
    assert hasattr(losses, "Losses")
    assert hasattr(nets, "Nets")
    assert hasattr(optims, "Optims")
    assert hasattr(schedulers, "Schedulers")


def test_params_modules_import():
    from nnx.nn.params import (
        nn_checkpoint,
        nn_evaluation_data_point,
        nn_iteration_data_point,
        nn_model_params,
        nn_optim_params,
        nn_params,
        nn_run,
        nn_scheduler_params,
        nn_train_params,
        nn_transformer_params,
    )

    assert hasattr(nn_model_params, "NNModelParams")
    assert hasattr(nn_train_params, "NNTrainParams")
    assert hasattr(nn_optim_params, "NNOptimParams")
    assert hasattr(nn_checkpoint, "NNCheckpoint")
    assert hasattr(nn_run, "NNRun")
    assert hasattr(nn_evaluation_data_point, "NNEvaluationDataPoint")
    assert hasattr(nn_iteration_data_point, "NNIterationDataPoint")
    assert hasattr(nn_scheduler_params, "NNSchedulerParams")
    assert hasattr(nn_params, "NNParams")
    assert hasattr(nn_transformer_params, "NNTransformerParams")


def test_top_level_scheduler_builder_importable():
    """`nnx.NNSchedulerParamsBuilder` is the canonical top-level handle
    for the new Builder. Reachable via `nnx.NNSchedulerParams.builder()`
    too, but the explicit name lets users `from nnx import
    NNSchedulerParamsBuilder` if they want to type-annotate against it.
    """
    import nnx

    assert hasattr(nnx, "NNSchedulerParamsBuilder")
    builder = nnx.NNSchedulerParams.builder()
    assert isinstance(builder, nnx.NNSchedulerParamsBuilder)


def test_top_level_optim_builder_importable():
    """`nnx.NNOptimParamsBuilder` is the canonical top-level handle
    for the new Builder."""
    import nnx

    assert hasattr(nnx, "NNOptimParamsBuilder")
    builder = nnx.NNOptimParams.builder()
    assert isinstance(builder, nnx.NNOptimParamsBuilder)


def test_top_level_transformer_builder_importable():
    import nnx

    assert hasattr(nnx, "NNTransformerParamsBuilder")
    builder = nnx.NNTransformerParams.builder()
    assert isinstance(builder, nnx.NNTransformerParamsBuilder)


def test_top_level_trainer_builder_importable():
    import nnx

    assert hasattr(nnx, "NNTrainerParamsBuilder")
    builder = nnx.NNTrainerParams.builder()
    assert isinstance(builder, nnx.NNTrainerParamsBuilder)


def test_top_level_logits_chain_builder_importable():
    import nnx

    assert hasattr(nnx, "LogitsChain")
    assert hasattr(nnx, "LogitsChainBuilder")
    chain = nnx.LogitsChain.builder().build()
    assert isinstance(chain, nnx.LogitsChain)
    builder = nnx.LogitsChain.builder()
    assert isinstance(builder, nnx.LogitsChainBuilder)


def test_every_train_step_factory_is_top_level():
    """Convention: every `*_train_step_factory` defined anywhere in the
    package must be re-exported at top-level `nnx.*` AND listed in
    `nnx.__all__` — 11 factories visible in one `nnx.<TAB>`. The
    convention was broken once (PR #54 caught
    `text_contrastive_train_step_factory` reachable only via
    `nnx.embeddings.*`); this test makes a 12th factory — or a refactor
    dropping an existing one from `__all__` — fail loudly. Discovery is
    AST-based over src/nnx so a factory in a brand-new subpackage can't
    hide from the scan."""
    import ast
    from pathlib import Path

    import nnx

    src_root = Path(nnx.__file__).parent
    defined: set[str] = set()
    for py in src_root.rglob("*.py"):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name.endswith("_train_step_factory"):
                defined.add(node.name)

    assert len(defined) >= 11, f"factory scan looks broken — found only {sorted(defined)}"
    missing_attr = sorted(n for n in defined if not hasattr(nnx, n))
    missing_all = sorted(n for n in defined if n not in nnx.__all__)
    assert not missing_attr, f"not reachable at top-level nnx.*: {missing_attr}"
    assert not missing_all, f"missing from nnx.__all__: {missing_all}"


# The hosted model SDKs that importing nnx.decisions must not load. Generic
# HTTP clients (httpx, httpx2) are not among them: huggingface_hub, which
# `import nnx` loads when installed, imports one of them, as does the Jev SDK
# (whose own package, typesafe_sdk, is listed).
_HOSTED_SDK_ROOTS = frozenset({"openai", "anthropic", "typesafe_sdk", "cohere", "mistralai", "groq"})
_HOSTED_SDK_PREFIXES = ("google.generativeai", "google.genai")


def _hosted_sdk_modules(names) -> list[str]:
    return sorted(
        name for name in names if name.split(".")[0] in _HOSTED_SDK_ROOTS or name.startswith(_HOSTED_SDK_PREFIXES)
    )


def test_hosted_sdk_sentinel_flags_provider_sdks_but_not_generic_http_clients():
    """huggingface_hub imports httpx2 now (httpx before it), so an HTTP client
    alone is no hosted SDK; every provider SDK, the Jev one included, still is."""
    generic = ["httpx", "httpx._client", "httpx2", "httpx2._models", "huggingface_hub", "google.protobuf"]
    assert _hosted_sdk_modules(generic) == []
    sdks = ["anthropic._client", "cohere", "google.genai.types", "google.generativeai", "groq", "mistralai.client"]
    sdks += ["openai", "typesafe_sdk"]
    assert _hosted_sdk_modules([*generic, *sdks]) == sorted(sdks)


def test_decisions_import_starts_no_provider_backend_or_hosted_sdk():
    """FEAT-009: importing nnx and nnx.decisions in a fresh process builds no
    provider or model, starts no thread and loads no hosted-SDK package."""
    code = r"""
import gc
import json
import sys
import threading

before = threading.active_count()
import nnx
from nnx import decisions
from nnx.decisions import FixedHeadProvider

assert "decisions" in nnx.__all__ and nnx.decisions is decisions
assert not any(isinstance(obj, (nnx.NNModel, FixedHeadProvider)) for obj in gc.get_objects())
assert threading.active_count() == before, threading.enumerate()
print("modules=" + json.dumps(sorted(sys.modules)))
"""
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr[-4000:]
    (line,) = [line for line in completed.stdout.splitlines() if line.startswith("modules=")]
    loaded = json.loads(line.removeprefix("modules="))
    assert "nnx.decisions" in loaded
    assert _hosted_sdk_modules(loaded) == []


def test_importing_nnx_never_imports_optuna_or_creates_a_study():
    """FEAT-033: nnx.search is bound at import, but Optuna loads only when a
    search runs — importing nnx (with or without the extra) creates no study."""
    import subprocess
    import sys

    code = "import sys, nnx; import nnx.search; print('optuna' in sys.modules)"
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert completed.stdout.strip() == "False"


def test_import_nnx_loads_decisions_and_export_conformance_on_first_access():
    """FEAT-059: a bare `import nnx` imports neither nnx.decisions nor
    nnx.export_conformance; first access loads each, as the same module
    object `import nnx.<name>` gives, and dir(nnx) lists both."""
    code = r"""
import sys
import nnx
assert "nnx.decisions" not in sys.modules, "import nnx loaded nnx.decisions"
assert "nnx.export_conformance" not in sys.modules, "import nnx loaded nnx.export_conformance"
assert {"decisions", "export_conformance"} <= set(dir(nnx))
decisions = nnx.decisions
assert decisions is sys.modules["nnx.decisions"]
assert hasattr(decisions, "FixedHeadProvider")
import nnx.export_conformance as conformance
assert nnx.export_conformance is conformance and hasattr(conformance, "validate_record")
try:
    nnx.no_such_name
except AttributeError:
    pass
else:
    raise AssertionError("an unknown name did not raise AttributeError")
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_the_warning_helper_is_standard_library_only_and_imported_at_module_level():
    """FEAT-082: nnx._warnings imports only the standard library, and no nnx
    module imports _warn_at_user_frame inside a function."""
    import ast
    import pathlib

    import nnx
    import nnx._warnings as user_warnings
    from nnx.nn.callbacks import _warn_at_user_frame

    assert _warn_at_user_frame is user_warnings._warn_at_user_frame
    root = pathlib.Path(nnx.__file__).parent
    tree = ast.parse((root / "_warnings.py").read_text(encoding="utf-8"))
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {
        n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module and not n.level
    }
    assert imported <= set(sys.stdlib_module_names) and not any(
        isinstance(n, ast.ImportFrom) and n.level for n in ast.walk(tree)
    )
    local = []
    for path in root.rglob("*.py"):
        for function in (
            n
            for n in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        ):
            for node in ast.walk(function):
                if isinstance(node, ast.ImportFrom) and any(a.name == "_warn_at_user_frame" for a in node.names):
                    local.append(f"{path.relative_to(root)}:{node.lineno}")
    assert local == []


def test_nnx_decisions_imports_abstention_only_at_module_level():
    """FEAT-060: abstention.decide's body lives in nnx.decisions.selective, so
    nnx.decisions imports nnx.abstention at module level, never in a function."""
    import ast
    import pathlib

    import nnx.decisions

    root = pathlib.Path(nnx.decisions.__file__).parent
    local = []
    for path in sorted(root.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for function in (n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))):
            for node in ast.walk(function):
                if isinstance(node, ast.ImportFrom) and node.level == 2 and node.module == "abstention":
                    local.append(f"{path.name}:{node.lineno}")
    assert local == []


def test_the_lazy_module_descriptor_lives_in_nnx_models_and_stays_importable_from_nn_model():
    """FEAT-078: nn_model re-exports the descriptor code nnx.models now owns."""
    import nnx.models as models
    import nnx.nn.nn_model as nn_model

    for name in (
        "_resolve_net_descriptor",
        "_descriptor_mismatch",
        "_match_lazy_module",
        "_saved_dtypes",
        "_fits_state",
        "_LazyReload",
        "_LAZY_RELOAD",
        "_LAZY_RULE",
    ):
        assert getattr(nn_model, name) is getattr(models, name), name


def test_transform_replay_lives_in_nnx_transforms_and_stays_importable_from_nn_model():
    """FEAT-075: nn_model re-exports the replay helpers nnx.transforms now owns."""
    import nnx.nn.nn_model as nn_model
    import nnx.transforms as transforms

    for name in (
        "_topology_preflight",
        "_collect_checkpoint_transforms",
        "_replay_checkpoint_transform",
        "_replay_transforms_on",
        "_replay_transforms",
        "_parametrized_prefix",
        "_reparameterizing_hooks",
        "_replaced_layers",
        "_check_trained_recipe",
        "_final_transforms",
        "_refuse_unrecorded_recipe_state",
    ):
        assert getattr(nn_model, name) is getattr(transforms, name), name
    assert transforms._replay_transforms.__module__ == "nnx.transforms"


def test_the_resume_machinery_lives_in_nnx_nn_resume_and_stays_importable_from_nn_model():
    """FEAT-074: nn_model re-exports the moved names; nothing in _resume imports nn_model at module top."""
    import ast
    import pathlib

    import nnx.nn._resume as resume
    import nnx.nn.nn_model as nn_model

    for name in (
        "_resume_fit",
        "_ResumeWindow",
        "_Optimization",
        "_SavedCheckpoints",
        "_check_resume_horizons",
        "_resume_hyperparameters",
        "_check_resume_precision",
        "_check_distributed_resume",
        "_load_verified_resume_point",
        "_resume_checkpoint_type",
        "_IN_MEMORY_RESUME",
    ):
        assert getattr(nn_model, name) is getattr(resume, name), name
    tree = ast.parse(pathlib.Path(resume.__file__).read_text(encoding="utf-8"))
    assert not [n for n in tree.body if isinstance(n, ast.ImportFrom) and (n.module or "").endswith("nn_model")]


def test_hub_io_lives_in_nnx_nn_hub_and_stays_importable_from_nn_model():
    """FEAT-076: NNModel's Hub methods delegate to nnx.nn._hub; nn_model re-exports its names."""
    import ast
    import inspect
    import pathlib
    import textwrap

    import nnx.nn._hub as hub
    import nnx.nn.nn_model as nn_model

    for name in (
        "_HUB_MODEL_FILENAME",
        "_HUB_CONFIG_FILENAME",
        "_HUB_TOKENIZER_FILENAME",
        "_HUB_MANIFEST_FILENAME",
        "_write_hub_manifest",
        "_verify_hub_manifest",
        "_refuse_shapes_before_build",
        "_safetensors_shapes",
    ):
        assert getattr(nn_model, name) is getattr(hub, name), name
    for method in ("save_pretrained", "_save_pretrained", "_from_pretrained"):
        source = textwrap.dedent(inspect.getsource(getattr(nn_model.NNModel, method)))
        body = ast.parse(source).body[0].body
        assert len(body) == 2, method  # the docstring and the one delegating statement
    tree = ast.parse(pathlib.Path(hub.__file__).read_text(encoding="utf-8"))
    assert not [n for n in tree.body if isinstance(n, ast.ImportFrom) and (n.module or "").endswith("nn_model")]


def test_no_core_module_imports_nnx_distributed_inside_a_function():
    """FEAT-077: nnx.distributed has no cycle back into nnx.nn, so nn_model,
    _resume and _ddp_fit import it at module level only."""
    import ast
    import pathlib

    import nnx.nn as nn_package
    import nnx.nn._ddp_fit as ddp_fit
    import nnx.nn.nn_model as nn_model

    for name in (
        "_distributed_scope",
        "_distributed_session",
        "_distributing",
        "_distributed_state",
        "_collectively",
        "_writer_owned_callbacks",
        "_GRAPH_NETS",
    ):
        assert getattr(nn_model, name) is getattr(ddp_fit, name), name
    root = pathlib.Path(nn_package.__file__).parent
    local = []
    for module in ("nn_model.py", "_resume.py", "_ddp_fit.py"):
        tree = ast.parse((root / module).read_text(encoding="utf-8"))
        for function in (n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))):
            for node in ast.walk(function):
                if isinstance(node, ast.ImportFrom) and node.level == 2 and node.module == "distributed":
                    local.append(f"{module}:{node.lineno}")
    assert local == []
