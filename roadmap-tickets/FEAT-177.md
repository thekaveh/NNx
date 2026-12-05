---
id: FEAT-177
title: "[FEAT-177] Add executed ONNX parity profiles for TransformerNN and ConvNN"
labels: ["enhancement", "area: interoperability", "priority: P2", "roadmap: 2026-12-03"]
sources: ["ML phase 1", "LS (ONNX)", "R: Three docs claims are wrong"]
depends_on: []
related_issues: [255, 994, 865, 956]
status: READY
---

**Category:** Interoperability · **Priority:** P2 · **Size:** M · **Evidence:** read at `747ac31` (develop); re-checked at `a237f15`

## Summary

FEAT-177: `nnx.export_conformance` runs exported ONNX files in ONNX Runtime and compares every logit with PyTorch, but only for one 4-8-2 `FeedFwdNN`. This ticket adds four profiles: a small `TransformerNN` and a small `ConvNN`, each under the legacy TorchScript exporter and the `torch.export`-based one. All six profiles then run in the existing CI `export-conformance` job, and the docs widen the executed-parity claim to exactly these models.

## Context

**What happens today.** The module docstring scopes the claim to one model (`src/nnx/export_conformance.py` L31-L39):

```text
Tested profiles (:data:`PROFILES`) — the only targets NNx claims executed
parity for: ``FeedFwdNN`` 4-8-2 (ReLU, dropout 0, deterministic nontrivial
FP32 weights), exported at batch 2 with a dynamic batch dimension and run
on ONNX Runtime's CPU provider at batches 1, 2, 3 and 7, under the legacy
TorchScript exporter (``feedfwd-fp32-torchscript``) and the
``torch.export``-based one (``feedfwd-fp32-dynamo``). Everything else —
other architectures, quantized exports, Netron files, GGUF / Ollama
artifacts — stays structural or container-only
```

and the code enforces it: `_check_model` (L231-L276) refuses any `net` other than `feed_fwd`, `build_model` (L403-L440) builds only `NNParams` / `Nets.FEED_FWD`, `_inputs` draws float features only, and `Profile.options` names the input `"features"`. `PROFILES` (L393-L397) holds two entries.

**What was measured for this ticket** (torch 2.15.0, onnx 1.23.2, onnxruntime 1.32.0, onnxscript 0.7.2, the versions in `uv.lock`): with the change below, `python scripts/check_export_conformance.py` passes all six profiles in 48 s on CPU. Largest absolute logit error per profile, over batches 1/2/3/7: feedfwd 2.4e-7 (both exporters), transformer 3.8e-6 (TorchScript) and 1.9e-6 (dynamo), conv 1.9e-6 (both); the tolerance is `rtol=1e-4, atol=1e-5`. Every wrong-width case is refused by ONNX Runtime. The whole conformance test file passed with `NNX_REQUIRE_ONNX_RUNTIME=1` (95 passed; 9 skipped only because the run was as root, which those tests skip by design).

**Two findings that shape the profiles.**
- The dynamo exporter writes opset 18. For the transformer, ONNX's version converter cannot convert the graph down to opset 17 (`axes_input_to_attribute.h:55: Assertion node->hasAttribute(kaxes) failed`, from a `Reduce*` node whose axes are not a constant), and torch then silently keeps opset 18. A profile that requests 17 would record `{"requested": 17, "model": {"ai.onnx": 18}}`. So `transformer-fp32-dynamo` requests opset 18. The conv graph converts to 17 and keeps the default.
- A transformer takes int64 token ids, not float features, and returns `(batch, positions, vocab)` logits. The profile's input is named `tokens`, its width is `max_seq_len`, and the wrong-width case is 9 positions (the graph's position axis is fixed at 8).

**Why it matters.** The roadmap study ([reports/NNx research and ecosystem roadmap.md](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md#L560-L570)) found that NNx's ONNX claims rest on one feed-forward model, while users export transformers and conv nets. DEC-029 (whether `to_onnx` should follow torch's dynamo default) waits on exactly this evidence.

**History.**
- #255 (FEAT-038, closed) created the harness. Its Scope In was "Executable CPU conformance profiles for the FP32 feed-forward model under both exporters"; other architectures were left structural.
- #994 (DEC-018, open) decides whether `nnx.export_conformance` stays in the runtime package or moves to `scripts/`. This ticket adds profiles to the module wherever it lives; it does not move it. If #994's option B lands first, apply the same diff to the moved file.
- #865 (FIX-108) changed how `to_onnx` names its external-data file; it landed on develop in #1168 (`a237f15`), and a `dynamo=True` export now writes `<name>.data` beside the file. The new profiles' records list every file the export writes, as the existing ones do, so they follow #865 with no change here.
- #956 (FEAT-107, open) builds `to_onnx`'s export arguments in one place. No overlap: this ticket only calls `to_onnx`.
- FIX-169 (this roadmap batch) adds a sentence to the `to_onnx` docstring and `docs/capabilities.md` saying executed parity covers only the 4-8-2 `FeedFwdNN`. Step 6 updates it.

**Background for the worker.**
- **ONNX / ONNX Runtime:** ONNX is a file format for computation graphs; ONNX Runtime (Microsoft, repo `microsoft/onnxruntime`) executes them. `onnx.checker` only proves a file is well formed ("structural"); "executed parity" means the runtime ran it and every output matched PyTorch within tolerance.
- **Opset:** the version of the ONNX operator set a file uses. Opset 18 changed `Reduce*` operators to take their axes as an input instead of an attribute.
- **The two exporters:** `torch.onnx.export(..., dynamo=False)` traces the model through TorchScript (deprecated upstream since torch 2.8); `dynamo=True` (torch ≥ 2.5) captures it with `torch.export` and translates with `onnxscript`. `NNModel.to_onnx(path, example_input, dynamo=...)` wraps both.
- **Profile:** a frozen `Profile` dataclass fixing the model config, exporter, opset, batches, tolerances and runtime. `run_profile` exports, checks, hashes, loads and compares, and returns a JSON record; `execute` replays a saved record against its artifacts.
- **`_TESTED`:** a snapshot of every profile's settings taken at import; a record whose profile settings differ from it is not "tested".
- **Dynamic batch:** the export marks dimension 0 as `"batch"`, so one file accepts batches 1, 2, 3 and 7 although it was traced at batch 2.

**Proposal.**

1. Apply this diff to `src/nnx/export_conformance.py` (it applies cleanly to `747ac31`; it was run as shown):

   ```diff
   --- a/src/nnx/export_conformance.py
   +++ b/src/nnx/export_conformance.py
   @@ -75,8 +75,10 @@
        "FAILURES",
        "FORMAT",
        "LEVELS",
   +    "CONV_MODEL",
        "MODEL",
        "PROFILES",
   +    "TRANSFORMER_MODEL",
        "STAGES",
        "ConformanceError",
        "Profile",
   @@ -137,6 +139,37 @@
        "dropout": 0.0,
        "weights": {"generator": "torch.Generator", "seed": 0, "distribution": "normal", "std": 0.5},
    }
   +# The TransformerNN the transformer profiles export: int64 token ids of shape (batch, max_seq_len) in,
   +# (batch, max_seq_len, vocab_size) logits out; tied embeddings, every other option at its default.
   +TRANSFORMER_MODEL: Mapping[str, Any] = {
   +    "net": "transformer",
   +    "vocab_size": 32,
   +    "n_layers": 2,
   +    "d_model": 16,
   +    "n_heads": 2,
   +    "max_seq_len": 8,
   +    "weights": {"generator": "torch.Generator", "seed": 0, "distribution": "normal", "std": 0.5},
   +}
   +# The ConvNN the conv profiles export: flattened FP32 rows of a 1 x 8 x 8 image in, 3 logits out.
   +CONV_MODEL: Mapping[str, Any] = {
   +    "net": "conv",
   +    "input_dim": 64,
   +    "in_channels": 1,
   +    "conv_channels": [4],
   +    "kernel_size": 3,
   +    "pool_size": 2,
   +    "hidden_dims": [8],
   +    "output_dim": 3,
   +    "activation": "relu",
   +    "dropout": 0.0,
   +    "weights": {"generator": "torch.Generator", "seed": 0, "distribution": "normal", "std": 0.5},
   +}
   +_MODELS: Mapping[str, Mapping[str, Any]] = {"feed_fwd": MODEL, "transformer": TRANSFORMER_MODEL, "conv": CONV_MODEL}
   +
   +
   +def _width(model: Mapping[str, Any]) -> int:
   +    """The second dimension of one input row: token positions for the transformer, features otherwise."""
   +    return int(model["max_seq_len"] if model["net"] == "transformer" else model["input_dim"])
    
    
    @dataclass(frozen=True)
   @@ -205,12 +238,12 @@
                "opset_version": self.opset_version,
                "dynamic_batch": self.dynamic_batch,
                "export_batch": self.export_batch,
   -            "input_names": ["features"],
   +            "input_names": ["tokens" if self.model["net"] == "transformer" else "features"],
                "output_names": ["logits"],
            }
    
        def cases(self) -> list[dict[str, Any]]:
   -        width = int(self.model["input_dim"])
   +        width = _width(self.model)
            cases = [{"name": f"batch-{b}", "shape": [b, width], "seed": 1000 + b, "expect": "match"} for b in self.batches]
            cases.append({"name": f"width-{width + 1}", "shape": [3, width + 1], "seed": 2000, "expect": "rejected"})
            return cases
   @@ -241,20 +274,29 @@
            return isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= MAX_DIM
    
        problems = []
   -    if not isinstance(config, Mapping) or set(config) != set(MODEL):
   -        raise ConformanceError(f"a profile's model holds exactly {sorted(MODEL)}, got {config!r}")
   -    if config["net"] != "feed_fwd":
   -        problems.append(f"net {config['net']!r} (only feed_fwd)")
   -    if not all(positive(config[key]) for key in ("input_dim", "output_dim")):
   -        problems.append(f"input_dim / output_dim must be integers in 1..{MAX_DIM}")
   -    hidden = config["hidden_dims"]
   -    if not isinstance(hidden, (list, tuple)) or not all(positive(h) for h in hidden):
   -        problems.append(f"hidden_dims must be integers in 1..{MAX_DIM}")
   -    if not isinstance(config["activation"], str) or config["activation"] not in {a.value for a in Activations}:
   -        problems.append(f"unknown activation {config['activation']!r}")
   -    dropout = config["dropout"]
   -    if not _finite(dropout) or not 0 <= dropout < 1:
   -        problems.append(f"dropout {dropout!r}")
   +    net = config.get("net") if isinstance(config, Mapping) else None
   +    template = next((t for t in _MODELS.values() if isinstance(net, str) and t["net"] == net), MODEL)
   +    if not isinstance(config, Mapping) or set(config) != set(template):
   +        raise ConformanceError(f"a profile's model holds exactly {sorted(template)}, got {config!r}")
   +    if net not in _MODELS:
   +        problems.append(f"net {net!r} (one of {sorted(_MODELS)})")
   +    elif net != "feed_fwd":
   +        # The transformer and conv profiles pin their architecture: only the weights may differ.
   +        if any(config[key] != template[key] for key in template if key != "weights"):
   +            problems.append(
   +                f"a {net} profile exports {sorted(template)} as in its template; only the weights' seed and std may differ"
   +            )
   +    else:
   +        if not all(positive(config[key]) for key in ("input_dim", "output_dim")):
   +            problems.append(f"input_dim / output_dim must be integers in 1..{MAX_DIM}")
   +        hidden = config["hidden_dims"]
   +        if not isinstance(hidden, (list, tuple)) or not all(positive(h) for h in hidden):
   +            problems.append(f"hidden_dims must be integers in 1..{MAX_DIM}")
   +        if not isinstance(config["activation"], str) or config["activation"] not in {a.value for a in Activations}:
   +            problems.append(f"unknown activation {config['activation']!r}")
   +        dropout = config["dropout"]
   +        if not _finite(dropout) or not 0 <= dropout < 1:
   +            problems.append(f"dropout {dropout!r}")
        weights = config["weights"]
        if not (
            isinstance(weights, Mapping)
   @@ -268,7 +310,8 @@
            == {k: MODEL["weights"][k] for k in ("generator", "distribution")}
        ):
            problems.append(f"weights {weights!r}")
   -    if not problems:
   +    if not problems and net == "feed_fwd":
   +        hidden = config["hidden_dims"]
            widths = [config["input_dim"], *hidden, config["output_dim"]]
            if len(hidden) > MAX_LAYERS or sum(a * b + b for a, b in zip(widths, widths[1:], strict=False)) > MAX_ELEMENTS:
                problems.append(f"the model exceeds {MAX_LAYERS} hidden layers or {MAX_ELEMENTS} weights")
   @@ -280,13 +323,26 @@
        """Refuse a profile whose largest batch, through its widest layer (input,
        hidden activations or logits), holds more than :data:`MAX_ELEMENTS` values."""
        batch = max((*batches, export_batch))
   -    widest = max(model["input_dim"], *model["hidden_dims"], model["output_dim"])
   +    widest = _widest(model)
        if batch * widest > MAX_ELEMENTS:
            raise ConformanceError(
                f"a batch of {batch} through a layer of {widest} units holds more than {MAX_ELEMENTS} values"
            )
    
    
   +def _widest(model: Mapping[str, Any]) -> int:
   +    """Values one input row puts through the model's widest layer (an upper bound for the pinned nets)."""
   +    if model["net"] == "transformer":  # token positions times the widest of logits, fused QKV and attention scores
   +        width = max(model["vocab_size"], 3 * model["d_model"], model["n_heads"] * model["max_seq_len"])
   +        return int(model["max_seq_len"] * width)
   +    if model["net"] == "conv":  # a convolution keeps at most its channels per input pixel
   +        pixels = model["input_dim"] // model["in_channels"]
   +        return int(
   +            max(model["input_dim"], max(model["conv_channels"]) * pixels, *model["hidden_dims"], model["output_dim"])
   +        )
   +    return int(max(model["input_dim"], *model["hidden_dims"], model["output_dim"]))
   +
   +
    def _settings(
        *, tolerances: Any, cases: Any, dtype: Any, runtime: Any, provider: Any, options: Any, model: Any, directory: Any
    ) -> str:
   @@ -312,9 +368,12 @@
    def _canonical_model(model: Mapping[str, Any]) -> dict[str, Any]:
        """A model config with its real-valued fields as floats (0 and 0.0 are one setting)."""
        canonical = copy.deepcopy(dict(model))
   -    canonical["dropout"] = float(canonical["dropout"])
        canonical["weights"] = {**canonical["weights"], "std": float(canonical["weights"]["std"])}
   -    canonical["hidden_dims"] = list(canonical["hidden_dims"])
   +    if "dropout" in canonical:
   +        canonical["dropout"] = float(canonical["dropout"])
   +    for key in ("hidden_dims", "conv_channels"):
   +        if key in canonical:
   +            canonical[key] = list(canonical[key])
        return canonical
    
    
   @@ -393,6 +452,11 @@
    PROFILES: Mapping[str, Profile] = {
        "feedfwd-fp32-torchscript": Profile("feedfwd-fp32-torchscript", "torchscript"),
        "feedfwd-fp32-dynamo": Profile("feedfwd-fp32-dynamo", "dynamo"),
   +    "transformer-fp32-torchscript": Profile("transformer-fp32-torchscript", "torchscript", model=TRANSFORMER_MODEL),
   +    # torch's dynamo exporter writes opset 18; ONNX cannot convert this graph down to 17 (its Reduce axes are not constants).
   +    "transformer-fp32-dynamo": Profile("transformer-fp32-dynamo", "dynamo", opset_version=18, model=TRANSFORMER_MODEL),
   +    "conv-fp32-torchscript": Profile("conv-fp32-torchscript", "torchscript", model=CONV_MODEL),
   +    "conv-fp32-dynamo": Profile("conv-fp32-dynamo", "dynamo", model=CONV_MODEL),
    }
    # What each tested name stands for, fixed at import: a profile changed in place later is not it.
    _TESTED = {name: _profile_settings(profile) for name, profile in PROFILES.items()}
   @@ -409,22 +473,55 @@
        from .nn.enum.losses import Losses
        from .nn.enum.nets import Nets
        from .nn.nn_model import NNModel
   +    from .nn.params.nn_conv_params import NNConvParams
        from .nn.params.nn_model_params import NNModelParams
        from .nn.params.nn_params import NNParams
   +    from .nn.params.nn_transformer_params import NNTransformerParams
    
   -    if config.get("net") != "feed_fwd":
   -        raise ConformanceError(f"conformance profiles export a feed_fwd net, got {config.get('net')!r}")
   +    if config.get("net") not in _MODELS:
   +        raise ConformanceError(
   +            f"conformance profiles export a {', '.join(sorted(_MODELS))} net, got {config.get('net')!r}"
   +        )
        weights = config["weights"]
   +    if config["net"] == "transformer":
   +        vocab = int(config["vocab_size"])
   +        net_params: NNParams = NNTransformerParams(
   +            input_dim=vocab,
   +            output_dim=vocab,
   +            dropout_prob=0.0,
   +            vocab_size=vocab,
   +            n_layers=int(config["n_layers"]),
   +            d_model=int(config["d_model"]),
   +            n_heads=int(config["n_heads"]),
   +            max_seq_len=int(config["max_seq_len"]),
   +        )
   +        net = Nets.TRANSFORMER
   +    elif config["net"] == "conv":
   +        net_params = NNConvParams(
   +            input_dim=int(config["input_dim"]),
   +            output_dim=int(config["output_dim"]),
   +            hidden_dims=[int(h) for h in config["hidden_dims"]],
   +            dropout_prob=float(config["dropout"]),
   +            activation=Activations(config["activation"]),
   +            in_channels=int(config["in_channels"]),
   +            conv_channels=[int(c) for c in config["conv_channels"]],
   +            kernel_size=int(config["kernel_size"]),
   +            pool_size=int(config["pool_size"]),
   +        )
   +        net = Nets.CONV
   +    else:
   +        net_params = NNParams(
   +            input_dim=int(config["input_dim"]),
   +            output_dim=int(config["output_dim"]),
   +            hidden_dims=[int(h) for h in config["hidden_dims"]],
   +            dropout_prob=float(config["dropout"]),
   +            activation=Activations(config["activation"]),
   +        )
   +        net = Nets.FEED_FWD
        with torch.random.fork_rng(devices=[]):
            model = NNModel(
   -            net_params=NNParams(
   -                input_dim=int(config["input_dim"]),
   -                output_dim=int(config["output_dim"]),
   -                hidden_dims=[int(h) for h in config["hidden_dims"]],
   -                dropout_prob=float(config["dropout"]),
   -                activation=Activations(config["activation"]),
   -            ),
   -            params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
   +            net_params=net_params,
   +            params=NNModelParams(net=net, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
            )
        # FP32 whatever torch's default dtype: the profiles and records say so.
        model.net.float()
   @@ -454,8 +551,10 @@
        return digest.hexdigest()
    
    
   -def _inputs(case: Mapping[str, Any]) -> torch.Tensor:
   +def _inputs(case: Mapping[str, Any], model: Mapping[str, Any] = MODEL) -> torch.Tensor:
        seed = torch.Generator().manual_seed(int(case["seed"]))
   +    if model["net"] == "transformer":  # int64 token ids, as the tokenizer gives them
   +        return torch.randint(0, int(model["vocab_size"]), tuple(case["shape"]), generator=seed, dtype=torch.int64)
        return torch.randn(*case["shape"], generator=seed, dtype=torch.float32)  # FP32, like the model
    
    
   @@ -689,8 +788,10 @@
        net.train()
        first = next(module for module in net.modules() if module is not net)
        first.eval()  # a mixed mode the export must restore exactly
   -    x = _inputs({"shape": [profile.export_batch, int(profile.model["input_dim"])], "seed": 7})
   -    torch.nn.functional.cross_entropy(net(x), torch.zeros(profile.export_batch, dtype=torch.long)).backward()
   +    x = _inputs({"shape": [profile.export_batch, _width(profile.model)], "seed": 7}, profile.model)
   +    logits = net(x)
   +    rows = logits.reshape(-1, logits.shape[-1])  # one row per sample, or per token for the transformer
   +    torch.nn.functional.cross_entropy(rows, torch.zeros(rows.shape[0], dtype=torch.long)).backward()
        params, grads, modes = _model_state(net)
        options = profile.options()
        caught: list[str] = []
   @@ -799,7 +900,13 @@
        return f"{type(error).__name__}: {(str(error).splitlines() or [''])[0][:300]}"
    
    
   -def _parity(profile_cases: Sequence[Mapping[str, Any]], session: Any, model: Any, tolerances: Mapping[str, float]):
   +def _parity(
   +    profile_cases: Sequence[Mapping[str, Any]],
   +    session: Any,
   +    model: Any,
   +    tolerances: Mapping[str, float],
   +    config: Mapping[str, Any] = MODEL,
   +):
        """Run every case: a valid batch must give the native raw logits within
        tolerance; an invalid one must be refused by the runtime as an invalid
        argument. Any other runtime failure is a ``runtime-error``."""
   @@ -809,7 +916,7 @@
        feed = session.get_inputs()[0].name
        results = []
        for case in profile_cases:
   -        x = _inputs(case)
   +        x = _inputs(case, config)
            result = {key: case[key] for key in ("name", "shape", "seed", "expect")}
            result.update(outcome=None, passed=False, failure=None, max_abs_error=None, max_rel_error=None, detail=None)
            results.append(result)
   @@ -985,7 +1092,9 @@
            record["stages"]["parity"] = _not_run()
            return _finish(record)
        cases = [{key: case[key] for key in ("name", "shape", "seed", "expect")} for case in record["input_cases"]]
   -    record["stages"]["parity"], record["input_cases"] = _parity(cases, session, model, record["tolerances"])
   +    record["stages"]["parity"], record["input_cases"] = _parity(
   +        cases, session, model, record["tolerances"], record["config"]
   +    )
        return _finish(record)
    
    
   ```

   What the diff does:
   - `TRANSFORMER_MODEL` (vocabulary 32, 2 layers, `d_model` 16, 2 heads, 8 positions, tied embeddings) and `CONV_MODEL` (one 1 × 8 × 8 channel, four 3 × 3 filters, 2 × 2 pooling, an 8-unit hidden layer, 3 logits) sit beside `MODEL` and are exported in `__all__`.
   - `_check_model` picks the template by `net`. A transformer or conv profile must equal its template except `weights` (seed and std may change), so the claim stays about these exact models; the feed-forward checks are unchanged.
   - `_widest` bounds the values one input row puts through the widest layer, so `_check_size` keeps its `MAX_ELEMENTS` guard for the new nets.
   - `build_model` builds `NNTransformerParams` / `Nets.TRANSFORMER` or `NNConvParams` / `Nets.CONV` from the config; `_inputs` draws int64 token ids for the transformer; `_export` flattens `(batch, positions, vocab)` logits to rows before its probe loss; `_parity` receives the record's config so replays use the right input kind.
   - Four new `PROFILES` entries; `transformer-fp32-dynamo` requests opset 18 (see Context).

2. Apply this diff to `tests/test_export_conformance.py`. It narrows the feed-forward test (which asserts feed-forward shapes) to the two feed-forward profiles, adds a parity test for the four new ones with their exact ONNX signatures, and adds a refusal test:

   ```diff
   --- a/tests/test_export_conformance.py
   +++ b/tests/test_export_conformance.py
   @@ -61,7 +61,7 @@
    # --- AC2 / AC3: parity under both exporters, shape cases -------------------------------------------------------
    
    
   -@pytest.mark.parametrize("name", sorted(PROFILES))
   +@pytest.mark.parametrize("name", ["feedfwd-fp32-dynamo", "feedfwd-fp32-torchscript"])
    def test_both_exporters_match_native_logits_in_onnx_runtime(name, tmp_path):
        _runtime(name)
        record = run_profile(name, tmp_path)
   @@ -82,6 +82,52 @@
        assert conformance._weights_digest(net) == record["config"]["weights_sha256"]
    
    
   +@pytest.mark.parametrize(
   +    ("name", "signature", "logits", "opset"),
   +    [
   +        (
   +            "transformer-fp32-torchscript",
   +            {"name": "tokens", "dtype": "int64", "shape": ["batch", 8]},
   +            ["batch", 8, 32],
   +            17,
   +        ),
   +        ("transformer-fp32-dynamo", {"name": "tokens", "dtype": "int64", "shape": ["batch", 8]}, ["batch", 8, 32], 18),
   +        ("conv-fp32-torchscript", {"name": "features", "dtype": "float", "shape": ["batch", 64]}, ["batch", 3], 17),
   +        ("conv-fp32-dynamo", {"name": "features", "dtype": "float", "shape": ["batch", 64]}, ["batch", 3], 17),
   +    ],
   +)
   +def test_transformer_and_conv_profiles_match_native_logits_in_onnx_runtime(name, signature, logits, opset, tmp_path):
   +    _runtime(name)
   +    record = run_profile(name, tmp_path)
   +    validate_record(record)
   +    assert record["status"] == "passed" and record["failure"] is None and record["level"] == "executed", record
   +    detail = record["stages"]["check"]["detail"]
   +    assert detail["inputs"] == [signature]
   +    assert detail["outputs"] == [{"name": "logits", "dtype": "float", "shape": logits}]
   +    assert record["opset"] == {"requested": opset, "model": {"ai.onnx": opset}}
   +    matched = [case for case in record["input_cases"] if case["expect"] == "match"]
   +    assert [case["shape"][0] for case in matched] == [1, 2, 3, 7]
   +    assert all(case["outcome"] == "match" for case in matched)
   +    (wrong,) = [case for case in record["input_cases"] if case["expect"] == "rejected"]
   +    assert wrong["shape"] == [3, signature["shape"][1] + 1] and wrong["outcome"] == "rejected" and wrong["passed"]
   +    model = conformance.TRANSFORMER_MODEL if name.startswith("transformer") else conformance.CONV_MODEL
   +    assert {k: v for k, v in record["config"].items() if k != "weights_sha256"} == dict(model)
   +    assert conformance._weights_digest(conformance.build_model(model).net) == record["config"]["weights_sha256"]
   +
   +
   +def test_a_transformer_or_conv_profile_may_change_only_its_weights():
   +    from nnx.export_conformance import CONV_MODEL, TRANSFORMER_MODEL
   +
   +    Profile(
   +        "reseeded", "torchscript", model={**TRANSFORMER_MODEL, "weights": {**TRANSFORMER_MODEL["weights"], "seed": 3}}
   +    )
   +    for model in ({**TRANSFORMER_MODEL, "d_model": 32}, {**CONV_MODEL, "conv_channels": [8]}):
   +        with pytest.raises(ConformanceError, match="only the weights' seed and std may differ"):
   +            Profile("custom", "torchscript", model=model)
   +    with pytest.raises(ConformanceError, match="holds exactly"):
   +        Profile("custom", "torchscript", model={**TRANSFORMER_MODEL, "input_dim": 4})
   +
   +
    def test_the_weights_digest_of_fp32_weights_keeps_its_format():
        torch.manual_seed(0)
        net = torch.nn.Linear(3, 2)
   ```

3. `tests/test_examples_smoke.py::test_structural_only_examples_never_claim_runtime_parity` (L647-L650) pins the profile list; update it (this test fails without the change):

   ```diff
   --- a/tests/test_examples_smoke.py
   +++ b/tests/test_examples_smoke.py
   @@ -646,5 +646,13 @@
        assert "structural only" in quantized and "no parity claimed" in quantized
        from nnx.export_conformance import PROFILES
    
   -    assert sorted(PROFILES) == ["feedfwd-fp32-dynamo", "feedfwd-fp32-torchscript"]
   -    assert all(profile.dtype == "float32" and profile.model["net"] == "feed_fwd" for profile in PROFILES.values())
   +    assert sorted(PROFILES) == [
   +        "conv-fp32-dynamo",
   +        "conv-fp32-torchscript",
   +        "feedfwd-fp32-dynamo",
   +        "feedfwd-fp32-torchscript",
   +        "transformer-fp32-dynamo",
   +        "transformer-fp32-torchscript",
   +    ]
   +    assert all(profile.dtype == "float32" for profile in PROFILES.values())
   +    assert {profile.model["net"] for profile in PROFILES.values()} == {"feed_fwd", "transformer", "conv"}
   ```

4. Module docstring of `src/nnx/export_conformance.py`: replace L31-L43 (from "Tested profiles" through "until a profile runs.") with

   ```text
   Tested profiles (:data:`PROFILES`) — the only targets NNx claims executed
   parity for. Each exports one fixed model with deterministic nontrivial FP32
   weights at batch 2 with a dynamic batch dimension, under the legacy
   TorchScript exporter (``*-torchscript``) or the ``torch.export``-based one
   (``*-dynamo``), and runs it on ONNX Runtime's CPU provider at batches 1, 2,
   3 and 7:

   * ``feedfwd-fp32-*``: ``FeedFwdNN`` 4-8-2, ReLU, dropout 0 (:data:`MODEL`);
   * ``transformer-fp32-*``: a 2-layer ``TransformerNN`` with vocabulary 32,
     ``d_model`` 16, 2 heads and 8 positions, int64 token ids in
     (:data:`TRANSFORMER_MODEL`; the dynamo profile at opset 18);
   * ``conv-fp32-*``: a ``ConvNN`` on 1 x 8 x 8 inputs with four 3 x 3 filters,
     2 x 2 pooling, an 8-unit hidden layer and 3 logits (:data:`CONV_MODEL`).

   Everything else — other configurations of these networks, other
   architectures, quantized exports, Netron files, GGUF / Ollama artifacts —
   stays structural or container-only: a checker pass or a parser round trip
   never promotes a target to executed parity.

   Run every profile with ``python scripts/check_export_conformance.py
   --output conformance.json`` (needs ``thekaveh-nnx[onnx-runtime,onnx-dynamo]``).
   Nothing here imports ``onnx`` or ``onnxruntime`` until a profile runs.
   ```

   and the comment above `MODEL` (L129-L130) "The model every tested profile exports: FeedFwdNN 4-8-2, deterministic" → "The model the feedfwd profiles export: FeedFwdNN 4-8-2, deterministic".

5. `docs/export-conformance.md`:
   - §1 table: after the `feedfwd-fp32-dynamo` row (L24) add

     ```markdown
     | `transformer-fp32-torchscript` | legacy `torch.onnx.export` (`dynamo=False`), opset 17 | `TransformerNN`: vocabulary 32, 2 layers, `d_model` 16, 2 heads, 8 positions, tied embeddings, deterministic nontrivial FP32 weights (local generator, seed 0, `normal(0, 0.5)`); int64 input `tokens` `[batch, 8]` | same | exported at batch 2 with `dynamic_batch=True`; batches 1, 2, 3 and 7 must match; 9 positions must be refused | same |
     | `transformer-fp32-dynamo` | `torch.export`-based (`dynamo=True`), opset 18 | same as above | same | same as above | same |
     | `conv-fp32-torchscript` | legacy `torch.onnx.export` (`dynamo=False`), opset 17 | `ConvNN`: 1 × 8 × 8 input flattened to 64 features, four 3 × 3 filters, 2 × 2 max pooling, an 8-unit ReLU hidden layer, 3 logits, dropout 0, same weights | same | exported at batch 2 with `dynamic_batch=True`; batches 1, 2, 3 and 7 must match; width 65 must be refused | same |
     | `conv-fp32-dynamo` | `torch.export`-based (`dynamo=True`), opset 17 | same as above | same | same as above | same |
     ```
     and below the table add: "The transformer's dynamo profile requests opset 18: torch's dynamo exporter writes 18, and ONNX cannot convert that graph down to 17. Only the weights' seed and std of the transformer and conv profiles can change; any other change is refused, so the claim stays about these exact models."
   - The second table's first row, "Any other `to_onnx` export (other architectures, registered modules)" → "Any other `to_onnx` export (other configurations or architectures, registered modules)".
   - L37-L38: "beyond the two FP32 feed-forward profiles are out of scope." → "beyond the six FP32 profiles above are out of scope."

6. The other places that state the scope:
   - `docs/external-contracts.md` L25, last cell: "`FeedFwdNN` 4-8-2 under both exporters." → "`FeedFwdNN` 4-8-2 and small `TransformerNN` and `ConvNN` configurations under both exporters ([Export conformance](export-conformance.md) §1)." and "Executed parity is claimed for these two profiles only;" → "Executed parity is claimed for these six profiles only;".
   - `scripts/docs/api_reference_catalog.txt` L1073: "`FeedFwdNN` 4-8-2 FP32 under both exporters" → "a 4-8-2 `FeedFwdNN` and small `TransformerNN` and `ConvNN` configurations, FP32, under both exporters", and "runs both profiles." → "runs every profile."
   - `scripts/check_export_conformance.py` L5-L6: "each exports ``FeedFwdNN`` 4-8-2 with its" → "each exports its fixed model (``FeedFwdNN`` 4-8-2, a small ``TransformerNN`` or ``ConvNN``) with its".
   - `.github/workflows/ci.yml` L155-L156, the first two comment lines of the `export-conformance` job:

     ```yaml
         # Executable ONNX export conformance (FEAT-038): both exporters' FP32
         # feed-forward profiles run in ONNX Runtime on CPU and every raw logit
     ```
     become

     ```yaml
         # Executable ONNX export conformance (FEAT-038, FEAT-177): the FP32
         # feed-forward, transformer and conv profiles run under both exporters
         # in ONNX Runtime on CPU and every raw logit
     ```
     and the step name at L212, `- name: Run both conformance profiles`, becomes `- name: Run every conformance profile`.
   - `examples/12_quantize_int8.py` L285-L286:

     ```python
             # parity is claimed. Executed conformance covers only the FP32
             # feed-forward profiles in nnx.export_conformance (docs/export-conformance.md).
     ```
     become

     ```python
             # parity is claimed. Executed conformance covers only the FP32
             # profiles in nnx.export_conformance (docs/export-conformance.md).
     ```
   - FIX-169's sentences. Run `grep -n "4-8-2" src/nnx/nn/nn_model.py docs/capabilities.md`. For each line found (FIX-169 adds one in the `to_onnx` docstring and one in `docs/capabilities.md`), replace the sentence:
     - docstring: "Executed ONNX Runtime parity is tested only for a 4-8-2 ``FeedFwdNN`` under each exporter (``nnx.export_conformance``); other networks have no executed-parity test." → "Executed ONNX Runtime parity is tested for a 4-8-2 ``FeedFwdNN`` and one small ``TransformerNN`` and ``ConvNN`` configuration under each exporter (``nnx.export_conformance``); other configurations have no executed-parity test."
     - capabilities: "for one 4-8-2 `FeedFwdNN` under each exporter; no other network has an executed-parity test." → "for a 4-8-2 `FeedFwdNN` and one small `TransformerNN` and `ConvNN` configuration under each exporter; other configurations have no executed-parity test."

     When the grep finds nothing, FIX-169 has not merged: leave both files, and add a comment on the FIX-169 pull request quoting these two replacements.
   - Regenerate `docs/api.md` (the module docstring and `to_onnx` docstring are rendered there): `uv run python -m scripts.docs.build_api_reference`.

7. `CHANGELOG.md`, `[Unreleased]` → `### Added` (L65):

   ```markdown
   - **Executed ONNX parity for TransformerNN and ConvNN.** `nnx.export_conformance` adds `transformer-fp32-torchscript`, `transformer-fp32-dynamo`, `conv-fp32-torchscript` and `conv-fp32-dynamo`: a small `TransformerNN` and `ConvNN` run in ONNX Runtime on CPU and match every PyTorch logit at batches 1, 2, 3 and 7 under both exporters. `TRANSFORMER_MODEL` and `CONV_MODEL` describe them.
   ```

**Torch floor.** NNx supports torch ≥ 2.4. `to_onnx(dynamo=True)` raises `RuntimeError` "to_onnx(dynamo=True) requires torch>=2.5 …" on torch 2.4 (`nn_model.py` L4497-L4501), so on 2.4 both new dynamo profiles fail at their export stage, exactly as `feedfwd-fp32-dynamo` does today. No CI lane runs them there: the `floor-deps` lane installs no `onnx` / `onnxruntime`, so `test_export_conformance.py`'s runtime tests skip, and the `export-conformance` job uses the locked torch (2.15.0). The profiles were run only on torch 2.15.0; torch 2.5–2.14 are untested. `test_a_transformer_or_conv_profile_may_change_only_its_weights` builds `Profile` objects only and runs on every lane.

**Worker setup.** Branch from `develop`. `uv sync --frozen --extra onnx-runtime --extra onnx-dynamo --extra dev` installs onnx, onnxruntime and onnxscript, as the CI job does. Run the conformance tests with `NNX_REQUIRE_ONNX_RUNTIME=1` so a missing runtime fails instead of skipping. The six profiles take about 50 s on a laptop CPU.

## Acceptance criteria

- [ ] `test_transformer_and_conv_profiles_match_native_logits_in_onnx_runtime`, four cases: each record is `passed` at level `executed`; the ONNX input is `tokens` int64 `["batch", 8]` (transformer) or `features` float `["batch", 64]` (conv); the output is `logits` `["batch", 8, 32]` or `["batch", 3]`; the model opset equals the requested one (18 for `transformer-fp32-dynamo`, else 17); batches 1, 2, 3, 7 match; the width+1 case is rejected; the recorded config equals the template and its weights digest matches `build_model`. Check: `NNX_REQUIRE_ONNX_RUNTIME=1 uv run pytest tests/test_export_conformance.py -k transformer_and_conv`
- [ ] `test_a_transformer_or_conv_profile_may_change_only_its_weights`: a reseeded transformer profile is accepted; `d_model=32` or `conv_channels=[8]` raises `ConformanceError` "only the weights' seed and std may differ"; an extra `input_dim` key raises "holds exactly". Check: `uv run pytest tests/test_export_conformance.py -k only_its_weights`
- [ ] On `develop` with only the test files changed, those five test cases fail. Check: `uv run pytest tests/test_export_conformance.py -k "transformer_and_conv or only_its_weights"` reports 5 failed
- [ ] The whole conformance file and the other tests the CI job runs pass with the runtime required, with no skip except the root-only read-only-folder tests. Check: `NNX_REQUIRE_ONNX_RUNTIME=1 uv run pytest tests/test_export_conformance.py "tests/test_inference_helpers_preserve_training_mode.py::test_to_onnx_keeps_parameters_gradients_and_mixed_modes" tests/test_examples_smoke.py::test_onnx_sample_runtime_conformance tests/test_examples_smoke.py::test_onnx_sample_never_claims_parity_without_the_runtime -rs`
- [ ] The smoke test pins the six profiles. Check: `uv run pytest tests/test_examples_smoke.py -k structural_only_examples`
- [ ] The script runs all six and exits 0. Check: `uv run python scripts/check_export_conformance.py --output conformance-check/conformance.json --artifacts conformance-check/artifacts --force` prints six `passed; level=executed` lines and `exit 0`
- [ ] No scope text still claims the feed-forward model alone. Check: `grep -rn "two profiles\|both profiles\|two FP32 feed-forward\|Run both conformance" docs/ scripts/ src/ .github/ examples/ --include="*.md" --include="*.py" --include="*.txt" --include="*.yml" | grep -v "docs/api.md"` prints nothing
- [ ] `uv run ruff check src/ tests/ examples/ scripts/` and `uv run ruff format --check src/ tests/ examples/ scripts/` pass. Check: `uv run ruff check src/ tests/ examples/ scripts/ && uv run ruff format --check src/ tests/ examples/ scripts/`
- [ ] `uv run pyright --warnings` passes. Check: `uv run pyright --warnings`
- [ ] `docs/api.md` is regenerated and the docs build passes. Check: `uv run python -m scripts.docs.build_api_reference && uv run python -m scripts.docs.build_docs --check`
- [ ] The CHANGELOG bullet of step 7 is under `[Unreleased]` → `### Added`. Check: `grep -n "Executed ONNX parity for TransformerNN and ConvNN" CHANGELOG.md`

## Evidence

| Location | What it shows |
|---|---|
| [export_conformance.py L31-L43](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/export_conformance.py#L31-L43) | The executed-parity scope: one 4-8-2 `FeedFwdNN` |
| [export_conformance.py L129-L138](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/export_conformance.py#L129-L138) | `MODEL` |
| [export_conformance.py L140-L214](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/export_conformance.py#L140-L214) | `Profile`, `options()` (`"features"`), `cases()` (`input_dim` width) |
| [export_conformance.py L231-L276](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/export_conformance.py#L231-L276) | `_check_model` refuses every `net` but `feed_fwd` |
| [export_conformance.py L393-L440](https://github.com/thekaveh/NNx/blob/747ac31/src/nnx/export_conformance.py#L393-L440) | `PROFILES` (two entries); `build_model` builds only `FeedFwdNN` |
| [nn_model.py L4490-L4501](https://github.com/thekaveh/NNx/blob/a237f15/src/nnx/nn/nn_model.py#L4490-L4501) | `to_onnx(dynamo=True)` refuses torch < 2.5 |
| [tests/test_examples_smoke.py L641-L650](https://github.com/thekaveh/NNx/blob/747ac31/tests/test_examples_smoke.py#L641-L650) | The test pinning the profile list |
| [docs/export-conformance.md L17-L38](https://github.com/thekaveh/NNx/blob/747ac31/docs/export-conformance.md#L17-L38) | §1 tables and the scope sentence |
| [docs/external-contracts.md L25](https://github.com/thekaveh/NNx/blob/747ac31/docs/external-contracts.md#L25) | Contract row |
| [.github/workflows/ci.yml L154-L225](https://github.com/thekaveh/NNx/blob/747ac31/.github/workflows/ci.yml#L154-L225) | The `export-conformance` job (runs every profile; no skips allowed) |
| [Roadmap report L566](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md#L566), [L637](https://github.com/thekaveh/NNx/blob/173f95b/reports/NNx%20research%20and%20ecosystem%20roadmap.md#L637) | Parity claimed only for 4-8-2; phase 1 of the language plan: executed ONNX parity for `TransformerNN` and `ConvNN` |
| #255, #994, #865, #956 | Harness origin; module placement decision; external-data naming; shared export arguments |

## Scope

**In:** the four profiles and the code that builds, feeds and checks them; the tests; the scope text in the module, scripts, CI comment, docs and example comment; FIX-169's two sentences; the CHANGELOG bullet.

**Out:**
- Moving `nnx.export_conformance` (#994).
- Configurable transformer or conv profiles (other sizes, GQA, untied embeddings); the templates are fixed on purpose.
- Other networks (`GraphConvNN`, `VitNN`, MoE), FP16 / INT8 profiles, GPU providers.
- Changing `to_onnx`'s default exporter (DEC-029).
- A `.pt2` profile (FEAT-178).

## Dependencies

**Blocked by:** none.
**Blocks:** FEAT-178 (reuses `TRANSFORMER_MODEL`, `CONV_MODEL` and `build_model`), DEC-029 (option A, chosen on 2026-12-05, waits on this evidence), FEAT-140 (#989) (it hoists the two function-local imports this ticket adds to `build_model`).
**Related:** #255, #994, #865, #956; FIX-169 (adds the scope sentences step 6 updates). Assumes FIX-169 provides the two sentences quoted in step 6, worded as its ticket gives them.
