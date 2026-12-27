# 6. HuggingFace Hub integration

NNx ships first-class interop with the HuggingFace ecosystem:

1. **safetensors** as an opt-in checkpoint format on `NNCheckpoint` —
safe (no arbitrary-code unpickling), mmap-friendly, and readable by
any safetensors reader. The tensors keep NNx's own parameter names and
NNx's `config.json` has no `architectures` field, so loading the file as
a model in vLLM or `transformers` is not supported today.
2. **`PyTorchModelHubMixin`** on `NNModel` — free `save_pretrained` /
   `push_to_hub` / `from_pretrained` for distributing models via the
   Hub.

Both paths require the `hub` extra:

```bash
pip install "thekaveh-nnx[hub]"
```

Without it, the rest of NNx keeps working — the integration is gated
behind import-time guards. Calling any Hub method without the extra
raises a clear `ImportError` pointing back at this install line.

A third, Hub-independent format — the **run bundle** (`nnx.bundles`, §3) —
carries a run checkpoint's training state and calibrators as data too. It
needs no optional dependency.

## 1. safetensors checkpoints

### 1.1. When to use it

Use safetensors when **any** of the following is true:

- You plan to publish weights to the Hub or share them with anyone
  outside your machine. Pickle checkpoints can execute arbitrary code
  on load (see the security note on `NNCheckpoint.from_file`);
  safetensors cannot.
- You need to read the tensors outside NNx, or outside Python, with a
safetensors reader.
- You care about mmap-based zero-copy loads — safetensors files are
  laid out so the underlying tensors can be mapped directly from disk.

Pickle remains the default. It is the right choice for local-only
training runs where the convenience of `torch.save`-ing the full
dataclass outweighs the security trade-off. A pickle checkpoint (`torch.save` of the whole
`NNCheckpoint`) preserves the `OrderedDict` key order and the dataclass identity.

### 1.2. Writing a safetensors checkpoint

`NNCheckpoint.to_file` takes a `format` kwarg:

```python
from nnx import NNCheckpoint

# Build a checkpoint as usual…
ckpt = NNCheckpoint(
    idp=...,                # NNIterationDataPoint
    model_params=model.params,
    net_params=model.net_params,
    net_state=model.net.state_dict(),
)

# …then write either format. Pickle is the default.
ckpt.to_file("checkpoint.pt")                            # legacy default
ckpt.to_file("checkpoint.safetensors", format="safetensors")
```

`NNParams`, `NNModelParams`, `NNIterationDataPoint` and the transform recipe are
JSON-serialized into the safetensors `metadata` dict. The format spec
limits metadata to `str -> str`, so a JSON wrapper is the cleanest
fit. The net's tensors are detached and cloned, because safetensors refuses
tensors that share storage. They are then written through safetensors'
standard `save_file`.

Writes are atomic. The file is staged in a hidden temporary file beside
`<path>`, flushed to disk and `os.replace`-d into place. This matches the
same KeyboardInterrupt-safety guarantee that the pickle path provides.

A runtime-only module (`MissingModelFactoryError`), a recorded transform NNx
cannot replay from data (`ValueError`, as `save_pretrained` refuses it) and a
record value JSON cannot hold (`TypeError`) are refused before anything is
written; keep such a checkpoint as `format="pickle"`.

### 1.3. Reading a checkpoint of either format

`NNCheckpoint.from_file` auto-detects which format the file was written
in by sniffing the first few bytes:

- Modern `torch.save` produces a ZIP container that starts with
  `b"PK\x03\x04"`.
- Legacy `torch.save` (with `_use_new_zipfile_serialization=False`)
  and bare pickle files start with the `\x80` PROTO opcode.
- safetensors files start with a little-endian u64 header length
  followed by a JSON object — byte 8 is always `{`. (The u64's low
  byte can legitimately be `0x80`, colliding with the pickle PROTO
  opcode. The loader therefore positively identifies safetensors via
  byte 8 before the pickle sniff.)

The same call works for both:

```python
ckpt = NNCheckpoint.from_file("checkpoint.safetensors")  # or .pt
model = NNModel.from_checkpoint(ckpt)
```

## 2. Publishing an NNModel to the Hub

### 2.1. When to use the Hub mixin

Use `save_pretrained` / `push_to_hub` / `from_pretrained` for
**distribution**: shipping a trained NNModel so others can
`from_pretrained("you/your-model")` and run it. The flat on-disk layout
this writes (`model.safetensors` + `config.json` + `nnx_hub_manifest.json` +
`README.md`, plus `tokenizer.json` for a `GenerativeNNModel`) is what
the Hub expects, and it's what downstream tools probe for.

Keep using `NNCheckpoint` for **local training state**. The
`runs/<id>/checkpoints/` layout that NNx writes during training carries
per-epoch IDPs, optimizer state sidecars, and run.id-keyed metadata.
The Hub layout deliberately strips these.

### 2.2. Save a model locally

```python
from nnx import NNModel, NNParams, NNModelParams, Activations, Devices, Losses, Nets

model = NNModel(
    net_params=NNParams(
        input_dim=4, output_dim=2, hidden_dims=[8],
        dropout_prob=0.0, activation=Activations.RELU,
    ),
    params=NNModelParams(
        net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY,
    ),
)
# …train…
model.save_pretrained("./my-model")
```

This writes these files into `./my-model/`:

- `model.safetensors` — `self.net.state_dict()` as safetensors.
- `config.json` — `{"net_params": <state>, "params": <state>}`, using
  the same public `state()` form NNRun hashes for `run.id` grouping. A
  model built from a registered factory (§2.6) has no `net_params`; its
  `params.net` is the `ModelSpec` descriptor. A model `nnx.merge.merge`
  built also writes `"merge"`, its merge record (the method, its arguments
  and the weight digests of the base and each fine-tune), and
  `from_pretrained` restores it as `merge_record`.

    A recorded recipe (`nnx.transforms`, see
    [Surgery §8](surgery.md#8-recorded-recipes-surgery-that-checkpoints-can-rebuild))
    can change a model's topology. Such a model writes its ordered operations
    to `"transforms"`, each with its `name`, `version` and `options` (the operation's own state). A
    torchao QAT conversion (`QATLifecycleCallback`) is recorded there too.
    A model with neither has an empty list.
    It is saved only while its topology is exactly its base plus that recipe.
    Unrecorded surgery is refused before anything is written, rather than
    failing at load.

    `save_pretrained` also refuses, before anything is written, any other
    recorded transform, such as a callback's own train-end transform
    declared through `Callback.checkpoint_transforms`. `from_pretrained`
    replays only recipe operations and the QAT conversion, so it could not
    rebuild that artifact. The error names the transform's index and id, as
    `nnx.bundles.export_bundle` does. Keep such a model in its run's pickle
    checkpoints.

- `nnx_hub_manifest.json` — the SHA-256 and size of each file above, written last. `from_pretrained` verifies it before it builds anything.
- `README.md` — auto-generated model card from the mixin.

A save is staged in a hidden `.nnx-hub-*` directory inside the target (inside the directory a symlink names), and each file moves into place only after the whole save succeeds, so a refused or failed save leaves the previous artifact intact. Staging inside the target keeps every move on one filesystem, so the target can be a mount point (a container volume), and only the target itself needs to be writable. A save killed part-way can leave the hidden directory behind; remove it before uploading the directory. An existing `README.md` is kept. A `tokenizer.json` that this save does not produce is removed last, after the new manifest is in place, and only if an earlier NNx save wrote it: the previous manifest lists it with the digest the file still has. The files move in a fixed order, with `config.json` and then the manifest last. If the process stops during the move, the directory can hold new files beside the previous manifest. Load refuses that mix, because the manifest's digests no longer match, so it is detected rather than read silently. Run `save_pretrained` again to repair the directory.

### 2.3. Load from a local directory

```python
from nnx import NNModel
model = NNModel.from_pretrained("./my-model")
```

`from_pretrained` reads `config.json` and rebuilds `NNParams` via `NNParams.resolve_from_state`
(LM configs become `NNTransformerParams`) and `NNModelParams` via `from_state`. It replays any
recorded `"transforms"` on the fresh base: LoRA wrappers are rebuilt, and
low-rank factors are allocated in their recorded shape (no SVD). It then
loads the safetensors weights into the freshly-built `self.net`.

Before it builds anything, `from_pretrained` verifies `nnx_hub_manifest.json`: every listed file must exist and match its digest, and paths must stay inside the directory. For a built-in net it also builds the declared network on the meta device and compares it with the tensor shapes in the `model.safetensors` header, so a config whose shapes do not match its weights is refused before any memory is allocated. A config and header that agree are built as declared, however large. A registered model factory (`ModelSpec`) is never run on the meta device: it runs once, and its module is checked against the weights after the build, before any weight loads; so is a built-in net whose constructor or recorded transforms cannot run on the meta device. Inspect an untrusted `config.json` first. A directory saved before manifests existed still loads, with a `UserWarning`.

An unknown
operation or version is refused before any tensor is loaded. The error names
the three possible causes: an operation of a newer NNx, a recipe operation of
your own that this process has not registered (call
`nnx.transforms.register_transform_op` before `from_pretrained`), or a
callback's own transform that only its producer can rebuild. Tensors
round-trip bit-exactly.

The params' `state()` round-trips too. `from_pretrained` replaces `NNModelParams.device`
with its `map_location` (default `"cpu"`), so a GPU or MPS model reloads on the CPU
unless you pass one.

The saved precision policy is resolved again on the destination device.
`precision=` replaces it, and the legacy `mixed_precision` flag with it.

A model can be saved with extra top-level submodules attached to its net,
such as a JEPA predictor registered as `model.net._jepa_predictor`. It can
also carry extra top-level tensors, such as a `logit_scale` parameter or a
buffer registered on `model.net`. It rebuilds without them through
`exclude_submodules`, which takes a submodule's or a tensor's name.

Every
other key still loads strictly (`strict=False` would also accept missing
weights). A name the saved weights do not hold is refused. Without it, the
error names the extra submodules and tensors and this option. The net's
own top-level tensors, such as `ViTNN`'s `cls_token`, are never named:

```python
encoder = NNModel.from_pretrained("./jepa-model", exclude_submodules=("_jepa_predictor",))
```

### 2.4. Publish to the Hub

```python
# One-time login (writes a token to ~/.cache/huggingface/token):
#   hf auth login

model.push_to_hub("your-user/your-model")
```

The mixin handles repo creation, file upload, and commit. Everything
that `save_pretrained` writes locally is pushed. Whatever `save_pretrained`
refuses (§2.2, §2.6), `push_to_hub` refuses before it creates the
repository or uploads anything.

### 2.5. Load from the Hub

```python
model = NNModel.from_pretrained("your-user/your-model")
```

Hugging Face's cache directory is used transparently — repeat loads
hit the local cache, not the network.

### 2.6. Registered and runtime-only modules

A model built from a registered factory (`ModelSpec`, see
[Concepts §3.2](concepts.md#32-arbitrary-modules-and-registered-model-factories))
round-trips through the Hub like a built-in one. `config.json` stores the
spec (`id`, `version`, `config`, `seed`) instead of `net_params`.
`from_pretrained` rebuilds the module through the factory registry, so
the same `register_model_factory(...)` must have run in the loading
process.

An unregistered factory raises `MissingModelFactoryError` before
anything is built. A factory whose topology no longer matches the
weights raises before they load. Pass `batch_adapter=` to
`from_pretrained` for a module that needs one.

A runtime-only module (`NNModel(module=...)`, `reconstructible=False`) has
no factory to rebuild it. `save_pretrained` / `push_to_hub` therefore reject
it with `MissingModelFactoryError` before any directory or file is written,
and `push_to_hub` before any repository is created. Register a factory and
train from a `ModelSpec` to publish it.

A net with a forward hook, a forward pre-hook or a
patched instance `forward` that its descriptor does not build is refused
too, before anything is written: hooks are not part of a `state_dict`, so
`from_pretrained` would run the net without them. Hooks a registered model
factory installs while it builds the net are allowed, because loading runs
the factory again. `NNModel.train` and `Trainer.train` only warn about such
hooks, since a run's checkpoints are reloaded by your own code, which can
register them again; a hook a callback registers in `on_train_begin` and
removes in `on_train_end` raises no warning.

## 3. Three artifact formats and their trust boundaries

NNx writes three kinds of artifact. Each has one reader, and no reader opens
another's files:

| Format | Written by | Holds | Read by | Trust boundary |
|---|---|---|---|---|
| Pickle checkpoint `runs/<id>/checkpoints/<tag>.pt` (+ `.opt.<generation>.pt` sidecar) | `NNModel.train`, `NNCheckpoint.save` / `to_file()` | weights, params, epoch record, and the training state that resumes the run | `NNCheckpoint.from_file` / `load`, `train(NNTrainParams(resume_from_run_id=...))` | **Unpickles** (`torch.load(weights_only=False)`): only files you produced. |
| safetensors checkpoint / Hub distribution | `to_file(format="safetensors")`, `save_pretrained` / `push_to_hub` | weights and params (no optimizer or RNG state) | `NNCheckpoint.from_file`, `NNModel.from_pretrained` | Data only; `from_pretrained` downloads from the Hub when given a repo id. |
| Run bundle `<dir>/bundle.json` + `g-<generation>/` | `nnx.bundles.export_bundle` | weights, params, epoch record, training state (a `"resume"` bundle) or none (`"inference"`), calibrator records | `inspect_bundle`, `validate_bundle`, `reconstruct_bundle` | Data only: safetensors plus schema-validated JSON, checked against SHA-256 sums before any tensor is read; never unpickles, imports code or downloads. |

- **Export reads your own run.** `export_bundle(run_id, "bundle")` opens the
  run's pickle checkpoint and publishes it as data. That checkpoint is the
  legacy trust boundary: files NNx wrote locally. From then on the bundle
  can travel. Before any tensor is read, `validate_bundle` checks every
  payload's size and SHA-256 and the generation id. It also checks that
  nothing is missing, unlisted, symlinked or outside the bundle.
- **Reconstruction takes caller-supplied registries.** A registered module
  (`ModelSpec`) is rebuilt only from the factories you pass. Pass them as
  `reconstruct_bundle(path, factories={(id, version): factory})`; the
  process registry is the default. The bundle names none to import. A missing
  factory or component is reported before any model is allocated.
- **The formats stay distinguishable.** `NNCheckpoint.from_file` refuses a
  bundle directory and a bundle's payload files. `from_pretrained` refuses a
  bundle directory. The bundle readers refuse a pickle checkpoint, a run
  directory and a Hub distribution (`config.json`). They never fall back to
  unpickling or downloading.
- **What does not fit is refused.** These fail with a message, with no
  pickle fallback. They include module extra state that is not a tensor, a
  custom object in optimizer or component state, and a runtime-only module.
  So do a
  recorded topology transform NNx cannot replay from data (named by index
  and id) and an unknown bundle version.

See [Concepts §22](concepts.md#22-run-bundles-nnxbundles) and
[`examples/run_bundle.py`](https://github.com/thekaveh/NNx/blob/main/examples/run_bundle.py).

## 4. What this does NOT do

- **`NNRun` is not Hub-published.** The Hub layout is per-model, not
  per-training-run. If you want to publish a full training run
  (idps.csv + run.yaml + every per-phase checkpoint), upload the
  `runs/<id>/` directory directly via `huggingface_hub.upload_folder`.
- **A raw state dict or adapter-only export does not rebuild a recipe.**
  `export_state_dict()` and `save_lora_weights` write tensors only. The
  recipe that produced the topology lives in checkpoints and
  `config.json`. Materialize the recipe before loading such a file.
- **Optimizer state is not in the Hub config.** `save_pretrained`
  writes only the network weights; resuming optimizer state from a
  Hub-loaded model isn't supported. Use `NNCheckpoint` — or a run bundle
  (§3), which carries the training state as data — for warm-resume
  workflows.
- **The Hub mixin doesn't rewrite `NNModel`'s constructor.** It still
  takes `(net_params, params)` keyword args at `__init__`. It also takes
  the keyword-only `module=` / `batch_adapter=` for your own modules. The
  mixin is purely additive. Existing code keeps working unchanged.

## 5. Export a TransformerNN as a Hugging Face Llama checkpoint

`nnx.interop.write_hf_llama` writes a `TransformerNN` and its tokenizer as a
`transformers.LlamaForCausalLM` directory: `config.json` (with
`"architectures": ["LlamaForCausalLM"]`), `model.safetensors`,
`tokenizer.json`, `tokenizer_config.json` and `generation_config.json`.
It needs the `hub` extra.

```python
from nnx.interop import write_hf_llama

write_hf_llama(net, tokenizer, "out/llama-hf", dtype="bfloat16")
# or, from a GenerativeNNModel with a tokenizer:
model.to_hf_llama("out/llama-hf")
```

NNx rotates consecutive channel pairs of each attention head; Hugging Face's
Llama rotates the two halves of the head. The export reorders each head's
query and key rows so `transformers` computes the same logits; the tests
check this within 1e-4.

- The export refuses what `write_gguf` refuses (a PEFT adapter, an unbaked or
  kept prune mask, a legacy weight-norm hook, a `quantize_int8` model, state the tensor map does not
  read), and any `NNTransformerParams` option it cannot express (`causal=False`,
  `qk_norm=True`, an `attn_gate`, `norm="dyt"`). Call
  `nnx.prune.bake_masks(model)` before exporting a model pruned with
  `keep_mask=True`.
- `num_key_value_heads` is `n_kv_heads` for a grouped-query network (`NNTransformerParams(n_kv_heads=k)`)
  and `num_attention_heads` otherwise.
- Only `tokenizer.json` carries the tokenizer. NNx's `train_bpe` tokenizer
  splits on whitespace, not GPT-2 bytes, so other runtimes that rebuild a
  tokenizer from the vocabulary alone can tokenize text differently; feed
  them token ids.
- Loading the directory in vLLM, SGLang or MLX-LM is not tested here.
