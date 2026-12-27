# 5. Model surgery — `nnx.surgery`

The `nnx.surgery` subpackage ships five primitives that take a trained `nn.Module` and return a fresh module with a structural change applied. Four are **function-preserving** in some sense:

- `widen` and `deepen` preserve the forward output (before any training step) within their supported sites (§5).
- `low_rank_factorize` is function-preserving at max rank and approximate below.
- `expand_embedding` preserves the forward output on original token IDs.

Only `drop_layer` is purely chain-preserving. It changes the function the network computes; the surged module is meant to be refined via `NNModel.train()` to recover quality. See the table in §1 for the per-primitive breakdown.

This is the unique compositional payoff of pairing surgery primitives with a training loop in the same toolkit. Every primitive returns a fresh module, and that module is a drop-in target for `NNModel.train()`.

## 1. The five primitives at a glance

| Primitive | Op | Function-preserving? | Returns |
|---|---|---|---|
| `widen(model, *, layer_name, new_width, rng_seed=0)` | Net2WiderNet — grow `out_features`, rescale the consumer's incoming columns | yes — for a Linear inside `nn.Sequential` or `FeedFwdNN.layers` whose path to the next Linear holds only elementwise ops (activations, `Dropout`, `Identity`). Parity is in eval mode when dropout > 0. Softmax / LayerNorm / BatchNorm boundaries, other containers and aliased modules are rejected. | fresh `nn.Module` |
| `deepen(model, *, after_layer_name)` | Net2DeeperNet — identity-init Linear after a ReLU | yes (ReLU only) | fresh `nn.Module` |
| `drop_layer(model, *, layer_name, importance=None)` | Replace the named layer, or the lowest-scoring of several candidates (§3.4), with `nn.Identity` | no — chain-preserving only | fresh `nn.Module` |
| `low_rank_factorize(linear, *, rank, method='svd')` | SVD truncation: Linear → `Sequential(Linear, Linear)` | yes at max rank, approximate below | fresh `nn.Sequential` |
| `expand_embedding(emb, *, new_num_embeddings, init=...)` | Resize Embedding; preserve original rows | yes on original token IDs | `(nn.Embedding, frozen_mask)` |

All primitives accept keyword-only arguments after the first positional and leave their input unchanged: `widen`, `deepen` and `drop_layer` deep-copy it, while `low_rank_factorize` and `expand_embedding` read its tensors into new modules.

## 2. End-to-end: widen → refine → save

The canonical surgery workflow has four steps. Load a trained checkpoint and apply a function-preserving edit. Hand the surged net to `NNModel.train()` for a brief refinement pass. Then save the result.

```python
import torch
from torch.utils.data import DataLoader, TensorDataset

from nnx import (
    NNCheckpoint, NNModel, NNModelParams, NNOptimParams, NNParams,
    NNRun, NNSchedulerParams, NNTrainParams, Activations, Checkpoints,
    Devices, Losses, Nets, Optims, widen,
)

# 1. Load a previously trained run (or train one inline if you don't have one).
run  = NNRun.load(id="<md5>")
ckpt = NNCheckpoint.load(run=run.id, type=Checkpoints.BEST)
model = NNModel.from_checkpoint(checkpoint=ckpt)

# 2. Widen the first hidden layer. The new model is a FeedFwdNN with
#    layers.0 expanded; the forward output equals model.net's exactly
#    (within FP rounding) before any training.
new_net = widen(model.net, layer_name="layers.0", new_width=64)

x = torch.randn(8, model.net.params.input_dim)
model.net.eval()  # compare in eval mode: dropout would break parity
new_net.eval()
with torch.no_grad():
    assert torch.allclose(model.net(x), new_net(x), atol=1e-5)

# 3. Rewire NNModel around the wider net: build a NEW, correctly
#    described model and load the surged state_dict. On a FeedFwdNN,
#    `widen` already returns aligned params (the new width, every
#    per-layer override kept), so adopt them. Never assign the widened
#    net beneath the old `net_params`: ordinary checkpoint
#    reconstruction reads the descriptor, and a stale one no longer
#    describes the network.
refined = NNModel(
    net_params=new_net.params,
    params=NNModelParams(net=Nets.FEED_FWD, device=Devices.CPU, loss=Losses.CROSS_ENTROPY),
)
refined.net.load_state_dict(new_net.state_dict())

# 4. Refine. A few epochs absorb the surgery — function-preservation
#    means the starting point is still good.
train_loader = DataLoader(TensorDataset(torch.randn(256, 8), torch.randint(0, 3, (256,))), batch_size=32, shuffle=True)
refined.train(params=NNTrainParams(
    n_epochs=3,
    train_loader=train_loader,
    optim=NNOptimParams(name=Optims.ADAM, max_lr=1e-3, momentum=(0.9, 0.999), weight_decay=5e-5),
    scheduler=NNSchedulerParams(min_lr=1e-7, factor=0.5, patience=3, cooldown=1, threshold=1e-3),
))
# The refined run is saved under runs/<new-id>/ via NNRun + NNCheckpoint as usual.
```

The same template works for `widen` and `deepen`: only the surgery line changes, and both return aligned `params` on a `FeedFwdNN`. A low-rank factorization cannot be described by `NNParams`, so record it as a recipe (§8). `expand_embedding` needs a module with an embedding (§7). `drop_layer` on a `FeedFwdNN` leaves its layer keys and `params.hidden_dims` as they were, so `NNParams` cannot describe the result either.

## 3. Parameter-count tables

Each table compares the original module against its surged form. The "delta" column is the bottom-line growth (negative for shrinking primitives).

### 3.1. `widen` on `nn.Linear(in=4, out=8)` followed by `nn.Linear(in=8, out=2)`

| Layer | Before | After (`new_width=16`) |
|---|---|---|
| First Linear (weight + bias) | `8·4 + 8 = 40` | `16·4 + 16 = 80` |
| Second Linear (weight + bias) | `2·8 + 2 = 18` | `2·16 + 2 = 34` |
| **Total** | **58** | **114** — **delta +56** |

The first layer grows by `q·(in + 1)` (new units · (incoming weight + bias)); the second's input fan-in grows by `q·out_down` (rescaled, not biased). The downstream bias is untouched.

### 3.2. `deepen` on `nn.Sequential(Linear(4,8), ReLU(), Linear(8,2))`

| Layer | Before | After (insert after the ReLU) |
|---|---|---|
| Linear(4, 8) | 40 | 40 |
| Identity-init Linear(8, 8) | — | `8·8 + 8 = 72` |
| Linear(8, 2) | 18 | 18 |
| **Total** | **58** | **130** — **delta +72** |

The inserted Linear has `dim·dim + dim` parameters and is identity-initialized (weight = I, bias = 0).

A *named* `nn.Sequential` is built from an `OrderedDict`, at the root or nested below another module. In one, address the ReLU by its dotted key — `deepen(model, after_layer_name="body.relu")`. Then:

- Every original key is preserved in order.
- The two new modules are registered as `_nnx_deepen_linear_N` / `_nnx_deepen_relu_N` right after the site. `N` increments until both keys are unused, so repeated deepening never collides.
- A module registered in several slots keeps every slot pointing at one copied object.

A purely numeric container keeps its positional contract: `deeper[2]` is the new Linear and `deeper[3]` the new ReLU. It is rebuilt by position, so the modules after the site shift by two (`"2"` becomes `"4"`). Loading such a model's checkpoint beneath the old descriptor fails; section 8 says which nets are refused. In a named container, retained keys (numeric ones included) are not renumbered, and every surgery primitive addresses a registered key exactly. So there a later `widen(deeper, layer_name="1")` targets the module named `"1"` even when it no longer sits at position 1.

On a `FeedFwdNN`, `deeper.params.hidden_dims` gains the matching entry. Any `activations` / `dropout_probs` overrides stay aligned (dropout `0.0` at the new site).

### 3.3. `low_rank_factorize` on `nn.Linear(in=64, out=32)`

| Form | Parameter count |
|---|---|
| Original `nn.Linear(64, 32)` | `32·64 + 32 = 2080` |
| Factored at `rank=8` | `8·64 + 32·8 + 32 = 800` — **delta −1280 (≈ 61% reduction)** |
| Factored at `rank=16` | `16·64 + 32·16 + 32 = 1568` — **delta −512 (≈ 25% reduction)** |
| Factored at `rank=32` (= max, exact) | `32·64 + 32·32 + 32 = 3104` — **delta +1024** (factored form is bigger past breakeven) |

The breakeven rank below which factoring saves parameters is `k* = (out·in) / (out + in)`. For a 64×32 Linear that's `32·64 / 96 ≈ 21`. At ranks below `k*`, factoring strictly reduces parameter count. At higher ranks the two-Linear sandwich actually carries more parameters than the original. The rank-truncated weight still fits the original lower-rank structure.

### 3.4. `drop_layer` and `expand_embedding`

`drop_layer` replaces a submodule with `nn.Identity`, so parameter count drops by the entire dropped layer. For example, dropping a square `Linear(d, d)` removes `d² + d` parameters.

`layer_name` takes one dotted name, or a list of candidates together with `importance=fn`. `fn` receives each candidate module and returns a number. The candidate with the lowest score is dropped. `importance=` with a single name raises `ValueError`, as does a list without it.

```python
smaller = drop_layer(
    model.net,
    layer_name=["layers.1", "layers.2"],
    importance=lambda layer: layer.weight.abs().mean().item(),
)
```

`expand_embedding` grows row count from `old_num` to `new_num`. Parameter count grows by `(new_num − old_num) · embedding_dim` — exactly the new-row weights, regardless of `init`.

## 4. The function-preservation contract

Every test in `tests/test_surgery_*.py` for a function-preserving primitive compares the surged module's output with the original's on the same input. The tests pass their own tolerances: usually `atol=1e-5` with the default `rtol=1e-5` of `torch.allclose` (whose default `atol` is `1e-8`), looser ones for the low-precision check, and tighter ones for some float64 checks. A `torch.testing.assert_close` check uses its own tolerances or its float32 defaults (`rtol=1.3e-6`, `atol=1e-5`).

Widen, and low-rank factorization at max rank, are exact in exact arithmetic. In float64 the difference grows with the input scale: in our measurements (CPU, Accelerate BLAS, torch 2.15), across new widths up to 32768 and up to 4096 copies per unit, it was at most about `1e-12` for inputs of order 1 and about `1e-9` for inputs of order 1000. To check a surgery, repeat it on a float64 copy of the model and compare with the float64 original, which differs by about 1e-15 at inputs of order 1 and about 1e-12 at order 1000. A float32 surgery cast to float64 keeps its float32-rounded weights and differs from the original by a rounding share of the output: about 1e-8 of the largest output in our default-initialized runs, but about the size of the output when a consumer bias cancels it. The float32 difference is rounding. It grows with the sums of absolute terms, faster when terms repeat or share a sign: duplicated units (widen's copies), positive ReLU features times positive weights, and identical terms in a batched product all grow it, and so do large inputs. So a float32 check at `atol=1e-5` can fail on a correct surgery, most often with large inputs, or when a bias cancels the output to near zero, since only `atol` applies there.

For `widen`, the bound that held for mixed-sign inputs in our measurements is `T_i = sum_j |w_ij| (sum_k |W_jk x_k| + |b_j|)`, the widened layer's own sums weighted by the consumer's weights (`w` is the consumer's weight; `W`, `x` and `b` are the widened layer's weight, input and bias), over its `n_w` inputs, for each output `i` and each sample: keep it below about `100/sqrt(n_w)`. It held in some shapes with up to a few hundred copies per unit. In others, float32 failed under it: in our sweeps at batch 64, from as few as 2 average copies per unit in layers of one to three inputs when a consumer bias cancels the output, from about 3 to 8 copies in layers of 16 to 64 inputs when a consumer bias cancels the output and the biases carry most of the bound, and for many shapes from about 100 to 250 copies. At batch 1 failures were rarer and needed a cancelling consumer bias. The lowest failing copy count depended on the input count and on how much of the bound the biases carried: as low as 2 copies with one input, and higher with more inputs; in our batch-1 sweeps none failed below 64 copies with 64 inputs. Measure the floor for your own shapes. The bound does not protect duplicated units, so check a surgery on a float64 copy. For `low_rank_factorize` at max rank, the bound that held is `A_i = sum_k |W_ik x_k| + |b_i|` over the factored layer's `n_f` inputs, for each output `i` and each sample: keep it below about `100/sqrt(n_f)`. These are limits from our measurements, not guarantees, and they do not cover same-sign consumer terms.

Check a surgery on a float64 copy first. If that matches, the float32 difference is rounding, so repeat the check in float64 or scale the float32 tolerance by the sums; if float64 does not match, the surgery is broken — **do not relax the tolerance**. The whole point of these primitives is that the post-surgery model is *immediately* a good starting point for training. An accuracy cliff at step 0 defeats the construction.

## 5. When function-preservation doesn't hold

- `widen` infers the consumer only where the execution order is proven:
    - A target inside an `nn.Sequential` (walking the following siblings).
    - A target inside `FeedFwdNN.layers` (resolving the *effective* `activation_for(i)` / `dropout_for(i)`, not the scalar defaults).
- Every op between the `widen` target and the next Linear must be elementwise: the built-in activations except Softmax, `Dropout`, `Identity`. Duplicating units through a width-dependent op (Softmax's denominator, LayerNorm / BatchNorm statistics) changes the output.
- `widen` raises a `ValueError` naming the boundary *before* anything is allocated. The source model, its module identities and the RNG are untouched. It refuses:
    - width-dependent ops;
    - other containers (registration order is not data flow), and a container subclass with its own forward;
    - hooks on the container, or on the path from the layer to its consumer;
    - missing consumers;
    - aliases (modules registered under more than one path);
    - a consumer whose in_features is not the target's out_features;
    - a target with no output units;
    - a quantized torchao weight on the target or on its consumer, which it cannot read as values.
- With dropout configured, the `widen` parity promise is for eval mode. A stochastic training forward is not identical by construction.
- `deepen` rejects any activation other than ReLU: a `ValueError` at a `FeedFwdNN` site, a `TypeError` for a non-ReLU target in an `nn.Sequential`. The ReLU must be fed by an `nn.Linear` through elementwise or norm modules only; any other module in between is refused with a `ValueError`. The identity-Linear trick only function-preserves through ReLU. For sigmoid / tanh / GELU networks, structurally similar insertions silently produce a drifted forward output.
- `deepen` rebuilds an `nn.Sequential` as a plain `nn.Sequential` of the same children. It therefore refuses a subclass with its own `forward`, and a container with its own parameters, buffers or hooks. These would be dropped. It also refuses a target ReLU with hooks, and a `ModuleList` that is not the `layers` / `fcs` of a stock `FeedFwdNN` / `ConvNN`.
- `deepen` writes the rebuilt `nn.Sequential` / `ModuleList` back at one path. So it refuses a container registered under more than one path, such as a tied block (`nn.ModuleList([block, block])`) or an alias (`self.backbone = self.body`). The `ValueError` names every path and is raised before the model is copied.

    Rebuilding one path would split the container: the other paths would keep the old one, so a tied block would compute two functions after training, and a `forward` that uses the alias would never run the inserted layer. Paths that reach one slot through an aliased *ancestor* are accepted, since the write changes that slot for every path. To deepen a tied block, deepen the block itself (`deepen(model.blocks[0], after_layer_name="1")`) and assign the result to every slot.

- On a `FeedFwdNN`, the `deepen` check reads the activation actually applied at the insertion site — `params.activation_for(i)`. So a per-layer override wins over the scalar default in both directions.
- On a `FeedFwdNN`, `deepen` returns a network with updated immutable `params`:
    - One more `hidden_dims` entry at the site.
    - A ReLU inserted into an explicit `activations` list.
    - The new identity site's dropout set to `0.0`, while every existing site keeps its own probability. A nonzero scalar dropout is materialized into a per-layer list rather than switched off.
- On a `FeedFwdNN`, `widen` likewise returns `params` whose `hidden_dims` record the new width, with every per-layer override kept.
- Adopt `deeper.params` (or the widened net's `params`) as the `net_params` of a *fresh* `NNModel` when you rebuild for refinement. An outer model still holding the old descriptor cannot reconstruct the deeper checkpoint.
- `drop_layer` is never function-preserving, with one degenerate exception. The exception is a dropped layer that was already the identity on its inputs (e.g. a ReLU fed strictly positive activations). The function is chain-preserving: dotted-name lookup, downstream shapes, and the forward pass still work.
- `low_rank_factorize` at `rank < min(out, in)` is an *approximation*. The Frobenius error of the truncation is bounded by the L2 norm of the discarded singular values (Eckart-Young). That bound is asserted as a regression test in `tests/test_surgery_low_rank.py`.
- `low_rank_factorize` and `expand_embedding` return a new plain module, and a hook stays on the module it replaces. So they refuse a source with a forward hook, forward pre-hook, backward hook or backward pre-hook of its own (an activation clamp, NEFTune-style embedding noise, a scale) with a `ValueError` naming the module, before allocating anything (§7).
- `expand_embedding` preserves the original rows exactly, so any token ID `< old_num` is unchanged. But it introduces new rows that *must* be initialized. Pick `init="zeros"` for a safe default, or `init="copy_mean"` when you want the new rows to warm-start near the existing manifold.

## 6. See it in practice

Worked end-to-end in [ml-eng-lab](https://github.com/thekaveh/ml-eng-lab):

- [model_surgery-mnist-ffnn-pytorch](https://github.com/thekaveh/ml-eng-lab/blob/main/notebooks/model_surgery-mnist-ffnn-pytorch/notebook.ipynb) — applies `nnx.surgery.widen` and `nnx.surgery.deepen` for function-preserving architectural edits on a trained MNIST `FeedFwdNN`.

## 7. Combining with `nnx.finetune` for the "freeze old, train new" pattern

Surgery preserves trainability and modes. Two primitives rebuild an *existing* Linear: `widen` for the target layer and its downstream consumer, and `low_rank_factorize` for both SVD factors. Each gives every replacement tensor the `requires_grad` flag of the tensor it replaces:

- The target's weight flag and bias flag are carried independently.
- The downstream layer keeps its own flags, never the target's.
- Both factors inherit the source weight's flag, while only the second factor's bias (`1.bias` in the returned `nn.Sequential`) inherits the source bias's flag.

Each replacement module also takes the train/eval mode of the module it replaces, so a mixed root/child configuration survives unchanged.

`widen`, `low_rank_factorize` and `expand_embedding` refuse a module with a `weight_norm` / `spectral_norm` or an unbaked prune mask, which a rebuilt plain module would drop silently. Remove it first: `torch.nn.utils.parametrize.remove_parametrizations` for the parametrization form, `remove_weight_norm` / `remove_spectral_norm` for the legacy hooks, `torch.nn.utils.prune.remove` for a mask.

`low_rank_factorize`, `widen` and `expand_embedding` refuse a quantized torchao weight whose values torch cannot read, with a `ValueError` that names it.

`low_rank_factorize` and `expand_embedding` also refuse a source with any other hook of its own — a forward hook, forward pre-hook, backward hook or backward pre-hook — which would stay on the discarded original. The source and its hooks are left as they were.

Remove the hook (its handle's `.remove()`), run the primitive, and re-register it on the returned module if it should still apply there. `widen` refuses hooks on the path from its target to the consumer (§5).

The same primitives refuse a subclass of `nn.Linear` / `nn.Embedding` with its own `forward`, such as a fake-quantized QAT Linear. The rebuilt plain module would drop that forward. `deepen` refuses a ReLU subclass with its own `forward` for the same reason. `widen` also refuses such a subclass as the consumer or on the path.

Build the optimizer *after* surgery. A frozen layer stays frozen through widening or factorization and never enters `build_param_groups(..., strict=True)`. If you want the new factors to learn, `unfreeze` them explicitly first. Genuinely new layers inserted by `deepen` are ordinary fresh modules: trainable, and in the mode of the container they join. Existing layers keep their own modes. `expand_embedding` gives the new table the source table's `requires_grad` flag and mode.

These flags and modes live on the returned object only. `state_dict()` carries neither, so they are not a cross-process freeze policy.


`expand_embedding` returns a `frozen_mask` of bool shape `(new_num_embeddings,)` — `True` for rows that came from the original embedding, `False` for new rows. The mask is a hand-off to the caller's training step.

The example uses a custom module `net` with an `embed` attribute; no built-in net has one. As in §2, a fresh `NNModel` wraps the changed module, so its runs and checkpoints describe the expanded topology:

```python
from nnx import NNModel, NNOptimParams, NNParamGroupSpec, Optims, expand_embedding

new_emb, frozen_mask = expand_embedding(net.embed, new_num_embeddings=20_000, init="copy_mean")
net.embed = new_emb  # reattach — expand_embedding returns a NEW module
model = NNModel(module=net, params=model_params)  # a fresh model over the expanded net; model_params is your NNModelParams

# Register a gradient hook ONCE before training: hooks fire during
# backward(), i.e. before optimizer.step(), so frozen rows receive
# zero gradient. (Zeroing .grad AFTER default_train_step(ctx) would
# be too late — that helper already stepped the optimizer.)
keep = (~frozen_mask).unsqueeze(1)
new_emb.weight.register_hook(lambda g: g * keep.to(device=g.device, dtype=g.dtype))

# One more trap: Adam applies weight decay INSIDE step() — after the
# hook — so the frozen rows would still drift under the default
# weight_decay. Give the embedding a decay-free param group:
optim = NNOptimParams(
    name=Optims.ADAM, max_lr=1e-2, momentum=(0.9, 0.999), weight_decay=5e-5,
    param_groups=[NNParamGroupSpec(name_pattern="embed.*", weight_decay=0.0)],
)
from dataclasses import replace

model.train(params=replace(train_params, optim=optim))  # train_params is your NNTrainParams; the default supervised step works as-is
```

With the reattach, the hook and the decay-free group together, the
frozen rows do not change during training while the new rows learn.

`nnx.finetune.freeze` covers the simpler case of freezing entire parameter tensors via fnmatch globs; the `frozen_mask` covers the row-level case that `freeze` can't reach.

## 8. Recorded recipes: surgery that checkpoints can rebuild

The primitives above edit a module without recording an operation that NNx can replay, so a model they changed may not be rebuilt from its descriptor. When NNx owns the update, it refuses some such nets before any run is reserved: `NNModel.train` without a `train_step_fn` (the default step, `default_train_step`) or with an `objective`, and `Trainer.train(objective=...)`. It refuses:

- unrecorded low-rank surgery;
- unbaked prune masks;
- parametrizations (`torch.nn.utils.parametrize`, `weight_norm` or `spectral_norm`) on the descriptor's own tensors, and legacy hooks wherever they sit, which the default step and objectives refuse;
- a module tree that differs from a fresh build of the descriptor: a module missing or of another class (as `drop_layer` makes, with an `nn.Identity` in place of the layer), or a module added below a top-level module the build has (as `deepen` makes on a `FeedFwdNN`).

For a model without a recipe it does not refuse a widened net: `widen` changes only shapes, so `NNModel.train` trains the widened net under the descriptor it was built with, and `NNModel.from_checkpoint` then cannot load that checkpoint. Never assign the widened net beneath the old descriptor; section 2 shows the rebuild.

New top-level submodules, untracked `nnx.peft` wrappers and a net of another class substituted into `model.net` whose tensor names differ from the descriptor's are not refused, so a composite net still trains. Some `deepen` calls on a root `nn.Sequential` are not refused either: a named container always passes the check, and a numeric one passes when every renumbered position keeps its class, as in an alternating Linear and ReLU stack. Such a model trains. `save_pretrained` saves it only when every descriptor tensor keeps its shape, and refuses it otherwise; loading its checkpoint or Hub artifact beneath the old descriptor fails. That error suggests `exclude_submodules`; do not use that option for such a model: the load then fails on shifted shapes; where the shapes all match, it loads and computes a different function (we measured this for a named container, an equal-width stack and a deepen after the closing ReLU). A custom step (`NNModel.train(train_step_fn=...)`, `Trainer.train(trainer_step_fn=...)`) owns its topology and is not checked, which keeps the GAN composite idiom working (a custom step is defined under **Training** below). Before a run, a recipe model's tensor names, shapes, recipe targets and module classes are checked in both loops, custom step included; its checkpoints during a run check tensor names, shapes and recipe targets only (see **Checkpoints during training** below).

Remove masks with `torch.nn.utils.prune.remove` and parametrizations with `torch.nn.utils.parametrize.remove_parametrizations` (`remove_weight_norm` / `remove_spectral_norm` for the legacy hooks). Alternatively, train the net as `NNModel(module=...)`. NNx can replay four topology changes: LoRA on explicit `nn.Linear` targets, SVD low-rank replacement, a kept prune mask (`prune_mask`, which `nnx.prune.keep_masks` and `magnitude_prune(model, ..., keep_mask=True)` build), and round-to-nearest weight quantization into `nnx.quantize.QuantizedLinear` (`quant_linear`). For these, use a **recipe** (`nnx.transforms`):

```python
from nnx.optimizers import build_optimizer
from nnx.transforms import TransformRecipe, check_optimizer, lora, low_rank

recipe = TransformRecipe(
    [lora("layers.0", r=4, alpha=8.0), low_rank("layers.1", rank=4)],
    materialization="in_place",  # the default; "fresh" transforms a new, randomly initialized base instead
)
recipe.validate(model)          # mutates nothing; one RecipeError names every problem
recipe.materialize(model)       # transactional (model and random streams); the operations are recorded
optimizer = build_optimizer(model.net, optim_params)  # optim_params is your NNOptimParams; build it AFTER the recipe
check_optimizer(model, optimizer)
```

- **What is recorded.** Each operation's `id` (`"lora"` / `"low_rank"` / `"prune_mask"` / `"quant_linear"`), `version`, explicit `targets` and `config`, in order.
    - Targets are dotted path strings under `model.net`, any module name included. Glob characters `*?[]`, empty segments and non-string targets are refused.
    - The recipe copies its operations: changing the list they came from changes nothing. Its configs are read-only.
    - Operations and recipes hash, compare and pickle by value.
- **Which models.** A recipe needs a model NNx can rebuild: built-in `Nets` or a registered `ModelSpec`.
    - A runtime-only `module=` is refused, because nothing could replay the recipe on it. Use `nnx.peft` / `nnx.surgery` directly there.
    - A target that was an uninitialized lazy layer (`nn.LazyLinear`) when the model was built is also refused, since a rebuild starts lazy again.
- **Materialization.** `"in_place"` (the default) transforms the given model and keeps its trained weights. `"fresh"` builds a new plain `NNModel` from the descriptor — randomly initialized, keeping the batch adapter — and transforms that, leaving the given model untouched. A `"fresh"` recipe is validated against that base, not the given model.
- **Validation.** Before anything changes, `validate` / `materialize` reject each of these, named by operation index and target:
    - a target whose weight is quantized (torchao): `prune_mask`, `low_rank` and `quant_linear` refuse it, since each reads the weight's values;
    - a missing target, or a target that is not exactly an `nn.Linear`;
    - a target registered under more than one name;
    - a `low_rank`, `prune_mask` or `quant_linear` target with a hook of its own (forward, forward pre-, backward or backward pre-), a legacy `weight_norm` / `spectral_norm` or an unbaked prune mask, which the replacement would drop. The model keeps its module identities, hooks and weights.

    - two targets of one operation that are the same or nested;
    - a target inside a subtree another operation (or an earlier recipe) transforms;
    - a rank above `min(in, out)`;
    - a `quant_linear` target whose `in_features` is not a multiple of `group_size`, or whose weight is complex or not finite;
    - an unknown operation or version.

    Loading a checkpoint does not apply this check: the replay rebuilds the saved factors, which carry no hook. A `lora` target keeps its hooks, since `LoRALinear` calls its base, so a hooked LoRA target is exact at init. `merge_lora` and `init="pissa"` move weight past that hook, so they refuse a base with a forward hook or forward pre-hook.

    They also reject any optimizer passed in `optimizers=` that already holds a target's parameters. The error instructs you to build the optimizer after the recipe.

- **What `validate` checks.** `validate` checks exactly what `materialize` would (the fresh base for `"fresh"`). In place, it also refuses a model that already differs from its descriptor plus its recorded recipe, since no checkpoint could rebuild it. This includes unrecorded surgery anywhere, such as an added, resized or bias-changed layer.
- **Optimizer check.** `check_optimizer(model, optimizer)` refuses an optimizer that is stale for the current topology, whenever it was built. A stale optimizer holds either of these:
    - parameters a low-rank operation replaced (or the parameters of the model a `"fresh"` materialization started from);
    - a LoRA target's frozen base weights but none of its adapter, so it would never train.

    It accepts an optimizer built afterwards over the trainable parameters. This covers every one, a subset, parameters outside `model.net` (a learnable loss temperature, say), or BitFit-style over unfrozen base tensors.

- **What carries the recipe.** The recorded operations travel with every run checkpoint (LAST, BEST, the phase tags and `ModelCheckpoint` snapshots).

    They also travel with `NNCheckpoint.to_file` in both formats, `save_pretrained`, and run bundles. `nnx.bundles.export_bundle` and `save_pretrained` (so `push_to_hub` too, before it creates the repository) refuse any other recorded transform except a torchao QAT conversion (a callback's own train-end operation, say), naming its index and id, because a bundle or a Hub artifact is rebuilt from data alone.

- **Reconstruction.** `NNModel.from_checkpoint` and `from_pretrained` build a fresh base and replay the operations. The replay puts LoRA wrappers around the fresh layers and allocates low-rank factors in their recorded two-Linear shape. Only then do they load the saved tensors. SVD is never rerun, and the ordered keys, shapes, trainability and predictions match the saved model. An unknown operation or version, or malformed recorded options, is refused before any tensor is loaded, naming the transform's index.
- **Operations of your own.** `nnx.transforms.register_transform_op(id, version, apply_fn, *, check_config=None, replace=False)` adds a recipe operation. `apply_fn(linear, config, *, allocate_only)` returns the module that replaces one `nn.Linear` target: with `allocate_only=False` it applies the method to the target's weights, and with `allocate_only=True` (a reload) it builds the same module with any values, on `linear.weight.device`, without reading the weights. `TransformOp(id=..., targets=..., config=..., version=...)` then validates, materializes, records, trains and replays like the built-in operations, and checkpoints, `save_pretrained` and run bundles carry it.
    - The config must be JSON-like (strings, finite numbers, booleans, `None`, lists and string-keyed mappings) without a `targets` key; `check_config(config)` returns any further problems as messages.
    - `validate` builds the replacement on the meta device first, so a target `apply_fn` refuses (a `ValueError` or `TypeError`) is named before anything changes. A target with a hook of its own is refused, as for `low_rank`.
    - The artifact stores the id, version, targets and config, never code. A process that loads it must register the same id and version first; otherwise the load is refused before any tensor is read, and the message names `register_transform_op`. Register a new version whenever the module `apply_fn` builds changes.
    - `unregister_transform_op(id, version)` and `registered_transform_ops()` remove and list registrations. The registry is per process and not thread-safe, like the model and optimizer registries.
- **Training.** A recipe model trains through `NNModel.train` / `Trainer.train`, with a custom step too.
    - A *custom step* is any `trainer_step_fn`, and any `train_step_fn` other than `default_train_step`. Passing `default_train_step` explicitly as `train_step_fn`, or calling `qat_train_step_factory()` without a base step, gets the default step's checks.
    - Before any run is reserved, both loops check the live topology. It must be exactly the base plus its recipe: tensor names and shapes, and each target's module and configuration. Surgery outside the recipe is refused, including a recipe target that unrecorded surgery added.
    - The module tree is compared too, on every model a descriptor builds. A model without a recipe skips it under a custom step. The check refuses a module the fresh build has and the model lacks, and a module the model adds below one of its top-level modules.
    - A layer swapped for another class (a parameter-free `nn.Linear` subclass, a `BitLinear`) is refused by `save_pretrained` and `push_to_hub`, and by `NNModel.train` and `Trainer.train` unless the model has no recipe and the step is custom. Every reload would build the original class and run different code on the same weights.
    - On a model without a recipe, a new top-level submodule stays allowed unless it carries a legacy hook or an unbaked prune mask. A custom step trains it, and `save_pretrained` saves it. `nnx.peft` wrappers added with `apply_lora_to`, `apply_dora_to` or `apply_ia3_to` train unless they carry a legacy hook or an unbaked prune mask, but `save_pretrained` and `push_to_hub` refuse them, and their checkpoints are refused by name on load.
    - The default step and an objective refuse a new top-level submodule or a replaced `model.net` that carries a legacy hook or an unbaked prune mask.
    - On a model without a recipe, a replaced `model.net` of another class is not refused when its tensor names differ from the descriptor's (a whole-net replacement, as in a GAN composite). Under a custom step it is not refused, whatever its names. With the descriptor's tensor names, the default step and an objective refuse it like a layer swap.
    - On a recipe model, the checks above refuse all of these except a top-level submodule without tensors.
    - A model built from a built-in `Nets` member without a `batch_adapter` reads batches through `model.net.unpack_batch` on NNx's own paths. A replaced net without that method fails at the first training batch under the default step, `supervised_objective()`, `kd_objective(teacher)`, `flow_matching_objective(null_label=...)` and NNx's supervised step factories (`kd_train_step_factory`, `feature_kd_train_step_factory`, `mixup_train_step_factory`, `cutmix_train_step_factory`, `moe_train_step_factory`, and `qat_train_step_factory`, which fails like its base step, `default_train_step` by default).
    - With a `val_loader` and no `eval_step_fn`, the default validation reads each batch through `unpack_batch`. So every run that gets through training fails at the first validation batch, after the first epoch: a step you write yourself that reads its batches without `unpack_batch`, the factories that read their own batches (`simclr_train_step_factory`, `jepa_train_step_factory`, `dpo_train_step_factory`, `diffusion_train_step_factory`, `text_contrastive_train_step_factory`), `qat_train_step_factory` with a base step that reads its own batches, and objectives such as `diffusion_objective`.
    - A step that reads its batches through `unpack_batch` fails at the first training batch instead. That covers a step that calls `unpack_batch` itself, as in the concepts guide's custom step, and one that calls `default_train_step`.
    - With an `eval_step_fn` that reads its batches without `unpack_batch`, the runs that get through training finish. `streaming_eval_step` reads through `unpack_batch` too and fails the same way.
    - `save_pretrained` and `push_to_hub` refuse every replaced root class.
    - On a model without a recipe, a replaced root class that keeps every descriptor tensor and adds a top-level head its forward uses (a `FeedFwdNN` subclass) trains. Its checkpoints load beneath the descriptor only with `exclude_submodules`, and that load computes a different function: do not use that option for such a net.
    - For a stock class with an attached head, such as a JEPA predictor, `exclude_submodules` is the documented reload.
    - On a model without a recipe, a class swap made during a run is not compared at that run's checkpoints, so such a checkpoint can reload with the original class (see **Checkpoints during training**). Record the change as a recipe operation, or train the modified net as `NNModel(module=...)`.
    - The recipe is part of the run id (runs without one keep theirs) and of `ExperimentManifest.for_model`.
- **Resume.** A resume, from any tag or snapshot, needs the resuming model to have materialized the same recipe — ids, versions, targets and configs. It says so otherwise. `ExperimentPlan` builds untransformed models and cannot express a recipe, so resume a recipe run through `NNModel.train` or `Trainer.train`.
- **Checkpoints during training.** The final `LAST` stores the weights once: a recipe is the live topology, not a train-end transform. A train-end transform such as a QAT conversion still keeps the pre-transform state for resuming.
    - A recipe is materialized before training. Before each checkpoint a run writes, and again after `on_train_end`, NNx refuses recipe operations a callback applied or declared during training.
    - On a recipe model, it also refuses unrecorded tensor surgery at those points (a changed tensor name, shape or recipe target), since no checkpoint could rebuild or resume it. A class swap that keeps the tensors is not compared there.
    - The run's earlier checkpoints are kept.
- **What cannot rebuild a recipe.** A raw `export_state_dict()` file or an adapter-only `save_lora_weights` export carries no recipe.
    - Loading transformed weights without one through `NNModel.from_checkpoint` or a strict `from_pretrained` fails with an error saying so.
    - A non-strict load (`from_pretrained(strict=False)`, `nnx.finetune.load_pretrained`) keeps its partial-load contract and cannot tell.
    - Materialize the recipe on the model first and load into it, or keep a checkpoint / `save_pretrained` artifact.

The manual refinement loop in [`examples/20_low_rank_surgery_ffn.py`](https://github.com/thekaveh/NNx/blob/main/examples/20_low_rank_surgery_ffn.py) stays (unrecorded surgery); its `recipe_reconstruction_workflow()` helper shows the recorded path end to end.
