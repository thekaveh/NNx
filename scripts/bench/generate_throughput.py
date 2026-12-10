"""Generation throughput benchmark (FEAT-167).

The roadmap study's generation setup: a 4-layer, d_model 128 TransformerNN
with a 256-token vocabulary and max_seq_len 512 decodes 200 new tokens with
top-k 50 after an 8-token prompt. Prints tokens per second, the best of
``--repeats`` runs, for:

* ``GenerativeNNModel.generate_ids`` with ``use_cache=True`` and ``False``;
* a bare ``TransformerNN.forward_with_cache`` greedy decode loop over
  ``--rows`` copies of the prompt, with the tuple cache and with a
  :class:`nnx.StaticKVCache`.

Run: ``uv run python -m scripts.bench.generate_throughput``. CPU, one thread
unless ``--threads`` says otherwise.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable

import torch

from nnx import GenerativeNNModel, Losses, Nets, NNModelParams, NNTransformerParams, StaticKVCache, TransformerNN


def _best_seconds(run: Callable[[], object], repeats: int) -> float:
    run()  # warm-up, not timed
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        times.append(time.perf_counter() - start)
    return min(times)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generation throughput benchmark.")
    parser.add_argument("--new-tokens", type=int, default=200)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--rows", type=int, default=1)
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    net_params = NNTransformerParams(
        input_dim=256,
        output_dim=256,
        vocab_size=256,
        dropout_prob=0.0,
        n_layers=4,
        n_heads=4,
        d_model=128,
        ffn_mult=4,
        max_seq_len=512,
    )
    model = GenerativeNNModel(
        net_params=net_params, params=NNModelParams(net=Nets.TRANSFORMER, loss=Losses.CROSS_ENTROPY)
    )
    net = model.net
    assert isinstance(net, TransformerNN)
    net.eval()
    prompt = [5, 17, 42, 99, 3, 250, 128, 64]
    n = args.new_tokens

    def generate(use_cache: bool) -> Callable[[], object]:
        return lambda: model.generate_ids(prompt, max_new_tokens=n, top_k=50, seed=0, use_cache=use_cache)

    def decode(static: bool) -> Callable[[], object]:
        def run() -> None:
            with torch.no_grad():
                past = StaticKVCache(len(prompt) + n) if static else None
                logits, past = net.forward_with_cache(torch.tensor([prompt] * args.rows), past_kvs=past)
                for _ in range(n - 1):
                    token = logits[:, -1].argmax(-1, keepdim=True)
                    logits, past = net.forward_with_cache(token, past_kvs=past)

        return run

    rows = [
        ("generate_ids, use_cache=True", 1, generate(True)),
        ("generate_ids, use_cache=False", 1, generate(False)),
        (f"forward_with_cache x{args.rows}, tuple cache", args.rows, decode(False)),
        (f"forward_with_cache x{args.rows}, StaticKVCache", args.rows, decode(True)),
    ]
    print(f"torch {torch.__version__}, {args.threads} thread(s), {n} new tokens, best of {args.repeats}")
    for name, batch, run in rows:
        seconds = _best_seconds(run, args.repeats)
        print(f"{name:40s} {batch * n / seconds:8.0f} tok/s  ({1000 * seconds / n:.2f} ms/step)")


if __name__ == "__main__":
    main()
