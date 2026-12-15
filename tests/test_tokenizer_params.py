"""Tests for NNTokenizerParams — the HF-tokenizer-wrapping params class.

Covers:
  * train_bpe helper produces a Tokenizer with the expected vocab size.
  * NNTokenizerParams serializes via tokenizer.save / from_file and
    round-trips a known encoding.
  * state() shape (single `path` key) per the LM-path tokenizer contract.
"""

from __future__ import annotations

import os

import pytest

pytest.importorskip("tokenizers")

from tokenizers import Tokenizer  # noqa: E402

from nnx.nn.params.nn_tokenizer_params import NNTokenizerParams, train_bpe  # noqa: E402


def _tiny_corpus() -> list[str]:
    return [
        "hello world",
        "the quick brown fox",
        "world peace and love",
        "fox jumps over the lazy dog",
        "the cat sat on the mat",
    ]


def test_train_bpe_produces_tokenizer_with_target_vocab(tmp_path):
    corpus_file = tmp_path / "corpus.txt"
    corpus_file.write_text("\n".join(_tiny_corpus()))
    tk = train_bpe(files=[str(corpus_file)], vocab_size=64, special_tokens=["<pad>", "<bos>", "<eos>"])
    assert isinstance(tk, Tokenizer)
    # With such a small corpus we may not hit the full 64; just check bounds.
    assert tk.get_vocab_size() <= 64
    assert tk.get_vocab_size() >= 3  # at least the 3 special tokens


def test_tokenizer_params_state_returns_path(tmp_path):
    tokenizer_path = tmp_path / "tok.json"
    tk = train_bpe(files=None, vocab_size=64, texts=_tiny_corpus(), special_tokens=["<pad>", "<bos>", "<eos>"])
    params = NNTokenizerParams.of(tokenizer=tk, path=str(tokenizer_path))
    s = params.state()
    assert "path" in s
    assert s["path"] == str(tokenizer_path)
    assert os.path.isfile(tokenizer_path), "save side-effect must persist the tokenizer to disk"


def test_tokenizer_params_round_trips_encoding(tmp_path):
    """State → from_state → encode must produce the same ids as the
    original tokenizer. This is the load path that NNRun.load takes."""
    tokenizer_path = tmp_path / "tok.json"
    tk = train_bpe(files=None, vocab_size=64, texts=_tiny_corpus(), special_tokens=["<pad>", "<bos>", "<eos>"])
    obj = NNTokenizerParams.of(tokenizer=tk, path=str(tokenizer_path))
    rt = NNTokenizerParams.from_state(obj.state())
    text = "the quick fox"
    ids_orig = obj.encode(text)
    ids_rt = rt.encode(text)
    assert ids_orig == ids_rt
    # And decode round-trips too.
    assert obj.decode(ids_orig) == rt.decode(ids_rt)


def test_tokenizer_params_vocab_size_property(tmp_path):
    tokenizer_path = tmp_path / "tok.json"
    tk = train_bpe(files=None, vocab_size=128, texts=_tiny_corpus(), special_tokens=["<pad>", "<bos>", "<eos>"])
    obj = NNTokenizerParams.of(tokenizer=tk, path=str(tokenizer_path))
    assert obj.vocab_size == tk.get_vocab_size()
    assert obj.vocab_size > 0


def test_tokenizer_params_encode_decode_roundtrip(tmp_path):
    tokenizer_path = tmp_path / "tok.json"
    tk = train_bpe(files=None, vocab_size=128, texts=_tiny_corpus(), special_tokens=["<pad>", "<bos>", "<eos>"])
    obj = NNTokenizerParams.of(tokenizer=tk, path=str(tokenizer_path))
    # Use words that appear multiple times in the corpus so BPE actually
    # learns merges for them. "the" and "world" both repeat.
    text = "the world"
    ids = obj.encode(text)
    assert len(ids) > 0
    decoded = obj.decode(ids)
    # BPE decoding may not preserve whitespace exactly; check the
    # well-merged words round-trip.
    assert "the" in decoded
    assert "world" in decoded


def test_tokenizer_params_from_state_loads_from_disk(tmp_path):
    tokenizer_path = tmp_path / "tok.json"
    tk = train_bpe(files=None, vocab_size=64, texts=_tiny_corpus())
    # Write directly via the underlying tokenizer.save and load via state-only.
    tk.save(str(tokenizer_path))
    loaded = NNTokenizerParams.from_state({"path": str(tokenizer_path)})
    assert loaded.vocab_size == tk.get_vocab_size()


def test_of_creates_parent_directories(tmp_path):
    """NNTokenizerParams.of("artifacts/tok.json") from a fresh cwd
    previously failed with a cryptic Rust-side 'No such file or
    directory' — parity with write_gguf / export_ollama_modelfile."""
    tk = train_bpe(files=None, vocab_size=64, texts=_tiny_corpus(), special_tokens=["<pad>", "<bos>", "<eos>"])
    nested = tmp_path / "deep" / "nested" / "tok.json"
    params = NNTokenizerParams.of(tokenizer=tk, path=str(nested))
    assert nested.exists()
    assert params.path == str(nested)


def test_train_bpe_keeps_an_unknown_token_for_unseen_characters():
    """special_tokens without "<unk>" used to build a tokenizer that raised
    on any unseen character; the unk token is appended after them."""
    pytest.importorskip("tokenizers")
    from nnx.nn.params.nn_tokenizer_params import train_bpe

    tk = train_bpe(texts=["hello world"] * 20, vocab_size=60, special_tokens=["<pad>", "<eos>"])
    assert tk.token_to_id("<pad>") == 0 and tk.token_to_id("<unk>") is not None
    assert tk.token_to_id("<unk>") in tk.encode("hello zzq!").ids  # an unseen character encodes as <unk>


class _RecordingTokenizer:
    """Stands in for a Tokenizer in NNTokenizerParams.of, which only calls save(path): records the path it was
    given and writes the real tokenizer there, or fails after a partial write."""

    def __init__(self, tokenizer, fail: bool = False):
        self.tokenizer, self.fail, self.paths = tokenizer, fail, []

    def save(self, path):
        self.paths.append(path)
        if self.fail:
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("trunc")
            raise RuntimeError("disk full")
        self.tokenizer.save(path)


def test_of_writes_through_a_unique_flushed_partial_file(tmp_path, monkeypatch):
    import nnx._atomic_io as atomic_io

    flushed = []
    real_fsync_file = atomic_io.fsync_file
    monkeypatch.setattr(atomic_io, "fsync_file", lambda path: flushed.append(path) or real_fsync_file(path))
    tk = train_bpe(files=None, vocab_size=64, texts=_tiny_corpus())
    recording = _RecordingTokenizer(tk)
    target = tmp_path / "tok.json"
    NNTokenizerParams.of(tokenizer=recording, path=str(target))
    written = os.path.basename(recording.paths[0])
    assert written.startswith(".tok.json.") and written.endswith(".partial")
    assert flushed == recording.paths  # flushed before the rename
    assert sorted(os.listdir(tmp_path)) == ["tok.json"]
    assert NNTokenizerParams.from_state({"path": str(target)}).vocab_size == tk.get_vocab_size()


def test_of_leaves_a_file_named_like_the_old_temporary_alone(tmp_path):
    (tmp_path / "tok.json.tmp").write_text("someone else's", encoding="utf-8")
    tk = train_bpe(files=None, vocab_size=64, texts=_tiny_corpus())
    NNTokenizerParams.of(tokenizer=tk, path=str(tmp_path / "tok.json"))
    assert (tmp_path / "tok.json.tmp").read_text(encoding="utf-8") == "someone else's"


def test_a_failed_save_keeps_the_previous_tokenizer_and_leaves_no_partial(tmp_path):
    tk = train_bpe(files=None, vocab_size=64, texts=_tiny_corpus())
    target = tmp_path / "tok.json"
    NNTokenizerParams.of(tokenizer=tk, path=str(target))
    previous = target.read_bytes()
    with pytest.raises(RuntimeError, match="disk full"):
        NNTokenizerParams.of(tokenizer=_RecordingTokenizer(tk, fail=True), path=str(target))
    assert target.read_bytes() == previous
    assert sorted(os.listdir(tmp_path)) == ["tok.json"]
