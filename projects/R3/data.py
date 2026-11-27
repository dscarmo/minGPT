"""TinyStories packed either with the GPT-2 tokenizer or as raw bytes.

The byte vocabulary is the 255 ids 0..254. Each id is that byte. There is
no unknown id. Valid UTF-8 never emits byte 255, so every story maps onto
the vocabulary. A story that does not already end in a newline gets one,
which keeps documents apart without adding a special token.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch
from dotenv import load_dotenv
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[2]
TOKENIZER_NAME = "openai-community/gpt2"
BYTE_TOKENIZER = "byte255"
BYTE_VOCAB = 255
DATASET_NAME = "roneneldan/TinyStories"


def load_hf_token() -> str:
    load_dotenv(REPO_ROOT / ".env")
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise SystemExit(f"HF_TOKEN is missing. Expected it in {REPO_ROOT / '.env'}.")
    return token


def cache_tag(max_stories: int | None, kind: str = "gpt2") -> str:
    base = "full" if max_stories is None else f"n{max_stories}"
    if kind == "byte255":
        return f"byte255_{base}"
    return base


class TokenDataset(Dataset):
    def __init__(self, path: Path, block_size: int, dtype=np.uint16):
        self.path = str(path)
        self.block_size = block_size
        self.dtype = np.dtype(dtype)
        self.n = Path(path).stat().st_size // self.dtype.itemsize
        self._data = None

    def __len__(self) -> int:
        return max(0, (self.n - 1) // self.block_size)

    def _array(self):
        if self._data is None:
            self._data = np.memmap(self.path, dtype=self.dtype, mode="r")
        return self._data

    def __getitem__(self, idx: int):
        start = idx * self.block_size
        chunk = np.array(self._array()[start:start + self.block_size + 1], dtype=np.int64)
        return torch.from_numpy(chunk[:-1]), torch.from_numpy(chunk[1:])

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_data"] = None
        return state


def _bin_paths(data_dir: Path, split: str, tag: str) -> tuple[Path, Path]:
    return data_dir / f"{split}_{tag}.bin", data_dir / f"{split}_{tag}.json"


def _cache_ready(data_dir: Path, split: str, tag: str, max_stories: int | None, tokenizer: str, dtype: str) -> bool:
    bin_path, meta_path = _bin_paths(data_dir, split, tag)
    if not bin_path.exists() or not meta_path.exists():
        return False
    meta = json.loads(meta_path.read_text())
    return (
        meta.get("tokenizer") == tokenizer
        and meta.get("max_stories") == max_stories
        and meta.get("n_tokens", 0) > 0
        and meta.get("dtype", "uint16") == dtype
    )


def _write_tokens(texts, tokenizer, eos: int, bin_path: Path, batch_size: int = 512) -> tuple[int, int]:
    """Pack documents into a uint16 file, appending the GPT-2 end-of-text id."""
    n_tokens = 0
    n_stories = 0
    batch: list[str] = []
    with bin_path.open("wb") as handle:
        def flush() -> None:
            nonlocal n_tokens, n_stories
            rows = tokenizer(batch, add_special_tokens=False)["input_ids"]
            for row in rows:
                if not row:
                    continue
                encoded = np.asarray(row + [eos], dtype=np.uint16)
                encoded.tofile(handle)
                n_tokens += int(encoded.size)
                n_stories += 1

        for text in texts:
            batch.append(text)
            if len(batch) >= batch_size:
                flush()
                batch.clear()
        if batch:
            flush()
    return n_tokens, n_stories


def _encode_story(text: str) -> bytes:
    """UTF-8 bytes of one story, with a trailing newline so the next story does not stick to it."""
    raw = text.encode("utf-8")
    if not raw:
        return b""
    if 255 in raw:
        raise RuntimeError(
            "a story encoded to byte 255, which is outside the 255-byte vocabulary; there is no unknown token"
        )
    if raw[-1] != 10:
        raw += b"\n"
    return raw


def _write_bytes(texts, bin_path: Path) -> tuple[int, int]:
    n_tokens = 0
    n_stories = 0
    buf = bytearray()
    with bin_path.open("wb") as handle:
        def flush() -> None:
            if buf:
                handle.write(buf)
                buf.clear()

        for text in texts:
            raw = _encode_story(text)
            if not raw:
                continue
            buf += raw
            n_tokens += len(raw)
            n_stories += 1
            if n_stories % 100_000 == 0:
                flush()
                print(f"  {n_stories:,} stories, {n_tokens:,} bytes", flush=True)
            elif len(buf) >= 8_000_000:
                flush()
        flush()
    return n_tokens, n_stories


def _prepare_byte255(data_dir: Path, max_stories: int | None) -> str:
    """Pack TinyStories as uint8 bytes. Does not touch the GPT-2 `full` cache."""
    data_dir.mkdir(parents=True, exist_ok=True)
    tag = cache_tag(max_stories, "byte255")
    ready = all(
        _cache_ready(data_dir, split, tag, max_stories, BYTE_TOKENIZER, "uint8")
        for split in ("train", "val")
    )
    if ready:
        print(f"using cached tokens in {data_dir} ({tag})")
        return tag

    from datasets import load_dataset

    token = load_hf_token()
    split_names = {"train": "train", "val": "validation"}
    for split, hf_split in split_names.items():
        bin_path, meta_path = _bin_paths(data_dir, split, tag)
        print(f"loading {DATASET_NAME} {hf_split} as bytes")
        ds = load_dataset(DATASET_NAME, split=hf_split, token=token)
        if max_stories is not None:
            ds = ds.select(range(min(max_stories, len(ds))))
        n_tokens, n_stories = _write_bytes((row["text"] for row in ds), bin_path)
        print(f"{split}: {n_stories:,} stories, {n_tokens:,} bytes -> {bin_path.name}")
        meta_path.write_text(json.dumps({
            "tokenizer": BYTE_TOKENIZER,
            "vocab_size": BYTE_VOCAB,
            "dtype": "uint8",
            "eos": None,
            "n_tokens": n_tokens,
            "max_stories": max_stories,
            "n_stories": n_stories,
        }))
    return tag


def prepare(data_dir: Path, max_stories: int | None = None, kind: str = "gpt2") -> str:
    """Pack TinyStories and return the cache tag. `byte255` writes its own files."""
    if kind == "byte255":
        return _prepare_byte255(data_dir, max_stories)
    if kind != "gpt2":
        raise ValueError(f"unknown tokenizer kind {kind}")
    data_dir.mkdir(parents=True, exist_ok=True)
    tag = cache_tag(max_stories)
    if all(_cache_ready(data_dir, split, tag, max_stories, TOKENIZER_NAME, "uint16") for split in ("train", "val")):
        print(f"using cached tokens in {data_dir} ({tag})")
        return tag

    from datasets import load_dataset
    from transformers import GPT2TokenizerFast

    token = load_hf_token()
    tokenizer = GPT2TokenizerFast.from_pretrained(TOKENIZER_NAME, token=token)
    tokenizer.model_max_length = 10**9
    eos = tokenizer.eos_token_id
    if tokenizer.vocab_size != 50257 or eos is None:
        raise RuntimeError(f"unexpected GPT-2 tokenizer: vocab={tokenizer.vocab_size} eos={eos}")

    split_names = {"train": "train", "val": "validation"}
    for split, hf_split in split_names.items():
        bin_path, meta_path = _bin_paths(data_dir, split, tag)
        print(f"loading {DATASET_NAME} {hf_split}")
        ds = load_dataset(DATASET_NAME, split=hf_split, token=token)
        if max_stories is not None:
            ds = ds.select(range(min(max_stories, len(ds))))

        n_tokens, n_stories = _write_tokens((row["text"] for row in ds), tokenizer, eos, bin_path)
        print(f"{split}: {n_stories:,} stories, {n_tokens:,} tokens -> {bin_path.name}")
        meta_path.write_text(json.dumps({
            "tokenizer": TOKENIZER_NAME,
            "eos": eos,
            "n_tokens": n_tokens,
            "max_stories": max_stories,
            "n_stories": n_stories,
        }))
    return tag


def make_loaders(data_dir: Path, tag: str, block_size: int, batch_size: int, num_workers: int):
    import lightning as L

    meta = json.loads((data_dir / f"train_{tag}.json").read_text())
    dtype = np.uint8 if meta.get("dtype") == "uint8" else np.uint16

    class TinyStoriesData(L.LightningDataModule):
        def setup(self, stage=None):
            self.train_ds = TokenDataset(data_dir / f"train_{tag}.bin", block_size, dtype)
            self.val_ds = TokenDataset(data_dir / f"val_{tag}.bin", block_size, dtype)
            if len(self.train_ds) < 1 or len(self.val_ds) < 1:
                raise RuntimeError(
                    f"not enough tokens for block size {block_size}. "
                    "Raise --max-stories or use the full TinyStories cache."
                )

        def train_dataloader(self):
            return _loader(self.train_ds, shuffle=True, drop_last=True)

        def val_dataloader(self):
            return _loader(self.val_ds, shuffle=False, drop_last=False)

    def _loader(dataset, shuffle: bool, drop_last: bool):
        if drop_last and len(dataset) < batch_size:
            raise RuntimeError(
                f"train set has {len(dataset)} blocks but batch size is {batch_size}. "
                "Lower --batch-size or raise --max-stories."
            )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=drop_last,
            persistent_workers=num_workers > 0,
        )

    return TinyStoriesData()
