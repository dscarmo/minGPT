"""TinyStories packed with the GPT-2 tokenizer."""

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
DATASET_NAME = "roneneldan/TinyStories"


def load_hf_token() -> str:
    load_dotenv(REPO_ROOT / ".env")
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise SystemExit(f"HF_TOKEN is missing. Expected it in {REPO_ROOT / '.env'}.")
    return token


def cache_tag(max_stories: int | None) -> str:
    return "full" if max_stories is None else f"n{max_stories}"


class TokenDataset(Dataset):
    def __init__(self, path: Path, block_size: int):
        self.path = str(path)
        self.block_size = block_size
        self.n = Path(path).stat().st_size // np.dtype(np.uint16).itemsize
        self._data = None

    def __len__(self) -> int:
        return max(0, (self.n - 1) // self.block_size)

    def _array(self):
        if self._data is None:
            self._data = np.memmap(self.path, dtype=np.uint16, mode="r")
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


def _cache_ready(data_dir: Path, split: str, tag: str, max_stories: int | None) -> bool:
    bin_path, meta_path = _bin_paths(data_dir, split, tag)
    if not bin_path.exists() or not meta_path.exists():
        return False
    meta = json.loads(meta_path.read_text())
    return meta.get("tokenizer") == TOKENIZER_NAME and meta.get("max_stories") == max_stories and meta.get("n_tokens", 0) > 0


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


def prepare(data_dir: Path, max_stories: int | None = None) -> str:
    """Tokenize TinyStories and pack stories into uint16 bins. Returns the cache tag."""
    data_dir.mkdir(parents=True, exist_ok=True)
    tag = cache_tag(max_stories)
    if all(_cache_ready(data_dir, split, tag, max_stories) for split in ("train", "val")):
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

    class TinyStoriesData(L.LightningDataModule):
        def setup(self, stage=None):
            self.train_ds = TokenDataset(data_dir / f"train_{tag}.bin", block_size)
            self.val_ds = TokenDataset(data_dir / f"val_{tag}.bin", block_size)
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
