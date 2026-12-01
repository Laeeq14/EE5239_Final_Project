"""Dataset loading, caching, and tokenization for domain adaptation and forgetting eval."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset


@dataclass
class TokenWindowDataset(Dataset):
    """Fixed-length causal LM token blocks."""

    blocks: torch.Tensor  # shape (N, block_size), dtype=torch.long

    def __len__(self) -> int:
        return int(self.blocks.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ids = self.blocks[idx]
        return {"input_ids": ids, "labels": ids}


def _extract_text(row: dict[str, Any], text_field: str | None = None) -> str:
    if text_field and text_field in row and row[text_field]:
        return str(row[text_field])
    if "whole_func_string" in row and row["whole_func_string"]:
        return str(row["whole_func_string"])
    if "func_code_string" in row:
        doc = str(row.get("func_documentation_string") or "").strip()
        code = str(row.get("func_code_string") or "")
        return f'"""{doc}"""\n{code}' if doc else code
    for candidate in ("content", "text", "code", "abstract", "article", "body"):
        if candidate in row and row[candidate]:
            return str(row[candidate])
    raise KeyError(f"Could not infer text column from keys: {list(row.keys())}")


def _fetch_dataset_license(dataset_name: str) -> str:
    if dataset_name in ("synthetic", "local"):
        return "synthetic/local"
    try:
        from huggingface_hub import HfApi

        info = HfApi().dataset_info(dataset_name)
        card = info.card_data
        if card and getattr(card, "license", None):
            return str(card.license)
        for tag in info.tags or []:
            if tag.startswith("license:"):
                return tag.split(":", 1)[1]
    except Exception:
        pass
    return "unknown (check Hugging Face dataset card)"


def _load_hf_parquet_fallback(
    name: str,
    config: str | None,
    split: str,
    max_docs: int,
    text_field: str | None = None,
    data_dir: str | None = None,
) -> list[str]:
    """Stream parquet or jsonl rows directly via huggingface_hub + pyarrow."""
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq

    api = HfApi()
    repo_id = "Salesforce/wikitext" if name == "wikitext" else name

    def _find_files(revision: str | None = None) -> tuple[list[str], str]:
        files = api.list_repo_files(repo_id=repo_id, repo_type="dataset", revision=revision)
        prefix = f"{data_dir}/" if data_dir else (f"{config}/" if config else "")
        for ext in (".parquet", ".jsonl"):
            matched = [
                f
                for f in files
                if f.endswith(ext) and (not prefix or prefix in f) and (split in Path(f).name)
            ]
            if not matched:
                matched = [f for f in files if f.endswith(ext) and (not prefix or prefix in f)]
            if matched:
                return sorted(matched), ext
        return [], ""

    matched_files, ext = _find_files(revision=None)
    revision_used: str | None = None
    if not matched_files:
        try:
            matched_files, ext = _find_files(revision="refs/convert/parquet")
            if matched_files:
                revision_used = "refs/convert/parquet"
        except Exception:
            pass

    if not matched_files:
        raise RuntimeError(
            f"No parquet or jsonl files found for dataset '{repo_id}' (config={config}, split={split})."
        )

    texts: list[str] = []
    for rel_path in matched_files:
        local_file = hf_hub_download(
            repo_id=repo_id, filename=rel_path, repo_type="dataset", revision=revision_used
        )
        if ext == ".parquet":
            pf = pq.ParquetFile(local_file)
            for batch in pf.iter_batches(batch_size=512):
                for row in batch.to_pylist():
                    txt = _extract_text(row, text_field=text_field).strip()
                    if txt:
                        texts.append(txt)
                    if len(texts) >= max_docs:
                        return texts
        else:
            with Path(local_file).open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    txt = _extract_text(json.loads(line), text_field=text_field).strip()
                    if txt:
                        texts.append(txt)
                    if len(texts) >= max_docs:
                        return texts
    return texts


def _load_hf_texts(
    name: str,
    config: str | None,
    split: str,
    max_docs: int,
    text_field: str | None = None,
    data_dir: str | None = None,
) -> list[str]:
    try:
        from datasets import load_dataset
    except ImportError:
        return _load_hf_parquet_fallback(
            name=name,
            config=config,
            split=split,
            max_docs=max_docs,
            text_field=text_field,
            data_dir=data_dir,
        )

    kwargs: dict[str, Any] = {"split": split, "streaming": True}
    if data_dir:
        kwargs["data_dir"] = data_dir

    try:
        try:
            if config:
                ds = load_dataset(name, config, **kwargs)
            else:
                ds = load_dataset(name, **kwargs)
        except Exception:
            kwargs["streaming"] = False
            if config:
                ds = load_dataset(name, config, **kwargs)
            else:
                ds = load_dataset(name, **kwargs)
    except Exception:
        return _load_hf_parquet_fallback(
            name=name,
            config=config,
            split=split,
            max_docs=max_docs,
            text_field=text_field,
            data_dir=data_dir,
        )

    texts: list[str] = []
    for row in ds:
        txt = _extract_text(row, text_field=text_field).strip()
        if txt:
            texts.append(txt)
        if len(texts) >= max_docs:
            break
    return texts


def _make_synthetic_code_texts(num_docs: int, seed: int = 42) -> list[str]:
    """Deterministic synthetic Python snippets for offline smoke tests."""
    import random

    rng = random.Random(seed)
    templates = [
        'def compute_norm_{i}(vec, eps=1e-8):\n    """Compute smoothed L2 norm."""\n    return sum(x * x for x in vec) ** 0.5 + eps\n',
        'class Buffer_{i}:\n    def __init__(self, cap={k}):\n        self.items = []\n        self.cap = cap\n    def push(self, v):\n        if len(self.items) < self.cap:\n            self.items.append(v)\n',
        'def step_multiplier_{i}(mu, g, c={c}):\n    val = mu + c * g\n    return val if val > 0.0 else 0.0\n',
    ]
    docs: list[str] = []
    for i in range(num_docs):
        tpl = rng.choice(templates)
        docs.append(tpl.format(i=i, k=rng.randint(4, 64), c=round(rng.uniform(0.5, 5.0), 2)))
    return docs


def load_adaptation_datasets(
    tokenizer: Any,
    dataset_name: str,
    dataset_config: str | None = None,
    split: str = "train",
    num_docs: int = 5000,
    val_docs: int = 500,
    block_size: int = 256,
    seed: int = 42,
    text_field: str | None = None,
    data_dir: str | None = None,
    local_file: str | None = None,
    cache_dir: str | Path = "data_cache",
) -> tuple[TokenWindowDataset, TokenWindowDataset, dict[str, Any]]:
    """Load, tokenize, pack into fixed windows, and cache train/val adaptation datasets."""
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    key_obj = {
        "dataset_name": dataset_name,
        "dataset_config": dataset_config,
        "split": split,
        "num_docs": num_docs,
        "val_docs": val_docs,
        "block_size": block_size,
        "seed": seed,
        "text_field": text_field,
        "data_dir": data_dir,
        "local_file": local_file,
        "tokenizer": getattr(tokenizer, "name_or_path", "unknown"),
    }
    cache_key = hashlib.sha256(json.dumps(key_obj, sort_keys=True).encode()).hexdigest()[:16]
    cache_file = cache_root / f"adapt_{cache_key}.pt"
    manifest_file = cache_root / f"adapt_{cache_key}.json"

    if cache_file.exists() and manifest_file.exists():
        payload = torch.load(cache_file, map_location="cpu", weights_only=True)
        manifest = json.loads(manifest_file.read_text())
        return (
            TokenWindowDataset(payload["train_blocks"]),
            TokenWindowDataset(payload["val_blocks"]),
            manifest,
        )

    total_docs = num_docs + val_docs
    if dataset_name == "synthetic":
        docs = _make_synthetic_code_texts(total_docs, seed=seed)
    elif local_file is not None:
        p = Path(local_file)
        if p.suffix == ".jsonl":
            docs = []
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    docs.append(_extract_text(json.loads(line), text_field=text_field))
                    if len(docs) >= total_docs:
                        break
        else:
            raw = p.read_text(encoding="utf-8")
            docs = [chunk for chunk in raw.split("\n\n") if chunk.strip()][:total_docs]
    else:
        docs = _load_hf_texts(
            name=dataset_name,
            config=dataset_config,
            split=split,
            max_docs=total_docs,
            text_field=text_field,
            data_dir=data_dir,
        )

    import random

    rng = random.Random(seed)
    rng.shuffle(docs)
    val_split = docs[:val_docs]
    train_split = docs[val_docs : val_docs + num_docs]

    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 50256

    def _pack(doc_list: list[str]) -> tuple[torch.Tensor, int]:
        token_stream: list[int] = []
        orig_max_len = getattr(tokenizer, "model_max_length", None)
        if orig_max_len is not None:
            tokenizer.model_max_length = 10**9
        try:
            for doc in doc_list:
                ids = tokenizer.encode(doc, add_special_tokens=False)
                token_stream.extend(ids)
                token_stream.append(eos_id)
        finally:
            if orig_max_len is not None:
                tokenizer.model_max_length = orig_max_len
        n_blocks = len(token_stream) // block_size
        if n_blocks == 0:
            raise ValueError(
                f"Not enough tokens ({len(token_stream)}) to form even one block of size {block_size}."
            )
        trimmed = token_stream[: n_blocks * block_size]
        tensor = torch.tensor(trimmed, dtype=torch.long).view(n_blocks, block_size)
        return tensor, len(token_stream)

    train_blocks, train_tokens = _pack(train_split)
    val_blocks, val_tokens = _pack(val_split)

    manifest = {
        **key_obj,
        "actual_train_docs": len(train_split),
        "actual_val_docs": len(val_split),
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "train_windows": int(train_blocks.shape[0]),
        "val_windows": int(val_blocks.shape[0]),
        "license": _fetch_dataset_license(dataset_name),
    }
    torch.save({"train_blocks": train_blocks, "val_blocks": val_blocks}, cache_file)
    manifest_file.write_text(json.dumps(manifest, indent=2))
    return TokenWindowDataset(train_blocks), TokenWindowDataset(val_blocks), manifest


def load_wikitext_tokens(
    tokenizer: Any,
    dataset_name: str = "wikitext",
    dataset_config: str = "wikitext-2-raw-v1",
    split: str = "test",
    max_tokens: int | None = None,
    cache_dir: str | Path = "data_cache",
) -> torch.Tensor:
    """Load and concatenate WikiText tokens for sliding-window perplexity evaluation."""
    if dataset_name == "synthetic":
        text = " ".join(
            [
                "Language models learn statistical regularities across diverse corpora.",
                "Fine-tuning on a narrow domain shifts parameters away from pretraining.",
            ]
            * 128
        )
        ids = tokenizer.encode(text, add_special_tokens=False)
        if max_tokens is not None:
            ids = ids[:max_tokens]
        return torch.tensor(ids, dtype=torch.long)

    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    safe_cfg = (dataset_config or "default").replace("/", "_")
    cache_file = cache_root / f"wikitext_{safe_cfg}_{split}.pt"
    if cache_file.exists():
        tokens = torch.load(cache_file, map_location="cpu", weights_only=True)
    else:
        repo_name = "Salesforce/wikitext" if dataset_name == "wikitext" else dataset_name
        try:
            from datasets import load_dataset

            ds = load_dataset(repo_name, dataset_config, split=split)
            raw_texts = [t for t in ds["text"] if t and t.strip()]
        except Exception:
            raw_texts = _load_hf_parquet_fallback(
                name=repo_name,
                config=dataset_config,
                split=split,
                max_docs=1_000_000,
                text_field="text",
            )
        full_text = "\n\n".join(raw_texts)
        orig_max_len = getattr(tokenizer, "model_max_length", None)
        if orig_max_len is not None:
            tokenizer.model_max_length = 10**9
        try:
            ids = tokenizer.encode(full_text, add_special_tokens=False)
        finally:
            if orig_max_len is not None:
                tokenizer.model_max_length = orig_max_len
        tokens = torch.tensor(ids, dtype=torch.long)
        torch.save(tokens, cache_file)

    if max_tokens is not None and tokens.numel() > max_tokens:
        tokens = tokens[:max_tokens]
    return tokens


def load_lambada_examples(
    dataset_name: str = "EleutherAI/lambada_openai",
    split: str = "test",
    max_examples: int | None = 1000,
) -> list[str]:
    """Load LAMBADA passages (or synthetic passages for offline smoke tests)."""
    if dataset_name == "synthetic":
        base = [
            "Alice went to the store to buy some fresh bread",
            "The optimization algorithm converged quickly to the global minimum",
            "After reviewing the proofs carefully the student solved the problem",
        ]
        out = (base * ((max_examples or 12) // len(base) + 1))[: (max_examples or 12)]
        return out

    try:
        from datasets import load_dataset

        ds = load_dataset(dataset_name, split=split)
        raw_texts = [str(row["text"]).strip() for row in ds]
    except Exception:
        raw_texts = _load_hf_parquet_fallback(
            name=dataset_name,
            config=None,
            split=split,
            max_docs=max_examples or 10_000,
            text_field="text",
        )

    examples: list[str] = []
    for txt in raw_texts:
        if " " in txt:
            examples.append(txt)
        if max_examples is not None and len(examples) >= max_examples:
            break
    return examples
