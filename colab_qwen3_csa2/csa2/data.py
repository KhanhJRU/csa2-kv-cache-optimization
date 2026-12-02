"""Deterministic, non-overlapping token blocks from public Hugging Face corpora.

Training defaults to FineWeb-Edu (educational web text, far more diverse than
WikiText and large enough for millions of training tokens). Evaluation uses the
held-out WikiText-103 test split and PG-19 test books for long contexts.
"""

import os
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from datasets import load_dataset


# Every corpus is read straight from its parquet files: resolving a whole repo
# issues one metadata request per file, the step that fails on unstable links.
# FineWeb-Edu uses one ~2.1 GB shard of sample-10BT (~0.7B tokens).
_HF = "hf://datasets/"
_WIKI = _HF + "Salesforce/wikitext/wikitext-103-raw-v1/"
FILES = {
    ("fineweb-edu", "train"): _HF + "HuggingFaceFW/fineweb-edu/sample/10BT/000_00000.parquet",
    ("wikitext", "train"): [_WIKI + "train-00000-of-00002.parquet", _WIKI + "train-00001-of-00002.parquet"],
    ("wikitext", "validation"): _WIKI + "validation-00000-of-00001.parquet",
    ("wikitext", "test"): _WIKI + "test-00000-of-00001.parquet",
    ("pg19", "test"): _HF + "emozilla/pg19-test/data/test-00000-of-00001-29a571947c0b5ccc.parquet",
}
# name -> (public dataset id, config, text field, documents are independent)
SOURCES = {
    "fineweb-edu": ("HuggingFaceFW/fineweb-edu", "sample-10BT", "text", True),
    "wikitext": ("Salesforce/wikitext", "wikitext-103-raw-v1", "text", False),
    "pg19": ("emozilla/pg19-test", None, "text", True),
}
DATASET_ID = SOURCES["wikitext"][0]
DATASET_CONFIG = SOURCES["wikitext"][1]


def _local_or_remote(files):
    """Prefer copies under $CSA2_DATA_DIR/<repo path> (e.g. cached on Google Drive)."""
    root = os.environ.get("CSA2_DATA_DIR")
    if isinstance(files, list):
        return [_local_or_remote(f) for f in files]
    if root:
        local = Path(root) / files.removeprefix(_HF)
        if local.is_file():
            return str(local)
    return files


def _texts(source, split, batch_rows=128):
    """Yield lists of strings. Documents end with an EOS marker added by the caller."""
    dataset_id, config, field, documents = SOURCES[source]
    if (source, split) not in FILES:
        raise ValueError(f"No {split} split configured for {source}.")
    rows = load_dataset("parquet", data_files={split: _local_or_remote(FILES[source, split])},
                        split=split, streaming=True)
    batch = []
    for row in rows:
        # WikiText rows already include line breaks. Blank rows separate paragraphs.
        batch.append(row[field] if documents else (row[field] or "\n"))
        if len(batch) == batch_rows:
            yield batch
            batch = []
    if batch:
        yield batch


def stream_blocks(tokenizer, source, split, length, limit, *, per_document=False, skip_tokens=0):
    """Return `limit` blocks of `length` tokens.

    Concatenated mode joins documents with EOS and cuts contiguous blocks.
    per_document mode takes at most one block per long document (PG-19 books),
    starting after `skip_tokens` to pass the title page.
    """
    if length < 1 or limit < 1:
        raise ValueError("Block length and count must be positive.")
    documents = SOURCES[source][3]
    eos = [tokenizer.eos_token_id] if documents and tokenizer.eos_token_id is not None else []
    blocks, pending = [], []
    for batch in _texts(source, split, 8 if per_document else 128):
        if documents:
            encoded = tokenizer(batch, add_special_tokens=False, verbose=False)["input_ids"]
        else:
            encoded = [tokenizer("".join(batch), add_special_tokens=False, verbose=False)["input_ids"]]
        for ids in encoded:
            if per_document:
                if len(ids) >= skip_tokens + length:
                    blocks.append(torch.tensor(ids[skip_tokens:skip_tokens + length], dtype=torch.long))
                    if len(blocks) == limit:
                        return blocks
                continue
            pending.extend(ids + eos)
        end = len(pending) - len(pending) % length
        for start in range(0, end, length):
            blocks.append(torch.tensor(pending[start:start + length], dtype=torch.long))
            if len(blocks) == limit:
                return blocks
        del pending[:end]
    raise ValueError(f"{source}/{split} produced {len(blocks)} blocks of {length} tokens. "
                     f"Reduce the requested {limit} blocks or the sequence length.")


def token_blocks(tokenizer, split, length, limit, *, dataset_config=DATASET_CONFIG):
    """Backward-compatible WikiText reader."""
    if dataset_config != DATASET_CONFIG:
        raise ValueError(f"Only {DATASET_CONFIG} is configured.")
    return stream_blocks(tokenizer, "wikitext", split, length, limit)


def fingerprint(*splits):
    """Detect a change in tokenization, data order, or the remotely hosted corpus."""
    digest = sha256()
    for blocks in splits:
        digest.update(f"{len(blocks)}:{len(blocks[0])}\n".encode("ascii"))
        for block in blocks:
            digest.update(block.long().numpy().astype("<i8", copy=False).tobytes())
    return digest.hexdigest()


def _make_splits(tokenizer, settings):
    source = settings.dataset
    if source == "wikitext":
        train = stream_blocks(tokenizer, source, "train", settings.seq_len, settings.train_blocks)
        valid = stream_blocks(tokenizer, source, "validation", settings.seq_len, settings.val_blocks)
        return train, valid
    if source != "fineweb-edu":
        raise ValueError(f"Unsupported training corpus {source!r}.")
    # FineWeb-Edu has only a train split: the first blocks are held out for validation.
    blocks = stream_blocks(tokenizer, source, "train", settings.seq_len,
                           settings.val_blocks + settings.train_blocks)
    return blocks[settings.val_blocks:], blocks[:settings.val_blocks]


def training_blocks(run_dir, tokenizer_factory, settings, expected_hash=None):
    """Return (train, validation, SHA-256), loading exact saved tokens on resume.

    A new run tokenizes its requested splits once and stores them as int32 in
    data.pt next to the checkpoints, so a resumed Colab session skips streaming.
    """
    path = Path(run_dir) / "data.pt"
    if path.is_file():
        tensors = torch.load(path, map_location="cpu", weights_only=True)
        splits = []
        for key, count in (("train", settings.train_blocks), ("validation", settings.val_blocks)):
            batch = tensors.get(key) if isinstance(tensors, dict) else None
            if not isinstance(batch, torch.Tensor) or batch.shape != (count, settings.seq_len):
                raise ValueError(f"Invalid {key} token blocks in {path}. Delete it to rebuild.")
            splits.append(list(batch.long().unbind()))
        train, valid = splits
        data_id = fingerprint(train, valid)
        if expected_hash is not None and data_id != expected_hash:
            raise ValueError(f"Tokenized splits in {path} differ from the checkpoint.")
        return train, valid, data_id

    tokenizer = tokenizer_factory()
    train, valid = _make_splits(tokenizer, settings)
    data_id = fingerprint(train, valid)
    if expected_hash is not None and data_id != expected_hash:
        raise ValueError("Reconstructed tokenized splits differ from the checkpoint.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        torch.save({"train": torch.stack(train).int(), "validation": torch.stack(valid).int()}, temp_path)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)
    return train, valid, data_id
