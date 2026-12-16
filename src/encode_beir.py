"""
encode_beir.py

Downloads standard BEIR retrieval datasets directly from the official UKP
TU Darmstadt archive (plain JSONL + TSV inside ZIP, zero fragile Hugging Face
dataset scripts) and encodes corpus + queries once with a native Matryoshka
embedding model (default: nomic-ai/nomic-embed-text-v1.5), caching contiguous
float32 `.npy` arrays to `data/<dataset>/`.

All subsequent experiments run purely on cached `.npy` arrays in seconds on CPU.
"""

from __future__ import annotations

import argparse
import io
import json
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

BEIR_BASE_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"
SUPPORTED_DATASETS = ("nfcorpus", "scifact", "fiqa", "arguana", "quora")


def download_and_extract_beir(name: str, raw_root: Path) -> Path:
    """Download and unzip an official BEIR dataset if not already present."""
    ds_dir = raw_root / name
    if (ds_dir / "corpus.jsonl").exists() and (ds_dir / "queries.jsonl").exists():
        print(f"[{name}] Found cached raw BEIR files at {ds_dir}")
        return ds_dir

    raw_root.mkdir(parents=True, exist_ok=True)
    url = f"{BEIR_BASE_URL}/{name}.zip"
    print(f"[{name}] Downloading {url} ...")
    resp = requests.get(url, stream=True, timeout=120)
    resp.raise_for_status()

    buf = io.BytesIO()
    total = 0
    for chunk in resp.iter_content(chunk_size=1 << 20):
        if chunk:
            buf.write(chunk)
            total += len(chunk)
    print(f"[{name}] Downloaded {total / 1e6:.1f} MB. Extracting...")
    buf.seek(0)
    with zipfile.ZipFile(buf) as zf:
        zf.extractall(raw_root)

    if not (ds_dir / "corpus.jsonl").exists():
        raise FileNotFoundError(f"Expected {ds_dir / 'corpus.jsonl'} after unzip.")
    return ds_dir


def load_beir_raw(ds_dir: Path, max_docs: int = 0) -> Tuple[List[str], List[str], List[str], List[str], Dict[str, Dict[str, float]], Dict[str, str]]:
    """
    Load corpus texts, queries that have qrels across train/dev/test, qrels dict,
    and per-query split label ('train', 'dev', 'test').
    """
    qrels: Dict[str, Dict[str, float]] = {}
    q_split: Dict[str, str] = {}

    qrels_dir = ds_dir / "qrels"
    for split in ("train", "dev", "test"):
        tsv = qrels_dir / f"{split}.tsv"
        if not tsv.exists():
            continue
        with tsv.open("r", encoding="utf-8") as f:
            header = f.readline()
            _ = header
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 3:
                    continue
                qid, doc_id, score_s = parts[0], parts[1], parts[2]
                score = float(score_s)
                if score <= 0.0:
                    continue
                qrels.setdefault(qid, {})[doc_id] = score
                # Prefer official 'test' tag if a query appears in multiple files
                if qid not in q_split or split == "test":
                    q_split[qid] = split

    doc_ids: List[str] = []
    doc_texts: List[str] = []
    with (ds_dir / "corpus.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            did = str(obj["_id"])
            title = str(obj.get("title", "")).strip()
            text = str(obj.get("text", "")).strip()
            combined = f"{title}. {text}".strip(". ").strip() if title else text
            doc_ids.append(did)
            doc_texts.append(combined)
            if max_docs > 0 and len(doc_ids) >= max_docs:
                break

    doc_id_set = set(doc_ids)

    query_ids: List[str] = []
    query_texts: List[str] = []
    filtered_qrels: Dict[str, Dict[str, float]] = {}
    filtered_splits: Dict[str, str] = {}

    with (ds_dir / "queries.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            qid = str(obj["_id"])
            if qid not in qrels:
                continue
            rel_in_corpus = {d: s for d, s in qrels[qid].items() if d in doc_id_set}
            if not rel_in_corpus:
                continue
            query_ids.append(qid)
            query_texts.append(str(obj.get("text", "")).strip())
            filtered_qrels[qid] = rel_in_corpus
            filtered_splits[qid] = q_split.get(qid, "test")

    return doc_ids, doc_texts, query_ids, query_texts, filtered_qrels, filtered_splits


def _compat_get_extended_attention_mask(self, attention_mask, input_shape, device=None, dtype=None):
    """Transformers 4.x compatibility helper for NomicBertModel under transformers >= 5."""
    import torch

    if dtype is None:
        dtype = self.dtype
    if attention_mask is None:
        attention_mask = torch.ones(input_shape, device=device or self.device)
    if attention_mask.dim() == 3:
        extended = attention_mask[:, None, :, :]
    elif attention_mask.dim() == 2:
        extended = attention_mask[:, None, None, :]
    else:
        raise ValueError(f"Unexpected attention_mask shape: {attention_mask.shape}")
    extended = extended.to(dtype=dtype)
    return (1.0 - extended) * torch.finfo(dtype).min


def load_matryoshka_model(model_name: str, max_seq_length: int = 256):
    """Load SentenceTransformer once on CPU (with transformers>=5 compat patch if needed)."""
    import os
    import types
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(min(12, os.cpu_count() or 8))
    model = SentenceTransformer(model_name, trust_remote_code=True, device="cpu")
    model.max_seq_length = max_seq_length

    # Patch legacy get_extended_attention_mask on trust_remote_code models (e.g. NomicBertModel)
    first_mod = model[0]
    auto_model = getattr(first_mod, "auto_model", None) or getattr(first_mod, "model", None)
    if auto_model is not None and not hasattr(auto_model, "get_extended_attention_mask"):
        auto_model.get_extended_attention_mask = types.MethodType(
            _compat_get_extended_attention_mask, auto_model
        )
    return model


def encode_texts_matryoshka(
    texts: List[str],
    model,
    model_name: str,
    prefix: str,
    batch_size: int = 64,
    checkpoint_path: Path | None = None,
    chunk_size: int = 1024,
) -> np.ndarray:
    """
    Encode texts on CPU with a native Matryoshka sentence-transformers model.
    Supports chunked resume via `checkpoint_path` so laptop sleep/restart never
    loses completed encoding work.
    Applies Nomic's official LayerNorm -> L2-normalize sequence when using
    nomic-embed-text-v1.5 so all prefix slices (64..768) preserve exact MRL geometry.
    Returns contiguous float32 matrix of shape (len(texts), D).
    """
    import torch.nn.functional as F

    prefixed = [f"{prefix}{t}" for t in texts] if prefix else texts
    n_total = len(prefixed)

    completed_chunks: List[np.ndarray] = []
    start_idx = 0
    if checkpoint_path is not None and checkpoint_path.exists():
        prev = np.load(checkpoint_path)
        if prev.ndim == 2 and prev.shape[0] <= n_total:
            completed_chunks.append(prev)
            start_idx = int(prev.shape[0])
            print(f"  Resuming from checkpoint {checkpoint_path.name}: {start_idx}/{n_total} texts done.")

    t0 = time.perf_counter()
    for pos in range(start_idx, n_total, chunk_size):
        sub = prefixed[pos : pos + chunk_size]
        raw = model.encode(
            sub,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_tensor=True,
            normalize_embeddings=False,
        )
        if "nomic" in model_name.lower():
            raw = F.layer_norm(raw, normalized_shape=(raw.shape[1],))
        emb_chunk = F.normalize(raw, p=2, dim=1).cpu().numpy().astype(np.float32)
        completed_chunks.append(emb_chunk)
        if checkpoint_path is not None and pos + len(sub) < n_total:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(checkpoint_path, np.vstack(completed_chunks))
            print(f"  Checkpointed {pos + len(sub)}/{n_total} texts -> {checkpoint_path.name}")

    embs = np.ascontiguousarray(np.vstack(completed_chunks), dtype=np.float32)
    if checkpoint_path is not None and checkpoint_path.exists():
        checkpoint_path.unlink(missing_ok=True)

    dt = time.perf_counter() - t0
    done_now = n_total - start_idx
    if done_now > 0:
        print(f"  Encoded {done_now} texts -> total shape={embs.shape} in {dt:.1f}s ({done_now/max(dt,1e-6):.1f} texts/s)")
    return embs


def process_dataset(
    name: str,
    model,
    model_name: str,
    batch_size: int,
    max_seq_length: int,
    max_docs: int,
    overwrite: bool,
) -> None:
    out_dir = DATA_DIR / name
    if not overwrite and (out_dir / "docs.npy").exists() and (out_dir / "queries.npy").exists():
        print(f"[{name}] Cached embeddings already exist at {out_dir} (use --overwrite to rebuild).")
        return

    raw_dir = download_and_extract_beir(name, DATA_DIR / "raw_beir")
    doc_ids, doc_texts, query_ids, query_texts, qrels, splits = load_beir_raw(raw_dir, max_docs=max_docs)
    print(
        f"[{name}] Loaded {len(doc_ids)} docs, {len(query_ids)} queries "
        f"(test={sum(v=='test' for v in splits.values())}, "
        f"dev={sum(v=='dev' for v in splits.values())}, "
        f"train={sum(v=='train' for v in splits.values())})"
    )

    is_nomic = "nomic" in model_name.lower()
    doc_prefix = "search_document: " if is_nomic else ""
    query_prefix = "search_query: " if is_nomic else ""

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{name}] Encoding documents with {model_name} (max_seq_length={max_seq_length})...")
    docs_emb = encode_texts_matryoshka(
        doc_texts,
        model,
        model_name,
        prefix=doc_prefix,
        batch_size=batch_size,
        checkpoint_path=out_dir / "docs_partial.npy",
    )
    print(f"[{name}] Encoding queries with {model_name}...")
    queries_emb = encode_texts_matryoshka(
        query_texts,
        model,
        model_name,
        prefix=query_prefix,
        batch_size=batch_size,
        checkpoint_path=out_dir / "queries_partial.npy",
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "docs.npy", docs_emb)
    np.save(out_dir / "queries.npy", queries_emb)
    (out_dir / "doc_ids.json").write_text(json.dumps(doc_ids), encoding="utf-8")
    (out_dir / "query_ids.json").write_text(json.dumps(query_ids), encoding="utf-8")
    (out_dir / "qrels.json").write_text(json.dumps(qrels), encoding="utf-8")
    (out_dir / "query_splits.json").write_text(json.dumps(splits), encoding="utf-8")
    meta = {
        "dataset": name,
        "model": model_name,
        "n_docs": len(doc_ids),
        "n_queries": len(query_ids),
        "dim": int(docs_emb.shape[1]),
        "max_seq_length": max_seq_length,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[{name}] Saved cached embeddings & metadata to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and encode BEIR datasets with Matryoshka embeddings.")
    parser.add_argument("--datasets", nargs="+", default=["nfcorpus", "scifact", "fiqa"], choices=SUPPORTED_DATASETS)
    parser.add_argument("--model", default="nomic-ai/nomic-embed-text-v1.5")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--max-docs", type=int, default=0, help="Optional cap for smoke testing (0 = full corpus)")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    model = load_matryoshka_model(args.model, max_seq_length=args.max_seq_length)
    for ds in args.datasets:
        process_dataset(
            name=ds,
            model=model,
            model_name=args.model,
            batch_size=args.batch_size,
            max_seq_length=args.max_seq_length,
            max_docs=args.max_docs,
            overwrite=args.overwrite,
        )


if __name__ == "__main__":
    main()
