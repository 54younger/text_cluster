from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


def compute_text_hash(text_items: list[str]) -> str:
    joined = "\0".join(text_items)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()


def load_embedding_cache(path: Path) -> dict | None:
    """Load embeddings cache from disk."""
    if not path.exists():
        return None
    try:
        # Load numpy object file that contains a dict
        loaded = np.load(path, allow_pickle=True)
        if isinstance(loaded, np.ndarray):
            payload = loaded.item()  # Convert single-element array to dict
        else:
            payload = loaded
        
        if isinstance(payload, dict):
            return payload
    except Exception as e:
        print(f"Warning: Failed to load cache from {path}: {e}")
        return None
    return None


def save_embedding_cache(path: Path, payload: dict) -> None:
    """Save embeddings cache to disk, creating parent directory if needed."""
    # Create parent directory if it doesn't exist
    path.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        np.save(path, payload, allow_pickle=True)
    except Exception as e:
        print(f"Warning: Failed to save cache to {path}: {e}")


def encode_texts_with_cache(
    texts: list[str],
    *,
    model_name: str,
    text_column: str,
    cache_path: Path,
    batch_size: int = 32,
) -> np.ndarray:
    source_hash = compute_text_hash(texts)
    cached_payload = load_embedding_cache(cache_path)

    if cached_payload is not None:
        cache_ok = (
            cached_payload.get("model_name") == model_name
            and cached_payload.get("text_column") == text_column
            and cached_payload.get("source_hash") == source_hash
            and cached_payload.get("row_count") == len(texts)
        )
        if cache_ok:
            embeddings = cached_payload.get("embeddings")
            if embeddings is not None:
                return np.asarray(embeddings, dtype=np.float32)

    model = SentenceTransformer(model_name)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)

    cache_payload = {
        "model_name": model_name,
        "text_column": text_column,
        "source_hash": source_hash,
        "row_count": len(texts),
        "embeddings": embeddings,
    }
    save_embedding_cache(cache_path, cache_payload)
    return embeddings
