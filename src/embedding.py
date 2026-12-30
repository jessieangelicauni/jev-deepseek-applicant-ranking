import os
import re
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np

_SPLITTER = re.compile(r"(?<=[.!])\s+|[\n|\u2022\u00b7;]+")


# Load the sentence-transformer model once and keep it, so later calls do not reload it.
@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer

    local_snapshot = os.getenv("CANDIDATE_RANKING_NOMIC_NATIVE_SNAPSHOT")
    if local_snapshot:
        return SentenceTransformer(local_snapshot, trust_remote_code=False, local_files_only=True)
    return SentenceTransformer(
        "nomic-ai/nomic-embed-text-v1.5",
        trust_remote_code=True,
        revision=os.getenv("CANDIDATE_RANKING_NOMIC_REVISION") or None,
    )


# Many threads cannot use the Nomic model at the same time: its rotary cache changes size while in
# use
# and raises "size of tensor a must match b". A lock lets only one thread encode at a time.
_ENCODE_LOCK = threading.Lock()


# Turn a list of texts into vectors (lists of numbers that stand for their meaning).
def _encode(items, prefix="search_document"):
    if items:
        prefixed = [f"{prefix}: {item}" for item in items]
        with _ENCODE_LOCK:
            return _model().encode(prefixed, normalize_embeddings=True)
    return np.zeros((0, 1), dtype="float32")


# Split the CV text into short sentences and phrases for the similarity search.
def split_text(text):
    sentences = []
    for piece in _SPLITTER.split(text):
        sentence = piece.strip().rstrip(".!")
        if sentence and not sentence.isdigit():
            sentences.append(sentence)
    return sentences


_SEGMENT = re.compile(r"[,;\u2022\u00b7|()\n:\[\]]+")
_WORD = re.compile(r"[A-Za-z0-9+#.\-/]+")


# List the phrases of a CV: short segments (up to 4 words) as they are, and 1-3 word windows of
# longer ones.
# A skill usually has 1-3 words, so we compare at this level and not whole sentences.
def phrases(text):
    found = set()
    for segment in _SEGMENT.split(text):
        words = _WORD.findall(segment)
        if not words:
            continue
        if len(words) <= 4:
            found.add(" ".join(words))
        for word_count in (1, 2, 3):
            if len(words) > 4 or word_count == 1:
                for start in range(len(words) - word_count + 1):
                    found.add(" ".join(words[start : start + word_count]))
    return {phrase.strip(".-/") for phrase in found if len(phrase.strip(".-/")) >= 2}


# Vectors of the skill labels, to be matched with the CV phrases.
def embed_queries(items):
    return _encode(items, prefix="search_query")


# Keep phrase vectors on disk (emb-cache/nomic_phrases.npz), so the same phrase is never encoded
# twice.
_STORE = {}
_STORE_LOADED = False


# Location of the vector cache file.
def _store_path():
    cache_folder = (
        os.getenv("CANDIDATE_RANKING_EMB_CACHE_DIR")
        or Path(__file__).resolve().parent.parent / "emb-cache"
    )
    return Path(cache_folder) / "nomic_phrases.npz"


# Read the vector cache from disk, only once.
def _load_store():
    global _STORE_LOADED
    if _STORE_LOADED:
        return
    _STORE_LOADED = True
    path = _store_path()
    if path.exists():
        data = np.load(path, allow_pickle=False)
        _STORE.update(zip(data["phrases"].tolist(), data["vecs"]))


# Save the vector cache to disk.
def _save_store():
    path = _store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(
        temporary_path,
        phrases=np.array(list(_STORE), dtype=str),
        vecs=np.stack(list(_STORE.values())),
    )
    os.replace(temporary_path, path)


# Return one vector per phrase. Only phrases that are not in the cache yet are encoded.
def embed_phrases(items):
    _load_store()
    items = list(items)
    missing = [phrase for phrase in dict.fromkeys(items) if phrase not in _STORE]
    if missing:
        _STORE.update(zip(missing, _encode(missing, prefix="search_document")))
        _save_store()
    return (
        np.stack([_STORE[phrase] for phrase in items])
        if items
        else np.zeros((0, 1), dtype="float32")
    )
