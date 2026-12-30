import hashlib
import json
import os
from pathlib import Path
import threading
from types import SimpleNamespace
from zipfile import BadZipFile, ZipFile


_DEFAULT_DIR = Path(__file__).resolve().parent.parent / "api-cache"
_ARCHIVE_PATH = _DEFAULT_DIR.parent / "api-cache.zip"
_ARCHIVE_CACHE = None
_ARCHIVE_LOCK = threading.Lock()


# Is the API answer cache in use?
def enabled():
    return os.getenv("CANDIDATE_RANKING_API_CACHE", "on").lower() not in ("off", "0", "false")


# Is the program running without the internet?
def offline():
    return os.getenv("CANDIDATE_RANKING_OFFLINE", "false").lower() in ("on", "1", "true", "yes")


# When offline, empty the Langfuse keys so that no trace is sent over the internet.
def turn_off_tracing_when_offline():
    if offline():
        os.environ["LANGFUSE_PUBLIC_KEY"] = ""
        os.environ["LANGFUSE_SECRET_KEY"] = ""


# Folder with the saved answers of one provider.
def _dir(provider):
    return Path(os.getenv("CANDIDATE_RANKING_API_CACHE_DIR") or _DEFAULT_DIR) / provider


# Stable fingerprint of a request. The salt separates repeated calls that must stay independent.
def make_key(provider, request, salt=""):
    request_text = json.dumps(
        {"provider": provider, "request": request, "salt": salt},
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(request_text.encode("utf-8")).hexdigest()


# Return a saved answer, or None when there is none.
def get(provider, key):
    if not enabled():
        return None
    path = _dir(provider) / f"{key}.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return _get_archived(provider, key)


# Look for the answer in api-cache.zip. The zip file is read only once.
def _get_archived(provider, key):
    global _ARCHIVE_CACHE
    if _ARCHIVE_CACHE is None:
        with _ARCHIVE_LOCK:
            if _ARCHIVE_CACHE is None:
                cached = {}
                if _ARCHIVE_PATH.exists():
                    try:
                        with ZipFile(_ARCHIVE_PATH) as archive:
                            for name in archive.namelist():
                                if name.endswith(".json") and name.split("/", 1)[0] in {
                                    "jev",
                                    "deepseek",
                                }:
                                    cached[name] = json.loads(archive.read(name))
                    except (BadZipFile, OSError, ValueError):
                        cached = {}
                _ARCHIVE_CACHE = cached
    return _ARCHIVE_CACHE.get(f"{provider}/{key}.json")


# Save one answer to the cache folder.
def put(provider, key, value):
    if not enabled():
        return
    folder = _dir(provider)
    folder.mkdir(parents=True, exist_ok=True)
    temporary_path = folder / f"{key}.{os.getpid()}.{id(value)}.tmp"
    # Write a temporary file first and then rename it, so threads and stopped runs never leave half
    # a file.
    temporary_path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary_path, folder / f"{key}.json")


# Send a DeepSeek chat request through the cache. When the client is langfuse.openai.OpenAI, real
# calls
# are also traced in Langfuse under the stage name. Answers from the cache are not traced.
def cached_chat(client, stage, salt="", **kwargs):
    key = make_key("deepseek", kwargs, salt)
    saved_answer = get("deepseek", key)
    if saved_answer is not None:
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=saved_answer["content"]))],
            usage=None,
        )
    if offline():
        raise RuntimeError(f"offline mode: no cached DeepSeek response for stage {stage}")

    trace_settings = {"name": stage} if type(client).__module__.startswith("langfuse") else {}
    completion = client.chat.completions.create(**kwargs, **trace_settings)
    put("deepseek", key, {"content": completion.choices[0].message.content})
    return completion
