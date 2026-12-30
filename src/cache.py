import hashlib
from pathlib import Path
from typing import Callable, Type, TypeVar

from pydantic import BaseModel

from models import CacheEntry

T = TypeVar("T", bound=BaseModel)


# Use the saved result when the input text has not changed. Otherwise compute it again and save it.
def load_or_compute(
    cache_dir: Path,
    key: str,
    model_cls: Type[T],
    input_text: str,
    compute: Callable[[], T],
) -> T:
    path = cache_dir / f"{key}.json"
    current_hash = hashlib.sha256(input_text.encode()).hexdigest()[:16]

    if path.exists():
        try:
            entry = CacheEntry.model_validate_json(path.read_text(encoding="utf-8"))
            if entry.input_hash == current_hash:
                return model_cls.model_validate(entry.value)
        except Exception:
            pass

    cache_dir.mkdir(parents=True, exist_ok=True)
    result = compute()
    path.write_text(
        CacheEntry(input_hash=current_hash, value=result.model_dump()).model_dump_json(indent=2),
        encoding="utf-8",
    )
    return result
