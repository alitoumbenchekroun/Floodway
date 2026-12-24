"""Small persistent cache for provider responses and downloaded rasters."""

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import uuid


@dataclass(frozen=True)
class CacheEntry:
    value: object
    stored_at: datetime


class DataCache:
    """Store provider payloads outside the source tree with stable cache keys."""

    def __init__(self, root: Path | None = None) -> None:
        if root is None:
            configured_root = os.environ.get("URBAN_FLOOD_CACHE_DIR")
            local_app_data = os.environ.get("LOCALAPPDATA")
            if configured_root:
                root = Path(configured_root)
            elif local_app_data:
                root = Path(local_app_data) / "UrbanFloodTwin" / "cache"
            else:
                root = Path.home() / ".cache" / "urban_flood_twin"
        self.root = root

    def read_json(self, key: str) -> CacheEntry | None:
        cache_path = self._path(key, ".json")
        if not cache_path.exists():
            return None
        try:
            record = json.loads(cache_path.read_text(encoding="utf-8"))
            stored_at = datetime.fromisoformat(record["stored_at"])
            if stored_at.tzinfo is None:
                stored_at = stored_at.replace(tzinfo=timezone.utc)
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise RuntimeError(f"Cached provider data is unreadable: {cache_path}") from error
        return CacheEntry(record["value"], stored_at)

    def write_json(self, key: str, value: object) -> None:
        record = {
            "stored_at": datetime.now(timezone.utc).isoformat(),
            "value": value,
        }
        self._write_atomic(
            self._path(key, ".json"),
            json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode(
                "utf-8"
            ),
        )

    def read_bytes(self, key: str) -> CacheEntry | None:
        data_path = self._path(key, ".bin")
        metadata_path = self._path(key, ".meta.json")
        if not data_path.exists() or not metadata_path.exists():
            return None
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            stored_at = datetime.fromisoformat(metadata["stored_at"])
            if stored_at.tzinfo is None:
                stored_at = stored_at.replace(tzinfo=timezone.utc)
            value = data_path.read_bytes()
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise RuntimeError(f"Cached provider data is unreadable: {data_path}") from error
        return CacheEntry(value, stored_at)

    def write_bytes(self, key: str, value: bytes) -> None:
        self._write_atomic(self._path(key, ".bin"), value)
        metadata = {
            "stored_at": datetime.now(timezone.utc).isoformat(),
        }
        self._write_atomic(
            self._path(key, ".meta.json"),
            json.dumps(metadata, separators=(",", ":")).encode("utf-8"),
        )

    def _path(self, key: str, suffix: str) -> Path:
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        return self.root / f"{digest}{suffix}"

    def _write_atomic(self, path: Path, payload: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            temporary_path.write_bytes(payload)
            temporary_path.replace(path)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()
