"""Private local filesystem storage for sandbox artifacts."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path


def _safe_name(filename: str) -> str:
    name = Path(filename).name or "original.bin"
    cleaned = "".join(ch for ch in name if ch.isprintable() and ch not in {"/", "\\"})
    return cleaned.strip() or "original.bin"


@dataclass(frozen=True)
class LocalSandboxStorage:
    root: Path

    def __init__(self, root: str | Path) -> None:
        object.__setattr__(self, "root", Path(root))

    def _resolve(self, storage_key: str) -> Path:
        key = Path(storage_key)
        if key.is_absolute() or ".." in key.parts:
            raise ValueError("Invalid sandbox storage key")
        path = (self.root / key).resolve()
        root = self.root.resolve()
        if root not in path.parents and path != root:
            raise ValueError("Invalid sandbox storage key")
        return path

    async def save_original(
        self, *, document_id: str, version_id: str, filename: str, data: bytes
    ) -> str:
        safe = _safe_name(filename)
        rel = Path(document_id) / version_id / safe
        path = self._resolve(str(rel))
        await asyncio.to_thread(path.parent.mkdir, parents=True, exist_ok=True)
        await asyncio.to_thread(path.write_bytes, data)
        return rel.as_posix()

    async def read_original(self, storage_key: str) -> bytes:
        path = self._resolve(storage_key)
        return await asyncio.to_thread(path.read_bytes)

    async def delete_original(self, storage_key: str) -> None:
        path = self._resolve(storage_key)
        await asyncio.to_thread(path.unlink, missing_ok=True)
