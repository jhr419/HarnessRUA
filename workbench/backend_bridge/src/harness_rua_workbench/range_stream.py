"""Bounded MP4 streaming and per-episode image confinement."""
from __future__ import annotations

import mimetypes
import re
from pathlib import Path

from fastapi import HTTPException
from starlette.responses import FileResponse, Response, StreamingResponse


def parse_byte_range(value: str, size: int) -> tuple[int, int]:
    """Single inclusive byte range, including open-ended and suffix forms."""
    match = re.fullmatch(r"bytes=(\d*)-(\d*)", value.strip())
    if not match or size <= 0 or not any(match.groups()):
        raise ValueError("Unsatisfiable byte range")
    first, last = match.groups()
    if not first:
        length = int(last)
        if length <= 0:
            raise ValueError("Empty suffix")
        return max(0, size - length), size - 1
    start, end = int(first), min(int(last), size - 1) if last else size - 1
    if start >= size or end < start:
        raise ValueError("Unsatisfiable byte range")
    return start, end


def video_response(path: Path, range_header: str | None = None, *, head: bool = False):
    path = Path(path)
    if not path.is_file():
        raise HTTPException(404, "Video not found")
    size = path.stat().st_size
    headers = {"Accept-Ranges": "bytes"}
    status = 200
    start, end = 0, size - 1
    if range_header is not None:
        try:
            start, end = parse_byte_range(range_header, size)
        except ValueError:
            return Response(status_code=416, headers={
                **headers, "Content-Range": f"bytes */{size}", "Content-Length": "0",
            })
        status = 206
        headers["Content-Range"] = f"bytes {start}-{end}/{size}"
    headers["Content-Length"] = str(max(0, end - start + 1))
    if head:
        return Response(status_code=status, headers=headers, media_type="video/mp4")

    def chunks():
        with path.open("rb") as stream:
            stream.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                chunk = stream.read(min(64 * 1024, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                yield chunk

    return StreamingResponse(chunks(), status_code=status, headers=headers, media_type="video/mp4")


def safe_asset_path(root: Path, rel_path: str) -> Path:
    base = Path(root).resolve()
    relative = Path(rel_path)
    if relative.is_absolute() or ".." in relative.parts or "\\" in rel_path:
        raise HTTPException(404, "Asset not found")
    path = (base / relative).resolve()
    if not path.is_relative_to(base) or not path.is_file():
        raise HTTPException(404, "Asset not found")
    if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".gif"}:
        raise HTTPException(404, "Unsupported image asset")
    return path


def image_response(root: Path, rel_path: str):
    path = safe_asset_path(root, rel_path)
    return FileResponse(path, media_type=mimetypes.guess_type(path.name)[0],
                        headers={"X-Content-Type-Options": "nosniff"})
