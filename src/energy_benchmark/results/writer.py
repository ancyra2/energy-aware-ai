"""Publish complete JSON results atomically without overwriting existing runs."""
from datetime import datetime
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any
from uuid import uuid4

from energy_benchmark.results.inference import InferenceResult


def write_json(result: InferenceResult, directory: Path) -> Path:
    return write_document(result.to_dict(), directory, result.started_at_utc, result.runtime_metadata.model_name)


def write_document(document: dict[str, Any], directory: Path, started_at_utc: str, label: str) -> Path:
    """Same collision-safe publication for individual runs and pilot summaries."""
    payload = json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    timestamp = datetime.fromisoformat(started_at_utc).strftime("%Y%m%dT%H%M%S%f")
    model = re.sub(r"[^a-zA-Z0-9_-]", "_", label)
    directory.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory,
                                         prefix=".inference-", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        while True:
            target = directory / f"{timestamp}_{model}_{uuid4().hex}.json"
            try:
                # Same-directory hard link publishes only complete content;
                # unlike replace(), it cannot overwrite another run on collision.
                os.link(temporary, target)
                return target
            except FileExistsError:
                continue
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
