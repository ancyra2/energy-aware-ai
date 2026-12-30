"""Framework-independent inference boundary; no model dependencies."""
from typing import Protocol


class InferenceWorkload(Protocol):
    """Own model loading and prepared input outside measured windows.

    invoke must return only after inference completes, synchronizing any
    asynchronous accelerator work. Preparation and cleanup belong outside
    warm-up and measured loops.
    """

    def prepare(self) -> None: ...

    def invoke(self) -> None: ...

    def close(self) -> None: ...
