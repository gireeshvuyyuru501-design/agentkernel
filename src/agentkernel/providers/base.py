"""Provider interface: the only thing the runtime needs from a model."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..tools import ToolSpec
from ..types import Message, ProviderResponse


class ProviderError(Exception):
    """A model call failed. `transient=True` means retrying may help (rate limit, 5xx, timeout)."""

    def __init__(self, message: str, transient: bool = False) -> None:
        super().__init__(message)
        self.transient = transient


@runtime_checkable
class Provider(Protocol):
    name: str

    def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        system: str = "",
        max_tokens: int = 1024,
    ) -> ProviderResponse: ...
