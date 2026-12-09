"""Base interface for model-family quantization and runtime hook profiles."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelProfile:
    """Declares model-specific geometry and aliases."""

    name: str
    family: str
    num_layers: int
    hidden_size: int
    aliases: tuple[str, ...] = field(default_factory=tuple)
