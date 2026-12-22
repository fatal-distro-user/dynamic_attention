"""Phase 2 stub for visual patch and gradient delta encoding.

v1 of ``dynamic_attention`` focuses strictly on deterministic text macro
compression for AMD Radeon 780M (``gfx1103``) and AMD Radeon RX 9060 XT
(``gfx1200``) via PyTorch ROCm and native ``sdpa``. Visual patch/gradient
delta encoding for image and video streams is reserved for Phase 2.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

_PHASE2_ERROR = (
    "Phase 2 visual patch/gradient delta encoding is not yet implemented in v1"
)


@dataclass(frozen=True)
class VisualDeltaConfig:
    """Configuration stub for Phase 2 visual patch and gradient delta encoding."""

    patch_size: int = 16
    gradient_threshold: float = 0.05
    temporal_window: int = 4
    target_arch: str = "gfx1103"
    supported_archs: tuple[str, ...] = ("gfx1103", "gfx1200")


class VisualDeltaCodec:
    """Phase 2 placeholder for image/video patch and gradient delta encoding."""

    def __init__(self, config: VisualDeltaConfig | None = None) -> None:
        self.config = config or VisualDeltaConfig()

    def encode(self, frames: Any) -> Any:
        """Encode visual frames into patch/gradient delta representations."""
        raise NotImplementedError(_PHASE2_ERROR)

    def decode(self, encoded: Any) -> Any:
        """Decode patch/gradient delta representations back into frames."""
        raise NotImplementedError(_PHASE2_ERROR)


__all__ = [
    "VisualDeltaCodec",
    "VisualDeltaConfig",
]
