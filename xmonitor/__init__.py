"""`xmonitor` — Engine-agnostic, sub-millisecond streaming activation probe bank.

Provides the shared PyTorch `MultiProbeBank` contract consumed identically by
`xmonitor-sglang`, `xmonitor-vllm`, and `xmonitor-llamacpp`, and exported by
`xmonitor-train`.
"""

from .streaming_bank import (
    AnchorRelativeProbeBank,
    ExpDecayStreamingAttentionProbe,
    FusedLinearProbeBank,
    MultiProbeBank,
    PROMPT_ANCHOR_WINDOW,
    ProbeSpec,
    _hash_token_prefix,
    convert_legacy_checkpoint_to_bank,
)

__version__ = "0.2.1"

__all__ = [
    "AnchorRelativeProbeBank",
    "ExpDecayStreamingAttentionProbe",
    "FusedLinearProbeBank",
    "MultiProbeBank",
    "PROMPT_ANCHOR_WINDOW",
    "ProbeSpec",
    "_hash_token_prefix",
    "convert_legacy_checkpoint_to_bank",
    "__version__",
]
