"""`xmonitor` — Streaming residual-stream monitor interface, composite runner, and fused probe bank."""

from .monitor import (
    CUSTOM_MONITOR_FORMAT,
    CompositeMonitor,
    StreamingMonitor,
    is_custom_monitor_spec,
    load_monitor,
    parse_monitor_specs,
    save_custom_monitor,
)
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
    "CUSTOM_MONITOR_FORMAT",
    "CompositeMonitor",
    "StreamingMonitor",
    "is_custom_monitor_spec",
    "load_monitor",
    "parse_monitor_specs",
    "save_custom_monitor",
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
