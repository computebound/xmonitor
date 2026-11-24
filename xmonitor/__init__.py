"""xmonitor: Unified Decision Model Umbrella for Inline & Black-Box Agent Monitoring.

Organizes agent monitoring into three clean decision-model categories sharing a single
policy-free OpenAI-compatible `x_monitor` telemetry wire schema:
  1. Representation Decision Models (White-Box / Inline):
       Goodfire DoM, Apollo Linear Probes, DeepMind Attention / MultiMax / Max-of-Rolling-Means,
       Stateless MLP, and Prompt-Anchored Causal Multi-Layer Companion (DFlash-KV).
  2. Text Decision Models (Black-Box):
       TF-IDF / Lexical, autotrust/JEV-9B, supervised Qwen3-4B, and Prompted Qwen3.8-27B Judge.
  3. Mixed Decision Models (Representation + Text):
       Sub-ms Inline Fusion (Rep + Fast Text) and Two-Stage Cascade (Rep Stage 1 -> Text Stage 2).
"""

from .schema import (
    CalibratedAlerts,
    DecisionModelCategory,
    MonitorMetadata,
    WindowTraceItem,
    XMonitorTelemetry,
)

__all__ = [
    "CalibratedAlerts",
    "DecisionModelCategory",
    "MonitorMetadata",
    "WindowTraceItem",
    "XMonitorTelemetry",
]
