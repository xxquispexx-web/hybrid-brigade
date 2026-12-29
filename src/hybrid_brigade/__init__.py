"""Hybrid Brigade — Zero-Dependency Local-GPU + Frontier Inference Compiler & OpenAI Proxy.

Pure Python 3.10+ stdlib library implementing a 5-stage size-aware hybrid inference compiler,
incremental SQLite Hybrid-RRF vector store, and hardened OpenAI-compatible HTTP proxy.
"""

__version__ = "1.0.0"

from .compiler import (
    compute_anchor_coverage_gaps,
    extract_gap_token_set,
    extract_verbatim_anchors,
    ground_critic_citations,
    guard_path_for_cloud,
    guard_text_for_cloud,
    slice_file_for_local,
)
from .pipeline import HybridConfig, HybridResult, run_hybrid_pipeline

__all__ = [
    "__version__",
    "HybridConfig",
    "HybridResult",
    "run_hybrid_pipeline",
    "slice_file_for_local",
    "extract_verbatim_anchors",
    "extract_gap_token_set",
    "compute_anchor_coverage_gaps",
    "ground_critic_citations",
    "guard_path_for_cloud",
    "guard_text_for_cloud",
]
