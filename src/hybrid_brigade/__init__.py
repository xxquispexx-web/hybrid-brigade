"""Hybrid Brigade — Zero-Dependency Local-GPU + Frontier Inference Compiler & OpenAI Proxy.

Pure Python 3.10+ stdlib library implementing a 5-stage size-aware hybrid inference compiler,
incremental vectorized SQLite Hybrid-RRF vector store with sticky `local_only` provenance,
multi-provider cascading cloud router, and hardened OpenAI-compatible HTTP proxy.
"""

__version__ = "1.1.0"

from .compiler import (
    LOCAL_ONLY_MARKER,
    PrivacyFirewallError,
    compute_anchor_coverage_gaps,
    decode_text_bytes_safely,
    extract_gap_token_set,
    extract_verbatim_anchors,
    ground_critic_citations,
    guard_path_for_cloud,
    guard_text_for_cloud,
    slice_file_for_local,
)
from .pipeline import DryRunReport, HybridConfig, HybridResult, dry_run_hybrid_pipeline, run_hybrid_pipeline
from .proxy import create_proxy_server
from .rag import HybridVectorStore, SearchHit
from .router import CascadingCloudClient, OpenAICompatClient, probe_endpoints_parallel

__all__ = [
    "__version__",
    "LOCAL_ONLY_MARKER",
    "PrivacyFirewallError",
    "HybridConfig",
    "HybridResult",
    "DryRunReport",
    "HybridVectorStore",
    "SearchHit",
    "create_proxy_server",
    "run_hybrid_pipeline",
    "dry_run_hybrid_pipeline",
    "OpenAICompatClient",
    "CascadingCloudClient",
    "probe_endpoints_parallel",
    "decode_text_bytes_safely",
    "slice_file_for_local",
    "extract_verbatim_anchors",
    "extract_gap_token_set",
    "compute_anchor_coverage_gaps",
    "ground_critic_citations",
    "guard_path_for_cloud",
    "guard_text_for_cloud",
]
