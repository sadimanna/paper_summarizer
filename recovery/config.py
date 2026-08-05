"""Configuration for the paragraph-recovery stage.

All values can be overridden through environment variables so the existing
deployment keeps working without code changes.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

DEFAULT_RERANKER_BASE_URL = "http://reranker:8080"

_ENABLED_ENV = "PARAGRAPH_RECOVERY_ENABLED"
_RERANKER_URL_ENV = "RERANKER_BASE_URL"
_RERANKER_TIMEOUT_ENV = "RERANKER_TIMEOUT"
_RERANKER_BATCH_ENV = "RERANKER_BATCH_SIZE"
_LOOKAHEAD_ENV = "RECOVERY_LOOKAHEAD"
_DELTA_ENV = "RECOVERY_DELTA"
_MIN_MATCH_CHARS_ENV = "RECOVERY_MIN_MATCH_CHARS"
_MATCH_CONTAINMENT_ENV = "RECOVERY_MATCH_CONTAINMENT"


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class RecoveryConfig:
    """Tunables for the recovery stage.

    Attributes
    ----------
    enabled:
        Master switch; the stage is skipped entirely when False.
    lookahead:
        Look-ahead window (in native paragraphs) used to realign the graphs.
    delta:
        Insertion threshold. ``P`` is inserted iff
        ``w(L,P) + w(P,R) - w(L,R) > delta``.
    min_match_chars:
        Minimum fingerprint length before containment is considered a match.
    match_containment:
        Allow containment-based matching during alignment (deterministic;
        not part of the recovery decision).
    reranker_base_url:
        Base URL of the llama.cpp reranker server (``/rerank`` endpoint).
    reranker_timeout:
        Per-request timeout for rerank calls.
    reranker_batch_size:
        Documents per rerank request.
    """

    enabled: bool = True
    lookahead: int = 3
    delta: float = 0.1
    min_match_chars: int = 20
    match_containment: bool = True
    reranker_base_url: str = DEFAULT_RERANKER_BASE_URL
    reranker_timeout: int = 300
    reranker_batch_size: int = 8

    @classmethod
    def from_env(cls) -> "RecoveryConfig":
        return cls(
            enabled=_env_bool(_ENABLED_ENV, True),
            lookahead=int(os.getenv(_LOOKAHEAD_ENV, "3")),
            delta=float(os.getenv(_DELTA_ENV, "0.1")),
            min_match_chars=int(os.getenv(_MIN_MATCH_CHARS_ENV, "20")),
            match_containment=_env_bool(_MATCH_CONTAINMENT_ENV, True),
            reranker_base_url=os.getenv(_RERANKER_URL_ENV, DEFAULT_RERANKER_BASE_URL),
            reranker_timeout=int(os.getenv(_RERANKER_TIMEOUT_ENV, "300")),
            reranker_batch_size=int(os.getenv(_RERANKER_BATCH_ENV, "8")),
        )

    def to_dict(self) -> dict:
        return {
            "enabled": self.enabled,
            "lookahead": self.lookahead,
            "delta": self.delta,
            "min_match_chars": self.min_match_chars,
            "match_containment": self.match_containment,
            "reranker_base_url": self.reranker_base_url,
            "reranker_timeout": self.reranker_timeout,
            "reranker_batch_size": self.reranker_batch_size,
        }