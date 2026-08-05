"""Transition scoring - the only learned component.

Wraps the ``mradermacher/bge-reranker-v2-gemma-GGUF`` cross-encoder, served
through llama.cpp's OpenAI-style ``/rerank`` endpoint, as a transition
scorer. Given a preceding paragraph ``a`` and a following candidate ``b`` it
returns ``w(a, b)``: how naturally ``b`` continues ``a``.

The reranker is the *sole* learned decision function used for paragraph
recovery. No embedding similarity, perplexity, lexical-overlap or handcrafted
confidence heuristics are used anywhere in the recovery decision.
"""

from __future__ import annotations

import logging
from typing import List

import requests

logger = logging.getLogger("paper_summarizer.recovery.scorer")

RERANK_ENDPOINT = "/rerank"


class RerankerTransitionScorer:
    """Scores paragraph transitions with a llama.cpp-hosted reranker.

    Requests go to ``{base_url}/rerank`` with ``{"query", "documents"}``,
    returning per-document scores (index to score). Scores are assumed
    sigmoid-normalised to ``[0, 1]`` (llama.cpp rerank output).
    """

    def __init__(
        self,
        base_url: str = "http://reranker:8080",
        timeout: int = 300,
        batch_size: int = 8,
    ):
        self.url = base_url.rstrip("/") + RERANK_ENDPOINT
        self.timeout = timeout
        self.batch_size = batch_size

    def score_query_docs(self, query: str, documents: List[str]) -> List[float]:
        """Score ``documents`` against ``query`` in batches. Returns a score
        per input document, aligned to ``documents`` order."""
        scores: List[float] = [0.0] * len(documents)
        for start in range(0, len(documents), self.batch_size):
            batch = documents[start : start + self.batch_size]
            payload = {"query": query, "documents": [d for d in batch if d]}
            if not batch:
                continue
            response = requests.post(self.url, json=payload, timeout=self.timeout)
            response.raise_for_status()
            results = response.json().get("results", [])
            logger.debug("rerank request n_docs=%d status=%s", len(batch), response.status_code)
            batch_scores: List[float] = [0.0] * len(batch)
            for item in results:
                batch_scores[item["index"]] = float(item.get("score", 0.0))
            scores[start : start + len(batch)] = batch_scores
        return scores

    def w(self, a: str, b: str) -> float:
        """Transition weight ``w(a, b)``: how naturally ``b`` follows ``a``."""
        if not a or not b:
            return 0.0
        logger.info("rerank w(a,b): a=%r b=%r", a[:60], b[:60])
        return self.score_query_docs(a, [b])[0]