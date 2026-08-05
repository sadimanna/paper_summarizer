"""Steps 3-7 - Graph alignment, paragraph recovery, reconstructed graph.

Implements a deterministic two-pointer alignment between the native and OCR
paragraph graphs, a look-ahead realignment window, and the reranker-driven
insertion rule.

Insertion rule
--------------
For a native candidate ``P`` lying between the last accepted paragraph ``L``
and the current OCR paragraph ``R``:

    InsertScore = w(L,P) + w(P,R) - w(L,R)

where ``w(a,b)`` is the reranker's transition weight. ``P`` is added to the
reconstructed graph iff ``InsertScore > delta`` (configurable ``delta``).
The reranker is the sole decision function; no other heuristics are applied
to the insertion decision.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import List, Optional

from .config import RecoveryConfig
from .models import PROSE, ParagraphNode
from .scorer import RerankerTransitionScorer

logger = logging.getLogger("paper_summarizer.recovery.align")

_NON_ALNUM_RE = re.compile(r"[^0-9a-z]+")


def fingerprint(text: str) -> str:
    """Deterministic text fingerprint for alignment matching (not scoring).

    Lowercases and drops every non-alphanumeric character. Used only to check
    whether a native paragraph corresponds to an OCR paragraph; the reranker
    remains the sole decision function for *recovery*.
    """
    return _NON_ALNUM_RE.sub("", text.lower())


def paragraphs_match(a: ParagraphNode, b: ParagraphNode, cfg: RecoveryConfig) -> bool:
    """Deterministic correspondence test between a native and an OCR node."""
    fa = fingerprint(a.text)
    fb = fingerprint(b.text)
    if not fa or not fb:
        return False
    if fa == fb:
        return True
    if not cfg.match_containment:
        return False
    # Guard against spurious containment matches on very short texts.
    if len(fa) < cfg.min_match_chars or len(fb) < cfg.min_match_chars:
        return False
    return fa in fb or fb in fa


@dataclass
class RecoveryReport:
    """Structured summary of what the recovery stage did."""

    native_paragraphs: int = 0
    ocr_paragraphs: int = 0
    matched: int = 0
    recovered: int = 0
    decisions: List[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "native_paragraphs": self.native_paragraphs,
            "ocr_paragraphs": self.ocr_paragraphs,
            "matched": self.matched,
            "recovered": self.recovered,
            "decisions": self.decisions,
        }


def align_and_recover(
    native: List[ParagraphNode],
    ocr: List[ParagraphNode],
    scorer: RerankerTransitionScorer,
    cfg: RecoveryConfig,
) -> tuple[List[ParagraphNode], RecoveryReport]:
    """Align the native and OCR graphs and produce the reconstructed graph.

    ``native`` and ``ocr`` are lists of :class:`ParagraphNode`. Returns a new
    list that preserves OCR content (including assets) and inserts native
    paragraphs the reranker decides were omitted.
    """
    reconstructed: List[ParagraphNode] = []
    report = RecoveryReport(native_paragraphs=len(native), ocr_paragraphs=len(ocr))
    np = 0
    op = 0

    while op < len(ocr):
        ocr_node = ocr[op]

        # Non-prose OCR nodes (image/table) are kept as-is. If the native
        # pointer lines up with their caption text, consume it too so the
        # caption is not later re-inserted as a recovered paragraph.
        if ocr_node.kind != PROSE:
            if np < len(native) and paragraphs_match(native[np], ocr_node, cfg):
                np += 1
            reconstructed.append(ocr_node)
            op += 1
            continue

        # Fast path: native pointer lines up with the OCR paragraph.
        if np < len(native) and paragraphs_match(native[np], ocr_node, cfg):
            reconstructed.append(ocr_node)
            report.matched += 1
            np += 1
            op += 1
            logger.debug("align FAST ocr[%d] matched native[%d] (%r)",
                         op - 1, np - 1, ocr_node.text[:50])
            continue

        # Mismatch: attempt to realign by scanning forward in the native
        # graph within the look-ahead window for the paragraph that matches
        # the current OCR paragraph R.
        k = _find_realignment(native, np, ocr_node, cfg)
        if k is not None:
            candidates = native[np : np + k]
            L = _last_prose(reconstructed)
            logger.info(
                "align REALIGN k=%d np=%d ocr[%d] label=%s L=%s "
                "candidates=%d (reranker decisions follow)",
                k, np, op, ocr_node.label,
                "none" if L is None else L.text[:40],
                len(candidates),
            )
            inserted = _recover_group(reconstructed, L, candidates, ocr_node, scorer, cfg, report)
            report.recovered += inserted
            # Advance past the k candidates *and* the native paragraph that
            # matched this OCR paragraph (native[np + k]).
            np += k + 1
            reconstructed.append(ocr_node)
            op += 1
            logger.info(
                "align REALIGN done k=%d inserted=%d decisions_now=%d np->%d op->%d",
                k, inserted, len(report.decisions), np, op,
            )
            continue

        # No native paragraph within the window matches R: R is either an OCR
        # hallucination or a paragraph native extraction could not see. Keep it.
        logger.debug("align NO-MATCH ocr[%d] label=%s np=%d (empty-native window)",
                     op, ocr_node.label, np)
        reconstructed.append(ocr_node)
        op += 1

    # OCR graph exhausted - remaining native paragraphs were omitted by OCR.
    # NOTE: this tail path inserts native paragraphs WITHOUT the reranker
    # decision rule (no OCR anchor R to score against), so a large tail often
    # means few rerank decisions.
    if np < len(native):
        logger.warning(
            "align TAIL: %d native paragraphs remain after OCR graph was "
            "exhausted and will be inserted unconditionally (reranker NOT used)",
            len(native) - np,
        )
    while np < len(native):
        reconstructed.append(native[np])
        report.recovered += 1
        np += 1

    return reconstructed, report


def _find_realignment(
    native: List[ParagraphNode],
    np: int,
    ocr_node: ParagraphNode,
    cfg: RecoveryConfig,
) -> Optional[int]:
    """Return the number of native paragraphs ``k`` such that
    ``native[np + k]`` matches ``ocr_node``, or ``None`` if no match exists
    within the look-ahead window."""
    limit = min(len(native), np + 1 + cfg.lookahead)
    for npk in range(np + 1, limit):
        if paragraphs_match(native[npk], ocr_node, cfg):
            return npk - np
    return None


def _last_prose(nodes: List[ParagraphNode]) -> Optional[ParagraphNode]:
    """Most recently accepted prose paragraph (the ``L`` of the insertion rule)."""
    for node in reversed(nodes):
        if node.kind == PROSE:
            return node
    return None


def _recover_group(
    reconstructed: List[ParagraphNode],
    L: Optional[ParagraphNode],
    candidates: List[ParagraphNode],
    R: ParagraphNode,
    scorer: RerankerTransitionScorer,
    cfg: RecoveryConfig,
    report: RecoveryReport,
) -> int:
    """Run the insertion rule for each candidate between L and R.

    Returns the number of paragraphs actually inserted.
    """
    if L is None:
        # Without a previous paragraph the transition scores cannot be
        # anchored, so nothing is decided/inserted.
        logger.info(
            "recover_group SKIPPED: L=None (no accepted prose anchor yet) -> "
            "%d candidate(s) not scored by reranker", len(candidates),
        )
        return 0

    # w(L,R) only changes when L becomes a newly accepted paragraph; when L
    # is unchanged the value is reused across candidates.
    wLR = scorer.w(L.text, R.text)
    inserted = 0
    for P in candidates:
        wLP = scorer.w(L.text, P.text)
        wPR = scorer.w(P.text, R.text)
        insert_score = wLP + wPR - wLR
        do_insert = insert_score > cfg.delta
        logger.info(
            "rerank decide P=%r insert_score=%.4f wLP=%.4f wPR=%.4f wLR=%.4f delta=%.2f -> %s",
            P.text[:50], insert_score, wLP, wPR, wLR, cfg.delta, do_insert,
        )
        report.decisions.append(
            {
                "page": P.page,
                "native_text": P.text[:120],
                "insert_score": round(insert_score, 6),
                "inserted": do_insert,
            }
        )
        if do_insert:
            reconstructed.append(
                ParagraphNode(
                    text=P.text,
                    page=P.page,
                    source=P.source,
                    kind=P.kind,
                    bboxes=P.bboxes,
                    coordinate_space=P.coordinate_space,
                )
            )
            L = P
            wLR = wPR  # L is now P, so w(L, R) = w(P, R)
            inserted += 1
    return inserted