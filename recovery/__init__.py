"""Graph-based paragraph recovery for the DeepSeek OCR pipeline.

The recovery stage runs *after* OCR extraction and *before* markdown
reconstruction. It detects paragraphs DeepSeek OCR omitted by aligning the
native text extracted from PyMuPDF against the OCR paragraph graph, and uses
the ``mradermacher/bge-reranker-v2-gemma-GGUF`` reranker as the sole learned
decision function for whether a missing paragraph should be inserted.

Pipeline placement::

    PDF -> page images -> DeepSeek OCR (unchanged)
                    -> [PARAGRAPH RECOVERY (this package)]
                    -> markdown reconstruction (unchanged)
                    -> section split -> summarization (unchanged)

The recovery framework is generic over node kinds so future recovery modules
(tables, figures, captions, equations) can reuse the same alignment core.
"""

from __future__ import annotations

import logging
from typing import List, Optional

from .align import align_and_recover
from .config import RecoveryConfig
from .markdown import render_reconstructed_markdown
from .native import extract_and_filter_native_paragraphs
from .ocr_graph import build_ocr_graph
from .scorer import RerankerTransitionScorer

logger = logging.getLogger("paper_summarizer.recovery")


def recover_paragraphs(
    pdf_bytes: bytes,
    raw_pages: List[str],
    cfg: Optional[RecoveryConfig] = None,
) -> tuple[List[str], dict]:
    """Run the full recovery stage.

    Parameters
    ----------
    pdf_bytes:
        Original PDF bytes (for native text extraction).
    raw_pages:
        Raw per-page OCR markdown (output of ``process_page_ocr``).

    Returns
    -------
    ``(page_markdowns, report)`` where ``page_markdowns`` is the recovered
    per-page markdown and ``report`` is a serialisable summary dict.

    Raises
    ------
    RuntimeError
        If recovery is disabled.
    """
    if cfg is None:
        cfg = RecoveryConfig.from_env()
    if not cfg.enabled:
        raise RuntimeError("Paragraph recovery is disabled.")

    # Native paragraphs that overlap a DeepSeek figure/table region (table
    # cells, figure/table titles...) are discarded: the OCR crop already
    # captures that content and they are not recoverable prose.
    native = extract_and_filter_native_paragraphs(pdf_bytes, raw_pages)
    ocr = build_ocr_graph(raw_pages)
    scorer = RerankerTransitionScorer(
        base_url=cfg.reranker_base_url,
        timeout=cfg.reranker_timeout,
        batch_size=cfg.reranker_batch_size,
    )
    logger.info(
        "recover_paragraphs: native=%d paragraphs, ocr=%d nodes, reranker=%s",
        len(native), len(ocr), scorer.url,
    )

    reconstructed, report = align_and_recover(native, ocr, scorer, cfg)
    logger.info(
        "recover_paragraphs: alignment matched=%d, recovered=%d, %d rerank decisions",
        report.matched, report.recovered, len(report.decisions),
    )
    page_markdowns = render_reconstructed_markdown(reconstructed, raw_pages)

    result = {
        "enabled": cfg.enabled,
        "config": cfg.to_dict(),
        "recovered": report.recovered,
        "native_paragraphs": report.native_paragraphs,
        "ocr_paragraphs": report.ocr_paragraphs,
        "matched": report.matched,
        "decisions": report.decisions,
    }
    logger.info(
        "Paragraph recovery: %d/%d native paragraphs inserted into %d OCR paragraphs.",
        report.recovered,
        report.native_paragraphs,
        report.ocr_paragraphs,
    )
    return page_markdowns, result