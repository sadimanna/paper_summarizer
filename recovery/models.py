"""Data model for the paragraph-recovery graph framework.

A document is represented as a sequential list of :class:`ParagraphNode`
objects (the graph). Both the native PDF extraction and the DeepSeek OCR
pipeline produce this representation, which lets a single alignment routine
reconcile the two sources.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

# Coordinate space of a native (PyMuPDF) bounding box: PDF points.
NATIVE_SPACE = "pdf_points"

# Coordinate space of a DeepSeek OCR grounding box: normalized 0..999 grid.
OCR_SPACE = "ocr_999"

# Paragraph kinds used by the aligner.
PROSE = "prose"  # readable text paragraph (text, sub_title, title, figure_title, ...)
ASSET = "asset"  # image / table segment (no natural language paragraph to align against)

# Source of the paragraph.
SRC_NATIVE = "native"
SRC_OCR = "ocr"


@dataclass
class ParagraphNode:
    """A single sequential node in the document graph.

    Attributes
    ----------
    text:
        Plain (human readable) text used for matching and transition scoring.
    page:
        1-based page number from which the node was extracted.
    source:
        ``"native"`` (PyMuPDF) or ``"ocr"`` (DeepSeek OCR).
    kind:
        ``"prose"`` or ``"asset"``.
    label:
        Original OCR grounding label (e.g. ``text``, ``image``, ``sub_title``).
        Empty string for native nodes.
    bboxes:
        List of bounding boxes in the source's own coordinate space
        (see :data:`NATIVE_SPACE` / :data:`OCR_SPACE`).
    raw_markdown:
        Raw OCR markdown segment (including its grounding header) used to
        rebuild the document losslessly. Empty string for native nodes.
    start_offset / end_offset:
        Character offsets of the raw markdown segment inside the original
        per-page OCR output. ``None`` for native nodes.
    """

    text: str
    page: int
    source: str
    kind: str = PROSE
    label: str = ""
    bboxes: List[Tuple[float, float, float, float]] = field(default_factory=list)
    raw_markdown: str = ""
    coordinate_space: str = NATIVE_SPACE
    start_offset: Optional[int] = None
    end_offset: Optional[int] = None

    @property
    def bbox(self) -> Optional[Tuple[float, float, float, float]]:
        if not self.bboxes:
            return None
        xs0 = [b[0] for b in self.bboxes]
        ys0 = [b[1] for b in self.bboxes]
        xs1 = [b[2] for b in self.bboxes]
        ys1 = [b[3] for b in self.bboxes]
        return (min(xs0), min(ys0), max(xs1), max(ys1))