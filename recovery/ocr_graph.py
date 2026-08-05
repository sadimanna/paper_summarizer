"""Step 2 - Convert the DeepSeek OCR markdown into the paragraph graph.

Each page of OCR markdown is split on its grounding headers (e.g.
``text[[85, 862, 476, 892], [495, 85, 886, 146]]``). Every segment becomes
one node in the OCR graph, preserving:

* OCR paragraph text
* OCR bounding box(es)
* raw OCR markdown (the lossless segment, header included)
* page number

Only well-formed headers are treated as segment boundaries; malformed /
partial grounding headers emitted by the OCR model are left as literal text
inside the surrounding segment, so round-tripping the markdown is lossless.
"""

from __future__ import annotations

import re
from typing import List

from .models import (
    ASSET,
    OCR_SPACE,
    PROSE,
    SRC_OCR,
    ParagraphNode,
)

# Labels that denote non-prose assets (image / table crops).
_ASSET_LABELS = frozenset({"image", "table"})

_NUM = r"-?\d+"
_BOX = rf"\[?\s*{_NUM}\s*,\s*{_NUM}\s*,\s*{_NUM}\s*,\s*{_NUM}\s*\]?"

# Matches only *well-formed* grounding headers: ``label[[box], [box], ...]``
# where every box is exactly four integers. Tolerates newlines inside boxes.
HEADER_RE = re.compile(rf"([A-Za-z_][A-Za-z0-9_]*)\[\[({_BOX}(?:\s*,\s*{_BOX})*)\]\]")

# Markdown constructs to neutralise when deriving readable paragraph text.
_IMAGE_MD_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK_MD_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_MATH_DELIM_RE = re.compile(r"\\[\[\(\]\)]|\$\$")
_NOISE_RE = re.compile(r"[*_`~|#]")
_WS_RE = re.compile(r"\s+")


def to_plain_text(markdown: str) -> str:
    """Derive a readable plain-text paragraph from an OCR markdown segment."""
    text = _IMAGE_MD_RE.sub(" ", markdown)
    text = _LINK_MD_RE.sub(r"\1", text)
    text = _MATH_DELIM_RE.sub(" ", text)
    text = _NOISE_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text)
    return text.strip()


def _boxes_from_header(group: str) -> List[tuple]:
    nums = [int(n) for n in re.findall(r"-?\d+", group)]
    return [tuple(nums[i : i + 4]) for i in range(0, len(nums), 4)]


def segment_ocr_page(page_md: str) -> List[dict]:
    """Split one page of OCR markdown into ordered segments.

    Returns a list of dicts: ``label``, ``boxes``, ``raw``, ``start``,
    ``end`` where ``raw`` is ``page_md[start:end]`` (header + content).
    """
    matches = list(HEADER_RE.finditer(page_md))
    segments = []
    for i, m in enumerate(matches):
        next_start = matches[i + 1].start() if i + 1 < len(matches) else len(page_md)
        segments.append(
            {
                "label": m.group(1),
                "boxes": _boxes_from_header(m.group(2)),
                "text": to_plain_text(page_md[m.end() : next_start]),
                "raw_text": page_md[m.start() : next_start],
                "start": m.start(),
                "end": next_start,
            }
        )
    return segments


def build_ocr_graph(raw_pages: List[str]) -> List[ParagraphNode]:
    """Build the OCR paragraph graph from per-page raw OCR markdown."""
    nodes: List[ParagraphNode] = []
    for page_no, page_md in enumerate(raw_pages, start=1):
        for seg in segment_ocr_page(page_md):
            label = seg["label"]
            nodes.append(
                ParagraphNode(
                    text=seg["text"],
                    page=page_no,
                    source=SRC_OCR,
                    kind=ASSET if label in _ASSET_LABELS else PROSE,
                    label=label,
                    bboxes=seg["boxes"],
                    raw_markdown=seg["raw_text"],
                    coordinate_space=OCR_SPACE,
                    start_offset=seg["start"],
                    end_offset=seg["end"],
                )
            )
    return nodes