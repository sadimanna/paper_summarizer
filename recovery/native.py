"""Step 1 - Native PDF paragraph extraction.

Extracts paragraph-level text from the original PDF using PyMuPDF. This
stage performs *no* OCR. Each returned node carries the paragraph text,
the 1-based page number and a bounding box in PDF-point coordinates.
"""

from __future__ import annotations

import re
from typing import List

import fitz

from .models import NATIVE_SPACE, PROSE, SRC_NATIVE, ParagraphNode

# A block whose whole text is just a page number / footer numeral (e.g. "12").
_PAGE_NUMBER_RE = re.compile(r"^\s*\d{1,4}\s*$")

# Soft hyphenation at a line break: "mem-\nory" -> "memory".
_HYPHEN_JOIN_RE = re.compile(r"(\w)-\n(?=\w)")

_WS_RE = re.compile(r"\s+")

_NUM = r"-?\d+"
_BOX = rf"\[?\s*{_NUM}\s*,\s*{_NUM}\s*,\s*{_NUM}\s*,\s*{_NUM}\s*\]?"
_GROUNDING_HEADER_RE = re.compile(
    rf"([A-Za-z_][A-Za-z0-9_]*)\[\[({_BOX}(?:\s*,\s*{_BOX})*)\]\]"
)


def parse_grounding_box_sets(page_md: str) -> List[tuple]:
    """Return ``[(label, [box, ...]), ...]`` parsed from one OCR page."""
    result = []
    for m in _GROUNDING_HEADER_RE.finditer(page_md):
        nums = [int(n) for n in re.findall(r"-?\d+", m.group(2))]
        boxes = [tuple(nums[i : i + 4]) for i in range(0, len(nums), 4)]
        result.append((m.group(1), boxes))
    return result


def _clamp_box(box, w: float, h: float) -> tuple:
    x0, y0, x1, y1 = box
    return (max(0.0, x0), max(0.0, y0), min(w, x1), min(h, y1))


def _intersect_area(a, b) -> float:
    ow = min(a[2], b[2]) - max(a[0], b[0])
    oh = min(a[3], b[3]) - max(a[1], b[1])
    if ow <= 0 or oh <= 0:
        return 0.0
    return ow * oh


def _union_intersect_area(node_box, asset_boxes) -> float:
    """Union area of the intersections of ``asset_boxes`` with ``node_box``.

    Unlike summing the per-box intersections, this does not double-count
    regions covered by more than one asset box (e.g. a merged paragraph that
    spans several horizontally-placed figures).
    """
    rects = []
    for box in asset_boxes:
        inter = _intersect_area(node_box, box)
        if inter > 0:
            rects.append(
                (
                    max(node_box[0], box[0]),
                    max(node_box[1], box[1]),
                    min(node_box[2], box[2]),
                    min(node_box[3], box[3]),
                )
            )
    if not rects:
        return 0.0
    xs = sorted({r[0] for r in rects} | {r[2] for r in rects})
    total = 0.0
    for i in range(len(xs) - 1):
        x0, x1 = xs[i], xs[i + 1]
        if x1 <= x0:
            continue
        ys = sorted((r[1], r[3]) for r in rects if r[0] <= x0 and x1 <= r[2])
        if not ys:
            continue
        covered_y = 0.0
        cur_y0, cur_y1 = ys[0]
        for y0, y1 in ys[1:]:
            if y0 <= cur_y1:
                cur_y1 = max(cur_y1, y1)
            else:
                covered_y += cur_y1 - cur_y0
                cur_y0, cur_y1 = y0, y1
        covered_y += cur_y1 - cur_y0
        total += (x1 - x0) * covered_y
    return total


def normalize_block_text(raw: str) -> str:
    """Clean a raw PyMuPDF text block into a single normalized paragraph."""
    text = _HYPHEN_JOIN_RE.sub(r"\1", raw)
    text = _WS_RE.sub(" ", text)
    return text.strip()


def page_rects(pdf_bytes: bytes) -> dict:
    """Return ``{1-based_page_number: (width, height)}`` in PDF points."""
    rects = {}
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        for page in doc:
            rects[page.number + 1] = (page.rect.width, page.rect.height)
    finally:
        doc.close()
    return rects


def extract_ocr_asset_boxes(raw_pages: List[str]) -> dict:
    """Collect the figure / table bounding boxes DeepSeek OCR produced.

    Returns ``{1-based_page_number: [(label, (x1, y1, x2, y2)), ...]}`` in
    DeepSeek OCR normalized 0..999 coordinates, for every ``image``/``table``
    annotation across the per-page raw OCR markdown.
    """
    asset_boxes: dict = {}
    for page_no, page_md in enumerate(raw_pages, start=1):
        asset_boxes[page_no] = []
        for label, boxes in parse_grounding_box_sets(page_md):
            if label in ("image", "table"):
                for box in boxes:
                    asset_boxes[page_no].append((label, box))
    return asset_boxes


def filter_native_paragraphs(
    nodes: List[ParagraphNode],
    ocr_asset_boxes: dict,
    page_sizes: dict,
    overlap_frac: float = 0.5,
) -> List[ParagraphNode]:
    """Discard native paragraphs whose bbox overlaps a DeepSeek figure/table.

    PyMuPDF's native extraction also surfaces text sitting inside -- or right on
    top of -- a DeepSeek `image`/`table` region (table cell rows / columns,
    figure titles, table titles). Those are not prose we want: the DeepSeek crop
    already captures the figure/table content.

    A native paragraph is kept unless at least ``overlap_frac`` of its bbox area
    is covered by the *union* of the DeepSeek figure/table bboxes on the *same
    page*. Using the union (rather than any single box) handles paragraphs that
    were merged across several horizontally-placed figures, where each asset box
    alone covers only a small fraction of the paragraph bbox.

    Coordinates are reconciled per page: ``nodes`` bboxes are in PDF points, the
    DeepSeek ``ocr_asset_boxes`` are in the normalized 0..999 grid, and
    ``page_sizes`` gives the page size (points) needed to convert between them.
    """
    kept: List[ParagraphNode] = []
    for node in nodes:
        nat_bbox = node.bbox
        if nat_bbox is None:
            kept.append(node)
            continue
        w, h = page_sizes.get(node.page, (None, None))
        if w is None or h is None:
            kept.append(node)
            continue
        clamped = _clamp_box(nat_bbox, w, h)
        nat_area = (clamped[2] - clamped[0]) * (clamped[3] - clamped[1])
        if nat_area <= 0:
            kept.append(node)
            continue
        asset_pts = []
        for _label, ocr_box in ocr_asset_boxes.get(node.page, []):
            if len(ocr_box) < 4:
                continue
            ocr_pts = _clamp_box(
                (
                    ocr_box[0] / 999.0 * w,
                    ocr_box[1] / 999.0 * h,
                    ocr_box[2] / 999.0 * w,
                    ocr_box[3] / 999.0 * h,
                ),
                w,
                h,
            )
            asset_pts.append(ocr_pts)
        if nat_area > 0 and _union_intersect_area(clamped, asset_pts) / nat_area >= overlap_frac:
            continue
        kept.append(node)
    return kept


def extract_and_filter_native_paragraphs(
    pdf_bytes: bytes,
    raw_pages: List[str],
) -> List[ParagraphNode]:
    """Extract native paragraphs and drop any overlapping a DeepSeek asset."""
    nodes = extract_native_paragraphs(pdf_bytes)
    return filter_native_paragraphs(
        nodes,
        extract_ocr_asset_boxes(raw_pages),
        page_rects(pdf_bytes),
    )


def extract_native_paragraphs(pdf_bytes: bytes) -> List[ParagraphNode]:
    """Return the native paragraph graph for a PDF.

    Blocks are iterated in reading order (content-stream order) page by page.
    Each non-empty text block becomes one paragraph node. Coordinate space is
    ``pdf_points``.
    """
    nodes: List[ParagraphNode] = []
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        for page in doc:
            page_no = page.number + 1
            for block in page.get_text("blocks"):
                if block[6] != 0:  # block_type 0 = text block (1 = image)
                    continue
                text = normalize_block_text(block[4])
                if not text:
                    continue
                if _PAGE_NUMBER_RE.fullmatch(text):
                    continue
                x0, y0, x1, y1 = block[0], block[1], block[2], block[3]
                nodes.append(
                    ParagraphNode(
                        text=text,
                        page=page_no,
                        source=SRC_NATIVE,
                        kind=PROSE,
                        bboxes=[(x0, y0, x1, y1)],
                        coordinate_space=NATIVE_SPACE,
                    )
                )
    finally:
        doc.close()
    return nodes