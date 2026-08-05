"""Step 8 - Markdown generation from the reconstructed graph.

Rebuilds the per-page OCR markdown from the reconstructed graph. OCR nodes
contribute their lossless raw segments (grounding header included), while
inserted native paragraphs contribute their plain text. The produced
markdown is fed to the existing per-page markdown post-processing stage, so
figure/table cropping and placeholder handling stay untouched.
"""

from __future__ import annotations

from typing import List

from .models import SRC_NATIVE, ParagraphNode


def render_reconstructed_markdown(
    reconstructed: List[ParagraphNode],
    raw_pages: List[str],
) -> List[str]:
    """Return one raw markdown string per page, in page order.

    ``raw_pages`` must be the original per-page OCR markdown. Native nodes
    inserted by recovery are emitted as plain markdown paragraphs at the
    correct reading-order position on their page.
    """
    nodes_by_page: dict[int, List[ParagraphNode]] = {}
    for node in reconstructed:
        nodes_by_page.setdefault(node.page, []).append(node)

    rendered: List[str] = []
    for page_no in range(1, len(raw_pages) + 1):
        page_nodes = nodes_by_page.get(page_no, [])
        raw_md = raw_pages[page_no - 1]
        rendered.append(_render_page(page_nodes, raw_md))
    return rendered


def _render_page(page_nodes: List[ParagraphNode], raw_md: str) -> str:
    parts: List[str] = []
    pending_native: List[str] = []
    cursor = 0

    def flush_native() -> None:
        while pending_native:
            parts.append("\n\n" + pending_native.pop(0).strip() + "\n")

    for node in page_nodes:
        if node.source == SRC_NATIVE:
            pending_native.append(node.text)
            continue
        flush_native()
        start = node.start_offset if node.start_offset is not None else cursor
        end = node.end_offset if node.end_offset is not None else start
        if start > cursor:
            parts.append(raw_md[cursor:start])
        parts.append(node.raw_markdown)
        cursor = max(cursor, end)

    flush_native()
    if cursor < len(raw_md):
        parts.append(raw_md[cursor:])
    return "".join(parts)