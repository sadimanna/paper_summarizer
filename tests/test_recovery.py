"""Tests for the paragraph-recovery module.

The test builds a synthetic PDF with PyMuPDF, fakes DeepSeek OCR markdown
(which omits one paragraph), and drives alignment with a mocked reranker.

Run with:  pytest tests/  (or: python -m tests.test_recovery)
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import fitz

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from recovery.align import align_and_recover, fingerprint
from recovery.config import RecoveryConfig
from recovery.markdown import render_reconstructed_markdown
from recovery.models import PROSE, SRC_NATIVE, SRC_OCR, ParagraphNode
from recovery.native import extract_native_paragraphs
from recovery.ocr_graph import build_ocr_graph, segment_ocr_page, to_plain_text


def make_pdf_bytes(paragraphs_per_page: list[list[str]]) -> bytes:
    """Render paragraphs as a PDF (one page per group of paragraphs)."""
    doc = fitz.open()
    for paragraphs in paragraphs_per_page:
        page = doc.new_page()
        y = 72
        for para in paragraphs:
            page.insert_text((72, y), para, fontsize=11)
            y += 40
    data = doc.tobytes()
    doc.close()
    return data


PARAS_PAGE1 = [
    "Gradient Low-Rank Projection (GaLore) is a training strategy.",
    "The key idea is to leverage the low-rank structure of the gradient.",
    "This paragraph is completely missing from the OCR output.",
    "Our approach reduces memory usage by up to 65.5 percent.",
    "We train LLaMA 7B models on the C4 dataset.",
]

# DeepSeek OCR output for page 1 that OMITS the third native paragraph.
OCR_PAGE1 = (
    "title[[72, 50, 500, 70]]\nGaLore: Memory-Efficient LLM Training\n"
    "text[[72, 80, 500, 110]]\nGradient Low-Rank Projection (GaLore) is a training strategy.\n"
    "text[[72, 120, 500, 150]]\nThe key idea is to leverage the low-rank structure of the gradient.\n"
    "text[[72, 160, 500, 190]]\nOur approach reduces memory usage by up to 65.5 percent.\n"
    "text[[72, 200, 500, 230]]\nWe train LLaMA 7B models on the C4 dataset.\n"
)


class MockScorer:
    """Fake reranker. Scores are high when two texts are similar, low otherwise."""

    def __init__(self, delta_bonus: float = 0.0):
        self.calls = 0
        self.delta_bonus = delta_bonus

    def w(self, a: str, b: str) -> float:
        self.calls += 1
        fa, fb = fingerprint(a), fingerprint(b)
        if not fa or not fb:
            return 0.0
        overlap = len(set(fa)) & len(set(fb))
        return float(overlap / max(len(set(fa)), len(set(fb)))) + self.delta_bonus


def make_native_graph(pdf_bytes: bytes) -> list[ParagraphNode]:
    return extract_native_paragraphs(pdf_bytes)


def make_ocr_graph() -> list[ParagraphNode]:
    return build_ocr_graph([OCR_PAGE1])


def make_cfg() -> RecoveryConfig:
    return RecoveryConfig(
        enabled=True,
        lookahead=3,
        delta=0.1,
        min_match_chars=10,
        match_containment=True,
    )


def test_fingerprint() -> None:
    assert fingerprint("Hello, World! 42") == "helloworld42"


def test_ocr_segmentation_multibox() -> None:
    md = "text[[85, 862, 476, 892], [495, 85, 886, 146]]\nSome content\nimage[[10, 10, 20, 20]]\n![x](y)\n"
    segs = segment_ocr_page(md)
    assert len(segs) == 2
    assert segs[0]["label"] == "text"
    assert segs[0]["boxes"] == [(85, 862, 476, 892), (495, 85, 886, 146)]
    assert "Some content" in segs[0]["text"]
    assert segs[1]["label"] == "image"
    assert segs[1]["boxes"] == [(10, 10, 20, 20)]


def test_ocr_segmentation_malformed_header_left_as_text() -> None:
    md = "sub_title[[497, 84, 884, 746, 101]]\nAlgorithm 2\n"  # 5 numbers: malformed
    segs = segment_ocr_page(md)
    assert segs == []
    assert to_plain_text(md) != ""


def test_build_ocr_graph_kinds() -> None:
    md = "text[[72, 80, 500, 110]]\nhello\nimage[[10, 10, 20, 20]]\n![fig](x)\ntext[[72, 120, 500, 150]]\nworld\n"
    nodes = build_ocr_graph([md])
    assert [n.label for n in nodes] == ["text", "image", "text"]
    assert [n.kind for n in nodes] == [PROSE, "asset", PROSE]
    assert [n.source for n in nodes] == [SRC_OCR, SRC_OCR, SRC_OCR]
    assert all(n.page == 1 for n in nodes)


def test_native_extraction() -> None:
    pdf_bytes = make_pdf_bytes([PARAS_PAGE1])
    nodes = extract_native_paragraphs(pdf_bytes)
    texts = [n.text for n in nodes]
    assert len(nodes) == len(PARAS_PAGE1)
    assert texts[0] == PARAS_PAGE1[0]
    assert nodes[0].page == 1
    assert nodes[0].bbox is not None and len(nodes[0].bbox) == 4


def test_alignment_recovers_missing_paragraph() -> None:
    native = make_native_graph(make_pdf_bytes([PARAS_PAGE1]))
    ocr = make_ocr_graph()
    scorer = MockScorer()
    cfg = make_cfg()

    reconstructed, report = align_and_recover(native, ocr, scorer, cfg)

    recovered_texts = [n.text for n in reconstructed if n.source == SRC_NATIVE]
    assert any("missing from the OCR" in t for t in recovered_texts)
    assert report.recovered >= 1
    assert report.matched >= 3
    # Original OCR paragraphs must all still be present, in order.
    ocr_texts = [n.text for n in reconstructed if n.source == SRC_OCR]
    assert ocr_texts == [
        "GaLore: Memory-Efficient LLM Training",
        "Gradient Low-Rank Projection (GaLore) is a training strategy.",
        "The key idea is to leverage the low-rank structure of the gradient.",
        "Our approach reduces memory usage by up to 65.5 percent.",
        "We train LLaMA 7B models on the C4 dataset.",
    ]


def test_alignment_drops_spurious_candidate() -> None:
    """A native paragraph that does not belong (low scores) must NOT be inserted."""
    native = [
        ParagraphNode(text="Our approach reduces memory usage by up to 65.5 percent.", page=1, source=SRC_NATIVE, kind=PROSE),
        ParagraphNode(text="We train LLaMA 7B models on the C4 dataset.", page=1, source=SRC_NATIVE, kind=PROSE),
    ]
    # OCR omits the paragraph before "We train ..." -> candidate "Our approach ..."
    ocr = build_ocr_graph(["text[[72, 80, 500, 110]]\nWe train LLaMA 7B models on the C4 dataset.\n"])

    class LowScorer(MockScorer):
        def w(self, a, b):
            self.calls += 1
            return 0.05  # always below delta, nothing is ever natural

    reconstructed, report = align_and_recover(native, ocr, LowScorer(), make_cfg())
    assert not any(n.source == SRC_NATIVE for n in reconstructed)
    assert report.recovered == 0


def test_markdown_round_trip_without_recovery() -> None:
    """Rendering an unchanged graph must reproduce the original page markdown."""
    raw_pages = [OCR_PAGE1]
    ocr = build_ocr_graph(raw_pages)
    # No native nodes -> reconstructed == ocr graph
    rendered = render_reconstructed_markdown(ocr, raw_pages)
    assert rendered == raw_pages


def test_markdown_inserts_native_paragraph() -> None:
    raw_pages = [OCR_PAGE1]
    ocr = build_ocr_graph(raw_pages)
    inserted = ParagraphNode(
        text="This paragraph is completely missing from the OCR output.",
        page=1,
        source=SRC_NATIVE,
        kind=PROSE,
    )
    graph = ocr[:3] + [inserted] + ocr[3:]
    rendered = render_reconstructed_markdown(graph, raw_pages)
    assert "missing from the OCR output" in rendered[0]
    assert "GaLore: Memory-Efficient LLM Training" in rendered[0]
    # Original OCR segments still intact
    assert "Our approach reduces memory usage" in rendered[0]


def test_recover_paragraphs_entrypoint(tmp_path=None) -> None:
    from recovery import recover_paragraphs

    pdf_bytes = make_pdf_bytes([PARAS_PAGE1])
    cfg = make_cfg()
    cfg.reranker_base_url = "http://unused:1"
    cfg.match_containment = True

    class FileScorer:
        def w(self, a, b):
            return 0.9 if fingerprint(a) in fingerprint(b) or fingerprint(b) in fingerprint(a) else 0.4

    # Patch scorer by calling lower-level functions directly (entrypoint needs a live server).
    # Instead validate recover_paragraphs with a locally swapped scorer via monkeypatching.
    import recovery as recovery_pkg

    original = recovery_pkg.RerankerTransitionScorer
    recovery_pkg.RerankerTransitionScorer = lambda *a, **k: FileScorer()  # noqa: E731
    try:
        pages, report = recover_paragraphs(pdf_bytes, [OCR_PAGE1], cfg)
    finally:
        recovery_pkg.RerankerTransitionScorer = original
    assert "missing from the OCR output" in pages[0]
    assert report["recovered"] >= 1
    assert report["native_paragraphs"] == len(PARAS_PAGE1)


if __name__ == "__main__":
    import traceback

    failures = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception:
                failures += 1
                print(f"FAIL {name}")
                traceback.print_exc()
    sys.exit(1 if failures else 0)