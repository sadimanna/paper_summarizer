"""Integration tests for the updated app.run_pipeline wiring.

These monkeypatch the OCR server call and the summarizer so the pipeline can
run without external model servers, letting us verify that the recovery stage
is invoked and its output flows into markdown reconstruction.
"""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import fitz

os.environ.setdefault("OUTPUT_DIR", "/tmp/ps_test_outputs")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app  # noqa: E402
import pytest  # noqa: E402

OCR_PAGE1 = (
    "title[[72, 50, 500, 70]]\nGaLore: Memory-Efficient LLM Training\n"
    "text[[72, 80, 500, 110]]\nGradient Low-Rank Projection (GaLore) is a training strategy.\n"
    "text[[72, 120, 500, 150]]\nThe key idea is to leverage the low-rank structure of the gradient.\n"
    "text[[72, 160, 500, 190]]\nOur approach reduces memory usage by up to 65.5 percent.\n"
    "text[[72, 200, 500, 230]]\nWe train LLaMA 7B models on the C4 dataset.\n"
)


def make_pdf_bytes() -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 80), OCR_PAGE1)
    data = doc.tobytes()
    doc.close()
    return data


def test_run_pipeline_invokes_recovery_and_merges_markdown(monkeypatch) -> None:
    pdf_bytes = make_pdf_bytes()

    fake_report = {"enabled": True, "recovered": 1, "native_paragraphs": 5, "ocr_paragraphs": 5}

    def fake_recover(_pdf, raw_pages, cfg):
        # Simulate recovering one paragraph that OCR omitted.
        page = raw_pages[0] + "\nThis missing paragraph was recovered by the recovery stage.\n"
        return [page], dict(fake_report, decisions=[{"inserted": True}])

    monkeypatch.setattr(app, "process_page_ocr", lambda _img: OCR_PAGE1)
    monkeypatch.setattr(app, "recover_paragraphs", fake_recover)
    monkeypatch.setattr(app, "summarize_sections", lambda *a, **k: "SUMMARY")
    monkeypatch.setattr(app, "save_final_summary", lambda *a, **k: "x")
    monkeypatch.setattr(app, "save_recovery_report", lambda *a, **k: "x")

    result = app.run_pipeline(pdf_bytes, paper_name="inttest", recovery_config=app.RECOVERY_CONFIG)

    images, full_md, summary, annotated, sections, assets, folder, recovery, _raw_pages = result

    assert summary == "SUMMARY"
    assert recovery["recovered"] == 1
    # Recovery output must have flowed through markdown reconstruction.
    assert "recovered by the recovery stage" in full_md
    # Original OCR content preserved.
    assert "GaLore: Memory-Efficient LLM Training" in full_md


def test_pipeline_falls_back_without_reranker(monkeypatch) -> None:
    pdf_bytes = make_pdf_bytes()

    def broken_recover(paragraph, raw_pages, cfg):
        raise RuntimeError("reranker unreachable")

    monkeypatch.setattr(app, "process_page_ocr", lambda _img: OCR_PAGE1)
    monkeypatch.setattr(app, "recover_paragraphs", broken_recover)
    monkeypatch.setattr(app, "summarize_sections", lambda *a, **k: "SUMMARY")
    monkeypatch.setattr(app, "save_final_summary", lambda *a, **k: "x")
    monkeypatch.setattr(app, "save_recovery_report", lambda *a, **k: "x")

    result = app.run_pipeline(pdf_bytes, paper_name="paper", recovery_config=app.RECOVERY_CONFIG)
    _, full_md, *_, recovery, _raw_pages = result
    # Pipeline must still produce a document when recovery fails.
    assert "GaLore: Memory-Efficient LLM Training" in full_md
    assert recovery["enabled"] is True
    assert "error" in recovery


if __name__ == "__main__":
    pytest.main([__file__, "-q"])