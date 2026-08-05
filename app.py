import base64
import io
import json
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import fitz
import requests
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageFont

from recovery import recover_paragraphs
from recovery.config import RecoveryConfig
from recovery.native import extract_and_filter_native_paragraphs

logger = logging.getLogger(__name__)

# Enable pipeline debug logs. Without this the recovery-module logger.info /
# logger.warning lines are silently dropped by the root WARNING default.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logging.getLogger("paper_summarizer.recovery").setLevel(logging.INFO)

DEEPSEEK_OCR_BASE_URL = os.getenv("DEEPSEEK_OCR_BASE_URL", "http://deepseek:8080")
GEMMA_BASE_URL = os.getenv("GEMMA_BASE_URL", "http://gemma:8080")

DEEPSEEK_OCR_URL = f"{DEEPSEEK_OCR_BASE_URL}/v1/chat/completions"
GEMMA_SERVER_URL = f"{GEMMA_BASE_URL}/v1/chat/completions"

OCR_MAX_TOKENS = int(os.getenv("OCR_MAX_TOKENS", "2048"))
GEMMA_MAX_TOKENS = int(os.getenv("GEMMA_MAX_TOKENS", "4096"))
OCR_TIMEOUT = int(os.getenv("OCR_TIMEOUT", "600"))
GEMMA_TIMEOUT = int(os.getenv("GEMMA_TIMEOUT", "600"))
PDF_DPI = int(os.getenv("PDF_DPI", "200"))
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "/app/outputs")
STATIC_URL_PREFIX = os.getenv("STATIC_URL_PREFIX", "/paper-assets")
GEMMA_MAX_INPUT_TOKENS = int(os.getenv("GEMMA_MAX_INPUT_TOKENS", "12000"))
GEMMA_MAX_WORKERS = int(os.getenv("GEMMA_MAX_WORKERS", "4"))

RECOVERY_CONFIG = RecoveryConfig.from_env()

GROUNDING_HEADER_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\[\[\[?(-?\d+,\s*-?\d+,\s*-?\d+,\s*-?\d+)\]?\]\]")
STRIP_BARE_BOX_RE = re.compile(r"\[\[\s*-?\d+,\s*-?\d+,\s*-?\d+,\s*-?\d+\s*\]\]")
PLACEHOLDER_RE = re.compile(r"\{\{\s*(FIG|TBL)\s*:\s*([a-z]{3}_\d+)\s*\}\}")
MARKDOWN_IMAGE_PLACEHOLDER_RE = re.compile(r"!\[([^\]]*)\]\(\s*\{\{(FIG|TBL):([a-z]{3}_\d+)\}\}\s*\)")

LABEL_COLORS = {
    "title": (220, 20, 60),
    "sub_title": (255, 0, 255),
    "text": (0, 150, 0),
    "table": (30, 144, 255),
    "image": (255, 140, 0),
    "figure_title": (255, 0, 128),
    "equation": (148, 0, 211),
}
DEFAULT_LABEL_COLOR = (100, 100, 100)

app = FastAPI(title="Paper Summarizer", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
app.mount(STATIC_URL_PREFIX, StaticFiles(directory=OUTPUT_DIR), name="assets")


def server_healthy(base_url: str) -> bool:
    try:
        response = requests.get(f"{base_url}/health", timeout=5)
        return response.status_code == 200
    except requests.RequestException:
        return False


@app.get("/health")
def health():
    return {
        "status": "ok",
        "deepseek_ocr": server_healthy(DEEPSEEK_OCR_BASE_URL),
        "gemma": server_healthy(GEMMA_BASE_URL),
        "reranker": server_healthy(RECOVERY_CONFIG.reranker_base_url) if RECOVERY_CONFIG.enabled else "disabled",
    }


def pdf_to_images(pdf_bytes: bytes) -> list[Image.Image]:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    images = []
    for page in doc:
        pix = page.get_pixmap(dpi=PDF_DPI)
        images.append(Image.open(io.BytesIO(pix.tobytes("png"))))
    doc.close()
    return images


def image_to_base64_data_uri(pil_img: Image.Image) -> str:
    buffered = io.BytesIO()
    pil_img.save(buffered, format="PNG")
    encoded = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def scale_grounding_box(box: tuple, img_w: int, img_h: int) -> tuple:
    x1, y1, x2, y2 = (int(coord) for coord in box)
    return (
        x1 * img_w / 999,
        y1 * img_h / 999,
        x2 * img_w / 999,
        y2 * img_h / 999,
    )


def iter_annotation_spans(markdown: str) -> list[dict]:
    spans = []
    for match in GROUNDING_HEADER_RE.finditer(markdown):
        nums = re.findall(r"-?\d+", match.group(2))
        box = [int(n) for n in nums[:4]]
        if len(box) < 4:
            continue
        spans.append(
            {
                "label": match.group(1),
                "boxes": [box],
                "start": match.start(),
                "end": match.end(),
            }
        )
    return spans


def parse_grounding(markdown: str) -> list[dict]:
    return [{"label": span["label"], "boxes": span["boxes"]} for span in iter_annotation_spans(markdown)]


def make_output_folder(paper_name: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", paper_name).strip("._") or "paper"
    safe = safe[:80]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = os.path.join(OUTPUT_DIR, f"{safe}_{timestamp}")
    os.makedirs(os.path.join(folder, "images"), exist_ok=True)
    os.makedirs(os.path.join(folder, "tables"), exist_ok=True)
    return folder


def extract_caption(segment_text: str, max_len: int = 200) -> str:
    for line in segment_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if "<" in stripped or ">" in stripped:
            continue
        if re.match(r"^[\s|:\-]+$", stripped):
            continue
        if "|" in stripped:
            continue
        return re.sub(r"[\[\]\|]", "", stripped).strip()[:max_len]
    return ""


def default_caption(kind: str, asset_id: str) -> str:
    num = re.search(r"(\d+)", asset_id)
    n = int(num.group(1)) if num else 0
    return f"Figure {n}" if kind == "FIG" else f"Table {n}"


def crop_asset(page_image, label, span, page_index, assets, counters, folder):
    key = "fig" if label == "image" else "tbl"
    counters[key] += 1
    asset_id = f"{key}_{counters[key]:03d}"

    w, h = page_image.size
    x1, y1, x2, y2 = scale_grounding_box(span["boxes"][0], w, h)
    x1 = max(0, min(int(x1), w - 1))
    y1 = max(0, min(int(y1), h - 1))
    x2 = max(0, min(int(x2), w - 1))
    y2 = max(0, min(int(y2), h - 1))
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None

    rel_dir = "images" if label == "image" else "tables"
    rel_path = os.path.join(rel_dir, f"{asset_id}.png")
    page_image.crop((x1, y1, x2, y2)).save(os.path.join(folder, rel_path))
    assets[asset_id] = {"type": label, "page": page_index, "file": rel_path, "caption": ""}
    return asset_id


def parse_page_markdown(page_md, page_image, page_index, assets, counters, folder):
    spans = iter_annotation_spans(page_md)
    annotations = [{"label": span["label"], "boxes": span["boxes"]} for span in spans]
    if not spans:
        return page_md, annotations

    pending_asset = None
    for i, span in enumerate(spans):
        label = span["label"]
        content_end = spans[i + 1]["start"] if i + 1 < len(spans) else len(page_md)
        segment = page_md[span["end"] : content_end]

        if label in ("image", "table"):
            asset_id = crop_asset(page_image, label, span, page_index, assets, counters, folder)
            if asset_id:
                pending_asset = asset_id
                span["asset_id"] = asset_id
                caption = extract_caption(segment)
                if caption:
                    assets[asset_id]["caption"] = caption
            continue
        elif label == "figure_title" and pending_asset is not None:
            caption = extract_caption(segment)
            if caption:
                assets[pending_asset]["caption"] = caption
                span["_consumed"] = True

        pending_asset = None

    out_parts = []
    cursor = 0
    for i, span in enumerate(spans):
        out_parts.append(page_md[cursor : span["start"]])
        label = span["label"]
        if label in ("image", "table") and span.get("asset_id"):
            asset_id = span["asset_id"]
            kind = "FIG" if label == "image" else "TBL"
            caption = assets[asset_id].get("caption") or default_caption(kind, asset_id)
            out_parts.append(f"![{caption}]({{{{{kind}:{asset_id}}}}})")
        elif label == "figure_title" and span.get("_consumed"):
            pass
        else:
            content_end = spans[i + 1]["start"] if i + 1 < len(spans) else len(page_md)
            out_parts.append(page_md[span["end"] : content_end])
        cursor = spans[i + 1]["start"] if i + 1 < len(spans) else len(page_md)

    out_parts.append(page_md[cursor:])
    return STRIP_BARE_BOX_RE.sub("", "".join(out_parts)), annotations


def _draw_labeled_boxes(pil_img: Image.Image, items: list, scale_fn) -> Image.Image:
    """Draw labeled rectangles onto a page image.

    ``items`` is a list of ``(label, rgb_color, boxes)`` and ``scale_fn`` maps
    one box ``(x1, y1, x2, y2)`` in model coordinates to image pixels.
    """
    if not items:
        return pil_img

    img = pil_img.convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    font_size = max(14, round(min(img.size) / 55))
    line_width = max(2, round(min(img.size) / 300))
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", font_size)
    except OSError:
        font = ImageFont.load_default(size=font_size)

    w, h = img.size
    for label, color, boxes in items:
        rgba = (*color, 255)
        for box in boxes:
            x1, y1, x2, y2 = scale_fn(box, w, h)
            x1 = max(0, min(int(x1), w - 1))
            y1 = max(0, min(int(y1), h - 1))
            x2 = max(0, min(int(x2), w - 1))
            y2 = max(0, min(int(y2), h - 1))
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            draw.rectangle([x1, y1, x2, y2], outline=rgba, width=line_width)

        x1, y1, _x2, _y2 = scale_fn(boxes[0], w, h)
        text_bbox = draw.textbbox((0, 0), label, font=font)
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]
        pad = 2
        label_y = y1 - text_h - 2 * pad
        if label_y < 0:
            label_y = y1 + 2 * pad
        if label_y + text_h + 2 * pad > h:
            label_y = max(0, h - text_h - 2 * pad)
        draw.rectangle(
            [x1, label_y, x1 + text_w + 2 * pad, label_y + text_h + 2 * pad],
            fill=(0, 0, 0, 190),
        )
        draw.text((x1 + pad, label_y + pad), label, font=font, fill=rgba)

    return Image.alpha_composite(img, overlay).convert("RGB")


def draw_annotations(pil_img: Image.Image, annotations: list[dict]) -> Image.Image:
    """Overlay the DeepSeek OCR grounding boxes on a page image."""
    items = [
        (ann["label"], LABEL_COLORS.get(ann["label"], DEFAULT_LABEL_COLOR), ann["boxes"])
        for ann in annotations
    ]
    return _draw_labeled_boxes(pil_img, items, scale_grounding_box)


def draw_native_bbox_images(images: list, pdf_bytes: bytes, raw_pages: list) -> list:
    """Overlay PyMuPDF native paragraph bounding boxes on the page images.

    Only paragraphs *surviving* the DeepSeek cross-checker are drawn: native
    blocks that overlap a DeepSeek ``image``/``table`` region (table cell
    rows/columns, figure titles, table titles) are discarded.

    The native bboxes are in PDF points; each page image is scaled from the
    page's points-space using ``page.rect`` so boxes align with the rendered
    pixel grid (``PDF_DPI``). Paragraphs are labelled ``p1, p2, ...`` in
    reading order.
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        rects = [page.rect for page in doc]
    finally:
        doc.close()

    by_page = {}
    for node in extract_and_filter_native_paragraphs(pdf_bytes, raw_pages):
        by_page.setdefault(node.page, []).append(node)

    native_annotated = []
    for idx, img in enumerate(images, start=1):
        if idx - 1 >= len(rects):
            native_annotated.append(img)
            continue
        rect = rects[idx - 1]
        sx = img.width / rect.width
        sy = img.height / rect.height

        def scale_pdf_point(box, _w, _h, sx=sx, sy=sy):
            return (box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy)

        items = [
            (f"p{i}", (0, 200, 255), node.bboxes or [])
            for i, node in enumerate(by_page.get(idx, []), start=1)
        ]
        native_annotated.append(_draw_labeled_boxes(img, items, scale_pdf_point))
    return native_annotated


def process_page_ocr(pil_img: Image.Image) -> str:
    image_data_uri = image_to_base64_data_uri(pil_img)
    payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_data_uri}},
                    {"type": "text", "text": "<|grounding|>Convert the document to markdown."},
                ],
            }
        ],
        "temperature": 0.0,
        "max_tokens": OCR_MAX_TOKENS,
    }
    logger.info("DeepSeek OCR request sent to %s (image_size=%s, max_tokens=%s)",
                DEEPSEEK_OCR_URL, pil_img.size, OCR_MAX_TOKENS)
    try:
        response = requests.post(DEEPSEEK_OCR_URL, json=payload, timeout=OCR_TIMEOUT)
    except requests.RequestException as exc:
        logger.error("DeepSeek OCR request FAILED (%s -> %s): %s",
                     DEEPSEEK_OCR_URL, pil_img.size, exc)
        raise
    logger.info("DeepSeek OCR response status=%s len=%s", response.status_code, len(response.content))
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


KNOWN_SECTION_NAMES = (
    r"abstract|introduction|background|related work|related works|methods?|methodology|"
    r"proposed (?:method|approach|framework|system)|system (?:overview|architecture)|architecture|"
    r"materials and methods|experimental setup|experiments?|results? and discussion|results?|"
    r"discussion|evaluation|limitations|conclusions?|future work|references|appendix|"
    r"acknowledg?ements?|acknowledg?ment"
)

SECTION_HEADING_PATTERNS = [
    (re.compile(r"^\s*#{1,6}\s+(.+?)\s*$", re.MULTILINE), False),
    (re.compile(r"^\s*\*{2}\s*(" + KNOWN_SECTION_NAMES + r")\s*\*{2}\s*[:.]?\s*$", re.MULTILINE | re.IGNORECASE), False),
    (re.compile(r"^\s*(" + KNOWN_SECTION_NAMES + r")\s*[:.]?\s*$", re.MULTILINE | re.IGNORECASE), False),
    (re.compile(r"^\s*(?:\d+(?:\.\d+)*)[.)]\s+[^\n]{2,80}$", re.MULTILINE), True),
    (re.compile(r"^\s*[IVX]{1,4}[.)]\s+[^\n]{2,80}$", re.MULTILINE), True),
]

STRIP_PAGE_MARKER_RE = re.compile(r"<!--\s*Page\s*\d+\s*-->")


def _looks_like_heading(title: str) -> bool:
    words = re.split(r"\s+", title.strip())
    if len(words) > 10:
        return False
    if title.rstrip().endswith((".", ";", ":", ",")):
        return False
    if re.search(r"(fig\.?|table\.?)\s*\d", title, re.IGNORECASE):
        return False
    return True


def _find_headings(markdown: str, patterns) -> list[tuple[int, str]]:
    matches = []
    for pattern, full_line in patterns:
        for m in pattern.finditer(markdown):
            title = m.group(0).strip().strip("*").strip() if full_line else m.group(1).strip()
            if not title or len(title) > 80:
                continue
            if "|" in title or "://" in title:
                continue
            if full_line and not _looks_like_heading(title):
                continue
            head_pos = m.start() + len(m.group(0)) - len(m.group(0).lstrip())
            matches.append((head_pos, title))

    matches.sort(key=lambda item: item[0])
    deduped = []
    seen_positions = set()
    for head_pos, title in matches:
        if head_pos in seen_positions:
            continue
        seen_positions.add(head_pos)
        deduped.append((head_pos, title))
    return deduped


def split_sections(markdown: str) -> list[dict]:
    markdown = STRIP_PAGE_MARKER_RE.sub("\n", markdown)
    headings = _find_headings(markdown, SECTION_HEADING_PATTERNS[:3])
    if len(headings) < 2:
        headings = _find_headings(markdown, SECTION_HEADING_PATTERNS)

    if not headings:
        return [{"order": 1, "title": "Paper", "markdown": markdown.strip()}]

    sections = []
    frontmatter = markdown[: headings[0][0]].strip()
    if frontmatter:
        sections.append({"order": 1, "title": "Frontmatter", "markdown": frontmatter})

    for i, (head_pos, title) in enumerate(headings):
        end = headings[i + 1][0] if i + 1 < len(headings) else len(markdown)
        line_end = markdown.find("\n", head_pos)
        if line_end == -1:
            line_end = len(markdown)
        body = markdown[line_end:end].strip()
        if not body:
            continue
        sections.append({"order": len(sections) + 1, "title": title, "markdown": body})

    return sections


def estimate_tokens(text: str) -> int:
    return max(1, int(len(text) / 4))


def chunk_section(markdown: str, max_tokens: int = GEMMA_MAX_INPUT_TOKENS) -> list[str]:
    if estimate_tokens(markdown) <= max_tokens:
        return [markdown]
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", markdown) if p.strip()]
    chunks, current = [], []
    for paragraph in paragraphs:
        if current and estimate_tokens("\n\n".join(current + [paragraph])) > max_tokens:
            chunks.append("\n\n".join(current))
            current = [paragraph]
        else:
            current.append(paragraph)
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def summarize_with_gemma(section_markdown: str) -> str:
    system_prompt = (
        "You are an expert AI research scientist and technical communicator. "
        "You convert a section of a research paper (extracted via OCR) into polished, "
        "well-structured Project Page prose that faithfully follows the original text.\n\n"
        "PLACEHOLDER RULE (critical): Figures and tables are inserted automatically later. "
        "In the input they appear as markdown images whose URL is a placeholder token, e.g. "
        "![Figure 3: Overview]({{FIG:fig_001}}) or ![Table 2]({{TBL:tbl_001}}). "
        "You MUST copy every such markdown image line EXACTLY as-is (including the {{...}} URL) "
        "into your output at the exact narrative position where it appears. Never rename, expand, "
        "delete, or rewrite the {{...}} placeholder URL, and never substitute your own description "
        "or a rendered table in its place.\n"
        "Do NOT reconstruct table contents and do NOT explain table numbers; tables are inserted "
        "later as images."
    )

    user_prompt = f"""Summarize the paper section below into high-quality Project Page prose.

Requirements:
- Keep the original narrative order, flow, and structure of the section.
- Keep any in-line LaTeX mathematics ($...$ / $$...$$) where it appears.
- Copy every markdown image line with a {{FIG:...}} / {{TBL:...}} placeholder URL exactly as-is, in place.
- Do not invent results, numbers, citations, or claims that are not in the text.
- Do not reproduce tables or their numerical values.

SECTION TEXT:
{section_markdown}"""

    payload = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.2,
        "max_tokens": GEMMA_MAX_TOKENS,
    }
    response = requests.post(GEMMA_SERVER_URL, json=payload, timeout=GEMMA_TIMEOUT)
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def summarize_sections(sections, assets=None, progress=None, start=0.72, end=0.95, max_workers=None) -> str:
    assets = assets or {}
    max_workers = max_workers or GEMMA_MAX_WORKERS

    jobs = []  # (section_index, chunk_index, future)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for i, section in enumerate(sections):
            for c, chunk in enumerate(chunk_section(section["markdown"])):
                jobs.append((i, c, executor.submit(summarize_with_gemma, chunk)))

        total = max(1, len(jobs))
        for completed, future in enumerate(as_completed([job[2] for job in jobs]), start=1):
            if progress is not None:
                progress(
                    start + (end - start) * completed / total,
                    desc=f"Summarizing section chunk {completed}/{total} with Gemma...",
                )

        chunks_by_section = {}
        for i, c, future in jobs:
            chunks_by_section.setdefault(i, []).append((c, future.result()))

    summaries = []
    for i, section in enumerate(sections):
        parts = [part.strip() for _c, part in sorted(chunks_by_section.get(i, [])) if part.strip()]
        body = "\n\n".join(parts)

        present = {asset_id for _kind, asset_id in PLACEHOLDER_RE.findall(body)}
        for asset_id in sorted(set(section.get("asset_ids", [])) - present):
            info = assets.get(asset_id)
            kind = "FIG" if asset_id.startswith("fig") else "TBL"
            caption = (info or {}).get("caption") or default_caption(kind, asset_id)
            body = f"{body}\n\n![{caption}]({{{{{kind}:{asset_id}}}}})"

        if body:
            summaries.append(f"## {section['title']}\n\n{body}")

    return "\n\n".join(summaries)


def insert_assets(markdown: str, assets: dict, folder_name: str) -> str:
    def url_for(asset_id):
        info = assets.get(asset_id)
        if not info:
            return None
        return f"{STATIC_URL_PREFIX}/{folder_name}/{info['file']}"

    def to_image(kind, asset_id, alt=""):
        info = assets.get(asset_id)
        caption = (info or {}).get("caption") or default_caption(kind, asset_id)
        return f"![{alt or caption}]({url_for(asset_id)})"

    def replace_image(match):
        kind, asset_id, alt = match.group(2), match.group(3), match.group(1).strip()
        if asset_id not in assets:
            return match.group(0)
        if re.fullmatch(r"(FIG|TBL):[a-z]{3}_\d+", alt):
            alt = ""
        return to_image(kind, asset_id, alt)

    def replace_bare(match):
        kind, asset_id = match.group(1), match.group(2)
        if asset_id not in assets:
            return match.group(0)
        return to_image(kind, asset_id)

    out = MARKDOWN_IMAGE_PLACEHOLDER_RE.sub(replace_image, markdown)
    out = PLACEHOLDER_RE.sub(replace_bare, out)
    return out


def save_sections_json(folder: str, paper_name: str, sections) -> str:
    path = os.path.join(folder, "sections.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"paper": paper_name, "sections": sections}, f, indent=2, ensure_ascii=False)
    return path


def save_final_summary(folder: str, summary: str) -> str:
    path = os.path.join(folder, "final_summary.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(summary)
    return path


def save_recovery_report(folder: str, recovery_report: dict) -> str:
    path = os.path.join(folder, "recovery.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(recovery_report, f, indent=2, ensure_ascii=False)
    return path


def run_pipeline(pdf_bytes: bytes, paper_name: str = "paper", progress=None, recovery_config=None):
    if progress is not None:
        progress(0.05, desc="Extracting PDF page images...")
    images = pdf_to_images(pdf_bytes)

    if not images:
        raise ValueError("PDF contains no pages.")

    folder = make_output_folder(paper_name)
    assets = {}
    counters = {"fig": 0, "tbl": 0}
    full_ocr_markdown = ""
    annotated_images = []

    # Stage 1: OCR extraction (unchanged calls).
    raw_pages = []
    logger.info("[pipeline] Stage 1/4 OCR: %d pages", len(images))
    for idx, image in enumerate(images, start=1):
        if progress is not None:
            progress(0.05 + 0.6 * idx / len(images), desc=f"OCR processing page {idx}/{len(images)}...")
        raw_pages.append(process_page_ocr(image))
    logger.info("[pipeline] Stage 1/4 OCR complete: %d pages extracted", len(raw_pages))

    # Stage 2: paragraph recovery - runs *after* OCR and *before* markdown
    # reconstruction. Only reinstates paragraphs DeepSeek OCR omitted.
    page_markdowns = raw_pages
    recovery_report = {"enabled": False, "recovered": 0}
    if recovery_config is None:
        recovery_config = RECOVERY_CONFIG
    if recovery_config.enabled:
        if progress is not None:
            progress(0.66, desc="Recovering missing paragraphs from native text...")
        try:
            logger.info("[pipeline] Stage 2/4 recovery: starting (reranker=%s, delta=%s, lookahead=%s)",
                        recovery_config.reranker_base_url, recovery_config.delta, recovery_config.lookahead)
            page_markdowns, recovery_report = recover_paragraphs(pdf_bytes, raw_pages, recovery_config)
            logger.info("[pipeline] Stage 2/4 recovery: DONE recovered=%s decisions=%d",
                        recovery_report.get("recovered"), len(recovery_report.get("decisions", [])))
        except Exception as exc:  # keep the pipeline functional if recovery fails
            logger.warning("[pipeline] Stage 2/4 recovery FAILED - skipping recovery for this document: %s",
                           exc, exc_info=True)
            page_markdowns = raw_pages
            recovery_report = {"enabled": True, "recovered": 0, "error": str(exc)}
    else:
        logger.warning("[pipeline] Stage 2/4 recovery SKIPPED: recovery disabled in config %s", recovery_config.to_dict())

    # Stage 3: markdown reconstruction (unchanged functions)
    logger.info("[pipeline] Stage 3/4 markdown reconstruction: %d pages", len(page_markdowns))
    for idx, (image, page_md) in enumerate(zip(images, page_markdowns), start=1):
        if progress is not None:
            progress(0.67 + 0.03 * idx / len(images), desc=f"Reconstructing markdown for page {idx}/{len(images)}...")
        page_md, annotations = parse_page_markdown(page_md, image, idx, assets, counters, folder)
        full_ocr_markdown += f"\n\n<!-- Page {idx} -->\n" + page_md.strip()
        annotated_images.append(draw_annotations(image, annotations))

    if progress is not None:
        progress(0.72, desc="Splitting OCR into sections...")
    sections = split_sections(full_ocr_markdown)
    for section in sections:
        section["asset_ids"] = sorted({aid for _kind, aid in PLACEHOLDER_RE.findall(section["markdown"])})
    save_sections_json(folder, paper_name, sections)
    save_recovery_report(folder, recovery_report)

    if progress is not None:
        progress(0.74, desc="Summarizing sections with Gemma...")
    combined = summarize_sections(sections, assets, progress, start=0.74, end=0.97)
    summary = insert_assets(combined, assets, os.path.basename(folder))
    save_final_summary(folder, summary)

    if progress is not None:
        progress(1.0, desc="Complete!")
    logger.info("[pipeline] Stage 4/4 summary complete. recovery_report=%s", recovery_report)
    return images, full_ocr_markdown, summary, annotated_images, sections, assets, folder, recovery_report, raw_pages


@app.post("/summarize")
async def summarize(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    pdf_bytes = await file.read()
    paper_name = os.path.splitext(os.path.basename(file.filename or "paper"))[0] or "paper"
    try:
        images, full_ocr_markdown, summary, annotated_images, sections, assets, folder, recovery_report, raw_pages = run_pipeline(
            pdf_bytes, paper_name=paper_name
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Processing failed: {exc}")

    return {
        "pages": len(images),
        "page_images": [image_to_base64_data_uri(img) for img in images],
        "annotated_page_images": [image_to_base64_data_uri(img) for img in annotated_images],
        "ocr_markdown": full_ocr_markdown,
        "summary": summary,
        "output_dir": folder,
        "sections": sections,
        "assets": assets,
        "recovery": recovery_report,
        "sections_json": os.path.join(folder, "sections.json"),
        "recovery_json": os.path.join(folder, "recovery.json"),
        "final_summary_md": os.path.join(folder, "final_summary.md"),
    }


import gradio as gr


def gradio_process_pipeline(pdf_file, progress=gr.Progress()):
    if pdf_file is None:
        raise gr.Error("Please upload a PDF paper.")

    path = getattr(pdf_file, "name", None) or pdf_file
    paper_name = os.path.splitext(
        os.path.basename(getattr(pdf_file, "orig_name", "") or path)
    )[0] or "paper"
    with open(path, "rb") as f:
        pdf_bytes = f.read()

    images, full_ocr_markdown, summary, annotated_images, sections, assets, folder, _recovery, raw_pages = run_pipeline(
        pdf_bytes, paper_name=paper_name, progress=progress
    )
    native_annotated = draw_native_bbox_images(images, pdf_bytes, raw_pages)
    return (
        annotated_images,
        full_ocr_markdown,
        summary,
        images,
        annotated_images,
        sections,
        native_annotated,
    )


def build_gradio_ui():
    with gr.Blocks(title="Paper Summarizer") as demo:
        gr.Markdown("# Paper Summarizer")
        gr.Markdown(
            "Pipeline: **DeepSeek-OCR-2 (llama.cpp:8080)** -> **Gemma 3 (llama.cpp:8081)**"
        )

        page_images_state = gr.State()
        annotated_images_state = gr.State()

        with gr.Row():
            with gr.Column(scale=1):
                pdf_input = gr.File(label="Upload Research Paper (PDF)", file_types=[".pdf"])
                submit_btn = gr.Button("Process Paper", variant="primary")
                bbox_toggle = gr.Checkbox(
                    label="Show element bounding boxes",
                    value=True,
                    info="Overlays image/table/text boxes detected by the OCR model",
                )
                gallery_output = gr.Gallery(label="Extracted Page Images", columns=2, height="auto")

            with gr.Column(scale=2):
                with gr.Tabs():
                    with gr.TabItem("Project Page Summary"):
                        project_page_output = gr.Markdown(label="Generated Summary")
                    with gr.TabItem("Section-wise OCR (JSON)"):
                        sections_output = gr.JSON(label="sections.json")
                    with gr.TabItem("Raw OCR Markdown"):
                        raw_ocr_output = gr.Code(language="markdown", label="OCR Text")
                    with gr.TabItem("PyMuPDF BBox Overlay"):
                        gr.Markdown(
                            "PyMuPDF native paragraph bounding boxes drawn on the page images. "
                            "Each **p<number>** box is one native text block in reading order; "
                            "boxes that overlap a DeepSeek figure/table region are filtered out "
                            "by the cross-checker. Coordinates are PDF points scaled to the rendered page."
                        )
                        native_overlay_gallery = gr.Gallery(
                            label="PyMuPDF Bounding Box Overlay", columns=2, height="auto"
                        )

        submit_btn.click(
            fn=gradio_process_pipeline,
            inputs=[pdf_input],
            outputs=[
                gallery_output,
                raw_ocr_output,
                project_page_output,
                page_images_state,
                annotated_images_state,
                sections_output,
                native_overlay_gallery,
            ],
        )
        bbox_toggle.change(
            fn=lambda show, originals, annotated: annotated if show else originals,
            inputs=[bbox_toggle, page_images_state, annotated_images_state],
            outputs=[gallery_output],
        )

    return demo


demo = build_gradio_ui()
demo.queue()
app = gr.mount_gradio_app(app, demo, path="/")
