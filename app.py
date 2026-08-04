import base64
import io
import os
import re

import fitz
import requests
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageDraw, ImageFont

DEEPSEEK_OCR_BASE_URL = os.getenv("DEEPSEEK_OCR_BASE_URL", "http://deepseek:8080")
GEMMA_BASE_URL = os.getenv("GEMMA_BASE_URL", "http://gemma:8080")

DEEPSEEK_OCR_URL = f"{DEEPSEEK_OCR_BASE_URL}/v1/chat/completions"
GEMMA_SERVER_URL = f"{GEMMA_BASE_URL}/v1/chat/completions"

OCR_MAX_TOKENS = int(os.getenv("OCR_MAX_TOKENS", "2048"))
GEMMA_MAX_TOKENS = int(os.getenv("GEMMA_MAX_TOKENS", "4096"))
OCR_TIMEOUT = int(os.getenv("OCR_TIMEOUT", "600"))
GEMMA_TIMEOUT = int(os.getenv("GEMMA_TIMEOUT", "600"))
PDF_DPI = int(os.getenv("PDF_DPI", "200"))

GROUNDING_HEADER_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\[\[(.*?)\]\]")
GROUNDING_BOX_RE = re.compile(r"\[(-?\d+),\s*(-?\d+),\s*(-?\d+),\s*(-?\d+)\]")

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


def parse_grounding(markdown: str) -> list[dict]:
    annotations = []
    for match in GROUNDING_HEADER_RE.finditer(markdown):
        boxes = [
            [int(x1), int(y1), int(x2), int(y2)]
            for x1, y1, x2, y2 in GROUNDING_BOX_RE.findall(markdown[match.start() : match.end()])
        ]
        if boxes:
            annotations.append({"label": match.group(1), "boxes": boxes})
    return annotations


def draw_annotations(pil_img: Image.Image, annotations: list[dict]) -> Image.Image:
    if not annotations:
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
    for ann in annotations:
        color = LABEL_COLORS.get(ann["label"], DEFAULT_LABEL_COLOR)
        rgba = (*color, 255)
        for box in ann["boxes"]:
            x1, y1, x2, y2 = scale_grounding_box(box, w, h)
            x1 = max(0, min(int(x1), w - 1))
            y1 = max(0, min(int(y1), h - 1))
            x2 = max(0, min(int(x2), w - 1))
            y2 = max(0, min(int(y2), h - 1))
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            draw.rectangle([x1, y1, x2, y2], outline=rgba, width=line_width)

        x1, y1, _x2, _y2 = scale_grounding_box(ann["boxes"][0], w, h)
        label = ann["label"]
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
    response = requests.post(DEEPSEEK_OCR_URL, json=payload, timeout=OCR_TIMEOUT)
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def summarize_with_gemma(ocr_markdown: str) -> str:
    system_prompt = (
        "You are an expert AI research scientist and technical communicator. "
        "Your task is to transform raw paper OCR text into a high-quality Project Page summary. "
        "CRITICAL REQUIREMENT: You must faithfully maintain the original narrative flow, structure, "
        "and sequence of the paper. Do NOT omit or aggregate any figures, tables, or equations. "
        "Incorporate every single visual element, benchmark table, and mathematical formulation "
        "at the exact point in the narrative where it appears in the original paper."
    )

    user_prompt = f"""
Transform the raw OCR text below into a structured, comprehensive **Project Page Summary** that faithfully follows the original paper's progression from start to finish.

---

### CORE INSTRUCTIONS FOR NARRATIVE & CONTENT PRESERVATION:

1. **Maintain Original Flow & Structure**:
   - Follow the paper section by section (e.g., Introduction -> Related Work/Background -> Method -> Experiments/Results -> Discussion/Conclusion).
   - Do NOT restructure the paper into generic summary bullet points. Keep the exact logical sequence of the authors' argument.

2. **Inline Figure & Visual Integration**:
   - Every time a diagram, architecture schematic, or conceptual figure appears in the text, present it **in-place** right where the authors introduce it.
   - Use standard image markdown syntax or callouts: `![Figure X: Title](Detailed description of the diagram and architecture)`.

3. **In-Place Tables & Benchmark Preservation**:
   - **Do NOT omit, merge, or drop any data tables.**
   - Render every experimental table, baseline comparison, and ablation study directly as a clean **Markdown Table** at its exact position in the results section.
   - Preserve exact numerical metrics, baseline models, dataset details, and bolded top-performing values.
   - Follow each table with a concise summary of the key insights demonstrated by those specific numbers.

4. **In-Line Mathematics & Equations**:
   - Retain key mathematical definitions, loss functions, and algorithmic formulations using LaTeX notation (`$...$` for inline math, `$$...$$` for display equations) exactly where they are derived in the methodology.

---

RAW PAPER OCR MARKDOWN:
{ocr_markdown}
"""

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


def run_pipeline(pdf_bytes: bytes, progress=None):
    if progress is not None:
        progress(0.1, desc="Extracting PDF page images...")
    images = pdf_to_images(pdf_bytes)

    if not images:
        raise ValueError("PDF contains no pages.")

    full_ocr_markdown = ""
    annotated_images = []
    for idx, image in enumerate(images, start=1):
        if progress is not None:
            progress(0.1 + 0.6 * idx / len(images), desc=f"OCR processing page {idx}/{len(images)}...")
        page_md = process_page_ocr(image)
        full_ocr_markdown += f"\n\n<!-- Page {idx} -->\n" + page_md
        annotations = parse_grounding(page_md)
        annotated_images.append(draw_annotations(image, annotations))

    if progress is not None:
        progress(0.8, desc="Generating Project Page with Gemma...")
    summary = summarize_with_gemma(full_ocr_markdown)

    if progress is not None:
        progress(1.0, desc="Complete!")
    return images, full_ocr_markdown, summary, annotated_images


@app.post("/summarize")
async def summarize(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    pdf_bytes = await file.read()
    try:
        images, full_ocr_markdown, summary, annotated_images = run_pipeline(pdf_bytes)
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
    }


import gradio as gr


def gradio_process_pipeline(pdf_file, progress=gr.Progress()):
    if pdf_file is None:
        raise gr.Error("Please upload a PDF paper.")

    path = getattr(pdf_file, "name", None) or pdf_file
    with open(path, "rb") as f:
        pdf_bytes = f.read()

    images, full_ocr_markdown, summary, annotated_images = run_pipeline(pdf_bytes, progress)
    return annotated_images, full_ocr_markdown, summary, images, annotated_images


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
                    with gr.TabItem("Raw OCR Markdown"):
                        raw_ocr_output = gr.Code(language="markdown", label="OCR Text")

        submit_btn.click(
            fn=gradio_process_pipeline,
            inputs=[pdf_input],
            outputs=[
                gallery_output,
                raw_ocr_output,
                project_page_output,
                page_images_state,
                annotated_images_state,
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
