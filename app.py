import base64
import io
import os

import fitz
import requests
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

DEEPSEEK_OCR_BASE_URL = os.getenv("DEEPSEEK_OCR_BASE_URL", "http://deepseek:8080")
GEMMA_BASE_URL = os.getenv("GEMMA_BASE_URL", "http://gemma:8080")

DEEPSEEK_OCR_URL = f"{DEEPSEEK_OCR_BASE_URL}/v1/chat/completions"
GEMMA_SERVER_URL = f"{GEMMA_BASE_URL}/v1/chat/completions"

OCR_MAX_TOKENS = int(os.getenv("OCR_MAX_TOKENS", "2048"))
GEMMA_MAX_TOKENS = int(os.getenv("GEMMA_MAX_TOKENS", "4096"))
OCR_TIMEOUT = int(os.getenv("OCR_TIMEOUT", "600"))
GEMMA_TIMEOUT = int(os.getenv("GEMMA_TIMEOUT", "600"))
PDF_DPI = int(os.getenv("PDF_DPI", "200"))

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


@app.post("/summarize")
async def summarize(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    pdf_bytes = await file.read()
    try:
        images = pdf_to_images(pdf_bytes)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to read PDF: {exc}")

    if not images:
        raise HTTPException(status_code=400, detail="PDF contains no pages.")

    full_ocr_markdown = ""
    page_images = []
    for idx, image in enumerate(images, start=1):
        page_md = process_page_ocr(image)
        page_images.append(image_to_base64_data_uri(image))
        full_ocr_markdown += f"\n\n<!-- Page {idx} -->\n" + page_md

    summary = summarize_with_gemma(full_ocr_markdown)

    return {
        "pages": len(images),
        "page_images": page_images,
        "ocr_markdown": full_ocr_markdown,
        "summary": summary,
    }
