import os
import base64
import io
import fitz  # PyMuPDF
import requests
from PIL import Image
import gradio as gr

DEEPSEEK_OCR_URL = "http://localhost:8080/v1/chat/completions"
GEMMA3_SERVER_URL = "http://localhost:8081/v1/chat/completions"

def pdf_to_images(pdf_path):
    """Extracts pages from PDF and converts them into PIL Images."""
    doc = fitz.open(pdf_path)
    images = []
    for page in doc:
        pix = page.get_pixmap(dpi=200)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        images.append(img)
    return images

def image_to_base64(pil_img):
    """Converts PIL image to base64 string."""
    buffered = io.BytesIO()
    pil_img.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{img_str}"

def process_page_ocr(pil_img):
    """Sends page image to llama-server (DeepSeek-OCR-2)."""
    b64_image = image_to_base64(pil_img)
    payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "<|grounding|>Convert the document to markdown with layout preservation."},
                    {"type": "image_url", "image_url": {"url": b64_image}}
                ]
            }
        ],
        "temperature": 0.0,
        "max_tokens": 4096
    }
    
    try:
        response = requests.post(DEEPSEEK_OCR_URL, json=payload, timeout=600)
        response.raise_for_status()
        print(response.json())
        # print(response.text)
        return response.json()["choices"][0]["message"]["content"]
    except Exception as e:
        return f"\n> **OCR Error for page:** {str(e)}\n"

def run_gemma3_summarizer(ocr_markdown):
    """Flow-preserving summarizer using Gemma 3 4B-IT."""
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
   - Follow the paper section by section (e.g., Introduction ➔ Related Work/Background ➔ Method ➔ Experiments/Results ➔ Discussion/Conclusion).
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
            {"role": "user", "content": user_prompt}
        ],
        "temperature": 0.2,
        "max_tokens": 4096
    }

    try:
        response = requests.post(GEMMA3_SERVER_URL, json=payload, timeout=600)
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]
    except Exception as e:
        return f"**Gemma 3 Processing Error:** {str(e)}"

def process_paper_pipeline(pdf_file, progress=gr.Progress()):
    if pdf_file is None:
        return [], "", "Please upload a PDF paper."
    
    progress(0.1, desc="Extracting PDF page images...")
    images = pdf_to_images(pdf_file.name)
    
    full_ocr_markdown = ""
    for idx, img in enumerate(images):
        progress((0.1 + 0.6 * ((idx + 1) / len(images))), desc=f"OCR processing page {idx + 1}/{len(images)}...")
        page_md = process_page_ocr(img)
        full_ocr_markdown += f"\n\n<!-- Page {idx + 1} -->\n" + page_md
    
    progress(0.8, desc="Generating Project Page with Gemma 3...")
    project_page_summary = run_gemma3_summarizer(full_ocr_markdown)
    
    progress(1.0, desc="Complete!")
    return images, full_ocr_markdown, project_page_summary


# Gradio Layout
with gr.Blocks(title="Paper to Project Page Converter") as demo:
    gr.Markdown("# 📄 Paper-to-Markdown & Project Page Generator")
    gr.Markdown("Pipeline: **DeepSeek-OCR-2 (llama.cpp:8080)** ➔ **Gemma 3 4B-IT (llama.cpp:8081)**")
    
    with gr.Row():
        with gr.Column(scale=1):
            pdf_input = gr.File(label="Upload Research Paper (PDF)", file_types=[".pdf"])
            submit_btn = gr.Button("Process Paper", variant="primary")
            gallery_output = gr.Gallery(label="Extracted Page Images", columns=2, height="auto")
            
        with gr.Column(scale=2):
            with gr.Tabs():
                with gr.TabItem("🚀 Flow-Preserving Project Page Summary"):
                    project_page_output = gr.Markdown(label="Generated Summary")
                
                with gr.TabItem("📝 Raw OCR Markdown"):
                    raw_ocr_output = gr.Code(language="markdown", label="OCR Text")

    submit_btn.click(
        fn=process_paper_pipeline,
        inputs=[pdf_input],
        outputs=[gallery_output, raw_ocr_output, project_page_output]
    )

if __name__ == "__main__":
    demo.queue().launch(
        server_name="0.0.0.0", 
        server_port=7860, 
        theme=gr.themes.Soft()
    )