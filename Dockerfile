# FROM nvidia/cuda:12.2.2-devel-ubuntu22.04
FROM ubuntu:22.04 AS builder

# Avoid interactive prompts during apt install
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3-pip \
    python3-dev \
    git \
    curl \
    cmake \
    build-essential \
    libgomp1 \
    libgl1-mesa-glx \
    libglib2.0-0 \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

# Fix: Clone from ggml-org/llama.cpp with depth 1, and set explicit build parallelism (-j4)
RUN git clone --depth 1 https://github.com/ggml-org/llama.cpp /opt/llama.cpp && \
    cd /opt/llama.cpp && \
    cmake -B build -DGGML_CUDA=OFF -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON && \
    cmake --build build --config Release -j2

ENV PATH="/opt/llama.cpp/build/bin:${PATH}"

# Setup application directory
WORKDIR /app
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# --- BAKE MODEL WEIGHTS INTO CONTAINER IMAGE ---
RUN mkdir -p /app/models/deepseek-ocr-2 /app/models/gemma-3

# Download DeepSeek-OCR-2 GGUF + Multimodal Vision Projector
RUN hf download sabafallah/DeepSeek-OCR-2-GGUF \
  --include "deepseek-ocr-2-bf16.gguf" \
  --include "mmproj-deepseek-ocr-2-bf16.gguf" \
  --local-dir /app/models/deepseek-ocr-2

# Download Gemma 3 4B-IT GGUF
RUN hf download unsloth/gemma-3-4b-it-GGUF \
  --include "*Q8_0.gguf" \
  --local-dir /app/models/gemma-3

# Copy application source code and scripts
COPY . .
RUN chmod +x entrypoint.sh

# HF Spaces default port
EXPOSE 7860

ENTRYPOINT ["/app/entrypoint.sh"]