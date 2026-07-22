#!/bin/bash

echo "---------------------------------------------------"
echo "Starting DeepSeek-OCR-2 llama-server (Port 8080)..."
echo "---------------------------------------------------"
llama-server \
  -m /app/models/deepseek-ocr-2/deepseek-ocr-2-bf16.gguf \
  --mmproj /app/models/deepseek-ocr-2/mmproj-deepseek-ocr-2-bf16.gguf \
  --chat-template deepseek-ocr \
  --no-jinja --timeout 600 \
  --port 8080 \
  --temp 0 \
  -c 4096 \
  -ngl 0 &

echo "---------------------------------------------------"
echo "Starting Gemma 3 4B-IT llama-server (Port 8081)..."
echo "---------------------------------------------------"
llama-server \
  -m /app/models/gemma-3/gemma-3-4b-it-Q8_0.gguf \
  --port 8081 \
  --timeout 600 \
  -c 16384 \
  -ngl 0 &

echo "Waiting for models to allocate VRAM..."
sleep 15

echo "Starting Gradio Interface..."
python3 app.py