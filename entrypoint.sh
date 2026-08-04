#!/bin/bash
set -e

DEEPSEEK_OCR_BASE_URL="${DEEPSEEK_OCR_BASE_URL:-http://deepseek:8080}"
GEMMA_BASE_URL="${GEMMA_BASE_URL:-http://gemma:8080}"
APP_HOST="${APP_HOST:-0.0.0.0}"
APP_PORT="${APP_PORT:-8000}"

echo "[entrypoint] Waiting for DeepSeek-OCR-2 server (${DEEPSEEK_OCR_BASE_URL})..."
until curl -sf "${DEEPSEEK_OCR_BASE_URL}/health" > /dev/null 2>&1; do
  echo "[entrypoint] DeepSeek-OCR-2 not ready, retrying in 5s..."
  sleep 5
done
echo "[entrypoint] DeepSeek-OCR-2 is ready."

echo "[entrypoint] Waiting for Gemma server (${GEMMA_BASE_URL})..."
until curl -sf "${GEMMA_BASE_URL}/health" > /dev/null 2>&1; do
  echo "[entrypoint] Gemma not ready, retrying in 5s..."
  sleep 5
done
echo "[entrypoint] Gemma is ready."

echo "[entrypoint] Starting FastAPI application on ${APP_HOST}:${APP_PORT}..."
exec uvicorn app:app --host "${APP_HOST}" --port "${APP_PORT}"
