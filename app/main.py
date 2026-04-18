"""
FastAPI сервис, проксирующий запросы к Ollama.
"""

import logging
import json
from typing import Optional, Dict, Any

import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="LLM SMS Spam Detection Service")

# URL Ollama сервера внутри контейнера
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:0.5b"


class GenerateRequest(BaseModel):
    """
    Модель запроса для генерации текста.
    """
    prompt: str
    system: Optional[str] = None
    stream: bool = False
    options: Optional[Dict[str, Any]] = None


class GenerateResponse(BaseModel):
    """
    Модель ответа от LLM.
    """
    response: str
    model: str
    done: bool


@app.post("/generate", response_model=GenerateResponse)
async def generate_text(request: GenerateRequest) -> GenerateResponse:
    """
    Эндпоинт для генерации текста. Проксирует запрос к Ollama.

    Args:
        request (GenerateRequest): запрос с промптом и параметрами.

    Returns:
        GenerateResponse: ответ модели.

    Raises:
        HTTPException: если Ollama недоступен или вернул ошибку.
    """
    payload = {
        "model": MODEL_NAME,
        "prompt": request.prompt,
        "stream": request.stream,
    }
    if request.system:
        payload["system"] = request.system
    if request.options:
        payload["options"] = request.options

    try:
        logger.info(f"Sending request to Ollama: {payload['prompt'][:100]}...")
        response = requests.post(OLLAMA_URL, json=payload, timeout=60)
        response.raise_for_status()
        data = response.json()
        return GenerateResponse(
            response=data.get("response", ""),
            model=data.get("model", MODEL_NAME),
            done=data.get("done", True)
        )
    except requests.exceptions.RequestException as e:
        logger.error(f"Ollama request failed: {e}")
        raise HTTPException(status_code=503, detail="LLM service unavailable")
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.get("/health")
async def health_check():
    """Проверка работоспособности сервиса."""
    return {"status": "ok", "ollama": OLLAMA_URL}