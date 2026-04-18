#!/bin/bash
set -e

# Запускаем Ollama в фоновом режиме
ollama serve &
OLLAMA_PID=$!

# Ждём, пока сервер Ollama начнёт отвечать
echo "Waiting for Ollama to start..."
until curl -s http://localhost:11434/api/tags > /dev/null; do
    sleep 2
done

# Загружаем модель Qwen2.5:0.5b 
ollama pull qwen2.5:0.5b

# Запускаем FastAPI
exec uvicorn main:app --host 0.0.0.0 --port 8000