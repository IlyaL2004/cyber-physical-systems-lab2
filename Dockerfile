FROM python:3.12-bookworm

# Установка системных зависимостей, включая zstd для распаковки Ollama
RUN apt-get update && \
    apt-get install -y curl zstd && \
    curl -fsSL https://ollama.com/install.sh | sh && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Установка Python-зависимостей
COPY requirements.txt /tmp/
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Рабочая директория
WORKDIR /app

# Копируем код приложения
COPY app/ /app/

# Делаем скрипт запуска исполняемым
RUN chmod +x /app/start_services.sh

# Пробрасываем порт FastAPI
EXPOSE 8000

# Запускаем Ollama в фоне и FastAPI
CMD ["/app/start_services.sh"]