"""
Скрипт отправляет 10 произвольных запросов к LLM-сервису и формирует отчёт.
"""

import requests
import json
from typing import List, Tuple

# Адрес FastAPI сервиса
API_URL = "http://localhost:8000/generate"

# 10 произвольных запросов
SAMPLE_QUERIES = [
    "What is the capital of France?",
    "Explain quantum computing in simple terms.",
    "Write a short poem about autumn.",
    "How to make a classic Margherita pizza?",
    "What is the meaning of life?",
    "Translate 'Hello, how are you?' to Spanish.",
    "List three benefits of regular exercise.",
    "Who wrote 'War and Peace'?",
    "Give me a recipe for chocolate chip cookies.",
    "What is the tallest mountain in the world?",
]


def send_prompt(prompt: str, system_prompt: str = None) -> str:
    """
    Отправляет запрос к LLM-сервису и возвращает ответ.

    Args:
        prompt (str): пользовательский промпт.
        system_prompt (str, optional): системный промпт.

    Returns:
        str: ответ модели.
    """
    payload = {"prompt": prompt}
    if system_prompt:
        payload["system"] = system_prompt

    response = requests.post(API_URL, json=payload, timeout=60)
    response.raise_for_status()
    return response.json()["response"]


def generate_report(queries: List[str]) -> List[Tuple[str, str]]:
    """
    Генерирует отчёт с парами (запрос, ответ).

    Args:
        queries (List[str]): список запросов.

    Returns:
        List[Tuple[str, str]]: список кортежей (запрос, ответ).
    """
    results = []
    for i, q in enumerate(queries, 1):
        print(f"Processing query {i}/{len(queries)}: {q[:50]}...")
        answer = send_prompt(q)
        results.append((q, answer))
    return results


def save_report(results: List[Tuple[str, str]], filename: str = "inference_report.txt"):
    """
    Сохраняет отчёт в текстовый файл.

    Args:
        results (List[Tuple[str, str]]): результаты инференса.
        filename (str): имя файла.
    """
    with open(filename, "w", encoding="utf-8") as f:
        f.write("LLM Inference Report\n")
        f.write("=" * 80 + "\n\n")
        for i, (query, answer) in enumerate(results, 1):
            f.write(f"Query {i}: {query}\n")
            f.write(f"Response {i}:\n{answer}\n")
            f.write("-" * 80 + "\n\n")
    print(f"Report saved to {filename}")


if __name__ == "__main__":
    print("Starting inference test...")
    results = generate_report(SAMPLE_QUERIES)
    save_report(results)
    print("Done.")