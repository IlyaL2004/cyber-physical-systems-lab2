### Инструкция по запуску
На 4 работа
1. Клонируем репозиторий

2. Установите Python‑зависимости для клиентских скриптов (локально, не в контейнере)

   **pip install requests pandas scikit-learn**

3. Запустите Docker‑контейнер из корня проекта

   **docker-compose up --build**

4. Выполните клиентский скрипт для 10 запросов

    **cd client**
    **python client.py**

В папке client появится файл inference_report.txt

5. Запустите оценку техник промптинга

    **python prompts_eval.py**

Через несколько минут будет создан файл prompting_evaluation_report.txt с таблицей метрик

Проверьте работоспособность сервиса (опционально):

Invoke-RestMethod -Uri http://localhost:8000/generate -Method POST -ContentType "application/json" -Body '{"prompt": "Hello, world!"}'
