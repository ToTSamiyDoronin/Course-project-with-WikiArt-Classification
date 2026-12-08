# Используем официальный образ PyTorch с поддержкой CPU
FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime

# Устанавливаем рабочую директорию
WORKDIR /app

# Копируем файл с зависимостями и устанавливаем их
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Копируем все файлы проекта
COPY . .

# Открываем порт 8000
EXPOSE 8000

# Команда для запуска микросервиса
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]