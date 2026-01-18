FROM python:3.10-slim
RUN apt-get update && apt-get install -y \
    build-essential \
    # Новые библиотеки для поддержки графики (OpenCV/PDF)
    libgl1 \
    libglib2.0-0 \
    # Инструменты для PDF и OCR
    tesseract-ocr \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8502
CMD ["streamlit", "run", "app.py", "--server.port=8502", "--server.address=0.0.0.0"]