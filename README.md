# Multimodal RAG Pipeline (Ollama)

Streamlit-приложение для **RAG (Retrieval‑Augmented Generation)** по PDF: вы загружаете документ, приложение строит **векторный индекс (Chroma)** и отвечает на вопросы через **Ollama**.

Проект выполняет **мультимодальный парсинг** PDF:
- текст
- таблицы
- изображения и диаграммы (генерация описаний через **LLaVA / llava** в Ollama)

---

## Возможности

- 📄 **Загрузка и индексация PDF** из интерфейса Streamlit
- 🔎 **RAG‑ответы**: поиск релевантных фрагментов (top‑k) + генерация ответа LLM
- 🧾 **Источники**: показывает страницы и фрагменты, на которые опирается ответ
- 🖼️ **Изображения/диаграммы**: извлекает картинки из PDF и добавляет их описание (через `llava`) в индекс
- 📊 **Eval (LLM‑as‑a‑Judge)**: генерирует проверочные Q/A по документу и оценивает ответы
- 🐳 **Запуск в Docker Compose**: отдельный контейнер под Ollama и отдельный под приложение
- 🎛️ Поддержка **GPU** (в т.ч. закрепление за конкретным GPU)

---

## Как это работает (упрощённо)

1. Вы загружаете PDF в UI
2. `parser.py` извлекает содержимое постранично:
   - текст
   - таблицы (в Markdown)
   - изображения/диаграммы (описание через `llava`)
3. `rag_engine.py` режет страницы на чанки и создаёт **Chroma** (`./chroma_db`)
4. На вопрос пользователя берётся `k` релевантных чанков → LLM формирует ответ → UI показывает источники

---

## Структура проекта

Приложение импортирует модули как `from core...`, поэтому ожидается структура:

```
.
├─ app.py
├─ core/
│  ├─ __init__.py
│  ├─ parser.py
│  ├─ rag_engine.py
│  ├─ evaluator.py
│  └─ ollama_client.py
├─ Dockerfile
├─ docker-compose.yml
├─ requirements.txt
├─ setup_models.sh
├─ data/          # примонтированная папка для данных (опционально)
└─ chroma_db/     # создаётся автоматически (persist)
```

---

## Быстрый старт (Docker Compose)

### 1) Запуск сервисов

```bash
docker compose up -d --build
```

- Streamlit: `http://localhost:8502`
- Ollama API (с хоста): `http://localhost:11439` (проброшен на контейнерный `11434`)

### 2) Скачать модели в Ollama

Скрипт `setup_models.sh` подтягивает модели внутрь контейнера `ollama_service`:

```bash
bash setup_models.sh
```

Он делает `ollama pull` для:
- `gpt-oss:20b`
- `llava`
- `mxbai-embed-large:latest`

---

## Как пользоваться

1) Откройте Streamlit: `http://localhost:8502`
2) В сайдбаре загрузите PDF
3) Нажмите **Index Document**
4) Задайте вопрос в поле **"Задайте вопрос по документу"**
5) Разверните **"Источники"**, чтобы увидеть страницы и фрагменты

### Eval

Нажмите **"Запустить Eval‑тест"** — приложение:
- берёт первые 5 страниц
- генерирует несколько проверочных вопросов (Q/A)
- отвечает через RAG
- просит LLM‑судью выставить балл 0–10

---

## Парсинг изображений и диаграмм (LLaVA)

`core/parser.py` извлекает визуальный контент и добавляет его описание в текст страницы, чтобы он участвовал в поиске и отвечании.

Алгоритм по каждой странице:

1) **Встроенные изображения (raster)**
- извлекаются встроенные картинки страницы через `PyMuPDF (fitz)`
- выбираются самые крупные (по умолчанию до `max_images_per_page=2`)
- каждая картинка отправляется в Ollama `llava` и добавляется как `Image N description: ...`

2) **Векторные диаграммы/чертежи**
- если на странице нет встроенных растровых картинок, но есть векторные рисунки, страница рендерится в PNG
- PNG также описывается через `llava`

Описания добавляются в `page_content` вместе с текстом и таблицами, поэтому они попадают в индекс Chroma.

---

## Конфигурация

### Переменные окружения

- `OLLAMA_HOST` — базовый URL Ollama.

В `docker-compose.yml` для приложения уже задано:

```yaml
environment:
  - OLLAMA_HOST=http://ollama:11434
```

Локально (без Docker) обычно:

```bash
export OLLAMA_HOST=http://localhost:11434
```

### Порты

В `docker-compose.yml`:

- `11439:11434` — Ollama наружу (чтобы не занимать `11434` на хосте)
- `8502:8502` — Streamlit UI

Если нужно сменить, меняйте левую часть проброса `HOST:CONTAINER`.

### Модели

Файл `core/ollama_client.py`:

- LLM по умолчанию: `gpt-oss:20b`
- Embeddings: `mxbai-embed-large:latest`

Файл `core/parser.py`:

- Vision‑модель для описания картинок: `llava`

### Настройки парсера изображений

Параметры `MultimodalParser` можно переопределить в `app.py`, если нужно:

```python
from core.parser import MultimodalParser

parser = MultimodalParser(
    vision_model="llava",
    max_images_per_page=2,
    min_image_area=20_000,
    render_vector_pages=True,
    request_timeout_s=120,
)
```

---

## GPU: как закрепить Ollama за GPU #2

### Вариант A (Docker Compose)

В `docker-compose.yml` для сервиса `ollama`:

```yaml
deploy:
  resources:
    reservations:
      devices:
        - driver: nvidia
          device_ids: ["2"]
          capabilities: [gpu]
```

### Вариант B (Ollama: CUDA_VISIBLE_DEVICES)

Можно ограничить видимые GPU через переменную окружения. Добавьте в сервис `ollama`:

```yaml
environment:
  - CUDA_VISIBLE_DEVICES=2
```

---

## Хранилище и персистентность

- Модели Ollama сохраняются в Docker‑volume `ollama_data`.
- Векторы Chroma сохраняются в `./chroma_db` и примонтированы в контейнер приложения.

---

## Локальный запуск без Docker (опционально)

1) Установите зависимости:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2) Запустите Ollama и скачайте модели:

```bash
ollama serve
ollama pull gpt-oss:20b
ollama pull llava
ollama pull mxbai-embed-large:latest
```

3) Запустите приложение:

```bash
export OLLAMA_HOST=http://localhost:11434
streamlit run app.py --server.port=8502
```


## Демонстрация работспособности

Тестовый .pdf файл и скриншоты работы находятся в папке test