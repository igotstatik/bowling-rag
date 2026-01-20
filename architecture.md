# Bowling Assistant — RAG-система для спортсменов

## Обзор проекта

Сервис-ассистент для боулинга на базе RAG (Retrieval-Augmented Generation). Классифицирует запросы пользователей, ищет релевантную информацию в базе знаний и генерирует ответы с помощью LLM.

### Бизнес-контекст
- Мобильное приложение для боулинга
- Общий чат спортсменов — вопросы от правил до психологии
- База знаний: PDF-документы (правила, техника, психология)

### Примеры вопросов
- "Где стоит 10-я кегля?"
- "Можно ли сбивать кеглю из желоба?"
- "Какие штрафы за несанкционированную полировку шаров?"
- "Я 3-й раз подряд промахиваюсь в 10-ю кеглю, что делать?"
- "Соперник давит морально, как защититься?"

---

## Технический стек

| Компонент | Технология | Версия/Модель |
|-----------|------------|---------------|
| Framework | LangChain | latest |
| API | FastAPI | latest |
| Vector DB | Qdrant | latest (Docker) |
| Embeddings | FlagEmbedding | BAAI/bge-m3 |
| Reranker | cross-encoder | ms-marco-MiniLM-L-6-v2 |
| LLM | OpenRouter API | deepseek/deepseek-r1-distill-qwen-32b |
| Monitoring | LangSmith | - |
| Config | Pydantic Settings + YAML | - |
| Deploy | Docker Compose | - |

### Требования к серверу
- RAM: 16GB
- CPU: 8 cores
- GPU: не требуется
- OS: Linux

### Оценка потребления RAM
- FastAPI app: ~200MB
- bge-m3: ~1.5GB
- cross-encoder reranker: ~500MB
- Qdrant: ~500MB
- Inference buffer: ~1-2GB
- **Итого: ~4-5GB**

---

## Архитектура

### Пайплайн обработки запроса

```
User Query
    │
    ▼
┌─────────────────────────┐
│     FastAPI Endpoint    │
│        /api/ask         │
└─────────────────────────┘
    │
    ▼
┌─────────────────────────┐
│   Intent Classifier     │
│      (LLM-based)        │
│                         │
│ Intents:                │
│ - RULES                 │
│ - TECHNIQUE             │
│ - PSYCHOLOGY            │
│ - EQUIPMENT             │
│ - GENERAL_SPORT         │
│ - OFF_TOPIC             │
└─────────────────────────┘
    │
    ├── OFF_TOPIC ──► "Я могу помочь только с вопросами о боулинге"
    │
    ▼ (остальные интенты)
┌─────────────────────────┐
│   Qdrant Vector Search  │
│       top_k=10          │
│  (bge-m3) │
└─────────────────────────┘
    │
    ▼
┌─────────────────────────┐
│       Reranker          │
│   cross-encoder → top_3 │
└─────────────────────────┘
    │
    ▼
┌─────────────────────────┐
│     LLM Generation      │
│      (OpenRouter)       │
│  context + query → ans  │
└─────────────────────────┘
    │
    ▼
┌─────────────────────────┐
│    Response + Source    │
└─────────────────────────┘
```

### Пайплайн индексации документов

```
PDF Documents
    │
    ▼
┌─────────────────────────┐
│     PDF Loader          │
│     (PyMuPDF)           │
└─────────────────────────┘
    │
    ▼
┌─────────────────────────┐
│   Text Chunking         │
│   chunk_size=500 tokens │
│   overlap=100 tokens    │
│   split_by=sentences    │
└─────────────────────────┘
    │
    ▼
┌─────────────────────────┐
│   Embedding Generation  │
│  bge-m3   │
└─────────────────────────┘
    │
    ▼
┌─────────────────────────┐
│   Qdrant Upsert         │
│   + metadata (source,   │
│     page, chunk_id)     │
└─────────────────────────┘
```

---

## Структура проекта

```
bowling-assistant/
├── config/
│   └── config.yaml              # основной конфиг
├── src/
│   ├── api/
│   │   ├── __init__.py
│   │   ├── main.py              # FastAPI app, lifespan
│   │   └── routes.py            # endpoints (/ask, /health, /ingest)
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py            # Pydantic Settings, загрузка YAML
│   │   └── dependencies.py      # DI: получение сервисов
│   ├── services/
│   │   ├── __init__.py
│   │   ├── classifier.py        # Intent classification (LLM-based)
│   │   ├── retriever.py         # Qdrant search + reranker
│   │   ├── generator.py         # LLM generation
│   │   └── pipeline.py          # Orchestration всего RAG
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py           # Pydantic: QueryRequest, QueryResponse, etc.
│   └── ingestion/
│       ├── __init__.py
│       ├── loader.py            # PDF loading (PyMuPDF)
│       ├── chunker.py           # Text splitting
│       └── indexer.py           # Embedding + Qdrant upsert
├── data/
│   └── documents/               # PDF файлы для индексации
├── scripts/
│   ├── ingest.py                # CLI скрипт индексации
│   └── test_queries.py          # Тестовые запросы
├── tests/
│   ├── __init__.py
│   ├── test_classifier.py
│   ├── test_retriever.py
│   └── test_pipeline.py
├── docker-compose.yaml
├── Dockerfile
├── requirements.txt
├── .env.example
└── README.md
```

---

## Конфигурация

### config/config.yaml

```yaml
# LLM Settings
llm:
  provider: openrouter
  model: deepseek/deepseek-r1-distill-qwen-32b
  temperature: 0.3
  max_tokens: 1024
  
# Fallback LLM (для сравнения на демо)
llm_fallback:
  provider: openrouter
  model: qwen/qwen-2.5-7b-instruct
  temperature: 0.3
  max_tokens: 1024

# Embeddings
embeddings:
  model: intfloat/bge-m3
  device: cpu

# Reranker
reranker:
  model: cross-encoder/ms-marco-MiniLM-L-6-v2
  device: cpu
  top_k: 3

# Retrieval
retrieval:
  top_k: 10

# Chunking
chunking:
  chunk_size: 500
  chunk_overlap: 100

# Qdrant
qdrant:
  host: qdrant
  port: 6333
  collection: bowling_docs

# Intent Classification
intents:
  - RULES
  - TECHNIQUE  
  - PSYCHOLOGY
  - EQUIPMENT
  - GENERAL_SPORT
  - OFF_TOPIC

# LangSmith
langsmith:
  enabled: true
  project: bowling-assistant
```

### .env.example

```bash
OPENROUTER_API_KEY=your_openrouter_api_key
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_api_key
LANGCHAIN_PROJECT=bowling-assistant
```

---

## Docker

### Dockerfile

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Download models on build (cache them)
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/bge-m3')"
RUN python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### docker-compose.yaml

```yaml
version: '3.8'

services:
  app:
    build: .
    ports:
      - "8000:8000"
    volumes:
      - ./config:/app/config
      - ./data:/app/data
    env_file:
      - .env
    depends_on:
      qdrant:
        condition: service_healthy
    restart: unless-stopped

  qdrant:
    image: qdrant/qdrant:latest
    ports:
      - "6333:6333"
      - "6334:6334"
    volumes:
      - qdrant_data:/qdrant/storage
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:6333/readiness"]
      interval: 10s
      timeout: 5s
      retries: 5
    restart: unless-stopped

volumes:
  qdrant_data:
```

---

## API Endpoints

### POST /api/ask
Основной endpoint для вопросов.

**Request:**
```json
{
  "query": "Где стоит 10-я кегля?",
  "language": "ru"  // optional, auto-detect
}
```

**Response:**
```json
{
  "answer": "10-я кегля находится в правом заднем углу...",
  "intent": "RULES",
  "sources": [
    {
      "document": "USBC Playing Rules 2024-2025",
      "page": 15,
      "chunk": "Rule 1: Pin Placement..."
    }
  ],
  "confidence": 0.92,
  "latency_ms": 1250
}
```

### POST /api/ingest
Добавление новых документов в базу знаний.

**Request:**
```json
{
  "file_path": "/app/data/documents/new_guide.pdf"
}
```

**Response:**
```json
{
  "status": "success",
  "chunks_added": 45,
  "document": "new_guide.pdf"
}
```

### GET /api/health
Health check.

**Response:**
```json
{
  "status": "healthy",
  "qdrant": "connected",
  "models_loaded": true
}
```

### GET /api/config
Текущая конфигурация (для отладки).

---

## Промпты

### Intent Classification Prompt

```
You are an intent classifier for a bowling assistant chatbot.

Classify the user's query into ONE of these categories:
- RULES: Questions about bowling rules, regulations, scoring, penalties
- TECHNIQUE: Questions about bowling technique, form, throws, spare shooting
- PSYCHOLOGY: Questions about mental game, pressure, stress, focus, confidence
- EQUIPMENT: Questions about bowling balls, shoes, gear
- GENERAL_SPORT: General questions about bowling as a sport
- OFF_TOPIC: Questions not related to sports/bowling at all

User query: {query}

Respond with ONLY the category name, nothing else.
```

### RAG Generation Prompt

```
You are a helpful bowling assistant for athletes. Answer the question based on the provided context.

Rules:
1. Answer in the same language as the question
2. If the context doesn't contain relevant information, say so honestly
3. Be concise but complete
4. If discussing technique, be specific and actionable
5. For rules questions, cite the specific rule if available

Context:
{context}

Question: {query}

Answer:
```

---

## База знаний (документы)

### Источники для индексации

| Документ | Страниц | Тип контента |
|----------|---------|--------------|
| USBC Playing Rules 2024-2025 | 96 | Правила, регламент |
| 2025-2026 League Level Handbook | 14 | Лиги, организация |
| How to handle pressure and anxiety in sport | 5 | Психология |
| Special Olympics Bowling Coaching Guide | ~60 | Техника, подходы |
| BOWL.com Fundamentals | web | Mental game |

### Метаданные чанков

При индексации сохраняем:
```python
{
    "chunk_id": "usbc_rules_chunk_042",
    "source": "USBC Playing Rules 2024-2025",
    "page": 15,
    "content_type": "rules",  # rules/technique/psychology/equipment
    "language": "en",
    "indexed_at": "2025-01-12T10:00:00Z"
}
```

---

## Мультиязычность

### Поддерживаемые языки
- English
- Russian

### Как работает
1. **Embeddings** — bge-m3 поддерживает cross-lingual retrieval
2. **Query на русском** может найти релевантный чанк на английском
3. **LLM** отвечает на языке вопроса (указано в промпте)

---

## Мониторинг (LangSmith)

### Что трекаем
- Full trace каждого запроса (classifier → retriever → reranker → LLM)
- Latency каждого шага
- Token usage
- Input/output на каждом шаге

### Настройка
```python
import os
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = "..."
os.environ["LANGCHAIN_PROJECT"] = "bowling-assistant"
```

---

## Узкие места при масштабировании (1000 RPS)

| Компонент | Проблема | Решение |
|-----------|----------|---------|
| Embeddings (CPU) | ~50-100ms/запрос | GPU / отдельный сервис / батчинг |
| Reranker (CPU) | ~30-50ms на 10 docs | GPU / отключить для простых запросов |
| Qdrant | ОК до ~10K RPS | Шардинг, реплики |
| LLM API | Rate limits, 1-3s latency | Кэширование, несколько провайдеров |
| FastAPI | ~500-1000 RPS single instance | Горизонтальное масштабирование |

### Рекомендации для прода
1. **Redis кэш** — для частых/похожих вопросов
2. **GPU** — для embeddings и reranker
3. **Replicas** — несколько инстансов app за load balancer
4. **Rate limiting** — защита от спама

---

## Feedback Loop с экспертами

### Процесс улучшения качества

```
1. Сбор данных
   └── LangSmith логирует все вопросы и ответы

2. Разметка экспертами (тренерами)
   └── Оценка: correct / partially_correct / incorrect
   └── Комментарии: что не так, как исправить

3. Анализ ошибок
   ├── Retrieval failure — не нашли нужный чанк
   ├── Reranker failure — нужный чанк не попал в top-3
   ├── Generation failure — LLM плохо сформулировала
   └── Knowledge gap — нет информации в базе

4. Улучшения
   ├── Добавление документов в базу
   ├── Корректировка промптов
   ├── Fine-tuning reranker (если нужно)
   └── Улучшение чанкинга
```

### Метрики качества

| Метрика | Как измерять |
|---------|--------------|
| Intent Accuracy | Тестовый датасет с размеченными интентами |
| Retrieval Recall@K | Есть ли нужный чанк в top-K |
| Answer Correctness | Экспертная оценка (1-5) |
| User Satisfaction | Thumbs up/down в интерфейсе |

---

## Команды для разработки

### Локальный запуск
```bash
# Поднять Qdrant
docker-compose up -d qdrant

# Установить зависимости
pip install -r requirements.txt

# Индексация документов
python scripts/ingest.py

# Запуск API
uvicorn src.api.main:app --reload
```

### Production запуск
```bash
# Создать .env из примера
cp .env.example .env
# Заполнить API ключи

# Запуск всего стека
docker-compose up -d --build

# Индексация (внутри контейнера)
docker-compose exec app python scripts/ingest.py
```

### Тестирование
```bash
# Unit тесты
pytest tests/

# Тестовые запросы
python scripts/test_queries.py
```

---

## Requirements.txt

```
# API
fastapi>=0.109.0
uvicorn>=0.27.0
pydantic>=2.0.0
pydantic-settings>=2.0.0
python-multipart>=0.0.6

# LangChain
langchain>=0.1.0
langchain-community>=0.0.10
langchain-openai>=0.0.5

# Vector DB
qdrant-client>=1.7.0

# Embeddings & Reranker
sentence-transformers>=2.2.0
torch>=2.0.0

# PDF Processing
pymupdf>=1.23.0

# Config
pyyaml>=6.0.0

# HTTP Client
httpx>=0.26.0

# Utilities
python-dotenv>=1.0.0
```

---

## TODO / Future Improvements

- [ ] Redis кэширование для частых запросов
- [ ] WebSocket для streaming ответов
- [ ] Admin UI для управления базой знаний
- [ ] A/B тестирование промптов
- [ ] Fine-tuned reranker на доменных данных
- [ ] Голосовой ввод (speech-to-text)
