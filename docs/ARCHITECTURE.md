# Bowling RAG Assistant — Техническая документация

## Оглавление

1. [Обзор системы](#1-обзор-системы)
2. [Архитектура](#2-архитектура)
3. [Структура проекта](#3-структура-проекта)
4. [Компоненты и обоснование выбора](#4-компоненты-и-обоснование-выбора)
5. [Workflow обработки запроса](#5-workflow-обработки-запроса)
6. [Pipeline индексации документов](#6-pipeline-индексации-документов)
7. [API Endpoints](#7-api-endpoints)
8. [Текущие лимиты и производительность](#8-текущие-лимиты-и-производительность)
9. [Слабые места](#9-слабые-места)
10. [Масштабирование](#10-масштабирование)
11. [Диаграммы](#11-диаграммы)

---

## 1. Обзор системы

**Bowling RAG Assistant** — интеллектуальный ассистент для боулинг-сообщества, построенный на архитектуре RAG (Retrieval-Augmented Generation).

### Ключевые возможности

| Функция | Описание |
|---------|----------|
| Классификация интентов | Автоматическое определение типа вопроса (правила, техника, психология и т.д.) |
| Семантический поиск | Поиск релевантной информации в базе знаний по смыслу, а не по ключевым словам |
| Реранкинг | Переоценка найденных результатов для повышения точности |
| Генерация ответов | Формирование ответа на основе найденного контекста с помощью LLM |
| Фильтрация off-topic | Отклонение вопросов, не связанных с боулингом |

### Текущая база знаний

- **4 документа** (3 PDF + 1 Markdown)
- **1326 чанков** проиндексировано
- Правила USBC 2025-2026, руководство по лигам, техника броска, психология игры

---

## 2. Архитектура

### Высокоуровневая схема

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              КЛИЕНТЫ                                         │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐                       │
│  │  Web UI      │  │  REST API    │  │  Curl/HTTP   │                       │
│  │  (браузер)   │  │  клиенты     │  │  запросы     │                       │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘                       │
└─────────┼─────────────────┼─────────────────┼───────────────────────────────┘
          │                 │                 │
          └─────────────────┼─────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         FASTAPI APPLICATION                                  │
│                              :8000                                           │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │                         API Layer (routes.py)                          │ │
│  │   POST /api/ask    POST /api/ingest    GET /api/health    GET /       │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│                                    │                                         │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │                      RAG Pipeline (pipeline.py)                        │ │
│  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌────────────┐ │ │
│  │  │  Classifier  │→ │  Retriever   │→ │  Reranker    │→ │ Generator  │ │ │
│  │  │  (LangChain) │  │  (Qdrant)    │  │(CrossEncoder)│  │ (LangChain)│ │ │
│  │  └──────────────┘  └──────────────┘  └──────────────┘  └────────────┘ │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│                                    │                                         │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │                         ML Models (локально)                           │ │
│  │  ┌─────────────────────────────┐  ┌─────────────────────────────────┐ │ │
│  │  │   BAAI/bge-m3 (568M)        │  │  cross-encoder/ms-marco (22M)   │ │ │
│  │  │   Embeddings Model          │  │  Reranker Model                 │ │ │
│  │  └─────────────────────────────┘  └─────────────────────────────────┘ │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────────────────┘
          │                                           │
          ▼                                           ▼
┌─────────────────────┐  ┌─────────────────────┐  ┌─────────────────────┐
│      QDRANT         │  │       REDIS         │  │    OPENROUTER       │
│   Vector Database   │  │   Queue (ARQ)       │  │    LLM API          │
│      :6333          │  │      :6379          │  │   (Mistral 24B)     │
│                     │  │                     │  │                     │
│  • 1326 vectors     │  │  • Background jobs  │  │  • Classification   │
│  • 1024 dimensions  │  │  • Task queue       │  │  • Generation       │
│  • HNSW index       │  │                     │  │                     │
└─────────────────────┘  └─────────────────────┘  └─────────────────────┘
```

### Компоненты Docker Compose

```
┌─────────────────────────────────────────────────────────────────┐
│                    Docker Compose Network                        │
│                    (bowling-network)                             │
│                                                                  │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────┐ │
│  │    app      │  │ arq-worker  │  │   qdrant    │  │  redis  │ │
│  │   :8000     │  │  (background)│  │   :6333    │  │  :6379  │ │
│  │             │  │             │  │   :6334    │  │         │ │
│  │  FastAPI    │  │  ARQ Tasks  │  │  VectorDB  │  │  Queue  │ │
│  └─────────────┘  └─────────────┘  └─────────────┘  └─────────┘ │
│                                                                  │
│  Volumes:                                                        │
│  • qdrant_data → /qdrant/storage                                │
│  • redis_data  → /data                                          │
│  • ./config    → /app/config                                    │
│  • ./docs_raw  → /app/docs_raw                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 3. Структура проекта

```
bowling_rag/
│
├── config/
│   └── config.yaml              # Конфигурация всех компонентов
│
├── src/
│   ├── api/                     # API Layer
│   │   ├── __init__.py
│   │   ├── main.py              # FastAPI приложение, lifespan, static files
│   │   └── routes.py            # Эндпоинты: /ask, /health, /ingest, /config
│   │
│   ├── core/                    # Ядро приложения
│   │   ├── __init__.py
│   │   ├── config.py            # Pydantic Settings, загрузка YAML
│   │   └── dependencies.py      # Dependency Injection
│   │
│   ├── services/                # Бизнес-логика
│   │   ├── __init__.py
│   │   ├── classifier.py        # Классификация интентов (LangChain + LLM)
│   │   ├── retriever.py         # Поиск в Qdrant + BGE-M3 embeddings
│   │   ├── reranker.py          # Переранжирование (CrossEncoder)
│   │   ├── generator.py         # Генерация ответов (LangChain + LLM)
│   │   └── pipeline.py          # Оркестрация RAG pipeline
│   │
│   ├── ingestion/               # Индексация документов
│   │   ├── __init__.py
│   │   ├── loader.py            # Загрузка PDF (PyMuPDF) и Markdown
│   │   ├── chunker.py           # Разбиение на чанки (LangChain)
│   │   └── indexer.py           # Создание embeddings и запись в Qdrant
│   │
│   ├── models/                  # Pydantic схемы
│   │   ├── __init__.py
│   │   └── schemas.py           # AskRequest, AskResponse, Source, etc.
│   │
│   ├── workers/                 # Фоновые задачи
│   │   ├── __init__.py
│   │   └── tasks.py             # ARQ worker, асинхронная обработка
│   │
│   └── static/                  # Веб-интерфейс
│       └── index.html           # Чат-интерфейс (HTML/CSS/JS)
│
├── scripts/
│   ├── ingest.py                # CLI для индексации документов
│   └── test_queries.py          # Тестовые запросы
│
├── docs_raw/                    # Исходные документы для индексации
│   ├── Rulebook-25-26_Nov-20-2025.pdf
│   ├── LeagueLevelHandbook3-0.pdf
│   ├── Bowling+Coaching+Guide.pdf
│   └── mental_game_bowl_com.md
│
├── docs/
│   └── ARCHITECTURE.md          # Эта документация
│
├── docker-compose.yaml          # Оркестрация контейнеров
├── Dockerfile                   # Сборка образа приложения
├── requirements.txt             # Python зависимости
├── .env                         # Переменные окружения (API ключи)
└── CLAUDE.md                    # Контекст для разработки
```

### Детальное описание модулей

#### `src/api/` — API Layer

| Файл | Назначение |
|------|------------|
| `main.py` | Инициализация FastAPI, CORS, статические файлы, lifespan events |
| `routes.py` | Определение эндпоинтов, валидация запросов, обработка ошибок |

#### `src/services/` — Бизнес-логика

| Файл | Назначение | Зависимости |
|------|------------|-------------|
| `classifier.py` | Определение интента запроса | LangChain, OpenRouter API |
| `retriever.py` | Семантический поиск в базе знаний | Qdrant, BGE-M3 |
| `reranker.py` | Переранжирование результатов | CrossEncoder |
| `generator.py` | Генерация финального ответа | LangChain, OpenRouter API |
| `pipeline.py` | Оркестрация всех этапов | Все сервисы |

#### `src/ingestion/` — Pipeline индексации

| Файл | Назначение | Зависимости |
|------|------------|-------------|
| `loader.py` | Извлечение текста из PDF/MD | PyMuPDF |
| `chunker.py` | Разбиение на семантические чанки | LangChain TextSplitter |
| `indexer.py` | Создание векторов и запись в БД | BGE-M3, Qdrant |

---

## 4. Компоненты и обоснование выбора

### 4.1 Vector Database: Qdrant

**Выбор:** Qdrant

**Альтернативы:** Pinecone, Weaviate, Milvus, ChromaDB, FAISS

| Критерий | Qdrant | Pinecone | ChromaDB | FAISS |
|----------|--------|----------|----------|-------|
| Self-hosted | ✅ | ❌ (SaaS) | ✅ | ✅ |
| Production-ready | ✅ | ✅ | ⚠️ | ⚠️ |
| Фильтрация | ✅ Payload | ✅ | ✅ | ❌ |
| Масштабирование | ✅ Кластер | ✅ | ❌ | ❌ |
| REST + gRPC | ✅ | ✅ | ❌ | ❌ |
| Русский язык | ✅ | ✅ | ✅ | ✅ |

**Почему Qdrant:**
1. **Self-hosted** — полный контроль над данными, нет vendor lock-in
2. **Production-ready** — используется в крупных проектах, стабилен
3. **Filtering** — фильтрация по метаданным (документ, страница, тип)
4. **Горизонтальное масштабирование** — шардинг и репликация из коробки
5. **Бесплатный** — open-source, Apache 2.0

---

### 4.2 Embedding Model: BAAI/bge-m3

**Выбор:** BAAI/bge-m3 (568M параметров)

**Альтернативы:** multilingual-e5-base, OpenAI ada-002, Cohere embed

| Критерий | BGE-M3 | e5-base | OpenAI ada-002 |
|----------|--------|---------|----------------|
| Контекст | 8192 токенов | 512 токенов | 8191 токенов |
| Русский язык | ✅ #1 ruMTEB | ⚠️ средний | ⚠️ средний |
| Self-hosted | ✅ | ✅ | ❌ (API) |
| Dense + Sparse | ✅ | ❌ | ❌ |
| Размерность | 1024 | 768 | 1536 |

**Почему BGE-M3:**
1. **Лидер на ruMTEB** — лучшие результаты для русского языка
2. **8192 токенов** — можно индексировать длинные документы без потери контекста
3. **Multi-vector** — поддерживает dense + sparse + multi-vector retrieval
4. **Кросс-языковой** — 100+ языков, пользователи могут спрашивать на русском по английским документам
5. **Self-hosted** — нет зависимости от внешних API

---

### 4.3 Reranker: cross-encoder/ms-marco-MiniLM-L-6-v2

**Выбор:** CrossEncoder на базе MiniLM

**Зачем нужен:**
```
Bi-encoder (BGE-M3):     Query → Vector    Document → Vector    → Cosine similarity
Cross-encoder (Reranker): Query + Document → Score (более точный)
```

| Этап | Модель | Скорость | Точность |
|------|--------|----------|----------|
| Retrieval | BGE-M3 (bi-encoder) | ⚡ Быстро (1000+ docs/sec) | 🎯 Хорошая |
| Reranking | CrossEncoder | 🐌 Медленно (10-50 docs/sec) | 🎯🎯 Отличная |

**Стратегия:**
1. Retrieval: получаем top-10 из Qdrant (быстро)
2. Reranking: переранжируем top-10 → выбираем top-3 (точно)

---

### 4.4 LLM: Mistral Small 3.2 24B

**Выбор:** mistralai/mistral-small-3.2-24b-instruct (через OpenRouter)

**Альтернативы рассмотренные:**

| Модель | Размер | Проблема |
|--------|--------|----------|
| DeepSeek R1 Distill | 32B | Reasoning mode — пустые ответы при низком max_tokens |
| Qwen 3 32B | 32B | Reasoning mode — те же проблемы |
| Qwen 2.5 Coder | 32B | Пустые ответы |
| GPT-4 | - | Дорого, закрытый |

**Почему Mistral Small 3.2:**
1. **24B параметров** — достаточно для качественной генерации
2. **Instruct-tuned** — хорошо следует инструкциям
3. **Нет reasoning mode** — стабильные ответы
4. **Open-source** — Apache 2.0, можно self-host при необходимости
5. **Цена** — $0.1/M input, $0.3/M output (через OpenRouter)

**Для классификации:** qwen/qwen-2.5-7b-instruct (быстрый, дешёвый)

---

### 4.5 Framework: LangChain

**Почему LangChain:**
1. **Стандарт индустрии** — много примеров, документации
2. **LCEL (LangChain Expression Language)** — декларативные цепочки
3. **Интеграции** — готовые коннекторы к Qdrant, OpenRouter
4. **Tracing** — интеграция с LangSmith для отладки

---

### 4.6 Queue: ARQ (вместо Celery)

**Почему ARQ:**

| Критерий | ARQ | Celery |
|----------|-----|--------|
| Async-native | ✅ asyncio | ❌ sync |
| Сложность | Простой | Сложный |
| Конфигурация | 1 файл | Много |
| Совместимость с FastAPI | ✅ Идеальная | ⚠️ Требует адаптации |
| Производительность | ✅ Высокая | ✅ Высокая |

---

## 5. Workflow обработки запроса

### Sequence Diagram

```
┌────────┐     ┌─────────┐     ┌────────────┐     ┌──────────┐     ┌─────────┐     ┌───────────┐
│ Client │     │ FastAPI │     │ Classifier │     │ Retriever│     │Reranker │     │ Generator │
└───┬────┘     └────┬────┘     └─────┬──────┘     └────┬─────┘     └────┬────┘     └─────┬─────┘
    │               │                │                 │                │                │
    │ POST /ask     │                │                 │                │                │
    │ {"query":...} │                │                 │                │                │
    │──────────────>│                │                 │                │                │
    │               │                │                 │                │                │
    │               │ classify(query)│                 │                │                │
    │               │───────────────>│                 │                │                │
    │               │                │                 │                │                │
    │               │                │ LLM API call    │                │                │
    │               │                │ (Qwen 7B)       │                │                │
    │               │                │                 │                │                │
    │               │   intent       │                 │                │                │
    │               │<───────────────│                 │                │                │
    │               │                │                 │                │                │
    │               │ [if OFF_TOPIC] │                 │                │                │
    │               │ return refusal │                 │                │                │
    │               │                │                 │                │                │
    │               │ retrieve(query, top_k=10)        │                │                │
    │               │─────────────────────────────────>│                │                │
    │               │                │                 │                │                │
    │               │                │                 │ embed(query)   │                │
    │               │                │                 │ BGE-M3         │                │
    │               │                │                 │                │                │
    │               │                │                 │ search Qdrant  │                │
    │               │                │                 │                │                │
    │               │   10 chunks    │                 │                │                │
    │               │<─────────────────────────────────│                │                │
    │               │                │                 │                │                │
    │               │ rerank(query, chunks)            │                │                │
    │               │─────────────────────────────────────────────────>│                │
    │               │                │                 │                │                │
    │               │                │                 │                │ CrossEncoder   │
    │               │                │                 │                │ score pairs    │
    │               │                │                 │                │                │
    │               │   top 3 chunks │                 │                │                │
    │               │<─────────────────────────────────────────────────│                │
    │               │                │                 │                │                │
    │               │ generate(query, context, intent) │                │                │
    │               │─────────────────────────────────────────────────────────────────>│
    │               │                │                 │                │                │
    │               │                │                 │                │                │ LLM API
    │               │                │                 │                │                │ Mistral
    │               │                │                 │                │                │
    │               │   answer       │                 │                │                │
    │               │<─────────────────────────────────────────────────────────────────│
    │               │                │                 │                │                │
    │  response     │                │                 │                │                │
    │  {answer,     │                │                 │                │                │
    │   intent,     │                │                 │                │                │
    │   sources,    │                │                 │                │                │
    │   latency}    │                │                 │                │                │
    │<──────────────│                │                 │                │                │
    │               │                │                 │                │                │
```

### Этапы обработки

| # | Этап | Компонент | Время | Описание |
|---|------|-----------|-------|----------|
| 1 | **Classification** | Qwen 7B | ~500-800ms | Определение интента (RULES/TECHNIQUE/...) |
| 2 | **OFF_TOPIC check** | Pipeline | <1ms | Если OFF_TOPIC → возврат отказа |
| 3 | **Embedding** | BGE-M3 | ~50-100ms | Создание вектора запроса (1024 dim) |
| 4 | **Retrieval** | Qdrant | ~10-30ms | Поиск top-10 похожих чанков (HNSW) |
| 5 | **Reranking** | CrossEncoder | ~200-500ms | Переоценка 10 чанков → top-3 |
| 6 | **Generation** | Mistral 24B | ~3-10s | Генерация ответа на основе контекста |

**Общее время:** 4-12 секунд (зависит от сложности запроса и нагрузки LLM API)

---

## 6. Pipeline индексации документов

### Процесс индексации

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   docs_raw/     │     │    Loader       │     │    Chunker      │     │    Indexer      │
│                 │     │                 │     │                 │     │                 │
│ • PDF файлы     │────>│ • PyMuPDF       │────>│ • Recursive     │────>│ • BGE-M3        │
│ • Markdown      │     │ • Markdown      │     │   TextSplitter  │     │ • Qdrant        │
│                 │     │                 │     │                 │     │                 │
│ 4 документа     │     │ 192 страницы    │     │ 1326 чанков     │     │ 1326 векторов   │
└─────────────────┘     └─────────────────┘     └─────────────────┘     └─────────────────┘
```

### Параметры чанкинга

| Параметр | Значение | Обоснование |
|----------|----------|-------------|
| `chunk_size` | 500 токенов | Оптимальный баланс: достаточно контекста, не слишком много шума |
| `chunk_overlap` | 100 токенов | 20% overlap — сохраняет контекст на границах |
| `separators` | `["\n\n", "\n", " "]` | Сначала по параграфам, потом по строкам |

### Метаданные чанка

```python
{
    "document": "Rulebook-25-26_Nov-20-2025.pdf",
    "page": 45,
    "chunk_index": 123,
    "source_type": "pdf"
}
```

### Запуск индексации

```bash
# Первичная индексация
docker compose exec app python scripts/ingest.py

# Переиндексация (удаляет старую коллекцию)
docker compose exec app python scripts/ingest.py --recreate

# Добавление новых документов
# 1. Положить файлы в docs_raw/
# 2. Запустить индексацию
```

---

## 7. API Endpoints

### POST /api/ask

**Основной endpoint для вопросов**

```bash
curl -X POST http://localhost:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "Как правильно прицеливаться при броске?"}'
```

**Request:**
```json
{
    "query": "string (required)",
    "top_k": 10,        // опционально, количество документов для поиска
    "rerank_top_k": 3   // опционально, количество после реранкинга
}
```

**Response:**
```json
{
    "answer": "Для правильного прицеливания...",
    "intent": "TECHNIQUE",
    "sources": [
        {
            "document": "Bowling+Coaching+Guide.pdf",
            "page": 59,
            "chunk": "Pin Bowling: Bowlers using this technique...",
            "score": -8.887
        }
    ],
    "confidence": 0.85,
    "latency_ms": 5432
}
```

### GET /api/health

**Проверка работоспособности**

```bash
curl http://localhost:8000/api/health
```

**Response:**
```json
{
    "status": "healthy",
    "qdrant": "connected",
    "models_loaded": true
}
```

### POST /api/ingest

**Добавление документов (для будущего расширения)**

```bash
curl -X POST http://localhost:8000/api/ingest \
  -H "Content-Type: application/json" \
  -d '{"path": "/app/docs_raw/new_document.pdf"}'
```

### GET /api/config

**Текущая конфигурация (debug)**

```bash
curl http://localhost:8000/api/config
```

---

## 8. Текущие лимиты и производительность

### Лимиты системы

| Параметр | Текущее значение | Ограничивающий фактор |
|----------|------------------|----------------------|
| **Документы** | 4 файла | Нет лимита (Qdrant держит миллионы) |
| **Чанки** | 1326 | Нет лимита |
| **Размер чанка** | 500 токенов | Память, качество retrieval |
| **Размер запроса** | 8192 токенов | Контекст BGE-M3 |
| **Concurrent users** | ~10-20 | CPU (embeddings), LLM API rate limits |
| **RPS** | ~5-10 | LLM latency (3-10s per request) |

### Производительность компонентов

| Компонент | Latency | Throughput | Bottleneck |
|-----------|---------|------------|------------|
| Classification | 500-800ms | ~2 RPS | LLM API |
| Embedding | 50-100ms | ~20 RPS | CPU |
| Qdrant search | 10-30ms | ~1000 RPS | - |
| Reranking | 200-500ms | ~5 RPS | CPU |
| Generation | 3-10s | ~0.5 RPS | LLM API |
| **Full pipeline** | **4-12s** | **~0.3 RPS** | LLM API |

### Потребление ресурсов

| Ресурс | Использование |
|--------|--------------|
| RAM (app) | ~2-3 GB (модели BGE-M3 + CrossEncoder) |
| RAM (Qdrant) | ~500 MB (1326 векторов) |
| RAM (Redis) | ~50 MB |
| CPU | 2-4 cores (при нагрузке) |
| Disk | ~3 GB (модели) + ~100 MB (данные) |

---

## 9. Слабые места

### 9.1 Производительность

| Проблема | Причина | Влияние |
|----------|---------|---------|
| **Долгий ответ (4-12s)** | LLM API latency | UX страдает |
| **Embeddings на CPU** | Нет GPU | Медленная индексация и retrieval |
| **Reranking на CPU** | Нет GPU | Добавляет 200-500ms |
| **Single instance** | Нет репликации | Не держит нагрузку |

### 9.2 Качество ответов

| Проблема | Причина | Решение |
|----------|---------|---------|
| **Галлюцинации LLM** | LLM может выдумывать | Улучшить промпт, добавить верификацию |
| **Неточный retrieval** | Чанки могут быть неоптимальны | Эксперименты с chunk_size, hybrid search |
| **Контекст на границах** | Чанк обрезает предложение | Увеличить overlap |

### 9.3 Надёжность

| Проблема | Причина | Решение |
|----------|---------|---------|
| **Зависимость от OpenRouter** | Внешний API | Self-hosted LLM (vLLM, Ollama) |
| **Нет кэширования** | Каждый запрос → LLM | Добавить Redis cache |
| **Нет rate limiting** | Любой может DDoS | Добавить лимиты |

### 9.4 Мониторинг

| Проблема | Решение |
|----------|---------|
| Нет метрик | Prometheus + Grafana |
| Нет алертов | Alertmanager |
| Логи не структурированы | JSON logging, ELK stack |

---

## 10. Масштабирование

### 10.1 Масштабирование на 1000+ файлов

**Текущее состояние:** 4 файла, 1326 чанков

**Расчёт для 1000 файлов:**
- ~300-400 чанков на документ (в среднем)
- 1000 файлов × 350 чанков = ~350,000 чанков
- Размер индекса: ~350,000 × 1024 × 4 bytes = ~1.4 GB

| Компонент | Изменения для 1000 файлов |
|-----------|---------------------------|
| **Qdrant** | Достаточно 1 инстанса (держит миллионы векторов) |
| **Индексация** | ~10-15 часов на CPU, ~1-2 часа на GPU |
| **RAM** | +1-2 GB для индекса |
| **Retrieval** | Без изменений (HNSW O(log n)) |

**Рекомендации:**
1. **GPU для индексации** — ускорит в 10x
2. **Batch processing** — индексация партиями по 1000 чанков
3. **Incremental indexing** — добавлять только новые документы

### 10.2 Масштабирование на 100-1000 пользователей

**Текущее состояние:** ~10-20 concurrent users

**Bottlenecks:**
1. **LLM API** — rate limits, latency
2. **Embeddings** — CPU-bound
3. **Single FastAPI instance** — ограничен 1 процессом

**План масштабирования:**

```
                                    ┌─────────────────┐
                                    │   Load Balancer │
                                    │    (nginx)      │
                                    └────────┬────────┘
                                             │
              ┌──────────────────────────────┼──────────────────────────────┐
              │                              │                              │
              ▼                              ▼                              ▼
     ┌─────────────────┐          ┌─────────────────┐          ┌─────────────────┐
     │   FastAPI #1    │          │   FastAPI #2    │          │   FastAPI #3    │
     │   + Uvicorn     │          │   + Uvicorn     │          │   + Uvicorn     │
     └────────┬────────┘          └────────┬────────┘          └────────┬────────┘
              │                              │                              │
              └──────────────────────────────┼──────────────────────────────┘
                                             │
              ┌──────────────────────────────┼──────────────────────────────┐
              │                              │                              │
              ▼                              ▼                              ▼
     ┌─────────────────┐          ┌─────────────────┐          ┌─────────────────┐
     │     Qdrant      │          │  Embedding GPU  │          │   Redis Cache   │
     │    (cluster)    │          │    Service      │          │  (semantic)     │
     └─────────────────┘          └─────────────────┘          └─────────────────┘
```

**Этапы:**

| Этап | Действия | Результат |
|------|----------|-----------|
| 1. Кэширование | Redis semantic cache | -50% LLM вызовов |
| 2. Горизонтальное масштабирование | 3-5 FastAPI инстансов | 3-5x throughput |
| 3. GPU для embeddings | Отдельный сервис | 10x быстрее |
| 4. Self-hosted LLM | vLLM + Mistral | Нет rate limits |
| 5. Qdrant cluster | Шардинг + репликация | Высокая доступность |

### 10.3 Оценка затрат на масштабирование

| Конфигурация | Users | Инфраструктура | Стоимость/мес |
|--------------|-------|----------------|---------------|
| **Текущая** | 10-20 | 1 VPS, 4 CPU, 8GB RAM | ~$50 |
| **Средняя** | 100-200 | 3 VPS + GPU | ~$500 |
| **Большая** | 1000+ | K8s cluster, GPU nodes | ~$3000+ |

---

## 11. Диаграммы

### 11.1 Component Diagram (PlantUML)

```plantuml
@startuml
!theme plain

package "Client Layer" {
    [Web Browser] as browser
    [API Clients] as api_client
}

package "API Layer" {
    [FastAPI App] as fastapi
    [Static Files] as static
}

package "Business Logic" {
    [Classifier] as classifier
    [Retriever] as retriever
    [Reranker] as reranker
    [Generator] as generator
    [Pipeline] as pipeline
}

package "ML Models" {
    [BGE-M3\n568M params] as bge
    [CrossEncoder\n22M params] as cross
}

package "External Services" {
    [OpenRouter API\nMistral 24B] as openrouter
}

package "Data Layer" {
    database "Qdrant\nVector DB" as qdrant
    database "Redis\nQueue" as redis
}

browser --> fastapi : HTTP
api_client --> fastapi : REST API
fastapi --> static : serve
fastapi --> pipeline : process request

pipeline --> classifier : 1. classify
pipeline --> retriever : 2. search
pipeline --> reranker : 3. rerank
pipeline --> generator : 4. generate

classifier --> openrouter : LLM call
generator --> openrouter : LLM call

retriever --> bge : embed query
retriever --> qdrant : vector search

reranker --> cross : score pairs

@enduml
```

### 11.2 Data Flow Diagram (Mermaid)

```mermaid
flowchart TD
    A[User Query] --> B{Classifier}
    B -->|OFF_TOPIC| C[Return Refusal]
    B -->|RULES/TECHNIQUE/...| D[Retriever]

    D --> E[BGE-M3 Embedding]
    E --> F[Qdrant Search]
    F --> G[Top-10 Chunks]

    G --> H[Reranker]
    H --> I[CrossEncoder Scoring]
    I --> J[Top-3 Chunks]

    J --> K[Generator]
    K --> L[Build Context]
    L --> M[Mistral 24B]
    M --> N[Answer + Sources]

    N --> O[Response to User]
```

### 11.3 Deployment Diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           Docker Host                                    │
│                        (150.241.107.166)                                │
│                                                                          │
│  ┌─────────────────────────────────────────────────────────────────────┐│
│  │                    Docker Compose Network                           ││
│  │                    (bowling-network)                                ││
│  │                                                                     ││
│  │  ┌───────────────┐  ┌───────────────┐  ┌───────────────┐           ││
│  │  │     app       │  │  arq-worker   │  │    qdrant     │           ││
│  │  │  ┌─────────┐  │  │  ┌─────────┐  │  │  ┌─────────┐  │           ││
│  │  │  │ FastAPI │  │  │  │   ARQ   │  │  │  │  Qdrant │  │           ││
│  │  │  │ Uvicorn │  │  │  │  Worker │  │  │  │  Server │  │           ││
│  │  │  └─────────┘  │  │  └─────────┘  │  │  └─────────┘  │           ││
│  │  │  ┌─────────┐  │  │  ┌─────────┐  │  │               │           ││
│  │  │  │ BGE-M3  │  │  │  │ BGE-M3  │  │  │  Volume:      │           ││
│  │  │  │CrossEnc │  │  │  │CrossEnc │  │  │  qdrant_data  │           ││
│  │  │  └─────────┘  │  │  └─────────┘  │  │               │           ││
│  │  │               │  │               │  │               │           ││
│  │  │  Port: 8000   │  │  (internal)   │  │  Port: 6333   │           ││
│  │  └───────────────┘  └───────────────┘  └───────────────┘           ││
│  │                                                                     ││
│  │  ┌───────────────┐                                                  ││
│  │  │     redis     │                                                  ││
│  │  │  ┌─────────┐  │                                                  ││
│  │  │  │  Redis  │  │                                                  ││
│  │  │  │  Server │  │                                                  ││
│  │  │  └─────────┘  │                                                  ││
│  │  │               │                                                  ││
│  │  │  Volume:      │                                                  ││
│  │  │  redis_data   │                                                  ││
│  │  │               │                                                  ││
│  │  │  Port: 6379   │                                                  ││
│  │  └───────────────┘                                                  ││
│  │                                                                     ││
│  └─────────────────────────────────────────────────────────────────────┘│
│                                                                          │
│  Systemd Services:                                                       │
│  • bowling-rag.service (docker compose)                                 │
│                                                                          │
└─────────────────────────────────────────────────────────────────────────┘
                    │
                    │ HTTPS (OpenRouter API)
                    ▼
            ┌───────────────┐
            │  OpenRouter   │
            │  (LLM API)    │
            │               │
            │ • Mistral 24B │
            │ • Qwen 7B     │
            └───────────────┘
```

---

## Приложение A: Конфигурация

### config/config.yaml

```yaml
# LLM Settings
llm:
  provider: openrouter
  model: mistralai/mistral-small-3.2-24b-instruct
  temperature: 0.3
  max_tokens: 1024

# Embeddings
embeddings:
  model: BAAI/bge-m3
  device: cpu
  max_length: 8192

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
  host: localhost  # overridden by QDRANT_HOST env
  port: 6333
  collection: bowling_docs
```

### Переменные окружения (.env)

```bash
OPENROUTER_API_KEY=sk-or-v1-...
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=lsv2_pt_...
LANGCHAIN_PROJECT=bowling-assistant
REDIS_URL=redis://localhost:6379
QDRANT_HOST=localhost
```

---

## Приложение B: Команды

### Запуск системы

```bash
# Запуск всех сервисов
cd /root/bowling_rag
docker compose up -d

# Проверка статуса
docker compose ps

# Просмотр логов
docker compose logs -f app
```

### Индексация документов

```bash
# Индексация
docker compose exec app python scripts/ingest.py

# Переиндексация
docker compose exec app python scripts/ingest.py --recreate
```

### Тестирование

```bash
# Health check
curl http://localhost:8000/api/health

# Тестовый запрос
curl -X POST http://localhost:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "Как выбить сплит 7-10?"}'
```

### Мониторинг

```bash
# Статус контейнеров
docker compose ps

# Использование ресурсов
docker stats

# Логи приложения
docker compose logs -f app

# Логи Qdrant
docker compose logs -f qdrant
```

---

*Документ создан: Январь 2026*
*Версия: 1.0.0*
