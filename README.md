# Bowling RAG Assistant

RAG-система для боулинг-сообщества. Отвечает на вопросы о правилах, технике, психологии игры и снаряжении на основе базы знаний.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104-green)
![Docker](https://img.shields.io/badge/Docker-Compose-blue)
![License](https://img.shields.io/badge/License-MIT-yellow)

## Возможности

- **Классификация интентов** — автоматическое определение типа вопроса
- **Семантический поиск** — поиск по смыслу в базе знаний (Qdrant + BGE-M3)
- **Реранкинг** — повышение точности результатов (CrossEncoder)
- **Генерация ответов** — LLM на основе найденного контекста
- **Фильтрация off-topic** — отклонение нерелевантных вопросов
- **Web-интерфейс** — готовый чат для тестирования

## Быстрый старт

### 1. Клонирование и настройка

```bash
git clone https://github.com/your-username/bowling-rag.git
cd bowling-rag

# Создать .env файл
cp .env.example .env
```

### 2. Получить API ключ

Зарегистрируйтесь на [OpenRouter](https://openrouter.ai/) и получите API ключ.

Добавьте в `.env`:
```
OPENROUTER_API_KEY=sk-or-v1-your-key-here
```

### 3. Запуск

```bash
docker compose up -d
```

### 4. Индексация документов

```bash
docker compose exec app python scripts/ingest.py
```

### 5. Готово!

- **Web-интерфейс:** http://localhost:8000
- **API документация:** http://localhost:8000/docs
- **Health check:** http://localhost:8000/api/health

## Архитектура

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│  Classifier │ ──▶ │  Retriever  │ ──▶ │  Reranker   │ ──▶ │  Generator  │
│  (Qwen 7B)  │     │(Qdrant+BGE) │     │(CrossEncoder)│     │(Mistral 24B)│
└─────────────┘     └─────────────┘     └─────────────┘     └─────────────┘
```

| Компонент | Технология |
|-----------|------------|
| API | FastAPI |
| Vector DB | Qdrant |
| Embeddings | BAAI/bge-m3 (568M) |
| Reranker | cross-encoder/ms-marco-MiniLM |
| LLM | Mistral Small 3.2 24B (OpenRouter) |
| Queue | ARQ + Redis |

## API

### POST /api/ask

```bash
curl -X POST http://localhost:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "Где стоит 10-я кегля?"}'
```

**Response:**
```json
{
  "answer": "10-я кегля находится в четвёртом ряду справа...",
  "intent": "RULES",
  "sources": [
    {
      "document": "Bowling+Coaching+Guide.pdf",
      "page": 62,
      "chunk": "pins are numerically identified 1-10...",
      "score": -8.887
    }
  ],
  "latency_ms": 5432
}
```

## Интенты

| Intent | Описание | Пример |
|--------|----------|--------|
| RULES | Правила, подсчёт очков | "Сколько очков за страйк?" |
| TECHNIQUE | Техника броска | "Как правильно прицеливаться?" |
| PSYCHOLOGY | Психология игры | "Как справиться с давлением?" |
| EQUIPMENT | Снаряжение | "Как выбрать шар?" |
| GENERAL_SPORT | Общие вопросы | "История боулинга" |
| OFF_TOPIC | Не про боулинг | → Отказ отвечать |

## Структура проекта

```
bowling_rag/
├── src/
│   ├── api/           # FastAPI endpoints
│   ├── services/      # Classifier, Retriever, Generator
│   ├── ingestion/     # PDF/MD loader, chunker, indexer
│   └── static/        # Web UI
├── config/
│   └── config.yaml    # Конфигурация
├── docs_raw/          # Документы для индексации
├── scripts/
│   └── ingest.py      # CLI индексации
└── docker-compose.yaml
```

## Добавление документов

1. Положите PDF или MD файлы в `docs_raw/`
2. Запустите индексацию:
```bash
docker compose exec app python scripts/ingest.py
```

## Конфигурация

Основные параметры в `config/config.yaml`:

```yaml
llm:
  model: mistralai/mistral-small-3.2-24b-instruct
  temperature: 0.3

embeddings:
  model: BAAI/bge-m3

chunking:
  chunk_size: 500
  chunk_overlap: 100
```

## Мониторинг

### LangSmith (опционально)

Для трейсинга запросов добавьте в `.env`:
```
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your-langsmith-key
```

### Логи

```bash
docker compose logs -f app
```

## Документация

- [Архитектура и обоснование решений](docs/ARCHITECTURE.md)

## Лицензия

MIT
