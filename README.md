# RAG-ассистенты: OpenAI API и GigaChat (опционально)

Готовая **Retrieval-Augmented Generation (RAG)** система, построенная на базе OpenAI API, которая отвечает на вопросы на основе собственной базы знаний.

Консольные RAG-приложения для ответов по загруженным документам. Два режима: **assistant_api** (OpenAI) и **assistant_giga** (GigaChat, Сбер).

## Проект объединяет

- 📘 FAQ по GigaChat  
- 📗 Материалы по физике (7 класс)  
- 🧠 Векторный поиск (ChromaDB)  
- 🤖 Генерацию ответов через OpenAI API  
- 📊 Автоматическую оценку качества через RAGAS  

## 🚀 Возможности

- ✅ Семантический поиск по векторной базе  
- ✅ Фильтрация по тематикам источников (gigachat / physics / all)  
- ✅ Кэширование ответов  
- ✅ Консольный режим + оценка через скрипт (RAGAS)  
- ✅ Автоматическая оценка качества (Faithfulness, Context Precision)  
- ✅ Поддержка OpenAI-моделей (gpt-4o-mini)  

## 🏗 Архитектура

Пайплайн системы:

1. **Загрузка документов**  
2. **Разбиение на чанки**  
3. **Создание эмбеддингов**  
4. **Сохранение в ChromaDB**  
5. **Поиск top_k релевантных документов**  
6. **Формирование промпта**  
7. **Генерация ответа через OpenAI API**  

---

## Описание (модули)

- **assistant_api** — документы: FAQ по GigaChat и учебник по физике (7 класс). Выбор тематики (gigachat / physics / all), оценка через RAGAS, ответы через OpenAI API.
- **assistant_giga** — те же документы и тематики (gigachat / physics / all), ответы через GigaChat (эмбеддинги и LLM от Сбера).

Зависимости: Python 3.11, пакеты из `requirements.txt` в корне.

---

## Структура проекта

```
5-8-final/
├── README.md                 # этот файл
├── .gitignore                # игнор для Git (venv, .env, chroma_db, *.db и др.)
├── requirements.txt         # зависимости (openai, chromadb, langchain, ragas и др.)
├── .env                      # ключи API (не коммитить; см. .gitignore)
├── установка python 3-11.txt # краткая инструкция по установке Python и venv
│
├── assistant_api/            # RAG на OpenAI API + тематики документов
│   ├── app.py                # точка входа, консольный чат, выбор темы
│   ├── rag_pipeline.py        # pipeline: кеш → поиск → LLM, конфиг тематик
│   ├── vector_store.py       # ChromaDB, загрузка по темам, поиск с фильтром
│   ├── cache.py              # кеш ответов (SQLite)
│   ├── evaluate_ragas.py     # оценка качества RAG (RAGAS)
│   └── data/                 # документы для поиска
│       ├── faq_gigachat.txt  # тема gigachat
│       ├── fizika_7klass.txt # тема physics
│       └── _backup/
│           └── docs.txt
│
└── assistant_giga/           # RAG на GigaChat, те же тематики
    ├── app.py                # точка входа, консольный чат, выбор темы
    ├── rag_pipeline.py       # pipeline, конфиг тематик, фильтр по topic
    ├── vector_store.py       # ChromaDB, загрузка по темам, поиск с фильтром
    ├── gigachat_client.py    # клиент GigaChat API
    ├── cache.py              # кеш ответов
    └── data/
        ├── faq_gigachat.txt  # тема gigachat
        ├── fizika_7klass.txt # тема physics
        └── docs.txt          # (опционально, для режима без тематик)
```

После первого запуска в папках `assistant_api/` и `assistant_giga/` появятся:
- `chroma_db/` — данные ChromaDB;
- `api_rag_cache.db` / `gigachat_rag_cache.db` — базы кеша.

---

## Установка и запуск

### 1. Python и окружение

- Установить **Python 3.11** (например: `winget install Python.Python.3.11`).
- В корне проекта:
  - `py -3.11 -m venv venv_py311`
  - Активировать: `.\venv_py311\Scripts\activate`
  - Установить зависимости **из корня проекта** (здесь лежит `requirements.txt`):
    - `python -m pip install -r requirements.txt`  
    (именно `python -m pip`, чтобы пакеты ставились в venv, а не в системный Python)

### 2. Переменные окружения

В корне создать файл `.env`:

**Для assistant_api (OpenAI):**
```env
OPENAI_API_KEY=sk-...
```

**Для assistant_giga (GigaChat):**
```env
GIGACHAT_AUTH_KEY=...
GIGACHAT_RQUID=...
```

### 3. Запуск приложений

**RAG-ассистент (OpenAI, с тематиками):**
```bash
cd assistant_api
python app.py
```
- При старте выбрать тематику: `gigachat` | `physics` | `all`.
- Команды: `topic` — сменить тему, `stats` — статистика, `clear` — очистка кеша, `exit`/`quit` — выход.

**RAG-ассистент (GigaChat):**
```bash
cd assistant_giga
python app.py
```
- Те же документы и тематики (gigachat / physics / all). При старте — выбор темы, в диалоге команда `topic` для смены.

**Оценка RAG (RAGAS) для assistant_api:**
```bash
cd assistant_api
python evaluate_ragas.py
```
- Использует те же документы (FAQ GigaChat + физика 7 класс) и коллекцию `api_rag_topics`.
- Тестовые вопросы и эталонные ответы заданы в `evaluate_ragas.py` (EVALUATION_QUESTIONS, GROUND_TRUTHS) по тематике проекта.
- Метрики: Faithfulness, Context Precision.

---

## Тематики документов (assistant_api)

| Ключ      | Описание                          | Файл              |
|-----------|-----------------------------------|-------------------|
| `gigachat`| FAQ по GigaChat                   | `data/faq_gigachat.txt`  |
| `physics` | Физика, 7 класс (первые 5 глав)   | `data/fizika_7klass.txt`  |
| `all`     | Поиск по всем документам          | —                 |

Фильтр по тематике задаётся при старте и командой `topic` в диалоге.

---

## Возможные проблемы

- **ModuleNotFoundError: No module named 'dotenv'** — зависимости не установлены в venv. Из корня проекта: `python -m pip install -r requirements.txt`.
- **Connection error** при первом запуске — проверьте интернет, ключ `OPENAI_API_KEY` в `.env` и при необходимости VPN/доступ к api.openai.com.

---

## Зависимости (основные)

- **openai** — API OpenAI (эмбеддинги и LLM для assistant_api).
- **chromadb** — векторная БД.
- **langchain**, **ragas** — пайплайн и оценка RAG (assistant_api).
- **python-dotenv** — загрузка `.env`.

Полный список — в `requirements.txt`.
