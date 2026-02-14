"""
Консольное приложение для взаимодействия с RAG ассистентом (API mode).
"""

import sys
import os
from pathlib import Path
from dotenv import load_dotenv
from rag_pipeline import RAGPipeline, DATA_BY_TOPIC

# Загрузка переменных окружения из .env файла
# Ищем .env в корне проекта (на уровень выше)
env_path = Path(__file__).parent.parent / '.env'
if env_path.exists():
    load_dotenv(env_path)
else:
    # Пытаемся загрузить из текущей директории
    load_dotenv()


# Короткие ключи тематик и их описание для пользователя
TOPIC_LABELS = {
    "gigachat": "FAQ по GigaChat",
    "physics": "Физика, 7 класс (первые 5 глав)",
}

def print_banner():
    """Вывод приветственного баннера под тематику документов."""
    banner = """
╔══════════════════════════════════════════════════════════╗
║         RAG Ассистент (API Mode)                        ║
║  Документы: FAQ по GigaChat · Учебник физики 7 класс    ║
╚══════════════════════════════════════════════════════════╝
    """
    print(banner)
    print("Тематики: gigachat | physics | all (по всем документам)")
    print("Команды: exit / quit — выход, stats — статистика, clear — очистка кеша, topic — сменить тему\n")


def print_response(result: dict):
    """
    Форматированный вывод ответа.
    
    Args:
        result: словарь с результатом запроса
    """
    print(f"\n{'─'*60}")
    print(f"📝 Вопрос: {result['query']}")
    print(f"{'─'*60}")
    
    # Индикатор источника ответа
    if result['from_cache']:
        print("💾 Источник: КЕШ")
        if 'cached_at' in result:
            print(f"   Сохранено: {result['cached_at']}")
    else:
        print(f"🌐 Источник: OpenAI API ({result.get('model', 'LLM')})")
        print(f"   Использовано документов: {len(result.get('context_docs', []))}")
    
    print(f"\n💬 Ответ:\n{result['answer']}")
    
    # Показать контекст (опционально)
    if not result['from_cache'] and result.get('context_docs'):
        print(f"\n📚 Использованный контекст:")
        for i, doc in enumerate(result['context_docs'][:2], 1):  # Показываем только 2 первых
            preview = doc['text'][:150] + "..." if len(doc['text']) > 150 else doc['text']
            print(f"   {i}. {preview}")
    
    print(f"{'─'*60}\n")


def print_stats(pipeline: RAGPipeline, current_topic: str = None):
    """Вывод статистики системы."""
    stats = pipeline.get_stats()
    
    print(f"\n{'═'*60}")
    print("📊 СТАТИСТИКА СИСТЕМЫ")
    print(f"{'═'*60}")
    
    print("\n🗄️  Векторное хранилище:")
    print(f"   Коллекция: {stats['vector_store']['name']}")
    print(f"   Документов: {stats['vector_store']['count']}")
    print(f"   Директория: {stats['vector_store']['persist_directory']}")
    if stats.get("topics"):
        print(f"   Тематики: {', '.join(stats['topics'])}")
    
    print("\n💾 Кеш:")
    print(f"   Записей: {stats['cache']['total_entries']}")
    print(f"   Размер БД: {stats['cache']['db_size_mb']:.2f} MB")
    if stats['cache']['oldest_entry']:
        print(f"   Первая запись: {stats['cache']['oldest_entry']}")
    if stats['cache']['newest_entry']:
        print(f"   Последняя запись: {stats['cache']['newest_entry']}")
    
    print(f"\n🤖 Модель: {stats['model']}")
    print(f"🌐 Режим: {stats['mode']}")
    if current_topic is not None:
        label = TOPIC_LABELS.get(current_topic, current_topic) if current_topic else "все"
        print(f"📂 Текущая тема: {label}")
    print(f"{'═'*60}\n")


def choose_topic() -> str:
    """Запрос выбора тематики: gigachat, physics или all. Возвращает '' для all."""
    while True:
        choice = input("Выберите тематику (gigachat / physics / all): ").strip().lower() or "all"
        if choice == "all":
            return ""
        if choice in ("gigachat", "physics"):
            return choice
        print("Введите gigachat, physics или all")


def main():
    """Главная функция приложения."""
    print_banner()
    
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ Ошибка: переменная окружения OPENAI_API_KEY не установлена")
        print("\nУстановите её следующим образом:")
        print("  Windows (PowerShell): $env:OPENAI_API_KEY='your-key'")
        print("  Windows (CMD): set OPENAI_API_KEY=your-key")
        print("  Linux/Mac: export OPENAI_API_KEY='your-key'")
        sys.exit(1)
    
    try:
        print("🚀 Инициализация системы...\n")
        pipeline = RAGPipeline(
            collection_name="api_rag_topics",
            cache_db_path="api_rag_cache.db",
            data_by_topic=DATA_BY_TOPIC,
            model="gpt-4o-mini"
        )
        print("\n✅ Система готова к работе!\n")
    except Exception as e:
        print(f"❌ Ошибка инициализации: {e}")
        if "Connection" in str(e) or "connection" in str(type(e).__name__.lower()):
            print("\n💡 Проверьте: интернет, VPN/прокси, корректность OPENAI_API_KEY в .env")
        sys.exit(1)
    
    current_topic = choose_topic()
    topic_label = TOPIC_LABELS.get(current_topic, "все документы") if current_topic else "все документы"
    print(f"Тема: {topic_label}\n")
    
    while True:
        try:
            user_input = input("💭 Ваш вопрос: ").strip()
            
            if user_input.lower() in ['exit', 'quit', 'q']:
                print("\n👋 До свидания!")
                break
            
            if user_input.lower() == 'stats':
                print_stats(pipeline, current_topic)
                continue
            
            if user_input.lower() == 'topic':
                current_topic = choose_topic()
                topic_label = TOPIC_LABELS.get(current_topic, "все документы") if current_topic else "все документы"
                print(f"Тема: {topic_label}\n")
                continue
            
            if user_input.lower() == 'clear':
                confirm = input("⚠️  Вы уверены, что хотите очистить кеш? (yes/no): ")
                if confirm.lower() in ['yes', 'y', 'да']:
                    pipeline.cache.clear()
                    print("✅ Кеш очищен")
                continue
            
            if not user_input:
                print("⚠️  Пожалуйста, введите вопрос\n")
                continue
            
            result = pipeline.query(user_input, topic_filter=current_topic or None)
            print_response(result)
            
        except KeyboardInterrupt:
            print("\n\n👋 Прервано пользователем. До свидания!")
            break
        except Exception as e:
            print(f"\n❌ Ошибка: {e}\n")


if __name__ == "__main__":
    main()

