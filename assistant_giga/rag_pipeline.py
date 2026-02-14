"""
Основной RAG pipeline для GigaChat.
Управляет потоком: запрос → кеш → vector search → GigaChat → ответ → кеш.
"""

from typing import Dict, Any, List, Optional
import os
from gigachat_client import GigaChatClient

from vector_store import VectorStore
from cache import RAGCache


# Конфиг документов по тематикам (gigachat, physics)
DATA_BY_TOPIC = {
    "gigachat": "data/faq_gigachat.txt",
    "physics": "data/fizika_7klass.txt",
}


class RAGPipeline:
    """Основной pipeline для RAG системы с GigaChat."""
    
    def __init__(self, 
                 collection_name: str = "rag_collection",
                 cache_db_path: str = "rag_cache.db",
                 data_file: str = "data/docs.txt",
                 data_by_topic: Optional[Dict[str, str]] = None,
                 model: str = "GigaChat"):
        """
        Инициализация RAG pipeline.
        
        Args:
            collection_name: имя коллекции в ChromaDB
            cache_db_path: путь к базе данных кеша
            data_file: путь к одному файлу (если не используется data_by_topic)
            data_by_topic: словарь тематика -> путь к файлу (gigachat, physics)
            model: модель GigaChat для генерации ответов
        """
        if not os.getenv("GIGACHAT_AUTH_KEY"):
            raise ValueError("GIGACHAT_AUTH_KEY не установлен")
        if not os.getenv("GIGACHAT_RQUID"):
            raise ValueError("GIGACHAT_RQUID не установлен")
        
        self.model = model
        self.gigachat_client = GigaChatClient()
        self.available_topics = list(data_by_topic.keys()) if data_by_topic else []
        
        print("Инициализация векторного хранилища...")
        self.vector_store = VectorStore(collection_name=collection_name)
        
        if self.vector_store.collection.count() == 0:
            if data_by_topic:
                print("Загрузка документов по тематикам...")
                self.vector_store.load_documents_by_topics(data_by_topic)
            else:
                print(f"Загрузка документов из {data_file}...")
                self.vector_store.load_documents(data_file)
        
        print("Инициализация кеша...")
        self.cache = RAGCache(db_path=cache_db_path)
        
        print("RAG Pipeline инициализирован (GigaChat)")
    
    
    def _create_prompt(self, query: str, context_docs: List[Dict[str, Any]]) -> str:
        """
        Создание промпта для LLM с контекстом.
        
        Args:
            query: вопрос пользователя
            context_docs: релевантные документы из векторного хранилища
            
        Returns:
            сформированный промпт
        """
        # Формирование контекста из документов
        context_parts = []
        for i, doc in enumerate(context_docs, 1):
            context_parts.append(f"Документ {i}:\n{doc['text']}\n")
        
        context = "\n".join(context_parts)
        
        # Создание промпта
        prompt = f"""Ты - полезный AI ассистент. Ответь на вопрос пользователя на основе предоставленного контекста.

Контекст:
{context}

Вопрос: {query}

Инструкции:
- Отвечай только на основе предоставленного контекста
- Если в контексте нет информации для ответа, скажи об этом
- Будь точным и кратким
- Отвечай на русском языке

Ответ:"""
        
        return prompt
    
    def _generate_answer(self, prompt: str) -> str:
        """
        Генерация ответа через GigaChat.
        
        Args:
            prompt: промпт для модели
            
        Returns:
            сгенерированный ответ
        """
        messages = [
            {"role": "system", "content": "Ты - полезный AI ассистент, который отвечает на вопросы на основе предоставленного контекста."},
            {"role": "user", "content": prompt}
        ]
        
        answer = self.gigachat_client.chat_completion(
            messages=messages,
            model=self.model,
            temperature=0.3,  # Низкая температура для более точных ответов
            max_tokens=500
        )
        
        return answer.strip()
    
    def query(self, user_query: str, use_cache: bool = True, topic_filter: Optional[str] = None) -> Dict[str, Any]:
        """
        Основной метод для обработки запроса пользователя.
        
        Args:
            user_query: запрос пользователя
            use_cache: использовать ли кеш
            topic_filter: тематика для фильтра документов (gigachat, physics). None — по всем.
            
        Returns:
            словарь с ответом и метаданными
        """
        cache_key = f"{topic_filter or 'all'}:{user_query}" if topic_filter else user_query
        
        print(f"\n{'='*60}")
        print(f"Запрос: {user_query}" + (f" [тема: {topic_filter}]" if topic_filter else ""))
        print(f"{'='*60}")
        
        if use_cache:
            print("→ Проверка кеша...")
            cached_result = self.cache.get(cache_key)
            
            if cached_result:
                print("✓ Ответ найден в кеше")
                return {
                    "query": user_query,
                    "answer": cached_result["answer"],
                    "from_cache": True,
                    "context_docs": cached_result.get("context"),
                    "cached_at": cached_result.get("created_at")
                }
            else:
                print("✗ Ответ не найден в кеше")
        
        print("→ Поиск релевантных документов...")
        context_docs = self.vector_store.search(user_query, top_k=3, topic=topic_filter)
        print(f"✓ Найдено {len(context_docs)} релевантных документов")
        
        print("→ Формирование промпта...")
        prompt = self._create_prompt(user_query, context_docs)
        
        print(f"→ Генерация ответа через {self.model}...")
        answer = self._generate_answer(prompt)
        print("✓ Ответ получен")
        
        if use_cache:
            print("→ Сохранение в кеш...")
            context_for_cache = [doc['text'] for doc in context_docs]
            self.cache.set(cache_key, answer, context_for_cache)
            print("✓ Сохранено в кеш")
        
        return {
            "query": user_query,
            "answer": answer,
            "from_cache": False,
            "context_docs": context_docs,
            "model": self.model
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """Получение статистики системы."""
        stats = {
            "vector_store": self.vector_store.get_collection_stats(),
            "cache": self.cache.get_stats(),
            "model": self.model
        }
        if self.available_topics:
            stats["topics"] = self.available_topics
        return stats


if __name__ == "__main__":
    import sys
    
    try:
        pipeline = RAGPipeline(
            collection_name="gigachat_rag_topics",
            data_by_topic=DATA_BY_TOPIC,
        )
        
        test_queries = [
            "Что такое GigaChat?",
            "Что такое физическая величина?",
        ]
        
        for query in test_queries:
            result = pipeline.query(query)
            print(f"\n{'='*60}")
            print(f"Вопрос: {result['query']}")
            print(f"Из кеша: {result['from_cache']}")
            print(f"Ответ: {result['answer']}")
            print(f"{'='*60}\n")
        
        # Повторный запрос (должен быть из кеша)
        print("\n--- Повторный запрос ---")
        result = pipeline.query(test_queries[0])
        print(f"Из кеша: {result['from_cache']}")
        
        # Статистика
        stats = pipeline.get_stats()
        print(f"\nСтатистика системы:")
        print(f"Векторное хранилище: {stats['vector_store']}")
        print(f"Кеш: {stats['cache']}")
        
    except Exception as e:
        print(f"Ошибка: {e}")
        sys.exit(1)

