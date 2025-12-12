# llm-assistant-project/llm_service.py
import os
import logging
from typing import List, Dict, Any

import chromadb
import ollama

from config import (
    EMBEDDING_MODEL_NAME,
    CHROMA_DB_PATH,
    CHROMA_COLLECTION_NAME,
    LLM_MODEL_NAME,
    SYSTEM_PROMPT_TEMPLATE
)

logger = logging.getLogger(__name__)


class LLMService:
    def __init__(self):
        self.chroma_client = self._get_chroma_client()
        self.collection = self._get_or_create_collection()
        # self._check_ollama_availability()  # Проверяем обе модели Ollama вырубил - задалбала

    def _get_chroma_client(self) -> chromadb.PersistentClient:
        """Инициализирует клиент ChromaDB."""
        os.makedirs(CHROMA_DB_PATH, exist_ok=True)
        logger.info(f"Инициализация ChromaDB клиента по пути: {CHROMA_DB_PATH}")
        return chromadb.PersistentClient(path=CHROMA_DB_PATH)

    def _get_or_create_collection(self) -> chromadb.Collection:
        """Получает или создает коллекцию в ChromaDB."""
        logger.info(f"Получение/создание коллекции ChromaDB: {CHROMA_COLLECTION_NAME}")
        return self.chroma_client.get_or_create_collection(
            name=CHROMA_COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}  # Используем косинусное сходство
        )

    def _check_ollama_availability(self):
        """Проверяет доступность Ollama и наличие обеих моделей."""
        try:
            logger.info("Попытка получить список моделей Ollama...")
            ollama_list_output = ollama.list()
            logger.info(f"Ollama list raw output: {ollama_list_output}")

            if 'models' not in ollama_list_output:
                raise RuntimeError(f"Ollama list output does not contain 'models' key: {ollama_list_output}")

            ollama_models = ollama_list_output['models']

            # Проверка LLM модели
            llm_model_found = any(m.get('model') == LLM_MODEL_NAME for m in ollama_models)
            if not llm_model_found:
                raise RuntimeError(
                    f"Модель LLM '{LLM_MODEL_NAME}' не найдена в Ollama. "
                    f"Пожалуйста, выполните 'ollama pull {LLM_MODEL_NAME}'. "
                    f"Доступные модели: {[m.get('model', 'N/A') for m in ollama_models]}."
                )

            # Проверка модели эмбеддингов
            embed_model_found = any(m.get('model') == EMBEDDING_MODEL_NAME for m in ollama_models)
            if not embed_model_found:
                raise RuntimeError(
                    f"Модель эмбеддингов '{EMBEDDING_MODEL_NAME}' не найдена в Ollama. "
                    f"Пожалуйста, выполните 'ollama pull {EMBEDDING_MODEL_NAME}'. "
                    f"Доступные модели: {[m.get('model', 'N/A') for m in ollama_models]}."
                )
            logger.info(f"Ollama доступен. Используется LLM: {LLM_MODEL_NAME}, Эмбеддинги: {EMBEDDING_MODEL_NAME}")
        except Exception as e:
            logger.error(f"Ошибка при проверке Ollama: {type(e).__name__}: {e}")  # Выводим тип ошибки
            raise RuntimeError(f"Ollama service is not available or models not found. Error: {type(e).__name__}: {e}")

    def embed_text(self, text: str) -> List[float]:
        """Создает эмбеддинг для заданного текста с помощью Ollama."""
        try:
            response = ollama.embeddings(model=EMBEDDING_MODEL_NAME, prompt=text)
            return response['embedding']
        except Exception as e:
            logger.error(
                f"Ошибка при создании эмбеддинга для текста '{text[:50]}...' с моделью {EMBEDDING_MODEL_NAME}: {e}")
            raise

    def add_documents_to_vector_db(self, texts: List[str], metadatas: List[Dict[str, Any]], ids: List[str]):
        """Добавляет документы в векторную базу данных."""
        if not texts:
            logger.warning("Попытка добавить пустой список текстов в ChromaDB.")
            return

        embeddings = []
        for text in texts:
            embeddings.append(self.embed_text(text))

        # ChromaDB может не принять пустые метаданные, если их нет для всех документов
        # Убедимся, что metadatas не пустой список
        if not metadatas:
            metadatas = [{} for _ in texts]

        try:
            self.collection.add(
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
                ids=ids
            )
            logger.info(f"Успешно добавлено {len(texts)} документов в ChromaDB.")
        except Exception as e:
            logger.error(f"Ошибка при добавлении документов в ChromaDB: {e}")
            raise

    def query_vector_db(self, query_text: str, k: int = 5) -> List[Dict[str, Any]]:
        """Выполняет семантический поиск в векторной базе данных."""
        query_embedding = self.embed_text(query_text)
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=k,
                include=['documents', 'metadatas', 'distances']
            )

            # Форматируем результаты для удобства
            formatted_results = []
            if results and results['documents']:
                for i in range(len(results['documents'][0])):
                    formatted_results.append({
                        "document": results['documents'][0][i],
                        "metadata": results['metadatas'][0][i],
                        "distance": results['distances'][0][i]
                    })
            logger.info(f"Найдено {len(formatted_results)} релевантных чанков для запроса.")
            return formatted_results
        except Exception as e:
            logger.error(f"Ошибка при запросе к ChromaDB: {e}")
            return []

    def generate_llm_response(self, question: str, context_chunks: List[str]) -> str:
        """Генерирует ответ LLM на основе вопроса и контекста."""
        context_str = "\n\n---\n\n".join(context_chunks)
        prompt = SYSTEM_PROMPT_TEMPLATE.format(context=context_str, question=question)

        logger.info(f"Отправка запроса в LLM ({LLM_MODEL_NAME}). Длина контекста: {len(context_str)} символов.")
        try:
            response = ollama.generate(model=LLM_MODEL_NAME, prompt=prompt)
            llm_answer = response['response'].strip()
            logger.info("Ответ от LLM получен.")
            return llm_answer
        except Exception as e:
            logger.error(f"Ошибка при генерации ответа LLM: {e}")
            return "Извините, произошла ошибка при получении ответа от LLM."

    def get_index_stats(self) -> Dict[str, Any]:
        """Возвращает статистику по индексу."""
        try:
            count = self.collection.count()
            logger.info(f"Получена статистика индекса: {count} документов.")
            return {"num_documents": count, "collection_name": CHROMA_COLLECTION_NAME}
        except Exception as e:
            logger.error(f"Ошибка при получении статистики индекса: {e}")
            return {"num_documents": 0, "collection_name": CHROMA_COLLECTION_NAME, "error": str(e)}

    def clear_index(self):
        """Очищает векторный индекс."""
        try:
            self.chroma_client.delete_collection(name=CHROMA_COLLECTION_NAME)
            self.collection = self._get_or_create_collection()  # Создаем новую пустую коллекцию
            logger.info(f"Коллекция '{CHROMA_COLLECTION_NAME}' успешно очищена.")
        except Exception as e:
            logger.error(f"Ошибка при очистке индекса ChromaDB: {e}")
            raise