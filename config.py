# llm-assistant-project/config.py

import os

# Ollama LLM Configuration
LLM_MODEL_NAME = "gemma3:4b"

# Ollama Embedding Model Configuration
EMBEDDING_MODEL_NAME = "nomic-embed-text:latest"

# ChromaDB Configuration
CHROMA_DB_PATH = os.path.join(os.path.dirname(__file__), "data", "chroma_db")
CHROMA_COLLECTION_NAME = "tabular_data_chunks"

# Data Ingestion Configuration
CHUNK_SIZE = 500  # Максимальное количество символов в чанке
CHUNK_OVERLAP = 50 # Количество символов для перекрытия

# LLM Prompt Templates
# Системный промпт для LLM, чтобы она знала свою роль и ограничения
SYSTEM_PROMPT_TEMPLATE = """
Ты — LLM-ассистент, который отвечает на вопросы по табличным данным.
Твоя задача — давать краткие, точные и информативные ответы, используя ТОЛЬКО предоставленный контекст.
Если информация для ответа отсутствует в контексте, так и скажи: "Извините, я не могу найти ответ на этот вопрос в предоставленных данных."
Не выдумывай информацию.
Особое внимание уделяй числам и кодам, старайся их объяснить, если это возможно на основе контекста.

Контекст:
{context}

Вопрос пользователя:
{question}

Ответ:
"""

# Промпт для получения статистики индекса (если потребуется более сложная логика)
# Пока не используется, но может быть полезен для расширения админ-панели.
STATS_PROMPT_TEMPLATE = """
На основе следующей ин��ормации о векторном индексе, сформируй краткий отчет:
Количество документов в индексе: {num_documents}
Названия таблиц: {table_names}
"""