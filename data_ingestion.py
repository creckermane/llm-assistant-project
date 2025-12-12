# llm-assistant-project/data_ingestion.py

import pandas as pd
import logging
from typing import List, Dict, Any
import uuid

from llm_service import LLMService

logger = logging.getLogger(__name__)


class DataIngestion:
    def __init__(self, llm_service: LLMService):
        self.llm_service = llm_service

    def _format_row_to_text_chunk(self, row: pd.Series, table_name: str, row_index: int) -> str:
        """
        Формирует текстовое представление одной строки таблицы согласно ТЗ.
        "Таблица (...), строка N: Период планирования – …; Покупатель спроса – …; Продукт спроса – …; Минимальный заказ – …; …".
        """
        parts = []
        for col, value in row.items():
            # Пропускаем NaN значения, если они не несут смысла
            if pd.isna(value):
                continue
            parts.append(f"{col} – {value}")

        # Убираем дубликаты пробелов и лишние символы
        chunk_text = "; ".join(parts)
        chunk_text = f"Таблица {table_name}, строка {row_index}: {chunk_text}"

        # Очистка от возможных двойных пробелов или лишних знаков препинания
        chunk_text = ' '.join(chunk_text.split())
        chunk_text = chunk_text.replace(' ;', ';').replace(' .', '.')

        return chunk_text

    def process_csv_and_index(self, file_path: str, table_name: str):
        """
        Загружает CSV-файл, преобразует строки в текстовые чанки и индексирует их.
        """
        logger.info(f"Начало обработки файла: {file_path} для таблицы: {table_name}")
        try:
            df = pd.read_csv(file_path)
            logger.info(f"Загружено {len(df)} строк из CSV.")
        except Exception as e:
            logger.error(f"Ошибка при чтении CSV файла {file_path}: {e}")
            raise

        texts_to_index: List[str] = []
        metadatas_to_index: List[Dict[str, Any]] = []
        ids_to_index: List[str] = []

        for idx, row in df.iterrows():
            chunk_text = self._format_row_to_text_chunk(row, table_name, idx + 1)  # +1 для нумерации с 1

            texts_to_index.append(chunk_text)
            metadatas_to_index.append({
                "table_name": table_name,
                "row_index": idx + 1,
                "source_file": file_path
            })
            ids_to_index.append(str(uuid.uuid4()))  # Генерируем уникальный ID для каждого чанка

        if texts_to_index:
            logger.info(f"Индексация {len(texts_to_index)} чанков в ChromaDB...")
            self.llm_service.add_documents_to_vector_db(
                texts=texts_to_index,
                metadatas=metadatas_to_index,
                ids=ids_to_index
            )
            logger.info(f"Индексация данных для таблицы '{table_name}' завершена.")
        else:
            logger.warning(f"Нет данных для индексации из файла {file_path}.")