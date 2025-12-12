# llm-assistant-project/app.py

import streamlit as st
import os
import logging

from llm_service import LLMService
from data_ingestion import DataIngestion
from config import CHROMA_DB_PATH, LLM_MODEL_NAME, EMBEDDING_MODEL_NAME

# Настройка логирования
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# Инициализация сервисов (выполняется один раз при старте приложения)
@st.cache_resource
def get_llm_service():
    try:
        return LLMService()
    except RuntimeError as e:
        st.error(
            f"Ошибка инициализации LLMService: {e}. Пожалуйста, убедитесь, что Ollama запущен и модели '{LLM_MODEL_NAME}' и '{EMBEDDING_MODEL_NAME}' установлены.")
        st.stop()


llm_service = get_llm_service()
data_ingestion = DataIngestion(llm_service)

# --- Streamlit UI ---
st.set_page_config(layout="wide", page_title="LLM-Ассистент по табличным данным")

st.sidebar.title("Настройки и Администрирование")
page = st.sidebar.radio("Перейти к", ["Чат с ассистентом", "Админ-панель"])

if page == "Чат с ассистентом":
    st.title("🤖 LLM-Ассистент по табличным данным")
    st.write("Задайте вопрос по загруженным табличным данным.")

    # Инициализация истории чата
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Отображение истории чата
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and "chunks" in message:
                with st.expander("Использованные фрагменты контекста"):
                    for chunk in message["chunks"]:
                        st.write(
                            f"- **Таблица:** {chunk['metadata'].get('table_name', 'N/A')}, **Строка:** {chunk['metadata'].get('row_index', 'N/A')}")
                        st.caption(f"Сходство: {chunk['distance']:.4f}")
                        st.text(chunk['document'])
                        st.divider()

    # Поле ввода для нового вопроса
    if prompt := st.chat_input("Ваш вопрос..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Ищу ответ..."):
                # 1. Семантический поиск
                retrieved_chunks = llm_service.query_vector_db(prompt, k=5)  # top_k=5, можно настроить

                if not retrieved_chunks:
                    response_text = "Извините, я не смог найти релевантную информацию в базе данных."
                    st.markdown(response_text)
                    st.session_state.messages.append({"role": "assistant", "content": response_text})
                else:
                    context_for_llm = [chunk['document'] for chunk in retrieved_chunks]

                    # 2. Генерация ответа LLM
                    llm_response = llm_service.generate_llm_response(prompt, context_for_llm)
                    st.markdown(llm_response)

                    # Сохраняем ответ и использованные чанки в истории
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": llm_response,
                        "chunks": retrieved_chunks  # Сохраняем для отображения
                    })

elif page == "Админ-панель":
    st.title("⚙️ Админ-панель")
    st.write("Управление данными и индексом.")

    st.subheader("Загрузка и индексация данных")
    uploaded_file = st.file_uploader("Загрузите CSV-файл", type=["csv"])
    table_name = st.text_input("Название таблицы (для метаданных)", value="МояТаблица")

    if uploaded_file and table_name:
        if st.button("Индексировать данные"):
            # Сохраняем файл временно
            file_path = os.path.join("data", uploaded_file.name)
            os.makedirs("data", exist_ok=True)
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            try:
                data_ingestion.process_csv_and_index(file_path, table_name)
                st.success(f"Данные из '{uploaded_file.name}' успешно проиндексированы как '{table_name}'.")
            except Exception as e:
                st.error(f"Ошибка при индексации данных: {e}")
            finally:
                # Удаляем временный файл
                if os.path.exists(file_path):
                    os.remove(file_path)

    st.subheader("Статистика индекса")
    stats = llm_service.get_index_stats()
    st.write(f"Количество проиндексированных чанков: **{stats['num_documents']}**")
    st.write(f"Используемая коллекция ChromaDB: **{stats['collection_name']}**")
    st.write(f"Путь к базе данных ChromaDB: `{CHROMA_DB_PATH}`")
    st.write(f"Используемая LLM: `{LLM_MODEL_NAME}`")
    st.write(f"Используемая модель эмбеддингов: `{EMBEDDING_MODEL_NAME}`")

    st.subheader("Управление индексом")
    if st.button("Очистить весь индекс"):
        if st.warning("Вы уверены, что хотите полностью очистить индекс? Это действие необратимо."):
            if st.button("Подтвердить очистку"):
                try:
                    llm_service.clear_index()
                    st.success("Индекс успешно очищен.")
                    st.experimental_rerun()  # Перезагрузить страницу для обновления статистики
                except Exception as e:
                    st.error(f"Ошибка при очистке индекса: {e}")

    st.subheader("Диагностика (логи)")
    st.info(
        "Здесь можно было бы отображать логи запросов/ответов LLM и сырые данные поиска. Для простоты, пока это просто заглушка.")