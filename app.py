import streamlit as st
import pandas as pd
from core.parser import MultimodalParser
from core.rag_engine import RAGEngine
from core.evaluator import EvaluationModule

st.set_page_config(layout="wide", page_title="AI Trial RAG")

if 'rag' not in st.session_state:
    st.session_state.rag = RAGEngine()
    st.session_state.parser = MultimodalParser()
    st.session_state.evaluator = EvaluationModule()

st.title("🚀 Multimodal RAG Pipeline (Ollama)")

with st.sidebar:
    st.header("Upload Center")
    file = st.file_uploader("Загрузите PDF", type="pdf")
    if st.button("Index Document") and file:
        with open("temp.pdf", "wb") as f: f.write(file.getbuffer())
        docs = st.session_state.parser.parse_pdf("temp.pdf")
        st.session_state.rag.ingest(docs)
        st.session_state.docs = docs
        st.success("Готово!")

# Основной чат
query = st.text_input("Задайте вопрос по документу:")
if query:
    res = st.session_state.rag.query(query)
    st.subheader("Ответ:")
    st.write(res['result'])

    with st.expander("Источники"):
        for d in res['source_documents']:
            st.info(f"Стр {d.metadata['page']}: {d.page_content[:300]}...")

# Блок эвалюации
if st.button("Запустить Eval-тест"):
    st.divider()
    st.subheader("📊 Отчет оценки (LLM-as-a-Judge)")
    test_results = []
    # Генерируем 3 проверочных вопроса
    for doc in st.session_state.docs[:5]:
        qa = st.session_state.evaluator.generate_qa_pair(doc)
        if qa:
            ans = st.session_state.rag.query(qa['q'])['result']
            score = st.session_state.evaluator.evaluate_answer(qa['q'], qa['a'], ans)
            test_results.append({"Вопрос": qa['q'], "Ожидалось": qa['a'], "Ответ системы": ans, "Балл (0-10)": score})

    st.table(pd.DataFrame(test_results))