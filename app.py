
import streamlit as st
from homework import get_db_and_chunks, get_client, get_answer, DEFAULT_DOC

st.set_page_config(page_title="Домашняя работа", page_icon="📘", layout="centered")

st.title("Домашняя работа")
st.write("Введите вопрос по документу")

@st.cache_resource
def load_data():
    db, chunks = get_db_and_chunks(DEFAULT_DOC)
    client = get_client()
    return db, chunks, client

db, chunks, client = load_data()

question = st.text_input("Вопрос")

if question:
    answer = get_answer(db, chunks, client, question)
    st.subheader("Ответ")
    st.write(answer)
