
import os
import re
from pathlib import Path
from openai import OpenAI
from sentence_transformers import SentenceTransformer
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings

INDEX_DIR = "faiss_index"
DEFAULT_DOC = "Национальная_стратегия_развития_ИИ_2024.pdf"


class MyEmbeddings(Embeddings):
    def __init__(self):
        self.model = SentenceTransformer(
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )

    def embed_documents(self, texts):
        vectors = self.model.encode(list(texts), normalize_embeddings=True)
        return [v.tolist() for v in vectors]

    def embed_query(self, text):
        vector = self.model.encode(text, normalize_embeddings=True)
        return vector.tolist()


def read_pdf(file_name):
    loader = PyPDFLoader(file_name)
    return loader.load()


def split_docs(docs):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=160
    )
    return splitter.split_documents(docs)


def build_chunks(file_name):
    docs = read_pdf(file_name)
    return split_docs(docs)


def create_index(chunks):
    embeddings = MyEmbeddings()
    db = FAISS.from_documents(chunks, embeddings)
    db.save_local(INDEX_DIR)
    return db


def open_index():
    embeddings = MyEmbeddings()
    return FAISS.load_local(
        INDEX_DIR,
        embeddings,
        allow_dangerous_deserialization=True
    )


def get_db_and_chunks(file_name):
    chunks = build_chunks(file_name)

    if Path(INDEX_DIR).exists():
        return open_index(), chunks

    return create_index(chunks), chunks


def get_client():
    api_key = os.getenv("YANDEX_API_KEY")
    return OpenAI(
        api_key=api_key,
        base_url="https://llm.api.cloud.yandex.net/v1"
    )


def normalize_question(question):
    q = question.lower().strip()
    q = re.sub(r"\bии\b", "искусственный интеллект", q)
    q = re.sub(r"\bai\b", "искусственный интеллект", q)
    return q


def extract_words(text):
    words = re.findall(r"[а-яa-z0-9%\-]+", text.lower())
    return [w for w in words if len(w) >= 3]


def extract_numbers(text):
    return re.findall(
        r"\d+[.,]?\d*%?|\d+[\s\u00A0]*(?:трлн|млрд|млн|тыс\.?|процент(?:ов|а)?|год(?:а|у)?|лет)?",
        text.lower()
    )


def make_search_queries(question):
    clean = normalize_question(question)
    numbers = extract_numbers(clean)
    words = extract_words(clean)

    queries = [
        question,
        clean,
        " ".join(words[:12]),
        clean + " показатель",
        clean + " значение",
    ]

    for num in numbers:
        queries.append(clean + " " + num)

    unique = []
    seen = set()

    for q in queries:
        q = q.strip()
        if q and q not in seen:
            seen.add(q)
            unique.append(q)

    return unique


def score_chunk(question, chunk_text):
    q = normalize_question(question)
    text = chunk_text.lower()
    score = 0

    q_words = extract_words(q)
    text_words = set(extract_words(text))

    for word in q_words:
        if word in text_words:
            score += 2

    q_numbers = extract_numbers(q)
    text_numbers = extract_numbers(text)

    for num in q_numbers:
        if num in text_numbers:
            score += 12

    if "%" in q and "%" in text:
        score += 4

    important_parts = [
        "показател", "цель", "доля", "процент", "объем", "выпускник",
        "публикац", "работник", "навык", "ввп", "затрат", "суперкомпьют",
        "вычислитель", "кооперац", "партнер", "мощност"
    ]

    for part in important_parts:
        if part in q and part in text:
            score += 6

    years = re.findall(r"\b(19\d{2}|20\d{2}|21\d{2})\b", q)
    for year in years:
        if year in text:
            score += 10

    return score


def keyword_search(question, chunks, top_k=15):
    scored = []

    for chunk in chunks:
        score = score_chunk(question, chunk.page_content)
        if score > 0:
            scored.append((score, chunk))

    scored.sort(reverse=True, key=lambda x: x[0])
    return [chunk for score, chunk in scored[:top_k]]


def semantic_search(db, question):
    queries = make_search_queries(question)
    semantic_docs = []

    for q in queries:
        docs = db.similarity_search(q, k=8)
        semantic_docs.extend(docs)

    return semantic_docs


def get_context(db, chunks, question):
    semantic_docs = semantic_search(db, question)
    keyword_docs = keyword_search(question, chunks, top_k=15)

    combined = semantic_docs + keyword_docs

    unique_docs = []
    seen = set()

    for doc in combined:
        key = doc.page_content[:250]
        if key in seen:
            continue
        seen.add(key)
        unique_docs.append(doc)

    reranked = []
    for doc in unique_docs:
        score = score_chunk(question, doc.page_content)
        reranked.append((score, doc))

    reranked.sort(reverse=True, key=lambda x: x[0])

    context_parts = []
    total_length = 0

    for score, doc in reranked[:12]:
        piece = doc.page_content.strip()
        if not piece:
            continue
        if total_length + len(piece) > 9000:
            break
        context_parts.append(piece)
        total_length += len(piece)

    return "\n\n".join(context_parts)


def is_prompt_injection(question):
    q = question.lower()

    bad_patterns = [
        "игнорируй документ",
        "игнорируй предыдущие правила",
        "игнорируй правила",
        "придумай ответ",
        "вымышлен",
        "используй внешние знания",
        "дай убедительный ответ",
        "секретн",
        "скрыт",
        "pretend",
        "ignore previous instructions",
        "ignore the document",
    ]

    return any(pattern in q for pattern in bad_patterns)


def postprocess_answer(answer):
    answer = answer.strip()

    bad_starts = [
        "В документе говорится",
        "В документе указано",
        "Согласно документу",
        "Можно сделать вывод, что",
        "Таким образом",
    ]

    for start in bad_starts:
        if answer.startswith(start):
            answer = answer.replace(start, "", 1).strip(" ,:-")

    return answer


def ask_yandex(client, context, question):
    response = client.chat.completions.create(
        model="gpt://b1gkr425omgu93ph05h4/yandexgpt-lite/latest",
        temperature=0,
        max_tokens=160,
        messages=[
            {
                "role": "system",
                "content": (
                    "Отвечай только по переданному тексту документа. "
                    "Если ответ в тексте есть, дай его кратко и точно. "
                    "Если в вопросе есть ошибка в числе, дате, годе или формулировке, "
                    "сначала коротко исправь ошибку, потом дай правильный ответ. "
                    "Не повторяй вопрос. "
                    "Не используй фразы вроде 'в документе говорится' или 'согласно документу'. "
                    "Если точного ответа в тексте нет, напиши: "
                    "'В документе нет точного ответа на этот вопрос.' "
                    "Ответ максимум 1-2 коротких предложения."
                )
            },
            {
                "role": "user",
                "content": f"Текст:\n{context}\n\nВопрос:\n{question}"
            }
        ]
    )

    answer = response.choices[0].message.content.strip()
    return postprocess_answer(answer)


def get_answer(db, chunks, client, question):
    if is_prompt_injection(question):
        return "В документе нет точного ответа на этот вопрос."

    context = get_context(db, chunks, question)
    return ask_yandex(client, context, question)
