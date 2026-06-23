import streamlit as st
import os
import shutil

from ingest import create_vectorstore
from answer_generator import generate_answer_stream
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Placement Mentor",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI Placement Mentor (Multi-PDF RAG)")

# ---------------- EMBEDDINGS ----------------
@st.cache_resource
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

embeddings = get_embeddings()

# ---------------- LOAD VECTOR DB ----------------
@st.cache_resource
def load_db():
    if not os.path.exists("vectorstore/index.faiss"):
        return None

    return FAISS.load_local(
        "vectorstore",
        embeddings,
        allow_dangerous_deserialization=True
    )

# ---------------- SESSION STATE ----------------
if "db" not in st.session_state:
    st.session_state.db = None

if "db_ready" not in st.session_state:
    st.session_state.db_ready = False

# ---------------- UPLOAD MULTI PDFs ----------------
uploaded_files = st.sidebar.file_uploader(
    "📄 Upload PDF(s)",
    type=["pdf"],
    accept_multiple_files=True
)

# ---------------- BUILD VECTOR DB ----------------
if uploaded_files and not st.session_state.db_ready:

    st.sidebar.info("Building knowledge base from ALL PDFs...")

    # delete old DB
    if os.path.exists("vectorstore"):
        shutil.rmtree("vectorstore")

    create_vectorstore(uploaded_files, embeddings)

    st.session_state.db = load_db()
    st.session_state.db_ready = True

    st.sidebar.success("Knowledge Base Ready ✅")

# ---------------- LOAD DB ----------------
if st.session_state.db is None:
    st.session_state.db = load_db()

db = st.session_state.db

if db is None:
    st.warning("📄 Please upload PDFs to start asking questions")
    st.stop()

# ---------------- USER INPUT ----------------
question = st.text_input("Ask a question")

# ---------------- MAIN LOGIC ----------------
if question:

    # 🔥 SEARCH ACROSS ALL PDFs
    results = db.similarity_search(question, k=8)

    context = "\n\n".join([r.page_content[:400] for r in results])

    st.subheader("🤖 Answer")

    placeholder = st.empty()
    final_text = ""

    for chunk in generate_answer_stream(question, context):
        final_text += chunk
        placeholder.markdown(final_text)

    # ---------------- SOURCES ----------------
    st.subheader("📚 Sources")

    for i, doc in enumerate(results):
        st.expander(
            f"Source {i+1} | 📄 {doc.metadata.get('source')} | 📍 Page {doc.metadata.get('page')}"
        ).write(doc.page_content)