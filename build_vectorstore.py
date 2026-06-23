from ingest import create_vectorstore
from langchain_community.embeddings import HuggingFaceEmbeddings
import streamlit as st

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Temporary uploader (run once in Streamlit OR use fixed PDFs)
import streamlit as st

st.title("Build Vector DB")

uploaded_files = st.file_uploader(
    "Upload PDFs",
    type=["pdf"],
    accept_multiple_files=True
)

if uploaded_files:
    create_vectorstore(uploaded_files, embeddings)
    st.success("Vector DB Created Successfully!")