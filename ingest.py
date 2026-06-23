import os
import fitz

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS


# ---------------- PDF EXTRACTION ----------------
def extract_text_from_pdf(file):

    pdf = fitz.open(stream=file.read(), filetype="pdf")

    pages = []

    for page_num in range(len(pdf)):
        text = pdf[page_num].get_text("text")

        pages.append({
            "text": text,
            "page": page_num + 1
        })

    return pages


# ---------------- VECTOR STORE ----------------
def create_vectorstore(uploaded_files, embeddings):

    docs = []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    for file in uploaded_files:

        pages = extract_text_from_pdf(file)
        file_name = file.name

        for p in pages:

            chunks = splitter.split_text(p["text"])

            for chunk in chunks:

                docs.append(
                    Document(
                        page_content=chunk,
                        metadata={
                            "source": file_name,
                            "page": p["page"]
                        }
                    )
                )

    vectorstore = FAISS.from_documents(docs, embeddings)

    os.makedirs("vectorstore", exist_ok=True)
    vectorstore.save_local("vectorstore")

    return vectorstore