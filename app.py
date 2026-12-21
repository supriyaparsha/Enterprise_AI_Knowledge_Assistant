
import streamlit as st
import os
import requests

API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
).rstrip("/") + "/ask"
response = requests.post(
    API_URL,
    json={"question": user_question},
    timeout=120
)

response.raise_for_status()
answer = response.json()["answer"]

from src.document_loader import load_pdf_documents
from src.text_splitter import split_documents
from src.vector_store import create_vector_database
from src.rag_pipeline import ask_question

st.set_page_config(
    page_title="Enterprise AI Knowledge Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Enterprise AI Knowledge Assistant")

st.write(
    "Upload company documents and ask questions "
    "using an AI-powered RAG system."
)

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DOCUMENT_FOLDER = os.path.join(
    PROJECT_DIR, "data", "documents"
)

os.makedirs(DOCUMENT_FOLDER, exist_ok=True)

# Document upload
st.subheader("Upload Company Documents")

uploaded_files = st.file_uploader(
    "Upload PDF Documents",
    type=["pdf"],
    accept_multiple_files=True
)

if st.button("Process Documents", type="primary"):

    if not uploaded_files:
        st.warning("Please upload PDF documents.")

    else:

        try:
            with st.spinner("Processing documents..."):

                # Save uploaded PDFs
                for uploaded_file in uploaded_files:

                    file_path = os.path.join(
                        DOCUMENT_FOLDER,
                        os.path.basename(uploaded_file.name)
                    )

                    with open(file_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())

                # Load PDFs
                documents = load_pdf_documents(
                    DOCUMENT_FOLDER
                )

                if not documents:
                    st.error("No readable PDF content found.")
                    st.stop()

                # Split documents
                chunks = split_documents(documents)

                if not chunks:
                    st.error("No document chunks generated.")
                    st.stop()

                # Create vector database
                create_vector_database(chunks)

                st.session_state["documents_processed"] = True

            st.success(
                f"Successfully processed {len(chunks)} chunks!"
            )

        except Exception as e:
            st.error(f"Document processing failed: {e}")


st.divider()

# Question answering
st.subheader("💬 Ask Your Documents")

question = st.text_input(
    "Enter your question"
)

if st.button("Generate Answer"):

    if not question.strip():
        st.warning("Please enter a question.")

    else:

        try:
            with st.spinner("Searching documents and generating answer..."):

                result = ask_question(question)

            st.markdown("### AI Answer")
            st.write(result["answer"])

            st.markdown("### Sources")

            for source in result["sources"]:

                with st.expander(
                    f"{source['document']} | Page {source['page']}"
                ):
                    st.write(source["content"])

        except Exception as e:
            st.error(f"Answer generation failed: {e}")
