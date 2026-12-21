
from pathlib import Path

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

DB_PATH = r"C:\AI_Projects\Enterprise_AI_Knowledge_Assistant_DB"

COLLECTION_NAME = "enterprise_knowledge"


def get_embeddings():

    return OllamaEmbeddings(
        model="nomic-embed-text:latest"
    )


def create_vector_database(chunks):

    Path(DB_PATH).mkdir(
        parents=True,
        exist_ok=True
    )

    embeddings = get_embeddings()

    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=DB_PATH
    )

    # Generate unique IDs for each chunk
    import uuid

    ids = [str(uuid.uuid4()) for _ in chunks]

    vector_store.add_documents(
        documents=chunks,
        ids=ids
    )

    return vector_store


def load_vector_database():

    embeddings = get_embeddings()

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=DB_PATH
    )
