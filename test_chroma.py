
import os
import chromadb
from langchain_ollama import OllamaEmbeddings

DB_PATH = os.path.abspath("./chroma_test3")

# Initialize Ollama embeddings
embeddings = OllamaEmbeddings(
    model="nomic-embed-text:latest"
)

# Create ChromaDB client
client = chromadb.PersistentClient(
    path=DB_PATH
)

# Create collection WITHOUT default embedding function
collection = client.get_or_create_collection(
    name="test_collection",
    embedding_function=None
)

# Generate embeddings using Ollama
texts = ["This is a test document"]

vectors = embeddings.embed_documents(texts)

# Store documents and embeddings
collection.add(
    ids=["1"],
    documents=texts,
    embeddings=vectors
)

print("Heartbeat:", client.heartbeat())
print("Document count:", collection.count())
print("ChromaDB with Ollama embeddings works!")
