
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from functools import lru_cache

from src.rag_pipeline import get_rag_chain
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Enterprise AI Knowledge Assistant API",
    description="RAG-based document question-answering API using LangChain, ChromaDB and Ollama.",
    version="1.0.0"
)


class QuestionRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=1,
        description="Ask a question about your uploaded documents."
    )


@lru_cache(maxsize=1)
def load_rag_chain():
    """Load the RAG chain once and reuse it."""
    return get_rag_chain()


@app.get("/")
def home():
    return {
        "message": "Enterprise AI Knowledge Assistant API is running",
        "docs": "/docs"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "project": "Enterprise AI Knowledge Assistant"
    }


@app.post("/ask")
def ask_question(request: QuestionRequest):
    try:
        chain = load_rag_chain()

        result = chain.invoke(request.question)

        # Handle both string and dictionary responses
        if isinstance(result, dict):
            answer = (
                result.get("answer")
                or result.get("result")
                or str(result)
            )
        else:
            answer = str(result)

        return {
            "question": request.question,
            "answer": answer
        }

    except Exception as e:
        logger.exception("RAG pipeline failed while processing question")

    raise HTTPException(
        status_code=500,
        detail=f"RAG pipeline error: {str(e)}"
    )
        
