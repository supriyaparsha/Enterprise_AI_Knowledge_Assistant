
import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.rag_pipeline import ask_question as run_rag_question

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Enterprise AI Knowledge Assistant API",
    version="1.0.0"
)


class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=1)


@app.get("/")
def home():
    return {
        "message": "Enterprise AI Knowledge Assistant API is running"
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/ask")
def ask_question(request: QuestionRequest):
    try:
        logger.info("Received question: %s", request.question)

        result = run_rag_question(request.question)

        logger.info("RAG pipeline executed successfully")

        return {
            "question": request.question,
            "answer": result.get("answer", ""),
            "sources": result.get("sources", [])
        }

    except Exception as e:
        logger.exception("ERROR INSIDE RAG PIPELINE")

        raise HTTPException(
            status_code=500,
            detail=f"RAG pipeline error: {type(e).__name__}: {str(e)}"
        ) from e
