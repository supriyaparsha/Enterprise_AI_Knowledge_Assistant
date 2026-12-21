
import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.rag_pipeline import get_rag_chain
print("### DEPLOYMENT CHECK: API VERSION 2 ###")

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
    return {"message": "Enterprise AI Knowledge Assistant API is running"}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/ask")
def ask_question(request: QuestionRequest):
    try:
        logger.info("Received question: %s", request.question)

        chain = get_rag_chain()
        logger.info("RAG chain loaded successfully")

        result = chain.invoke(request.question)
        logger.info("RAG chain executed successfully")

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
        logger.exception("ERROR INSIDE RAG PIPELINE")

        raise HTTPException(
            status_code=500,
            detail=f"RAG pipeline error: {type(e).__name__}: {str(e)}"
        ) from e