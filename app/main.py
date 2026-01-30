from fastapi import FastAPI
from pydantic import BaseModel

from rag.qa import answer

app = FastAPI(title="GenAI RAG Starter")

class ChatRequest(BaseModel):
    question: str

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/chat")
def chat(req: ChatRequest):
    return answer(req.question)
