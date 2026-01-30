
import argparse
from typing import Dict, Any, List

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.vectorstores import FAISS

from langchain_core.documents import Document
from langchain_core.messages import SystemMessage, HumanMessage

from rag.config import settings
from rag.ingest import load_documents, chunk_documents
from rag.prompts import SYSTEM_PROMPT, USER_TEMPLATE

def get_embeddings():
    return HuggingFaceEmbeddings(model_name=settings.embedding_model)

def build_or_load_index() -> FAISS:
    embeddings = get_embeddings()
    try:
        vs = FAISS.load_local(settings.index_dir, embeddings, allow_dangerous_deserialization=True)
        return vs
    except Exception:
        docs = load_documents(settings.raw_data_dir)
        if not docs:
            raise RuntimeError(f"No hay documentos en {settings.raw_data_dir}. Agrega PDFs/MD/TXT.")
        chunks = chunk_documents(docs)
        vs = FAISS.from_documents(chunks, embeddings)
        vs.save_local(settings.index_dir)
        return vs

def get_llm():
    prov = settings.llm_provider.lower().strip()
    if prov == "openai":
        from langchain_openai import ChatOpenAI
        if not settings.openai_api_key:
            raise RuntimeError("Falta OPENAI_API_KEY en .env")
        return ChatOpenAI(model="gpt-4o-mini", temperature=0.2, api_key=settings.openai_api_key)

    # default: ollama
    from langchain_community.chat_models import ChatOllama
    return ChatOllama(model=settings.ollama_model, temperature=0.2)

def format_context(docs: List[Document]) -> str:
    blocks = []
    for d in docs:
        src = d.metadata.get("source", "unknown")
        cid = d.metadata.get("chunk_id", "no_chunk_id")
        blocks.append(f"[{cid}] (source={src})\n{d.page_content}")
    return "\n\n---\n\n".join(blocks)

def answer(question: str) -> Dict[str, Any]:
    vs = build_or_load_index()
    retriever = vs.as_retriever(search_kwargs={"k": 5})
    hits = retriever.invoke(question)


    context = format_context(hits)
    llm = get_llm()

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=USER_TEMPLATE.format(question=question, context=context)),
    ]

    resp = llm.invoke(messages).content

    sources = []
    for d in hits:
        sources.append({
            "chunk_id": d.metadata.get("chunk_id"),
            "source": d.metadata.get("source"),
        })

    return {"answer": resp, "sources": sources}

def cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-index", action="store_true")
    parser.add_argument("--q", type=str, default=None)
    args = parser.parse_args()

    if args.build_index:
        _ = build_or_load_index()
        print(f"Índice listo en {settings.index_dir}")
        return

    if args.q:
        out = answer(args.q)
        print(out["answer"])
        print("\nFuentes:")
        for s in out["sources"]:
            print("-", s)
        return

    print("Usa: python -m rag.qa --build-index  o  python -m rag.qa --q 'tu pregunta'")

if __name__ == "__main__":
    cli()
