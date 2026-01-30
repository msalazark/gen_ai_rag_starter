from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from rag.config import settings


def load_documents(raw_dir: str) -> List[Document]:
    docs: List[Document] = []
    raw_path = Path(raw_dir)
    if not raw_path.exists():
        return docs

    for p in raw_path.rglob("*"):
        if p.is_dir():
            continue

        if p.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(p))
            loaded = loader.load()
            for d in loaded:
                d.metadata["source"] = str(p)
            docs.extend(loaded)

        elif p.suffix.lower() in [".txt", ".md"]:
            loader = TextLoader(str(p), encoding="utf-8")
            loaded = loader.load()
            for d in loaded:
                d.metadata["source"] = str(p)
            docs.extend(loaded)

    return docs

def chunk_documents(docs: List[Document]) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=150,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    # agrega un id estable por chunk
    for i, c in enumerate(chunks):
        c.metadata["chunk_id"] = f"chunk_{i:05d}"
    return chunks

def main():
    docs = load_documents(settings.raw_data_dir)
    if not docs:
        print(f"No encontré docs en {settings.raw_data_dir}. Agrega PDFs/MD/TXT ahí.")
        return

    chunks = chunk_documents(docs)
    print(f"Docs: {len(docs)} | Chunks: {len(chunks)}")
    # El índice se construye en rag/qa.py para evitar duplicar lógica aquí.
    print("Listo. Ahora corre: python -m rag.qa --build-index")

if __name__ == "__main__":
    main()
