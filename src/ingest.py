import json
import faiss
import numpy as np
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import (
    RAW_DATA_DIR,
    VECTOR_STORE_DIR,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
)

def load_pdfs(raw_dir) -> list[Document]:
    documents: list[Document] = []
    pdf_files = sorted(raw_dir.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {raw_dir}. Add 1+ valid PDFs to data/raw/.")

    for pdf_path in pdf_files:
        reader = PdfReader(str(pdf_path))
        for page_idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if not text:
                continue
            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source_file": pdf_path.name,
                        "page_number": page_idx,
                    },
                )
            )
    return documents

def chunk_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = f"{chunk.metadata['source_file']}_p{chunk.metadata['page_number']}_c{idx}"
    return chunks

def build_vector_store(chunks: list[Document]):
    VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    texts = [c.page_content for c in chunks]
    vectors = np.array(embeddings.embed_documents(texts), dtype="float32")

    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)
    faiss.write_index(index, str(VECTOR_STORE_DIR / "index.faiss"))

    records = [{"page_content": c.page_content, "metadata": c.metadata} for c in chunks]
    (VECTOR_STORE_DIR / "chunks.json").write_text(json.dumps(records, indent=2))
    return index, embeddings, records

if __name__ == "__main__":
    raw_docs = load_pdfs(RAW_DATA_DIR)
    print(f"Loaded {len(raw_docs)} pages across PDFs.")

    chunks = chunk_documents(raw_docs)
    print(f"Created {len(chunks)} metadata-tagged chunks.")

    index, embeddings, records = build_vector_store(chunks)

    q_vec = np.array([embeddings.embed_query("eligibility warnings dosage")], dtype="float32")
    distances, indices = index.search(q_vec, k=min(2, len(records)))

    print("\n--- Smoke Test Retrieval ---")
    for idx in indices[0]:
        res = records[idx]
        print(f"[{res['metadata']['source_file']} | Page {res['metadata']['page_number']}]")
        print(res["page_content"][:200] + "...\n")
