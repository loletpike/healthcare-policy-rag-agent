import json
import re
import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import VECTOR_STORE_DIR, EMBEDDING_MODEL


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class HybridRetriever:
    """Combines dense semantic search (FAISS) + sparse lexical search (BM25) via Reciprocal Rank Fusion."""

    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        self.index = faiss.read_index(str(VECTOR_STORE_DIR / "index.faiss"))
        self.records: list[dict] = json.loads((VECTOR_STORE_DIR / "chunks.json").read_text())

        tokenized_corpus = [_tokenize(r["page_content"]) for r in self.records]
        self.bm25 = BM25Okapi(tokenized_corpus)

    def retrieve(self, query: str, top_k: int = 4, rrf_k: int = 60) -> list[dict]:
        candidate_pool = min(top_k * 3, len(self.records))

        # 1. Dense semantic ranking (FAISS)
        q_vec = np.array([self.embeddings.embed_query(query)], dtype="float32")
        _, dense_indices = self.index.search(q_vec, k=candidate_pool)
        dense_ranks = {int(idx): rank + 1 for rank, idx in enumerate(dense_indices[0]) if idx != -1}

        # 2. Sparse keyword ranking (BM25)
        bm25_scores = self.bm25.get_scores(_tokenize(query))
        sparse_indices = np.argsort(bm25_scores)[::-1][:candidate_pool]
        sparse_ranks = {int(idx): rank + 1 for rank, idx in enumerate(sparse_indices)}

        # 3. Reciprocal Rank Fusion (RRF)
        all_ids = set(dense_ranks.keys()) | set(sparse_ranks.keys())
        fused: list[tuple[int, float]] = []
        for doc_id in all_ids:
            score = 0.0
            if doc_id in dense_ranks:
                score += 1.0 / (rrf_k + dense_ranks[doc_id])
            if doc_id in sparse_ranks:
                score += 1.0 / (rrf_k + sparse_ranks[doc_id])
            fused.append((doc_id, score))

        fused.sort(key=lambda x: x[1], reverse=True)

        results = []
        for doc_id, rrf_score in fused[:top_k]:
            item = dict(self.records[doc_id])
            item["rrf_score"] = round(rrf_score, 5)
            item["dense_rank"] = dense_ranks.get(doc_id)
            item["sparse_rank"] = sparse_ranks.get(doc_id)
            results.append(item)
        return results


if __name__ == "__main__":
    retriever = HybridRetriever()
    query = "HIPAA compliance Databricks Unity Catalog"
    hits = retriever.retrieve(query, top_k=3)

    print(f"Query: '{query}'\n")
    for i, hit in enumerate(hits, start=1):
        meta = hit["metadata"]
        print(
            f"{i}. [{meta['source_file']} | Page {meta['page_number']}] "
            f"(RRF={hit['rrf_score']}, DenseRank={hit['dense_rank']}, SparseRank={hit['sparse_rank']})"
        )
        print("  ", hit["page_content"][:180].replace("\n", " ") + "...\n")
