import json
import numpy as np
from langchain_huggingface import HuggingFaceEmbeddings

from src.config import BASE_DIR, EMBEDDING_MODEL
from src.graph import build_agent


def _cosine(a: list[float], b: list[float]) -> float:
    va, vb = np.array(a, dtype="float32"), np.array(b, dtype="float32")
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return round(float(np.dot(va, vb) / denom), 4) if denom else 0.0


def run_evaluation():
    dataset_path = BASE_DIR / "tests" / "golden_dataset.json"
    cases = json.loads(dataset_path.read_text())

    agent = build_agent()
    embedder = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    precision_scores, faithfulness_scores, relevancy_scores = [], [], []

    print("=== RAG Evaluation Benchmark (Ragas-Aligned Metrics) ===\n")
    for idx, row in enumerate(cases, start=1):
        q = row["question"]
        gt = row["ground_truth"]
        kw = row["expected_keyword"].lower()

        state = agent.invoke({"raw_query": q})
        out = state["final_response"]
        docs = state.get("retrieved_docs", [])

        # 1. Context Precision: whether top retrieved chunks contain expected domain signal
        if out["escalate_to_human"] and "escalat" in kw:
            ctx_precision = 1.0
        else:
            hits_with_kw = sum(1 for d in docs if kw in d["page_content"].lower())
            ctx_precision = round(hits_with_kw / max(1, len(docs)), 4)

        # 2. Faithfulness (Groundedness): semantic alignment between answer and retrieved context (or safe escalation)
        if out["escalate_to_human"]:
            faithfulness = 1.0 if "escalat" in out["answer"].lower() else 0.0
        else:
            context_blob = " ".join(d["page_content"] for d in docs)
            faithfulness = _cosine(
                embedder.embed_query(out["answer"]),
                embedder.embed_query(context_blob[:1500]),
            )

        # 3. Answer Relevancy: semantic similarity between generated answer and ground-truth reference
        relevancy = _cosine(
            embedder.embed_query(out["answer"]),
            embedder.embed_query(gt),
        )

        precision_scores.append(ctx_precision)
        faithfulness_scores.append(faithfulness)
        relevancy_scores.append(relevancy)

        print(f"Case {idx}: {q}")
        print(
            f"  Context Precision: {ctx_precision:.3f} | "
            f"Faithfulness: {faithfulness:.3f} | "
            f"Answer Relevancy: {relevancy:.3f} | "
            f"Escalated: {out['escalate_to_human']}"
        )

    summary = {
        "mean_context_precision": round(float(np.mean(precision_scores)), 4),
        "mean_faithfulness": round(float(np.mean(faithfulness_scores)), 4),
        "mean_answer_relevancy": round(float(np.mean(relevancy_scores)), 4),
    }
    print("\n=== Aggregate Benchmark Summary ===")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_evaluation()
