import time
import mlflow
from fastapi import FastAPI
from pydantic import BaseModel

from src.config import BASE_DIR
from src.graph import build_agent
from src.guardrails import GroundedResponse

mlflow.set_tracking_uri(f"sqlite:///{BASE_DIR / 'mlflow.db'}")
mlflow.set_experiment("hipaa-clinical-policy-rag-audit")

app = FastAPI(
    title="HIPAA-Compliant Clinical Policy RAG Agent",
    description="Hybrid FAISS+BM25 retrieval, PII/PHI guardrails, LangGraph HITL escalation, and MLflow audit logging.",
    version="1.0.0",
)

agent = build_agent()


class QueryRequest(BaseModel):
    query: str
    user_role: str = "clinical_analyst"


@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "hipaa-rag-agent"}


@app.post("/ask", response_model=GroundedResponse)
def ask_policy_agent(req: QueryRequest):
    start_time = time.perf_counter()
    state = agent.invoke({"raw_query": req.query})
    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    out = state["final_response"]

    # Log immutable compliance & observability audit trail in MLflow
    with mlflow.start_run(run_name="inference_audit"):
        mlflow.log_param("user_role", req.user_role)
        mlflow.log_param("blocked", state.get("blocked", False))
        mlflow.log_param("escalate_to_human", out["escalate_to_human"])
        mlflow.log_param("redacted_pii_types", ",".join(out["redacted_pii_types"]) or "NONE")
        mlflow.log_metric("confidence_score", out["confidence_score"])
        mlflow.log_metric("latency_ms", latency_ms)
        mlflow.log_dict(
            {
                "sanitized_query": state.get("sanitized_query", ""),
                "citations": out["citations"],
                "escalation_reason": out["escalation_reason"],
            },
            "audit_record.json",
        )

    return out
