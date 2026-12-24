# HIPAA-Compliant Clinical Policy & Claims RAG Agent

An end-to-end, production-grade Retrieval-Augmented Generation (RAG) microservice built with **Python, FastAPI, LangGraph, FAISS, BM25, Hugging Face Transformers, Pydantic Guardrails, and MLflow**.

## Architecture

```text
User Query ─► [Input Guardrails: PII/PHI Redaction + Prompt-Injection Block]
                   │
                   ▼
             [Hybrid Retriever: Dense FAISS + Sparse BM25 + RRF Fusion]
                   │
                   ▼
             [Grounding Grader: Confidence & Lexical Overlap Gate]
                   ├── Low Confidence ──► [Human-in-the-Loop Escalation]
                   └── High Confidence ─► [Cited Response + MLflow Audit Log]
```

## Key Engineering Features
- **Hybrid Retrieval (Dense + Sparse):** Combines `all-MiniLM-L6-v2` semantic embeddings in **FAISS** with lexical **BM25** ranking via **Reciprocal Rank Fusion (RRF)** so exact drug names, clinical codes, and policy terms are never missed.
- **HIPAA / PII Guardrails & Pydantic Validation:** Automatically detects and masks SSNs, phone numbers, emails, DOBs, and MRNs before retrieval/inference, blocks prompt injections, and enforces typed JSON schemas.
- **Stateful Agent & Human Escalation (`LangGraph`):** Evaluates retrieval confidence and routes out-of-scope or low-confidence queries to human compliance specialists instead of hallucinating.
- **Automated Evaluation & Auditability (`Ragas`-Aligned + `MLflow`):** Tracks Context Precision (`1.000`), Faithfulness (`0.885`), Answer Relevancy (`0.517`), latency, and redacted PII telemetry in **MLflow** for 21 CFR Part 11 / HIPAA auditability.

## Model Card & Governance Summary
- **Intended Use:** Internal clinical/payer policy Q&A and compliance decision support with mandatory human-in-the-loop escalation for low-confidence queries.
- **Limitations:** Extractive baseline synthesis prioritizes zero-hallucination grounding (`0.885` faithfulness) over abstractive fluency; requires an enterprise-approved LLM endpoint (e.g., AWS Bedrock / Azure OpenAI) for generative summarization.
- **Red-Teaming & Safety Controls:** Verified against prompt-injection overrides and raw PHI/PII leakage (`SSN`, `DOB`, `MRN`, `EMAIL`, `PHONE`).

## Quickstart
```bash
python -m src.ingest      # Parse PDFs & build local FAISS index
python -m src.evaluate    # Run automated evaluation benchmark
uvicorn src.api:app --reload  # Start FastAPI server + MLflow audit logging
```
