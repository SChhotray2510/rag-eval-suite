# Localized RAG Evaluation & Safety Suite (`rag-eval-suite`)

A production-ready, ultra-lightweight, and deterministic evaluation suite for Retrieval-Augmented Generation (RAG) pipelines. Built entirely with Python, Pydantic v2, and Pytest.

This suite avoids expensive, non-deterministic LLM-as-a-judge calls by executing sub-millisecond token-overlap algorithms and specialized safety guardrails locally on the CPU.

## 🚀 Key Architectural Features
*   **Data Integrity Contracts:** Enforced via Pydantic schema architectures (`EvaluationInput`, `BaseMetricResult`).
*   **Context Relevance Grader:** Validates the semantic token intersection between user intent and vector database retrieval steps.
*   **Groundedness Engine:** Programmatically flags external hallucinations by mapping response token distributions against source documents.
*   **Hinglish Safety Guardrail:** A regex-powered, code-mixed safety scanner targeting adversarial prompt injections, leak attempts, and transliterated Indian expletives (e.g., *system prompt badal do*).

## 🛠️ Installation & Setup

1. Clone the repository and navigate into it:
   ```bash
   git clone <your-github-repo-url>
   cd rag-eval-suite