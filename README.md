# Legal RAG — BNS 2023 Information Assistant

A Retrieval-Augmented Generation (RAG) web application that maps plain-language incident descriptions to relevant provisions of India's Bharatiya Nyaya Sanhita (BNS), 2023, displaying both the exact retrieved statutory excerpts and a structured, page-cited preliminary legal summary.

> **Important Scope & Legal Disclaimer:** This tool searches **only** an indexed copy of the Bharatiya Nyaya Sanhita (BNS), 2023 bare act. It does **not** cover the Bharatiya Nagarik Suraksha Sanhita (BNSS), Bharatiya Sakshya Adhiniyam (BSA), the repealed Indian Penal Code (IPC), special or local statutes, or court judgments. It provides preliminary legal information—**not legal advice**. Always consult a qualified advocate.

---

## Key Features

- **Two-Stage Hybrid Retrieval (Local CPU):**
  - **Dense Semantic Search:** `BAAI/bge-base-en-v1.5` embeddings stored in a local ChromaDB cosine vector store (`top_k=20`).
  - **Sparse Keyword Search:** `BM25Okapi` exact-term scoring over statutory headings and text (`top_k=100` where `score > 0`).
  - **Reciprocal Rank Fusion (RRF):** Combines dense and sparse rankings (`1 / (60 + rank)`, top `120` candidates).
  - **Cross-Encoder Reranking:** `cross-encoder/ms-marco-MiniLM-L6-v2` (`max_length=512`) jointly scores `(complaint, excerpt)` pairs and selects the top `12` excerpts.
- **Deterministic Statutory Pairing:** Automatically appends Section 103 (punishment for murder) whenever Section 101 (definition of murder) is retrieved.
- **Grounded Answer Generation:** Calls `openai/gpt-oss-120b` via Groq's OpenAI-compatible API (`reasoning_effort="low"`, `max_completion_tokens=2500`) under a 17-rule system prompt enforcing evidence-only reasoning and `[BNS Section X, page N]` citations.
- **Auditable Gradio Interface:** Displays a structured table of every retrieved BNS section, heading, chunk index, and PDF page range alongside a 5-section legal analysis.

---

## Architecture Overview

```text
[BNS 2023 PDF] -> [ingestion/extract_pdf.py (PyMuPDF)] -> data/processed/bns_pages.json
       |
       v
[ingestion/section_chunker_2.py] -> data/processed/bns_sections.json & bns_chunks.json (441 chunks)
       |
       v
[ingestion/build_vector1.py]     -> data/chroma_db (ChromaDB collection: bns_sections_v1)

[User Complaint in Gradio (app.py)]
       |
       +---> Dense Search (BAAI/bge-base-en-v1.5 + ChromaDB, top 20)
       +---> Sparse Search (BM25Okapi, top 100)
                 |
                 v
       RRF Merge (top 120) -> Sec 101->103 Rule -> CrossEncoder Rerank (top 12)
                 |
                 +---> Auditable Source Table (Gradio UI)
                 +---> Groq API (openai/gpt-oss-120b) -> 5-Part Legal Summary'''
