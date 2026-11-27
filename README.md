# RAG-Knowledge-Synthesizer-
Enterprise RAG &amp; Knowledge Synthesizer (DocuMind AI)
# 🧠 DocuMind AI: Enterprise RAG & Knowledge Synthesizer

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green?style=flat-square&logo=fastapi)](https://fastapi.tiangolo.com/)
[![LangChain](https://img.shields.io/badge/LangChain-Orchestration-orange?style=flat-square)](https://www.langchain.com/)

An advanced Retrieval-Augmented Generation (RAG) system designed for accurate, citation-backed question answering over large enterprise knowledge bases.

## 🛠️ Tech Stack & Tools
* **Orchestration:** LangChain / LlamaIndex
* **Vector Store:** ChromaDB / FAISS
* **Embeddings & LLM:** OpenAI API / HuggingFace Transformers (Sentence-Transformers)
* **Retrieval & Reranking:** BM25 + Dense Vectors + Cross-Encoder Reranker
* **API & UI:** FastAPI, Streamlit, Docker

## 📂 Architecture Flow
1. **Ingestion:** Documents are loaded, cleaned, and split using semantic chunking.
2. **Indexing:** Embeddings are generated and indexed in ChromaDB alongside a BM25 sparse index.
3. **Retrieval & Reranking:** User queries trigger a hybrid search; top results are reranked using a cross-encoder model.
4. **Generation:** The context is fed into the LLM with strict grounding instructions and source citations.

## 🚀 Quickstart
1. Clone the repository: `git clone https://github.com/shreerakshaks6-lgtm/DocuMind-AI.git`
2. Install dependencies: `pip install -r requirements.txt`
3. Run the API: `uvicorn app:app --reload`
4. Launch the UI: `streamlit run ui.py`
