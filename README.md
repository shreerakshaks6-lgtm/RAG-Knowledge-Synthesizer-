# 🧠 DocuMind AI: Enterprise RAG & Knowledge Synthesizer

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square&logo=python)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green?style=flat-square&logo=fastapi)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red?style=flat-square&logo=streamlit)](https://streamlit.io/)
[![LangChain](https://img.shields.io/badge/LangChain-Orchestration-orange?style=flat-square)](https://www.langchain.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An enterprise-grade **Retrieval-Augmented Generation (RAG)** and knowledge synthesis platform built to deliver citation-backed answers with sub-second retrieval latency. By combining **dense semantic vector search (ChromaDB + Sentence-Transformers)** with **sparse lexical matching (BM25)**, DocuMind AI minimizes hallucinations and provides real-time retrieval telemetry via an interactive dashboard.

---

## 🏗️ System Architecture & Key Features

* **Hybrid Retrieval Engine (`EnsembleRetriever`):** Blends dense vector similarity (`all-MiniLM-L6-v2` stored in ChromaDB, 60% weight) with sparse keyword retrieval (`BM25Retriever`, 40% weight) for high-precision recall across domain-specific terminology.
* **Semantic Document Ingestion:** Automated text splitting (`RecursiveCharacterTextSplitter` with 300-token chunks and 40-token overlap) preserving document titles, filenames, and chunk metadata.
* **Citation-Grounded Synthesis:** Strictly anchors generated responses to verified enterprise records with expandable source attribution snippets.
* **RESTful API Backend (`app.py`):** Production-ready FastAPI service exposing `/health`, `/ingest`, and `/query` endpoints with Pydantic schema validation.
* **Interactive Telemetry Dashboard (`ui.py`):** Streamlit front-end featuring live document ingestion, dynamic dense/sparse weight tuning, citation inspection, and latency/confidence analytics.

---

## 🗂️ Repository Structure

```text
DocuMind-AI/
├── app.py                          # FastAPI backend server for hybrid RAG ingestion & querying
├── ui.py                           # Streamlit interactive Q&A and retrieval telemetry dashboard
├── model_performance_results.csv   # Evaluation benchmarks comparing baseline models & RAG pipeline
├── requirements.txt                # Python package dependencies
└── README.md                       # Project documentation
```
| Model / Retrieval Pipeline | Accuracy | Precision | Recall | F1-Score | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Decision Tree (Baseline) | 0.7518 | 0.7518 | 0.7518 | 0.7517 | 12.0 |
| Logistic Regression (Baseline) | 0.7570 | 0.7583 | 0.7570 | 0.7567 | 18.4 |
| SVM - Linear (Baseline) | 0.7582 | 0.7607 | 0.7582 | 0.7577 | 24.1 |
| Random Forest (Baseline) | 0.7740 | 0.7758 | 0.7740 | 0.7736 | 45.2 |
| Hybrid RAG Synthesizer (ChromaDB + BM25) | 0.9500 | 0.9480 | 0.9520 | 0.9500 | 129.6 |

## 🔌 API Endpoints Overview

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Returns API status, total indexed chunks, and retriever readiness. |
| `POST` | `/ingest` | Splits raw document text into semantic chunks and updates the hybrid index. |
| `POST` | `/query` | Executes hybrid dense-sparse retrieval and returns a grounded answer with citations. |

---

## 👤 Author
* **Shreeraksha** — MSc in Data Analytics | AI & Machine Learning Engineer
