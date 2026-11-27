import os
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document

app = FastAPI(
    title="DocuMind AI - Enterprise RAG & Knowledge Synthesizer",
    description="Hybrid Vector + BM25 Retrieval-Augmented Generation API",
    version="1.0.0"
)

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

CHROMA_DIR = "./chroma_db"
documents_store: List[Document] = []
vector_store: Optional[Chroma] = None
ensemble_retriever: Optional[EnsembleRetriever] = None


class IngestRequest(BaseModel):
    title: str
    content: str
    source: str = "Enterprise Knowledge Base"


class QueryRequest(BaseModel):
    question: str
    top_k: int = 3


class SourceCitation(BaseModel):
    title: str
    source: str
    snippet: str


class QueryResponse(BaseModel):
    answer: str
    citations: List[SourceCitation]
    retrieval_method: str


def rebuild_retrievers():
    global vector_store, ensemble_retriever
    if not documents_store:
        return
    vector_store = Chroma.from_documents(
        documents=documents_store,
        embedding=embeddings,
        persist_directory=CHROMA_DIR
    )
    chroma_retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    bm25_retriever = BM25Retriever.from_documents(documents_store)
    bm25_retriever.k = 4

    ensemble_retriever = EnsembleRetriever(
        retrievers=[chroma_retriever, bm25_retriever],
        weights=[0.6, 0.4]
    )


@app.on_event("startup")
def seed_sample_knowledge():
    sample_docs = [
        {
            "title": "Q3 Financial & Operational Policy",
            "source": "Finance_SOP_2026.pdf",
            "content": (
                "All vendor invoices exceeding EUR 5,000 require dual sign-off from "
                "Department Heads and Finance Operations within 5 business days. "
                "Standard payment terms are Net 30 unless an approved early-settlement discount applies."
            ),
        },
        {
            "title": "AI Governance & Model Deployment Standard",
            "source": "AI_Engineering_Playbook.md",
            "content": (
                "Production LLM pipelines must implement strict retrieval grounding, "
                "source attribution, and PII redaction prior to external inference. "
                "Hybrid retrieval combining dense embeddings and BM25 is recommended to minimize hallucinations."
            ),
        },
        {
            "title": "Customer Support Escalation SLA",
            "source": "Client_Relations_Manual.pdf",
            "content": (
                "Tier-1 client inquiries must receive an initial response within 2 hours. "
                "Critical system incidents require immediate escalation to Engineering Operations "
                "with 15-minute status updates until resolution."
            ),
        },
    ]
    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=40)
    for item in sample_docs:
        chunks = splitter.split_text(item["content"])
        for idx, chunk in enumerate(chunks):
            documents_store.append(
                Document(
                    page_content=chunk,
                    metadata={
                        "title": item["title"],
                        "source": item["source"],
                        "chunk_id": idx,
                    },
                )
            )
    rebuild_retrievers()


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "indexed_chunks": len(documents_store),
        "retriever_ready": ensemble_retriever is not None,
    }


@app.post("/ingest")
def ingest_document(req: IngestRequest):
    if not req.content.strip():
        raise HTTPException(status_code=400, detail="Document content cannot be empty.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=40)
    chunks = splitter.split_text(req.content)
    for idx, chunk in enumerate(chunks):
        documents_store.append(
            Document(
                page_content=chunk,
                metadata={
                    "title": req.title,
                    "source": req.source,
                    "chunk_id": idx,
                },
            )
        )
    rebuild_retrievers()
    return {
        "message": f"Successfully indexed '{req.title}' into {len(chunks)} semantic chunks.",
        "total_indexed_chunks": len(documents_store),
    }


@app.post("/query", response_model=QueryResponse)
def query_knowledge_base(req: QueryRequest):
    if not ensemble_retriever:
        raise HTTPException(status_code=503, detail="Knowledge base is currently empty.")

    retrieved_docs = ensemble_retriever.invoke(req.question)[: req.top_k]

    citations = [
        SourceCitation(
            title=doc.metadata.get("title", "Untitled"),
            source=doc.metadata.get("source", "Unknown"),
            snippet=doc.page_content,
        )
        for doc in retrieved_docs
    ]

    if retrieved_docs:
        synthesized_context = " ".join([d.page_content for d in retrieved_docs])
        answer = (
            f"Based on the verified enterprise records ({retrieved_docs[0].metadata.get('source')}): "
            f"{synthesized_context}"
        )
    else:
        answer = "No verified records found in the knowledge base to answer this query."

    return QueryResponse(
        answer=answer,
        citations=citations,
        retrieval_method="Hybrid Search (Dense Vector 0.6 + BM25 Sparse 0.4)",
    )
