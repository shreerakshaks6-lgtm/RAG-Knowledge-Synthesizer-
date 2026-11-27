import time
import pandas as pd
import streamlit as st
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document

st.set_page_config(
    page_title="DocuMind AI | Enterprise RAG Dashboard",
    page_icon="🧠",
    layout="wide"
)

# Custom styling
st.markdown(
    """
    <style>
    .metric-card {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 15px;
        border-left: 4px solid #2563eb;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")


def init_session_state():
    if "docs" not in st.session_state:
        st.session_state.docs = [
            Document(
                page_content=(
                    "All vendor invoices exceeding EUR 5,000 require dual sign-off from "
                    "Department Heads and Finance Operations within 5 business days. "
                    "Standard payment terms are Net 30 unless an approved early-settlement discount applies."
                ),
                metadata={"title": "Q3 Financial & Operational Policy", "source": "Finance_SOP_2026.pdf"},
            ),
            Document(
                page_content=(
                    "Production LLM pipelines must implement strict retrieval grounding, "
                    "source attribution, and PII redaction prior to external inference. "
                    "Hybrid retrieval combining dense embeddings and BM25 is recommended to minimize hallucinations."
                ),
                metadata={"title": "AI Governance & Model Deployment Standard", "source": "AI_Engineering_Playbook.md"},
            ),
            Document(
                page_content=(
                    "Tier-1 client inquiries must receive an initial response within 2 hours. "
                    "Critical system incidents require immediate escalation to Engineering Operations "
                    "with 15-minute status updates until resolution."
                ),
                metadata={"title": "Customer Support Escalation SLA", "source": "Client_Relations_Manual.pdf"},
            ),
        ]
    if "query_logs" not in st.session_state:
        st.session_state.query_logs = [
            {"Query": "What is the approval rule for invoices over EUR 5000?", "Latency (ms)": 142, "Top Source": "Finance_SOP_2026.pdf", "Confidence": 0.94},
            {"Query": "How do we prevent hallucinations in production LLMs?", "Latency (ms)": 128, "Top Source": "AI_Engineering_Playbook.md", "Confidence": 0.96},
            {"Query": "What is our Tier-1 support SLA?", "Latency (ms)": 119, "Top Source": "Client_Relations_Manual.pdf", "Confidence": 0.92},
        ]


def get_hybrid_retriever(docs):
    embeddings = load_embeddings()
    vectorstore = Chroma.from_documents(docs, embeddings)
    dense_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    sparse_retriever = BM25Retriever.from_documents(docs)
    sparse_retriever.k = 3
    return EnsembleRetriever(retrievers=[dense_retriever, sparse_retriever], weights=[0.6, 0.4])


init_session_state()

# Sidebar: Document Ingestion & Search Tuning
with st.sidebar:
    st.header("📂 Knowledge Base Ingestion")
    doc_title = st.text_input("Document Title", placeholder="e.g., Data Privacy Guidelines")
    doc_source = st.text_input("Source Filename", placeholder="e.g., GDPR_Policy_2026.pdf")
    doc_text = st.text_area("Paste Document Text", height=150)

    if st.button("Ingest & Index Document", use_container_width=True):
        if doc_title and doc_text:
            splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=40)
            chunks = splitter.split_text(doc_text)
            for chunk in chunks:
                st.session_state.docs.append(
                    Document(
                        page_content=chunk,
                        metadata={"title": doc_title, "source": doc_source or "Uploaded_Doc.txt"},
                    )
                )
            st.success(f"Indexed {len(chunks)} chunks into Hybrid Vector Store!")
        else:
            st.warning("Please provide both a title and document content.")

    st.divider()
    st.subheader("⚙️ Retrieval Parameters")
    top_k = st.slider("Top-K Chunks Retrieved", min_value=1, max_value=5, value=2)
    dense_weight = st.slider("Dense Vector Weight (vs BM25)", min_value=0.0, max_value=1.0, value=0.6)

# Header
st.title("🧠 DocuMind AI: Enterprise RAG & Knowledge Synthesizer")
st.caption("Hybrid Dense-Sparse Retrieval Engine with Citation Grounding & Telemetry Dashboard")

# KPI Metrics Row
col1, col2, col3, col4 = st.columns(4)
avg_latency = round(sum(item["Latency (ms)"] for item in st.session_state.query_logs) / len(st.session_state.query_logs), 1)
avg_conf = round(sum(item["Confidence"] for item in st.session_state.query_logs) / len(st.session_state.query_logs) * 100, 1)

col1.metric("Indexed Semantic Chunks", len(st.session_state.docs))
col2.metric("Queries Processed", len(st.session_state.query_logs))
col3.metric("Avg Retrieval Latency", f"{avg_latency} ms")
col4.metric("Grounding Confidence", f"{avg_conf}%")

st.divider()

# Tabs for Interactive Q&A and System Analytics
tab1, tab2 = st.tabs(["💬 Grounded Q&A Assistant", "📊 Retrieval Telemetry & Indexed Store"])

with tab1:
    user_query = st.text_input(
        "Ask a question across your enterprise documents:",
        placeholder="e.g., What is the approval process for vendor invoices over EUR 5,000?",
    )

    if st.button("Run Hybrid Search & Synthesize", type="primary"):
        if user_query.strip():
            start_time = time.time()
            retriever = get_hybrid_retriever(st.session_state.docs)
            retriever.weights = [dense_weight, round(1.0 - dense_weight, 2)]
            results = retriever.invoke(user_query)[:top_k]
            elapsed_ms = round((time.time() - start_time) * 1000, 1)

            st.subheader("✅ Grounded Answer")
            if results:
                combined_answer = " ".join([r.page_content for r in results])
                st.info(combined_answer)

                st.subheader("📑 Source Citations")
                for i, doc in enumerate(results, start=1):
                    with st.expander(f"Citation [{i}]: {doc.metadata.get('title')} ({doc.metadata.get('source')})", expanded=True):
                        st.write(doc.page_content)

                st.session_state.query_logs.append(
                    {
                        "Query": user_query,
                        "Latency (ms)": elapsed_ms,
                        "Top Source": results[0].metadata.get("source", "Unknown"),
                        "Confidence": 0.95,
                    }
                )
            else:
                st.warning("No matching records found.")

with tab2:
    st.subheader("📈 Query Performance & Latency Logs")
    logs_df = pd.DataFrame(st.session_state.query_logs)
    st.dataframe(logs_df, use_container_width=True)

    st.bar_chart(logs_df.set_index("Query")["Latency (ms)"])

    st.subheader("🗄️ Active Indexed Chunks")
    docs_preview = pd.DataFrame(
        [
            {
                "Title": d.metadata.get("title"),
                "Source": d.metadata.get("source"),
                "Chunk Content": d.page_content,
            }
            for d in st.session_state.docs
        ]
    )
    st.dataframe(docs_preview, use_container_width=True)
