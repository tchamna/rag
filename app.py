import os
from typing import Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backend.ingestion import IngestionManager
from backend.rag_manager import RAGManager

st.set_page_config(page_title="French-Nufi Translation RAG", layout="wide")

st.title("French-Nufi Translation System")
st.caption("Compare RAG methods for translation using parallel corpus (9,413 French-Nufi sentence pairs)")

def get_default_data_folder() -> str:
    return os.path.join(os.getcwd(), "data")


def build_ingestion_summary_table(summary) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Method": item.method.title(),
                "Status": item.status,
                "Chunks": item.chunks_indexed,
                "Index Path": item.index_path,
            }
            for item in summary
        ]
    )


def render_results(results: Dict[str, Dict]) -> None:
    metrics_df = pd.DataFrame(
        [
            {
                "Method": method,
                "Faithfulness": data["metrics"].get("faithfulness") or 0.0,
                "Relevancy": data["metrics"].get("answer_relevancy") or 0.0,
                "Precision": data["metrics"].get("context_precision") or 0.0,
                "Combined": data["metrics"].get("combined") or 0.0,
                "Latency (s)": data.get("latency", 0.0),
            }
            for method, data in results.items()
        ]
    )

    # Only show RAGAS winner if evaluation was enabled
    if any(data["metrics"].get("combined") is not None for data in results.values()):
        winner = metrics_df.sort_values("Combined", ascending=False).iloc[0]["Method"]
        st.success(f"🏆 Highest combined RAGAS score: {winner}")
    else:
        st.info("RAGAS evaluation disabled. Enable in sidebar for quality metrics.")

    # Only show metrics chart if RAGAS evaluation was enabled
    if any(data["metrics"].get("combined") is not None for data in results.values()):
        chart = go.Figure()
        chart.add_trace(
            go.Bar(
                x=metrics_df["Method"],
                y=metrics_df["Combined"],
                name="Combined Score",
                marker_color="#2e7d32",
            )
        )
        chart.update_layout(
            yaxis=dict(range=[0, 1]),
            margin=dict(l=20, r=20, t=40, b=10),
            height=320,
        )
        st.plotly_chart(chart, use_container_width=True)

    cols = st.columns(4)
    for idx, (method, data) in enumerate(results.items()):
        with cols[idx]:
            st.subheader(method)
            st.caption(f"Latency: {data['latency']:.2f}s")
            metrics = data.get("metrics", {})
            faithfulness = metrics.get('faithfulness')
            relevancy = metrics.get('answer_relevancy')
            precision = metrics.get('context_precision')
            st.metric("Faithfulness", f"{faithfulness:.2f}" if faithfulness is not None else "N/A")
            st.metric("Relevancy", f"{relevancy:.2f}" if relevancy is not None else "N/A")
            st.metric("Precision", f"{precision:.2f}" if precision is not None else "N/A")
            st.write(data.get("answer") or "No answer returned.")
            with st.expander("Sources"):
                for source in data.get("sources", []):
                    label = source.get("source") or "Unknown source"
                    score = source.get("score")
                    score_text = f" — score: {score:.2f}" if isinstance(score, (int, float)) else ""
                    st.markdown(f"**{label}**{score_text}")
                    snippet = source.get("text", "")[:500]
                    st.text(snippet)


if "ingestion_summary" not in st.session_state:
    st.session_state["ingestion_summary"] = None

if "rag_manager" not in st.session_state:
    st.session_state["rag_manager"] = None


with st.sidebar:
    st.header("Configuration")
    data_folder = st.text_input("Data Folder Path", value=get_default_data_folder())
    uploaded_files = st.file_uploader(
        "Optional: drop documents to copy into the data folder",
        type=["pdf", "docx", "txt", "md", "csv"],
        accept_multiple_files=True,
        help="Supports PDF, DOCX, TXT, MD, and CSV files.",
    )
    if uploaded_files:
        st.caption(f"{len(uploaded_files)} file(s) ready to copy into {data_folder}.")
        if st.button("Save Uploaded Files", key="save_uploads", use_container_width=True):
            os.makedirs(data_folder, exist_ok=True)
            for uploaded in uploaded_files:
                target_path = os.path.join(data_folder, uploaded.name)
                with open(target_path, "wb") as f:
                    f.write(uploaded.getbuffer())
            st.success(f"Saved {len(uploaded_files)} file(s) into {data_folder}.")
    model_name = st.selectbox(
        "LLM Model (via Ollama)",
        ["gemma3:1b", "deepseek-r1:8b"],
        index=0,
        help="Ensure the model is available locally via `ollama pull <name>`.",
    )
    
    enable_ragas = st.checkbox(
        "Enable RAGAS Evaluation",
        value=False,
        help="Enables quality metrics (faithfulness, relevancy, precision). Takes 2-3 min with gemma3:1b, 20+ min with deepseek-r1:8b.",
    )

    if st.button("Ingest / Re-index", use_container_width=True):
        with st.spinner("Refreshing indexes for all pipelines..."):
            try:
                # Clean up any existing RAGManager to release file locks
                if st.session_state["rag_manager"] is not None:
                    st.session_state["rag_manager"].cleanup()
                    st.session_state["rag_manager"] = None
                
                ingestion = IngestionManager(data_folder)
                summary = ingestion.process()
                st.session_state["ingestion_summary"] = summary
                st.success("Ingestion complete.")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Ingestion failed: {exc}")

    if st.session_state["ingestion_summary"]:
        st.subheader("Last Ingestion")
        summary_df = build_ingestion_summary_table(st.session_state["ingestion_summary"])
        st.dataframe(summary_df, use_container_width=True, hide_index=True, height=220)

    st.info("Indexes persist under ./indexes/{folder}_{method}. Re-run ingestion after data changes.")


query = st.text_input("Translation Query", placeholder="How do you say 'Where is your mother?' in Nufi?")

if st.button("Run Comparison", use_container_width=True, disabled=not query):
    if not query:
        st.warning("Enter a question to evaluate the pipelines.")
    else:
        with st.spinner("Querying LangChain, LlamaIndex, Haystack, and Vanilla pipelines..."):
            try:
                # Reuse or create RAGManager
                if st.session_state["rag_manager"] is None:
                    st.session_state["rag_manager"] = RAGManager(data_folder, model_name, enable_ragas=enable_ragas)
                rag_manager = st.session_state["rag_manager"]
                
                methods = list(RAGManager.METHODS.keys())
                results = {method: rag_manager.query(method, query) for method in methods}
                render_results(results)
            except Exception as exc:  # noqa: BLE001
                st.error(f"Comparison failed: {exc}")

        st.caption("Use the sidebar to refresh indexes or switch models.")

