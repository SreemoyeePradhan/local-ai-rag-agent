import streamlit as st
import os
from dotenv import load_dotenv
load_dotenv(override=True)

from rag_engine import (
    build_index,
    save_uploaded_file,
    query_knowledge_base,
    generate_quiz,
    clear_data,
    has_indexed_data,
)

# ---------------------------------------------------------------------------
# Page Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Knowledge Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main {
            background-color: #f8f9fa;
        }
        .stChatInput {
            border-radius: 20px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🤖 AI Agentic Tutor: TutoAI")
st.markdown("### Your personal Research Assistant & Examiner")

# ---------------------------------------------------------------------------
# Sidebar: Configuration & Knowledge Base management
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Configuration")

    provider = os.getenv("LLM_PROVIDER", "Gemini")
    api_key = os.getenv("GOOGLE_API_KEY")

    if provider == "Gemini":
        model_name = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        if not api_key:
            st.error("Missing GOOGLE_API_KEY in .env")
    else:
        model_name = os.getenv("OLLAMA_MODEL", "llama3")

    st.info(f"Using **{provider}** ({model_name})")

    st.divider()
    st.header("📚 Knowledge Base")

    uploaded_files = st.file_uploader(
        "Upload PDF Documents", type=["pdf"], accept_multiple_files=True
    )

    if st.button("Ingest & Train", type="primary", use_container_width=True):
        if uploaded_files:
            with st.spinner("Processing documents (extracting, embedding, indexing)..."):
                try:
                    for f in uploaded_files:
                        save_uploaded_file(f)

                    status = build_index()
                    st.session_state.index_built = has_indexed_data()
                    st.success(status)
                except Exception as e:
                    st.error(f"Error: {str(e)}")
        else:
            st.warning("Please upload files first.")

    if st.button("Reset Knowledge Base", use_container_width=True):
        clear_data()
        st.session_state.index_built = False
        st.session_state.messages = [
            {"role": "assistant", "content": "Knowledge base was reset. Upload new PDFs to get started."}
        ]
        st.success("Reset complete.")
        st.rerun()

    st.divider()
    if has_indexed_data():
        st.success("✅ Knowledge base is ready")
    else:
        st.warning("⚠️ No documents indexed yet")

# ---------------------------------------------------------------------------
# Session State
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I am ready to answer questions based on your PDFs."}
    ]

if "index_built" not in st.session_state:
    st.session_state.index_built = has_indexed_data()

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab1, tab2 = st.tabs(["💬 Chat & Research", "📝 Quiz Generator"])

# --- TAB 1: Chat Interface -------------------------------------------------
with tab1:
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if not has_indexed_data():
        st.info("📥 Upload and ingest at least one PDF from the sidebar before asking questions.")

    if prompt := st.chat_input("Ask a question about your documents..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = query_knowledge_base(prompt)
                    answer_text = response["response"]
                    st.markdown(answer_text)

                    if response.get("source_nodes"):
                        with st.expander("📚 Sources & Page Numbers"):
                            for node in response["source_nodes"]:
                                page_label = node.get("page", "N/A")
                                file_name = node.get("source", "Unknown")
                                st.markdown(f"**{file_name}** (Page {page_label})")
                                st.divider()

                    st.session_state.messages.append({"role": "assistant", "content": answer_text})
                except Exception as e:
                    err_msg = f"An error occurred: {str(e)}"
                    st.error(err_msg)
                    st.session_state.messages.append({"role": "assistant", "content": err_msg})

# --- TAB 2: Quiz Generator ---------------------------------------------
with tab2:
    st.header("Generate Practice Questions")

    if not has_indexed_data():
        st.info("📥 Upload and ingest at least one PDF from the sidebar before generating a quiz.")

    col1, col2 = st.columns(2)
    with col1:
        topic = st.text_input("Enter Topic for Questions", placeholder="e.g., Photosynthesis, Chapter 1...")
    with col2:
        q_type = st.selectbox("Question Type", ["MCQ", "Descriptive"])
        num_q = st.slider("Number of Questions", 1, 10, 5)

    if st.button("Generate Questions", type="primary"):
        if not topic:
            st.warning("Please enter a topic.")
        elif not has_indexed_data():
            st.warning("Please ingest at least one document first.")
        else:
            with st.spinner(f"Generating {q_type}s for '{topic}'..."):
                try:
                    result_text = generate_quiz(topic, num_q, q_type)
                    st.markdown("### Generated Questions")
                    st.markdown(result_text)
                except Exception as e:
                    st.error(f"Error: {e}")
