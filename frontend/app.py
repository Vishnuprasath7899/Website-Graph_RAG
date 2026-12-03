import os
import json
import uuid
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

BACKEND_URL = "http://127.0.0.1:8000"
API_HEADERS = {"X-API-Token": os.getenv("APP_INTERNAL_SECRET", "change-me-in-env")}

# -------------------------------------------------------------------------
# 1. PAGE CONFIG & HIGH-CONTRAST DARK UI THEME (CRISP WHITE TEXT)
# -------------------------------------------------------------------------
st.set_page_config(page_title="GraphRAG AI Studio", page_icon="🕸️", layout="wide")

st.markdown("""
<style>
    /* Deep Dark Canvas & Guaranteed White Text Everywhere */
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background-color: #0E1117 !important;
        color: #FFFFFF !important;
    }
    [data-testid="stSidebar"] {
        background-color: #161B22 !important;
        border-right: 1px solid #30363D;
    }
    /* Force all labels, markdown, captions, checkboxes, and inputs to crisp white */
    .stApp p, .stApp span, .stApp label, .stApp div, .stApp li,
    .stApp h1, .stApp h2, .stApp h3, .stApp h4,
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label, [data-testid="stSidebar"] h3 {
        color: #FFFFFF !important;
    }
    /* Text input box styling */
    input[type="text"], textarea {
        background-color: #1F2937 !important;
        color: #FFFFFF !important;
        border: 1px solid #4B5563 !important;
    }
    /* Chat Message Containers */
    [data-testid="stChatMessage"] {
        background-color: #161B22 !important;
        border: 1px solid #30363D;
        border-radius: 14px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.75rem;
    }
    /* Gradient Title Header */
    .gemini-title {
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(90deg, #60A5FA, #A78BFA, #F472B6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent !important;
        margin-bottom: 0.15rem;
    }
    .gemini-sub {
        color: #D1D5DB !important;
        font-size: 0.95rem;
        margin-bottom: 1.5rem;
    }
    /* Pipeline Step Badges */
    .step-badge {
        display: inline-block;
        background-color: #1F2937;
        border: 1px solid #60A5FA;
        color: #FFFFFF !important;
        font-size: 0.78rem;
        padding: 0.25rem 0.65rem;
        border-radius: 999px;
        margin: 0.2rem 0.2rem 0.2rem 0;
    }
    .stButton > button {
        background: linear-gradient(90deg, #2563EB, #7C3AED);
        color: #FFFFFF !important;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        width: 100%;
    }
    .stButton > button:hover {
        opacity: 0.92;
        color: #FFFFFF !important;
    }
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------------------------------
# 2. SESSION STATE & PERSISTENT MEMORY SYNC
# -------------------------------------------------------------------------
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]

if "messages" not in st.session_state:
    st.session_state.messages = []

# -------------------------------------------------------------------------
# 3. SIDEBAR: WEBSITE INGESTION & KNOWLEDGE GRAPH PIPELINE
# -------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🕸️ Knowledge Graph Builder")
    st.markdown("Ingest a website URL into Neo4j Graph Storage")

    website_url = st.text_input("Website URL", placeholder="https://www.python.org/about/")
    clear_old = st.checkbox("Replace existing Neo4j graph", value=False)

    if st.button("🚀 Build Knowledge Graph"):
        if not website_url.strip():
            st.warning("Please enter a valid website URL.")
        else:
            with st.status("Running GraphRAG Ingestion Pipeline...", expanded=True) as status:
                st.write("1️⃣ Scraping & chunking website data...")
                st.write("2️⃣ Extracting Entities & Mapping Relationships...")
                st.write("3️⃣ Storing Graph in Neo4j...")
                try:
                    resp = requests.post(
                        f"{BACKEND_URL}/ingest",
                        json={"url": website_url.strip(), "clear_existing": clear_old},
                        headers=API_HEADERS,
                        timeout=120,
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        st.session_state.last_ingest = data
                        status.update(label="✅ Knowledge Graph Ready!", state="complete", expanded=False)
                    else:
                        err_msg = resp.json().get("detail", resp.text)
                        status.update(label="❌ Ingestion Failed", state="error", expanded=True)
                        st.error(f"Details: {err_msg}")
                except Exception as e:
                    status.update(label="❌ Backend Unreachable", state="error", expanded=True)
                    st.error(f"Make sure FastAPI is running on port 8000: {e}")

    if "last_ingest" in st.session_state:
        info = st.session_state.last_ingest
        st.success(f"Created **{info['entities_created']}** Entities & **{info['relationships_mapped']}** Relationships")
        with st.expander("🔍 Inspect Extracted Entities & Edges"):
            st.markdown("**Sample Entities:**")
            for ent in info.get("sample_entities", []):
                st.markdown(f"<span class='step-badge'>{ent}</span>", unsafe_allow_html=True)
            st.markdown("**Sample Relationships:**")
            for rel in info.get("sample_relationships", []):
                st.code(rel, language="text")

    st.divider()
    st.markdown("### 🧠 Conversation Memory")
    st.markdown(f"Active Session ID: `{st.session_state.session_id}`")
    if st.button("🗑️ New Chat / Clear Memory"):
        requests.delete(f"{BACKEND_URL}/history/{st.session_state.session_id}", headers=API_HEADERS)
        st.session_state.messages = []
        st.session_state.session_id = str(uuid.uuid4())[:8]
        st.rerun()

# -------------------------------------------------------------------------
# 4. MAIN CHAT INTERFACE (GEMINI / CHATGPT STYLE)
# -------------------------------------------------------------------------
st.markdown('<div class="gemini-title">Hello, GraphRAG Explorer</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="gemini-sub">Ask questions across entities and relationships extracted from your website • Protected by NeMo & Neo4j Guardrails</div>',
    unsafe_allow_html=True,
)

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("cypher"):
            with st.expander("⚙️ Generated Neo4j Cypher Query & Graph Context"):
                st.code(msg["cypher"], language="cypher")
                if msg.get("context"):
                    st.markdown(f"Graph Records: `{msg['context']}`")

prompt = st.chat_input("Ask anything about the ingested website's entities and relationships...")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        cypher_placeholder = st.empty()
        full_response = ""
        cypher_used = ""
        context_used = ""

        try:
            with requests.post(
                f"{BACKEND_URL}/chat/stream",
                json={"session_id": st.session_state.session_id, "question": prompt},
                headers=API_HEADERS,
                stream=True,
                timeout=90,
            ) as response:
                if response.status_code != 200:
                    err_detail = response.json().get("detail", "Request blocked by security guardrail.")
                    message_placeholder.error(err_detail)
                    full_response = err_detail
                else:
                    for raw_line in response.iter_lines():
                        if raw_line:
                            decoded = raw_line.decode("utf-8")
                            if decoded.startswith("data: "):
                                payload = json.loads(decoded[6:])
                                if payload["type"] == "meta":
                                    cypher_used = payload.get("cypher", "")
                                    context_used = payload.get("context", "")
                                elif payload["type"] == "token":
                                    full_response += payload["content"]
                                    message_placeholder.markdown(full_response + "▌")
                                elif payload["type"] == "done":
                                    message_placeholder.markdown(full_response)

            if cypher_used:
                with cypher_placeholder.expander("⚙️ Generated Neo4j Cypher Query & Graph Context"):
                    st.code(cypher_used, language="cypher")
                    st.markdown(f"Graph Records: `{context_used}`")

            st.session_state.messages.append({
                "role": "assistant",
                "content": full_response,
                "cypher": cypher_used,
                "context": context_used,
            })
        except Exception as e:
            st.error(f"Connection error with FastAPI backend: {e}")