"""
App — Universal Offline Document Intelligence UI.

The Streamlit client provides document upload/management, explicit document
scope selection, persistent conversation sessions, evidence citations and
health diagnostics. Extraction, indexing, retrieval, orchestration and answer
validation remain backend services exposed through FastAPI.
"""

import os
import uuid
import requests
from app.core.document_scope import build_scope_fingerprint
import httpx
import streamlit as st

from app.core.config import validate_loopback_url


API = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
if not validate_loopback_url(API):
    raise RuntimeError("API_URL must be an HTTP loopback address for offline-only operation.")

st.set_page_config(
    page_title="Universal Document Intelligence",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Visual layer only — no backend, database, retrieval, or model logic here.
#
# Design notes
#   * One accent colour (cornflower) is used only for actions and focus.
#     Green / amber / red are reserved for status so they always mean something.
#   * Three surface levels: page < panel < raised. Borders do the separating,
#     not shadows or glows.
#   * System fonts only, so nothing is fetched from the internet (offline-safe).
#   * Two corner radii: 12px for panels, 8px for controls.
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
:root {
  --canvas:#f5f7fb; --surface:#ffffff; --surface-2:#f8f9fd; --line:#e6eaf2;
  --ink:#172033; --ink-2:#48546a; --muted:#8490a4; --brand:#5b5ce2;
  --brand-2:#7778f4; --brand-soft:#eeeeff; --good:#16865d; --warn:#b7791f;
  --bad:#c24152; --radius:18px; --shadow:0 8px 28px rgba(31,43,75,.06);
}
html, body, [class*="css"] { font-family: Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; }
.stApp { background:var(--canvas); color:var(--ink); }
[data-testid="stHeader"] { background:rgba(245,247,251,.88); border-bottom:1px solid var(--line); backdrop-filter:blur(14px); }
#MainMenu, footer, [data-testid="stDeployButton"], [data-testid="stHeaderActionElements"] { display:none!important; }
.block-container { max-width:1480px; padding:1.35rem 2.2rem 7rem; }
/* Sidebar: compact dark workspace rail */
[data-testid="stSidebar"] { background:#171a2b; border-right:1px solid #272b40; }
[data-testid="stSidebar"] > div:first-child { padding:1.25rem .9rem 1.5rem; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color:#aeb5ca!important; }
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3,[data-testid="stSidebar"] h4 { color:#f4f5ff!important; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { color:#dce0f2!important; padding:.58rem .7rem; border-radius:11px; }
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover { background:#242941; }
[data-testid="stSidebar"] [data-testid="stExpander"] { border:1px solid #303650; border-radius:13px; background:#1d2237; }
[data-testid="stSidebar"] [data-testid="stExpander"] summary { color:#f2f4ff!important; }
[data-testid="stSidebar"] [data-testid="stFileUploader"] section { background:#222840; border:1px dashed #58628a; border-radius:13px; }
[data-testid="stSidebar"] [data-testid="stFileUploader"] small,
[data-testid="stSidebar"] [data-testid="stFileUploader"] span { color:#c5cbe0!important; }
[data-testid="stSidebar"] .stButton button { border-radius:11px; font-weight:650; }
.sidebar-brand { display:flex; align-items:center; gap:12px; padding:.55rem .45rem 1.2rem; margin-bottom:.8rem; border-bottom:1px solid #303650; }
.brand-mark { display:grid; place-items:center; width:42px; height:42px; border-radius:14px; color:white; font-size:1.3rem; font-weight:800; background:linear-gradient(140deg,#7778f4,#5555d6); box-shadow:0 7px 18px #5555d644; }
.brand-title { color:#fff; font-size:1.12rem; font-weight:780; letter-spacing:-.04em; }
.brand-caption { color:#9ba4c0; font-size:.72rem; margin-top:2px; }
/* Main app header */
.chat-page-header { display:flex; justify-content:space-between; align-items:center; gap:20px; padding:4px 2px 18px; margin-bottom:18px; border-bottom:1px solid var(--line); }
.chat-page-title { display:flex; align-items:center; gap:11px; color:var(--ink); font-size:1.28rem; font-weight:780; letter-spacing:-.04em; }
.chat-brand-icon { display:grid; place-items:center; width:34px; height:34px; border-radius:12px; background:linear-gradient(145deg,#7475f0,#5556d8); color:#fff; box-shadow:0 5px 14px #5b5ce233; }
.chat-version { color:#8b94a8; font-size:.77rem; font-weight:600; letter-spacing:0; }
.chat-page-subtitle { color:#778298; font-size:.82rem; margin-top:4px; }
/* Typography and surfaces */
h1,h2,h3,h4 { color:var(--ink)!important; letter-spacing:-.035em!important; font-weight:740!important; }
h2 { font-size:1.5rem!important; } h3 { font-size:1.12rem!important; }
p,li { color:var(--ink-2); line-height:1.65; }
[data-testid="stCaptionContainer"] p { color:var(--muted)!important; font-size:.78rem; }
hr { border-color:var(--line)!important; }
.stButton button, .stDownloadButton button { border-radius:11px; min-height:2.55rem; font-weight:650; border:1px solid var(--line); transition:all .16s ease; }
.stButton button[kind="primary"] { background:linear-gradient(135deg,#6667e8,#5354d3); border:0; box-shadow:0 6px 16px #5b5ce226; }
.stButton button:hover { transform:translateY(-1px); box-shadow:var(--shadow); }
[data-testid="stTextInput"] input,[data-testid="stSelectbox"] input,[data-testid="stMultiSelect"] input,
[data-testid="stTextArea"] textarea { border-radius:11px!important; }
[data-testid="stSelectbox"] > div > div,[data-testid="stMultiSelect"] > div > div { border-radius:11px; }
/* Panels */
[data-testid="stVerticalBlockBorderWrapper"] { border:1px solid var(--line)!important; border-radius:var(--radius)!important; background:var(--surface); box-shadow:var(--shadow); }
[data-testid="stExpander"] { border:1px solid var(--line); border-radius:14px; background:var(--surface); }
[data-testid="stExpander"] summary { font-weight:650; }
/* Chat canvas */
[data-testid="stChatMessage"] { max-width:940px; margin:0 auto 1rem; padding:1rem 1.15rem; border:1px solid var(--line); border-radius:18px; background:#fff; box-shadow:0 4px 18px rgba(31,43,75,.035); }
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p { color:#28344a; }
[data-testid="stChatMessage"] [data-testid="stAvatar"] { border-radius:12px; }
[data-testid="stChatInput"] { max-width:940px; margin:0 auto; }
[data-testid="stChatInput"] > div { border:1px solid #dfe3ef!important; border-radius:18px!important; background:#fff!important; box-shadow:0 10px 32px rgba(35,45,80,.10)!important; padding:7px 10px; }
[data-testid="stChatInput"] textarea { min-height:54px!important; color:var(--ink)!important; }
[data-testid="stChatInput"] button { background:var(--brand)!important; border-radius:12px!important; }
.chat-hint { max-width:940px; margin:4.2rem auto 2rem; padding:2rem 2.1rem; border:1px solid #e2e5f6; border-radius:24px; background:radial-gradient(circle at 90% 5%,#eeeeff 0,transparent 34%),#fff; box-shadow:var(--shadow); text-align:left; }
.chat-hint-title { color:#202945; font-size:1.65rem; font-weight:780; letter-spacing:-.05em; }
.chat-hint-text { margin-top:7px; color:#778298; font-size:.91rem; }
.chat-examples { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:10px; margin-top:22px; }
.chat-examples span { padding:13px 15px; border:1px solid #e7e9f5; border-radius:13px; background:#fff; color:#46516a; font-size:.83rem; transition:.15s; }
.chat-examples span:hover { border-color:#b9baf5; background:#f8f8ff; }
/* Upload controls */
[data-testid="stFileUploader"] section { border:1.5px dashed #c8ccef!important; border-radius:16px!important; background:#f8f8ff!important; padding:1rem!important; }
[data-testid="stFileUploader"] section:hover { border-color:#7778e9!important; background:#f3f3ff!important; }
[data-testid="stFileUploader"] button { border-radius:10px!important; }
[data-testid="stProgress"] div[role="progressbar"] { height:8px; border-radius:99px; background:#e9ebf5; }
[data-testid="stProgress"] div[role="progressbar"] > div { border-radius:99px; background:linear-gradient(90deg,#7778ef,#5556d8); }
/* Metrics / alerts */
[data-testid="stMetric"] { padding:14px 16px; border:1px solid var(--line); border-radius:14px; background:#fff; }
[data-testid="stMetricLabel"] p { color:#8791a5!important; font-size:.76rem!important; }
[data-testid="stMetricValue"] { color:#202945!important; font-weight:760; }
[data-testid="stAlert"] { border-radius:13px; }
/* Responsive */
@media(max-width:900px) { .block-container{padding:1rem 1rem 6rem}.chat-page-header{align-items:flex-start;flex-direction:column}.chat-examples{grid-template-columns:1fr}.chat-hint{margin:2rem auto 1rem;padding:1.4rem} }
@media(prefers-reduced-motion:reduce){*{transition:none!important;animation:none!important}}
</style>
    """,
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []
health_limits = {}


def api_get(path, timeout=10):
    r = requests.get(API + path, timeout=timeout)
    r.raise_for_status()
    return r.json()


def api_post(path, **kwargs):
    r = requests.post(API + path, **kwargs)
    r.raise_for_status()
    return r.json()

def api_post_stream(path, **kwargs):
    """Send multipart uploads with httpx's chunked file streaming."""
    timeout = kwargs.pop("timeout", 30)
    with httpx.Client(timeout=timeout) as client:
        response = client.post(API + path, **kwargs)
        response.raise_for_status()
        return response.json()


def citation_line(sources):
    return " · ".join(
        f"[{source.get('rank', index)}] {source.get('filename', 'document')} — {source.get('source_location', 'location unavailable')}"
        for index, source in enumerate(sources, 1)
    )


# ---------------------------------------------------------------------------
# Compact ChatGPT-style application header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="chat-page-header">
        <div class="chat-page-title">
            <span class="chat-brand-icon">✦</span>
            <span>Universal Document Intelligence</span>
            <span class="chat-version">Document Intelligence</span>
        </div>
        <div class="chat-page-subtitle">
            Your private workspace for documents, conversations and source-backed answers. Runs locally.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Sidebar — same health request and upload workflow as the original UI.
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="brand-mark">✦</div>
            <div>
                <div class="brand-title">Universal Document Intelligence</div>
                <div class="brand-caption">Private · on-device intelligence</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("＋  New chat", use_container_width=True, type="primary"):
        st.session_state.messages = []
        st.session_state.chat_session_id = uuid.uuid4().hex
        st.session_state.saved_chat_selection = None
        st.session_state.chat_page = "Chat"
        st.rerun()

    st.markdown("#### Workspace")
    active_page = st.radio(
        "Navigate",
        ["Chat", "Document library & processing"],
        key="chat_page",
        label_visibility="collapsed",
    )

    with st.expander("Local system status", expanded=False):
        st.markdown("### System status")
        health_limits = {}
        try:
            health_response = requests.get(API + "/health", timeout=5)
            health_response.raise_for_status()
            h = health_response.json()
            health_limits = h.get("limits") or {}
            if h.get("status") == "ok":
                st.success("Local API online", icon=":material/check_circle:")
            else:
                st.warning(f"API status: {h.get('status', 'unknown')}")
            ollama = h.get("ollama", {})
            if (ollama.get("available") and ollama.get("generation_model_available")
                    and ollama.get("embedding_model_available")):
                st.success("Local models ready", icon=":material/memory:")
            else:
                st.warning("One or more local models are unavailable.")
            st.caption(f"Answer model: {ollama.get('generation_model', 'unknown')}")
            st.caption("Answer validation: deterministic checks + same-model claim verification")
            st.caption(f"Embedding model: {ollama.get('embedding_model', 'unknown')}")
            st.caption(f"Reranker: {(h.get('reranker') or {}).get('active_backend', 'unknown')}")
            st.caption(f"Indexed chunks: {h.get('chromadb', {}).get('count', 0)}")
            st.caption(f"File limit: {health_limits.get('max_file_mb',100)} MB | Batch limit: {health_limits.get('max_batch_mb',500)} MB")
        except Exception as e:
            st.warning(f"Backend not reachable. Start FastAPI first. {e}")

# ---------------------------------------------------------------------------
# Jobs and documents — original fragment cadence and API operations retained.
# ---------------------------------------------------------------------------
@st.fragment(run_every="3s")
def show_jobs_and_documents():
    jobs_column, documents_column = st.columns([1, 1], gap="large")

    with jobs_column:
        st.markdown("### Processing queue")
        st.caption("Live progress for document extraction, chunking, embedding and indexing.")

        try:
            job_data = api_get("/jobs", timeout=10).get("jobs", [])
            # Successful jobs are automatically removed by the backend. Keep only
            # active work and unsuccessful terminal jobs visible for diagnosis/retry.
            visible_jobs = [j for j in job_data if j.get("status") in
                            ("queued", "processing", "cancel_requested", "failed", "cancelled", "delete_failed")]
            active = [j for j in visible_jobs if j.get("status") in ("queued", "processing", "cancel_requested")]
            if active:
                st.caption(f"Auto-refreshing every 3 seconds · {len(active)} job(s) active")
            if not visible_jobs:
                st.info("No active or failed ingestion jobs. Successfully indexed documents are listed under Your documents.")
            for j in visible_jobs[:50]:
                label = f"{j['filename']} · {j['status']} · {j.get('progress',0)}%"
                with st.expander(label, expanded=j["status"] in ("queued", "processing", "failed")):
                    st.progress(max(0, min(100, int(j.get("progress", 0)))) / 100)
                    st.write("Stage:", j.get("stage") or j["status"])
                    st.write("Updated:", j.get("updated_at", "—"))
                    st.write("Size:", f"{j['size_bytes']/(1024*1024):.1f} MB")
                    if j.get("document_id"):
                        st.write("Document ID:", j["document_id"])
                    if j.get("error"):
                        st.error(j["error"])
                    # Deletion is available only after the worker is confirmed stopped.
                    state = j["status"]
                    can_stop = state in ("queued", "processing")
                    if state == "cancel_requested":
                        st.info("Stopping safely. The worker may finish its current local model request; deletion will become available after it exits.")
                    if can_stop and st.button("Stop", key="stop_" + j["job_id"]):
                        try:
                            response = api_post("/jobs/" + j["job_id"] + "/cancel", timeout=10)
                            st.info(response.get("message", "Cancellation requested."))
                            st.rerun()
                        except Exception as e:
                            st.error(str(e))
                    if j["status"] == "failed" and st.button("Retry", key="retry_" + j["job_id"]):
                        try:
                            api_post("/jobs/" + j["job_id"] + "/retry", timeout=10)
                            st.rerun()
                        except Exception as e:
                            st.error(str(e))
        except Exception as e:
            st.info(f"Jobs are not available: {e}")

    with documents_column:
        st.markdown("### Your library")
        st.caption("Indexed files and their current processing status.")

        try:
            docs = api_get("/documents", timeout=10).get("documents", [])
            indexed_docs = [
                doc for doc in docs
                if doc.get("processing_status") == "indexed"
                and doc.get("indexing_status", "complete") == "complete"
            ]
            metric_docs, metric_chunks = st.columns(2)
            metric_docs.metric("Indexed files", len(indexed_docs))
            metric_chunks.metric(
                "Searchable passages",
                sum(int(doc.get("chunk_count", 0) or 0) for doc in indexed_docs),
            )
            if not docs:
                st.info("No documents have been indexed yet.")
            for d in docs:
                with st.container(border=True):
                    a, b, c = st.columns([5, 2, 1])
                    a.write(d["filename"])
                    coverage = ((d.get("source_metadata") or d.get("metadata") or {}).get("extraction_coverage") or {})
                    extraction_status = d.get("extraction_status", "unknown")
                    b.write(f"{d.get('processing_status','unknown')} · {d.get('chunk_count',0)} chunks")
                    if coverage:
                        ratio = coverage.get("coverage_ratio")
                        ratio_label = f"{float(ratio):.0%}" if isinstance(ratio, (int, float)) else "not measurable for this format"
                        a.caption(f"Extraction: {extraction_status} · source coverage: {coverage.get('status', 'unknown')} ({ratio_label}) · {coverage.get('observed_units', coverage.get('unique_source_locations', 0))}/{coverage.get('expected_units', 'observed')} source units")
                        with st.expander("Extraction coverage details", expanded=False):
                            st.json(coverage)
                    if d.get("processing_error"):
                        a.caption("Issue: " + d["processing_error"])
                    if c.button("Delete", key="delete_" + d["document_id"]):
                        r = requests.delete(API + "/documents/" + d["document_id"], timeout=30)
                        r.raise_for_status()
                        st.rerun()
        except Exception as e:
            st.info(f"Document inventory unavailable: {e}")


if active_page == "Chat":
    # ---------------------------------------------------------------------------
    # Chat — same message history, payload, response parsing, and evidence checks.
    # ---------------------------------------------------------------------------
    st.markdown("### Your workspace")
    st.caption("Choose your sources, start a conversation, and inspect the evidence behind every answer.")

    if "chat_session_id" not in st.session_state:
        st.session_state["chat_session_id"] = uuid.uuid4().hex

    # A question must never silently search the entire library. Single/multi-document
    # scope is selected explicitly; collection-wide analysis is a deliberate choice.
    try:
        chat_docs = api_get("/documents", timeout=10).get("documents", [])
        chat_indexed_docs = [
            doc for doc in chat_docs
            if doc.get("processing_status") == "indexed"
            and doc.get("indexing_status", "complete") == "complete"
        ]
    except Exception:
        chat_indexed_docs = []
        st.warning("The document list is unavailable. Start the backend and refresh before asking a question.")

    # Main-workspace upload surface: users can add sources without hunting in the sidebar.
    with st.container(border=True):
        upload_title, upload_hint = st.columns([3, 2], vertical_alignment="center")
        upload_title.markdown("#### Add documents to your workspace")
        upload_hint.caption("Drop files or browse · files stay on this machine")
        if "uploader_id" not in st.session_state:
            st.session_state.uploader_id = 0
        upload_col, action_col = st.columns([4, 1], vertical_alignment="bottom")
        with upload_col:
            up = st.file_uploader(
                "Choose one or more files",
                accept_multiple_files=True,
                key=f"uploader_{st.session_state.uploader_id}",
                label_visibility="collapsed",
            )
        with action_col:
            if st.button("＋ Add sources", disabled=not up, type="primary", use_container_width=True):
                try:
                    total = sum(f.size for f in up)
                    max_batch_mb = int(health_limits.get("max_batch_mb", 500) or 500)
                    if total > max_batch_mb * 1024 * 1024:
                        st.error(f"Batch exceeds {max_batch_mb} MB.")
                    else:
                        files = []
                        for uploaded in up:
                            uploaded.seek(0)
                            files.append(("files", (uploaded.name, uploaded, uploaded.type or "application/octet-stream")))
                        with st.spinner("Adding files to the local ingestion queue..."):
                            data = api_post_stream("/documents/upload", files=files, timeout=600)
                        st.success(f"Accepted {data['files']} file(s) · {data['total_bytes'] / (1024*1024):.1f} MB")
                        st.caption("Extraction, chunking, embedding and indexing progress is available in the processing queue.")
                        st.session_state.uploader_id += 1
                        st.rerun()
                except Exception as e:
                    st.error(f"Upload failed: {e}")

    st.markdown("#### Sources for this conversation")
    scope_label = st.selectbox(
        "Analysis scope",
        ["Selected documents", "Compare selected documents", "All indexed documents"],
        key="chat_scope_mode_label",
        help="Selected mode searches only chosen files. Compare mode retrieves each chosen file independently. Collection mode explicitly searches every indexed file.",
    )
    if scope_label in {"Selected documents", "Compare selected documents"}:
        option_labels = {
            doc["document_id"]: f"{doc.get('filename', 'Document')} · {doc['document_id'][:8]}"
            for doc in chat_indexed_docs
        }
        valid_ids = set(option_labels)
        if "chat_scope_docs" not in st.session_state:
            st.session_state["chat_scope_docs"] = ([chat_indexed_docs[0]["document_id"]]
                                                     if len(chat_indexed_docs) == 1 else [])
        else:
            st.session_state["chat_scope_docs"] = [
                value for value in st.session_state["chat_scope_docs"] if value in valid_ids
            ]
        selected_document_ids = st.multiselect(
            "Choose the PDF, book or other files for this conversation",
            options=list(option_labels.keys()),
            format_func=lambda value: option_labels.get(value, value),
            key="chat_scope_docs",
            max_selections=50,
        )
        active_scope_mode = "compare" if scope_label == "Compare selected documents" else "selected"
        active_document_ids = sorted(selected_document_ids)
        if active_scope_mode == "compare" and len(active_document_ids) < 2:
            st.info("Select at least two indexed documents to compare them independently.")
        elif not active_document_ids:
            st.info("Select at least one indexed document. App will not search other files automatically.")
    else:
        active_scope_mode = "collection"
        active_document_ids = []
        st.info(f"Collection-wide mode is active: {len(chat_indexed_docs)} indexed document(s) are in scope.")

    history_scope_ids = (active_document_ids if active_scope_mode in {"selected", "compare"}
                         else sorted(doc["document_id"] for doc in chat_indexed_docs))
    chat_doc_versions = {doc["document_id"]: str(doc.get("content_hash") or doc.get("updated_at") or "")
                         for doc in chat_indexed_docs}
    history_scope_tokens = [f"{doc_id}@{chat_doc_versions.get(doc_id, '')}" for doc_id in history_scope_ids]
    scope_fingerprint = build_scope_fingerprint(active_scope_mode, history_scope_ids, chat_doc_versions)
    scope_signature = (active_scope_mode, tuple(history_scope_tokens))
    previous_scope_signature = st.session_state.get("chat_scope_signature")
    if previous_scope_signature is not None and previous_scope_signature != scope_signature:
        st.session_state.messages = []
        st.session_state.chat_session_id = uuid.uuid4().hex
        st.info("Document scope changed. A new conversation was started to prevent evidence from the previous scope carrying over.")
    st.session_state.chat_scope_signature = scope_signature

    # Persisted conversations are available only when their exact document/version
    # fingerprint matches the active scope.
    try:
        saved_sessions = api_get("/chat/sessions", timeout=10).get("sessions", [])
        matching_sessions = [item for item in saved_sessions if item.get("scope_fingerprint") == scope_fingerprint]
    except Exception:
        matching_sessions = []

    session_labels = {
        item["session_id"]: f"{(item.get('last_message') or 'Conversation')[:55]} · {item.get('updated_at', '')[:16]}"
        for item in matching_sessions
    }
    select_col, new_chat_col = st.columns([5, 1], vertical_alignment="center")
    select_options = [None] + list(session_labels)
    if st.session_state.get("saved_chat_selection") not in select_options:
        st.session_state["saved_chat_selection"] = None
    selected_saved_session = select_col.selectbox(
        "Saved conversations for this document scope",
        options=select_options,
        format_func=lambda value: "Current / new conversation" if value is None else session_labels.get(value, value),
        key="saved_chat_selection",
    )
    if selected_saved_session and selected_saved_session != st.session_state.chat_session_id:
        try:
            session_data = api_get(f"/chat/sessions/{selected_saved_session}", timeout=10)
            st.session_state.chat_session_id = selected_saved_session
            st.session_state.messages = session_data.get("messages", [])
            st.rerun()
        except Exception as exc:
            st.error(f"Could not resume saved conversation: {exc}")

    if new_chat_col.button("New chat", icon=":material/add:"):
        st.session_state.messages = []
        st.session_state.chat_session_id = uuid.uuid4().hex
        st.session_state.saved_chat_selection = None
        st.rerun()

    if not st.session_state.messages:
        st.markdown(
            """
            <div class="chat-hint">
                <div class="chat-hint-title">What would you like to understand?</div>
                <div class="chat-hint-text">Add documents to your workspace, choose the sources above, then ask a question. Try one of these:</div>
                <div class="chat-examples">
                    <span>What are the key points in this report?</span>
                    <span>What does the contract say about termination?</span>
                    <span>What changed between Chapters 2 and 5?</span>
                    <span>Compare the two proposals on cost.</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("sources"):
                st.caption("Sources: " + citation_line(m["sources"]))
            for src in m.get("sources", []):
                with st.expander(f"{src.get('filename')} — {src.get('source_location')}"):
                    st.write("Relevance:", src.get("relevance_score", "—"))
                    st.write(src.get("supporting_text", ""))

    can_ask = bool(chat_indexed_docs) and (
        active_scope_mode == "collection"
        or (active_scope_mode == "selected" and bool(active_document_ids))
        or (active_scope_mode == "compare" and len(active_document_ids) >= 2)
    )
    if hasattr(st, "bottom"):
        with st.bottom():
            q = st.chat_input("Ask a question about the selected documents", disabled=not can_ask)
    else:
        q = st.chat_input("Ask a question about the selected documents", disabled=not can_ask)

    if q:
        st.session_state.messages.append({"role": "user", "content": q,
                                          "scope_fingerprint": scope_fingerprint})
        with st.chat_message("user"):
            st.markdown(q)

        with st.chat_message("assistant"):
            try:
                with st.spinner("Resolving context, retrieving supporting passages, and generating a local answer..."):
                    # The API caps each history message at 2000 characters. Answers can
                    # be longer, so trim here instead of failing the next request with 422.
                    history = [
                        {"role": m["role"], "content": str(m["content"])[:2000],
                         "scope_fingerprint": m.get("scope_fingerprint")}
                        for m in st.session_state.messages[:-1][-8:]
                        if m.get("role") in ("user", "assistant") and str(m.get("content", "")).strip()
                    ]
                    data = api_post("/chat", json={
                        "question": q,
                        "history": history,
                        "session_id": st.session_state.chat_session_id,
                        "scope_mode": active_scope_mode,
                        "document_ids": active_document_ids,
                    }, timeout=600)

                st.markdown(data.get("answer", "No answer returned."))
                retrieval = data.get("retrieval", {})

                with st.expander("Answer details", expanded=False):
                    if data.get("question_resolved"):
                        st.caption("Interpreted follow-up as: " + data["question_resolved"])
                    if data.get("question_type"):
                        st.caption("Question type: " + data["question_type"])

                    st.caption(f"Status: {data.get('status', 'unknown')} | Response time: {data.get('response_seconds', '—')} seconds")
                    confidence = data.get("confidence") or {}
                    if confidence.get("label"):
                        score = confidence.get("score")
                        label = confidence["label"]
                        heading = f"Evidence score (heuristic): {label}" + (f" ({score:.0%})" if isinstance(score, (int, float)) else "")
                        (st.success if label == "high" else st.info if label == "medium" else st.warning)(heading)
                        st.caption("This is a heuristic evidence score, not a calibrated probability that the answer is correct.")
                        signals = confidence.get("signals") or {}
                        if signals:
                            st.caption(f"Retrieval similarity: {signals.get('retrieval_similarity', '—')} | Term coverage: {signals.get('term_coverage', '—')} | Citation coverage: {signals.get('citation_coverage', '—')} | Same-model check: {signals.get('verified', '—')}")

                    if retrieval:
                        st.caption(f"Evidence: {retrieval.get('selected_chunks', 0)} passage(s) selected from {retrieval.get('candidate_chunks', 0)} candidates | Best similarity: {retrieval.get('best_similarity', '—')} | Retrieval passes: {retrieval.get('retrieval_passes', 1)}")
                    answer_coverage = data.get("coverage") or {}
                    if answer_coverage:
                        st.caption(f"Multi-part completion: {answer_coverage.get('answered_requirements', 0)}/{answer_coverage.get('total_requirements', 0)} evidence-backed requirements | Complete: {answer_coverage.get('complete', False)}")
                        with st.expander("Requirement-by-requirement coverage", expanded=False):
                            st.json(answer_coverage)
                    field_observations = data.get("field_observations") or []
                    field_comparisons = data.get("field_comparisons") or []
                    if field_observations or field_comparisons:
                        st.caption(f"Field-level observations: {len(field_observations)} · comparisons: {len(field_comparisons)}. Cross-period values are trends; currency/unit mismatches are not converted or compared.")
                        with st.expander("Field observations and comparison details", expanded=False):
                            st.markdown("**Extracted field observations**")
                            st.json(field_observations[:50])
                            st.markdown("**Pairwise comparisons**")
                            st.json(field_comparisons[:30])

                    claims = data.get("claims") or []
                    if claims:
                        with st.expander(f"Claim verification ({len(claims)} claims)", expanded=False):
                            for c in claims:
                                status_icon = "✅" if c.get("status") == "supported" else "⚠️" if c.get("status") == "unsupported" else "❌"
                                st.markdown(f"{status_icon} **{c.get('claim_id')}:** {c.get('clean_text', c.get('text'))}")
                                st.caption(f"Type: {c.get('claim_type')} · Status: {c.get('status')} · Citations: {c.get('citation_refs')} · Locators: {', '.join(c.get('source_locators', [])) or '—'}")

                    trace = data.get("workflow_trace") or {}
                    if trace:
                        with st.expander("Workflow execution trace", expanded=False):
                            st.caption(f"Trace ID: {trace.get('trace_id')} · Total latency: {trace.get('total_latency_seconds', '—')}s · Status: {trace.get('final_status')}")
                            st.json(trace.get("steps", []))

                citation_check = data.get("citation_validation")
                # An abstention also carries an invalid citation block (the refusal has
                # no [n] markers). Reporting that as a citation failure contradicts the
                # real status, which is "no answer in the evidence".
                if data.get("status") == "citation_validation_failed" and citation_check and not citation_check.get("valid", False):
                    st.warning("Citation validation did not pass. The response may have been withheld because its source reference was missing or invalid.")

                verification = data.get("verification") or {}
                if verification.get("checked") and not verification.get("passed"):
                    st.warning("The same-model claim check could not confirm this answer against the cited passages. The draft was withheld or replaced with a safe per-document/verbatim fallback; inspect the sources below.")

                conflicts = data.get("potential_conflicts") or []
                if conflicts:
                    st.warning(f"Potential evidence disagreement detected in {len(conflicts)} passage pair(s). Review the cited passages; this is a heuristic warning, not a confirmed contradiction.")

                if retrieval.get("generation_fallback") or retrieval.get("extractive_fallback_attempted"):
                    if retrieval.get("generation_fallback"):
                        st.info("Ollama generation did not complete. The application returned a verbatim sentence from the retrieved source document instead of inventing an answer.")
                        if retrieval.get("generation_error"):
                            st.caption("Generation diagnostic: " + str(retrieval["generation_error"]))
                    else:
                        st.info("The generated answer did not pass citation checks. A verbatim sentence from the retrieved evidence was used as a conservative fallback.")
                if data.get("error"):
                    st.error(data["error"])

                if data.get("sources"):
                    st.markdown("**Evidence used**")
                    st.caption(citation_line(data["sources"]))

                for src in data.get("sources", []):
                    with st.expander(f"{src.get('filename')} — {src.get('source_location')}"):
                        st.write("Relevance:", src.get("relevance_score", "—"))
                        st.write(src.get("supporting_text", ""))

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": data.get("answer", "No answer returned."),
                    "sources": data.get("sources", []),
                    "scope_fingerprint": scope_fingerprint,
                })

            except Exception as e:
                st.error(f"Chat request failed: {e}")
                st.session_state.messages.append({"role": "assistant", "content": str(e),
                                                  "scope_fingerprint": scope_fingerprint})


else:
    st.markdown("### Your document workspace")
    st.caption("Manage your source library and follow every ingestion stage from extraction to indexing.")
    show_jobs_and_documents()

