"""Standalone Streamlit chat UI for Team 29's public-safe Project Knowledge Base."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import streamlit as st  # noqa: E402

from tools.project_kb.config import (  # noqa: E402
    POV_OPTIONS,
    REPO_ROOT,
    SESSION_RATE_LIMIT,
    build_github_url,
)
from tools.project_kb.engine import ProjectKBEngine  # noqa: E402
from tools.project_kb.guardrails import Citation  # noqa: E402
from tools.project_kb.indexer import FTS5Retriever  # noqa: E402


@st.cache_resource
def get_retriever_and_engine() -> tuple[FTS5Retriever, ProjectKBEngine]:
    """Build and cache the in-memory FTS5 retriever and KB engine."""
    retriever = FTS5Retriever.from_repo(REPO_ROOT)
    engine = ProjectKBEngine(retriever=retriever)
    return retriever, engine


def _render_citations(citations: list[Citation]) -> None:
    if not citations:
        return
    st.markdown("**Sources:**")
    for cit in citations:
        url = build_github_url(cit.path)
        st.markdown(f"- [`{cit.path}` — {cit.heading}]({url})")


def main() -> None:
    """Render the Streamlit Project Knowledge Base application."""
    st.set_page_config(
        page_title="Ask Team 29 — Retail CV & BI Knowledge Base",
        page_icon="📚",
        layout="wide",
    )
    st.title("Ask Team 29 — Retail CV & BI Knowledge Base")

    retriever, engine = get_retriever_and_engine()

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "session_query_count" not in st.session_state:
        st.session_state.session_query_count = 0

    with st.sidebar:
        selected_pov = st.radio("Perspective (PoV)", options=list(POV_OPTIONS), index=0)
        st.divider()
        st.subheader("Corpus Stats")
        col1, col2 = st.columns(2)
        col1.metric("Indexed Files", retriever.file_count)
        col2.metric("Indexed Chunks", retriever.chunk_count)
        quota_placeholder = st.empty()
        quota_placeholder.caption(
            f"Session quota: {st.session_state.session_query_count} / {SESSION_RATE_LIMIT} queries"
        )
        st.divider()
        st.info(
            "Public-Safe Project KB: grounded exclusively in Team 29's public repository "
            "documentation, ADRs, and configs. This tool is completely separate from the "
            "Store-Ops BI application and never accesses private store media or databases. "
            "Perspective (PoV) adjusts explanation style only; corpus access scope is "
            "enforced strictly via frontmatter visibility."
        )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("abstained"):
                st.caption("Abstained: insufficient grounded evidence in public docs.")
            citations = [Citation(**c) for c in msg.get("citations", [])]
            _render_citations(citations)

    prompt = st.chat_input(
        "Ask about Team 29 architecture, PR workflow, privacy, or edge deployment..."
    )
    if prompt is None:
        return

    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    if st.session_state.session_query_count >= SESSION_RATE_LIMIT:
        limit_msg = f"Session query limit reached ({SESSION_RATE_LIMIT} queries)."
        st.session_state.messages.append(
            {"role": "assistant", "content": limit_msg, "abstained": True, "citations": []}
        )
        with st.chat_message("assistant"):
            st.warning(limit_msg)
        return

    st.session_state.session_query_count += 1
    quota_placeholder.caption(
        f"Session quota: {st.session_state.session_query_count} / {SESSION_RATE_LIMIT} queries"
    )
    with st.chat_message("assistant"):
        with st.spinner("Searching public project docs..."):
            response = engine.ask(prompt, pov=selected_pov)
        st.markdown(response.answer)
        if response.abstained:
            st.caption("Abstained: no unverified claims returned.")
        _render_citations(response.citations)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response.answer,
            "abstained": response.abstained,
            "citations": [cit.model_dump() for cit in response.citations],
        }
    )


if __name__ == "__main__":
    main()
