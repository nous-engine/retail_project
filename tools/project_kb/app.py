"""Standalone Streamlit chat UI for Team 29's public-safe Project Knowledge Base."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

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
from tools.project_kb.guardrails import Citation, execute_cached_query  # noqa: E402
from tools.project_kb.indexer import FTS5Retriever  # noqa: E402
from tools.project_kb.suggestions import (  # noqa: E402
    DEFAULT_CATALOG_PATH,
    PromptsCatalog,
    load_prompts_catalog,
)

_TRAINING_CONTROL_PLANE_URL = "https://nous-engine-retail-ops.streamlit.app/"


@st.cache_resource
def get_kb_runtime() -> tuple[FTS5Retriever, ProjectKBEngine, PromptsCatalog]:
    """Build and cache the in-memory FTS5 retriever, catalog, and KB engine."""
    catalog = load_prompts_catalog(DEFAULT_CATALOG_PATH)
    retriever = FTS5Retriever.from_repo(REPO_ROOT)
    engine = ProjectKBEngine(retriever=retriever, catalog=catalog)
    return retriever, engine, catalog


def _queue_prompt(question: str) -> None:
    st.session_state.pending_prompt = question


def _render_citations(citations: list[Citation]) -> None:
    if not citations:
        return
    st.markdown("**Sources:**")
    for cit in citations:
        url = build_github_url(cit.path)
        st.markdown(f"- [`{cit.path}` — {cit.heading}]({url})")


def _render_chip_buttons(questions: list[str], *, key_prefix: str) -> None:
    if not questions:
        return
    cols = st.columns(len(questions))
    for idx, (col, question) in enumerate(zip(cols, questions, strict=True)):
        col.button(
            question,
            key=f"{key_prefix}_{idx}",
            use_container_width=True,
            on_click=_queue_prompt,
            args=(question,),
        )


def _submit_query(
    prompt: str,
    *,
    selected_pov: str,
    engine: ProjectKBEngine,
) -> None:
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.spinner("Searching public project docs..."):
        response, is_cached, new_session_query_count, _limit_reached = execute_cached_query(
            prompt,
            pov=selected_pov,
            engine=engine,
            cache=st.session_state.kb_response_cache,
            session_query_count=st.session_state.session_query_count,
            session_limit=SESSION_RATE_LIMIT,
        )

    st.session_state.session_query_count = new_session_query_count
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response.answer,
            "abstained": response.abstained,
            "citations": [cit.model_dump() for cit in response.citations],
            "follow_ups": list(response.follow_ups),
            "cached": is_cached,
        }
    )


def main() -> None:
    """Render the Streamlit Project Knowledge Base application."""
    st.set_page_config(
        page_title="Ask Team 29 — Retail CV & BI Knowledge Base",
        page_icon="📚",
        layout="wide",
    )
    st.title("Ask Team 29 — Retail CV & BI Knowledge Base")

    retriever, engine, catalog = get_kb_runtime()

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "session_query_count" not in st.session_state:
        st.session_state.session_query_count = 0
    if "kb_response_cache" not in st.session_state:
        st.session_state.kb_response_cache = {}
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None

    with st.sidebar:
        selected_pov = str(st.radio("Perspective (PoV)", options=list(POV_OPTIONS), index=0))
        pov_starters = catalog.pov_starters.get(selected_pov, [])
        if pov_starters:
            st.caption(f"Starter questions ({selected_pov}):")
            for idx, starter in enumerate(pov_starters):
                st.button(
                    starter,
                    key=f"sidebar_starter_{selected_pov}_{idx}",
                    use_container_width=True,
                    on_click=_queue_prompt,
                    args=(starter,),
                )
        st.divider()
        st.subheader("Corpus Stats")
        col1, col2 = st.columns(2)
        col1.metric("Indexed Files", retriever.file_count)
        col2.metric("Indexed Chunks", retriever.chunk_count)
        st.caption(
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
        st.divider()
        st.caption(
            "Companion read-only dev utility (offline CP2 experiment orchestration): "
            f"[Training Control Plane]({_TRAINING_CONTROL_PLANE_URL})"
        )

    pending_prompt = st.session_state.pending_prompt
    st.session_state.pending_prompt = None
    chat_prompt = st.chat_input(
        "Ask about Team 29 architecture, PR workflow, privacy, or edge deployment..."
    )
    active_prompt = pending_prompt or chat_prompt

    messages: list[dict[str, Any]] = st.session_state.messages
    if not messages and active_prompt is None:
        pov_starters = catalog.pov_starters.get(selected_pov, [])
        if pov_starters:
            st.markdown(f"**Try a grounded starter question for `{selected_pov}`:**")
            _render_chip_buttons(pov_starters[:3], key_prefix=f"empty_starter_{selected_pov}")

    last_assistant_idx = max(
        (idx for idx, msg in enumerate(messages) if msg.get("role") == "assistant"),
        default=-1,
    )
    for idx, msg in enumerate(messages):
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("cached"):
                st.caption("Cached response (0 API calls used).")
            if msg.get("abstained"):
                st.caption("Abstained: insufficient grounded evidence in public docs.")
            citations = [Citation(**c) for c in msg.get("citations", [])]
            _render_citations(citations)

            if idx == last_assistant_idx and active_prompt is None:
                if msg.get("abstained"):
                    fallback_starters = catalog.pov_starters.get(selected_pov, [])[:3]
                    if fallback_starters:
                        st.markdown("**Try one of these questions grounded in Team 29's ADRs:**")
                        _render_chip_buttons(
                            fallback_starters,
                            key_prefix=f"abstain_starter_{idx}_{selected_pov}",
                        )
                else:
                    follow_ups = [str(q) for q in msg.get("follow_ups", []) if str(q).strip()]
                    if follow_ups:
                        st.markdown("**Suggested follow-ups:**")
                        _render_chip_buttons(
                            follow_ups[:3],
                            key_prefix=f"followup_{idx}",
                        )

    if active_prompt is not None:
        _submit_query(active_prompt, selected_pov=selected_pov, engine=engine)
        st.rerun()


if __name__ == "__main__":
    main()
