import os
import uuid
import requests
import streamlit as st

API_BASE_URL = os.getenv("RAG_API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Enterprise Agentic RAG",
    page_icon="🔍",
    layout="wide",
)

st.title("🔍 Enterprise Agentic RAG Assistant")
st.caption("LangGraph Intent Router • Qdrant Vector DB • FlashRank Re-ranking • Security Guardrails")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.subheader("Session Controls")
    st.code(f"Thread: {st.session_state.thread_id[:8]}...")
    if st.button("Reset Session", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("meta"):
            st.caption(msg["meta"])
        if msg.get("sources"):
            with st.expander(f"Retrieved Sources ({len(msg['sources'])})"):
                for s in msg["sources"]:
                    st.markdown(f"**{s['filename']}** (chunk #{s['chunk_index']} • score `{s['score']}`)")
                    st.text(s["preview"])

if prompt := st.chat_input("Ask a technical question about your indexed documentation..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Routing intent & retrieving grounded context..."):
            try:
                res = requests.post(
                    f"{API_BASE_URL}/query",
                    json={"query": prompt, "thread_id": st.session_state.thread_id},
                    timeout=60,
                )
                res.raise_for_status()
                data = res.json()
                answer = data["answer"]
                badge = f"Intent: `{data['intent']}`" + (" • 🛡️ Guardrail Triggered" if data.get("blocked") else "")
                st.markdown(answer)
                st.caption(badge)

                sources = data.get("sources", [])
                if sources:
                    with st.expander(f"Retrieved Sources ({len(sources)})"):
                        for s in sources:
                            st.markdown(f"**{s['filename']}** (chunk #{s['chunk_index']} • score `{s['score']}`)")
                            st.text(s["preview"])

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "meta": badge,
                        "sources": sources,
                    }
                )
            except Exception as err:
                st.error(f"Backend error: {err}")
