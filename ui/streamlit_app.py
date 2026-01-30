import os
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="RAG Chat", layout="wide")
st.title("🔎 RAG Chat (RAG + citas)")

with st.sidebar:
    st.markdown("### Config")
    api_url = st.text_input("API URL", API_URL)
    st.caption("Normalmente: http://127.0.0.1:8000")
    st.divider()
    if st.button("Limpiar conversación"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Mostrar historial
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("sources"):
            with st.expander("Fuentes"):
                for s in m["sources"]:
                    st.write(f"- `{s.get('chunk_id')}` — {s.get('source')}")

prompt = st.chat_input("Escribe tu pregunta…")

if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Consultando..."):
            try:
                r = requests.post(f"{api_url}/chat", json={"question": prompt}, timeout=120)
                r.raise_for_status()
                data = r.json()
                answer = data.get("answer", "")
                sources = data.get("sources", [])
            except Exception as e:
                answer = f"Error llamando al API: {e}"
                sources = []

            st.markdown(answer)
            if sources:
                with st.expander("Fuentes"):
                    for s in sources:
                        st.write(f"- `{s.get('chunk_id')}` — {s.get('source')}")

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
