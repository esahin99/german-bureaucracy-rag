"""Streamlit demo. Run with: streamlit run app/streamlit_app.py"""

import streamlit as st

from bureaucracy_rag.pipeline import RagPipeline

st.set_page_config(page_title="German Bureaucracy Assistant", page_icon="🇩🇪")
st.title("German Bureaucracy Assistant")
st.caption(
    "Ask about visas, Anmeldung or taxes in English or Turkish. "
    "Answers cite official sources. General information, not legal advice."
)


@st.cache_resource
def get_pipeline() -> RagPipeline:
    return RagPipeline.from_settings()


pipe = get_pipeline()
if pipe.store.count() == 0:
    st.warning("The index is empty. Run `bureaucracy-rag ingest` first.")

examples = [
    "How long do I have to register my address after moving?",
    "What salary do I need for an EU Blue Card?",
    "Vergi numarası (Steuer-ID) nasıl alınır?",
]
cols = st.columns(len(examples))
for col, ex in zip(cols, examples):
    if col.button(ex, use_container_width=True):
        st.session_state["q"] = ex

question = st.text_input("Your question", key="q")
if question:
    with st.spinner("Searching official documents..."):
        answer = pipe.ask(question)
    st.markdown(answer.text)
    if answer.citations:
        st.subheader("Sources")
        for i, c in enumerate(answer.citations, 1):
            page = f", p. {c.page}" if c.page else ""
            link = f"[{c.title}{page}]({c.url})" if c.url else f"{c.title}{page}"
            st.markdown(f"**[{i}]** {link}\n\n> {c.quote}")
    with st.expander("Retrieved passages"):
        for r in answer.retrieved:
            st.markdown(f"**{r.score:.3f}** · {r.chunk.label}")
            st.text(r.chunk.text[:600])
