"""Streamlit demo. Run with: python -m streamlit run app/streamlit_app.py

Hosting settings (environment variables or Streamlit secrets):
  ANTHROPIC_API_KEY          required
  MAX_QUESTIONS_PER_SESSION  new questions one visitor may ask (0 = no limit)
  MAX_QUESTIONS_PER_DAY      new questions across all visitors per day (0 = no limit)
"""

import datetime as dt
import os
import sys
from pathlib import Path

import anthropic
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
# Make the package importable even if it wasn't installed with `pip install -e .`
sys.path.insert(0, str(ROOT / "src"))

from bureaucracy_rag.pipeline import RagPipeline  # noqa: E402
from bureaucracy_rag.sources import download_sources  # noqa: E402
from bureaucracy_rag.types import Answer  # noqa: E402

PER_SESSION = int(os.environ.get("MAX_QUESTIONS_PER_SESSION", "0"))
PER_DAY = int(os.environ.get("MAX_QUESTIONS_PER_DAY", "0"))

st.set_page_config(page_title="German Bureaucracy Assistant", page_icon="🇩🇪")
st.title("German Bureaucracy Assistant")
st.caption(
    "Ask about visas, Anmeldung or taxes in English or Turkish. "
    "Answers cite official sources. General information, not legal advice. "
    "[Source code](https://github.com/esahin99/german-bureaucracy-rag)"
)


@st.cache_resource(show_spinner=False)
def get_pipeline() -> RagPipeline:
    pipe = RagPipeline.from_settings()
    if pipe.store.count() == 0:
        # Fresh deployment: fetch the official pages and build the index once.
        download_sources(ROOT / "data/sources.yaml", ROOT / "data/raw", log=lambda _: None)
        pipe.ingest(ROOT / "data/raw", ROOT / "data/sources.yaml")
    return pipe


@st.cache_resource
def daily_counter() -> dict:
    return {}


@st.cache_data(ttl=24 * 3600, max_entries=500, show_spinner=False)
def cached_answer(question: str) -> Answer:
    # Same question → same answer, without paying for another API call.
    return get_pipeline().ask(question)


with st.spinner("Loading the index (first start takes a minute)..."):
    pipe = get_pipeline()
if pipe.store.count() == 0:
    st.error("The index is empty. Run `bureaucracy-rag ingest` first.")
    st.stop()

examples = [
    "How long do I have to register my address after moving?",
    "What salary do I need for an EU Blue Card?",
    "Vergi numarası (Steuer-ID) nasıl alınır?",
]
cols = st.columns(len(examples))
for col, ex in zip(cols, examples, strict=True):
    if col.button(ex, use_container_width=True):
        st.session_state["q"] = ex

question = st.text_input("Your question", key="q").strip()
if question:
    asked: set = st.session_state.setdefault("asked", set())
    today = daily_counter().setdefault(dt.date.today().isoformat(), set())
    is_new = question not in asked
    if is_new and PER_SESSION and len(asked) >= PER_SESSION:
        st.info(f"This demo allows {PER_SESSION} questions per visitor. Try the example buttons.")
        st.stop()
    if is_new and PER_DAY and question not in today and len(today) >= PER_DAY:
        st.info("The demo has reached today's question limit. Please come back tomorrow.")
        st.stop()

    with st.spinner("Searching official documents..."):
        try:
            answer = cached_answer(question)
        except anthropic.APIError as exc:  # show API errors (bad key, no credit) in the page
            st.error(f"Couldn't get an answer: {exc}")
            st.stop()
    asked.add(question)
    today.add(question)

    st.markdown(answer.text)
    if answer.citations:
        st.subheader("Sources")
        for i, c in enumerate(answer.citations, 1):
            page = f", p. {c.page}" if c.page else ""
            link = f"[{c.title}{page}]({c.url})" if c.url else f"{c.title}{page}"
            # Quotes can span several lines; prefix each so the whole quote stays a blockquote.
            quote = "\n".join(f"> {line}" for line in c.quote.splitlines() if line.strip())
            st.markdown(f"**[{i}]** {link}\n\n{quote}")
    with st.expander("Retrieved passages"):
        for r in answer.retrieved:
            st.markdown(f"**{r.score:.3f}** · {r.chunk.label}")
            st.text(r.chunk.text[:600])
