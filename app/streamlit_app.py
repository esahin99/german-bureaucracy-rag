"""Streamlit demo. Run with: python -m streamlit run app/streamlit_app.py

Hosting settings (environment variables or Streamlit secrets):
  ANTHROPIC_API_KEY          required
  MAX_QUESTIONS_PER_SESSION  new questions one visitor may ask (0 = no limit)
  MAX_QUESTIONS_PER_DAY      new questions across all visitors per day (0 = no limit)
"""

import datetime as dt
import html
import os
import sys
import time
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
REPO = "https://github.com/esahin99/german-bureaucracy-rag"

# (topic, question): shown as cards under the search box.
EXAMPLES = [
    ("Anmeldung", "How long do I have to register my address after moving?"),
    ("EU Blue Card", "What salary do I need for an EU Blue Card?"),
    ("Steuer-ID · Türkçe", "Vergi numarası (Steuer-ID) nasıl alınır?"),
]

st.set_page_config(
    page_title="German Bureaucracy Assistant",
    page_icon="🇩🇪",
    layout="centered",
    initial_sidebar_state="collapsed",
)
css = (Path(__file__).parent / "style.css").read_text(encoding="utf-8")
st.html(f"<style>{css}</style>")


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


def ask(question: str) -> None:
    st.session_state["q"] = question
    st.session_state["active"] = question


def submit() -> None:
    st.session_state["active"] = st.session_state.get("q", "").strip()


def notice(text: str, kind: str = "info") -> None:
    st.html(f'<div class="notice notice-{kind}">{html.escape(text)}</div>')


def sources_html(answer: Answer) -> str:
    cards = []
    for i, c in enumerate(answer.citations, 1):
        title = html.escape(c.title)
        if c.url:
            url = html.escape(c.url)
            title = f'<a href="{url}" target="_blank" rel="noopener">{title} ↗</a>'
        page = f'<span class="src-page">p. {c.page}</span>' if c.page else ""
        quote = html.escape(" ".join(c.quote.split()))
        cards.append(
            f'<div class="src-card"><div class="src-num">{i}</div><div class="src-body">'
            f'<div class="src-title">{title}{page}</div>'
            f'<div class="src-quote">“{quote}”</div></div></div>'
        )
    return f'<div class="section-label">Sources</div>{"".join(cards)}'


# ---------- Hero ----------
st.html(
    """
<div class="hero">
  <div class="eyebrow"><span class="dot"></span>Answers grounded in official German sources</div>
  <h1>German Bureaucracy <span class="accent">Assistant</span></h1>
  <p class="lede">Ask about visas, Anmeldung or taxes in English or Turkish.
  Every answer quotes the official page it comes from.</p>
  <div class="stats">
    <div class="stat"><b>8</b><span>official sources</span></div>
    <div class="stat"><b>97%</b><span>top-3 retrieval hit rate</span></div>
    <div class="stat"><b>EN · TR</b><span>questions and answers</span></div>
    <div class="stat"><b>Quoted</b><span>citation for every claim</span></div>
  </div>
</div>
"""
)

with st.spinner("Loading the search index (the first start takes about a minute)..."):
    pipe = get_pipeline()
if pipe.store.count() == 0:
    notice("The index is empty. Run `bureaucracy-rag ingest` first.", "error")
    st.stop()

# ---------- Search ----------
with st.form("ask", border=False):
    left, right = st.columns([5, 1], vertical_alignment="bottom")
    left.text_input(
        "Your question",
        key="q",
        placeholder="e.g. Which documents do I need for the Anmeldung?",
        label_visibility="collapsed",
    )
    right.form_submit_button("Ask", type="primary", use_container_width=True, on_click=submit)

with st.container(key="examples"):
    st.html('<div class="section-label">Try an example</div>')
    for col, (topic, ex) in zip(st.columns(len(EXAMPLES)), EXAMPLES, strict=True):
        col.button(
            f"**{topic}**\n\n{ex}",
            key=f"ex-{topic}",
            on_click=ask,
            args=(ex,),
            use_container_width=True,
        )

# ---------- Answer ----------
question = st.session_state.get("active", "")
if question:
    asked: set = st.session_state.setdefault("asked", set())
    today = daily_counter().setdefault(dt.date.today().isoformat(), set())
    is_new = question not in asked
    if is_new and PER_SESSION and len(asked) >= PER_SESSION:
        notice(
            f"This demo allows {PER_SESSION} questions per visitor. The examples and "
            "questions you already asked still work."
        )
        st.stop()
    if is_new and PER_DAY and question not in today and len(today) >= PER_DAY:
        notice("The demo has reached today's question limit. Please come back tomorrow.")
        st.stop()

    started = time.perf_counter()
    with st.spinner("Searching official documents and writing a cited answer..."):
        try:
            answer = cached_answer(question)
        except anthropic.APIError as exc:  # show API errors (bad key, no credit) in the page
            notice(f"Couldn't get an answer: {exc}", "error")
            st.stop()
    elapsed = time.perf_counter() - started
    asked.add(question)
    today.add(question)

    n = len(answer.citations)
    with st.container(key="answer"):
        st.html(
            f'<div class="answer-head"><div class="answer-q">{html.escape(question)}</div>'
            f'<div class="pills"><span class="pill">{n} citation{"" if n == 1 else "s"}</span>'
            f'<span class="pill">{len(answer.retrieved)} passages retrieved</span>'
            f'<span class="pill">{elapsed:.1f} s</span></div></div>'
        )
        st.markdown(answer.text)
    if answer.citations:
        st.html(sources_html(answer))
    with st.expander("Retrieved passages and relevance scores"):
        for r in answer.retrieved:
            st.markdown(f"**{r.score:.3f}** · {r.chunk.label}")
            st.caption(r.chunk.text[:600])

# ---------- Footer ----------
st.html(
    f"""
<div class="footer">
  <div class="stack">
    <span>multilingual-e5</span><span>BM25 + vector hybrid</span>
    <span>cross-encoder reranker</span><span>Claude API citations</span>
  </div>
  <p>General information, not legal or tax advice. Always check with the responsible office.
  · <a href="{REPO}" target="_blank" rel="noopener">Source code on GitHub</a></p>
</div>
"""
)
