# German Bureaucracy Assistant (RAG)

[![CI](https://github.com/esahin99/german-bureaucracy-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/esahin99/german-bureaucracy-rag/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Ask questions about **German visas, address registration (Anmeldung) and taxes** in
English or Turkish, and get answers grounded in official sources, with every claim
cited back to the exact passage it came from.

> Example: *"Adres kaydı (Anmeldung) için hangi belgeler gerekli?"* → an answer in Turkish,
> citing the official registration pages and quoting the line about the Wohnungsgeberbestätigung.

General information only, not legal or tax advice.

## Demo

Asking *"How long do I have to register my address after moving?"* in the Streamlit app:

| Answer | Sources with the exact quoted passages |
|---|---|
| ![Answer with numbered citations](docs/images/answer.png) | ![Sources list with quoted passages](docs/images/sources.png) |

One question like this costs about $0.04 in API usage with the default settings.

<details>
<summary>See the full answer (all 13 cited sources)</summary>

![Sources 4 to 10](docs/images/sources-2.png)
![Sources 10 to 13](docs/images/sources-3.png)

</details>

<details>
<summary>Start screen</summary>

![Start screen with example questions](docs/images/home.png)

</details>

## What it does

Newcomers to Germany lose hours on official pages written in dense bureaucratic
language. This assistant answers their questions in English or Turkish from official
sources only, and every sentence links to the exact passage it came from.

Under the hood it is a retrieval-augmented generation (RAG) system built and measured
like a production one:

- **Multilingual retrieval:** `multilingual-e5` embeddings put English, Turkish and German in one vector space, so a Turkish question finds an English or German passage
- **Hybrid search:** BM25 keyword search and vector search merged with reciprocal rank fusion, plus optional cross-encoder reranking
- **Verifiable citations:** Claude's API-level citations return the exact quoted passage for each claim
- **Measured, not guessed:** a 34-question bilingual eval set scored on whether the retrieved passage actually contains the answer, with every retrieval setup compared in one table
- **Built to run unattended:** auto-indexing on first start, answer caching and per-visitor limits for the hosted demo, tests and CI that need no API key

## Results

<!-- results:start -->
_Run `python eval/experiments.py` to fill this table._
<!-- results:end -->

Hit@k: share of questions where a passage containing the answer is in the top k results.
MRR: mean reciprocal rank of the first such passage (1.0 = always first). Full per-question
output is in [`eval/results/`](eval/results/).

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["Ingest (offline)"]
        S[sources.yaml<br/>official URLs] --> D[download]
        D --> L[parse PDF / HTML<br/>clean German text]
        L --> C[chunk<br/>paragraph-aware, overlap]
        C --> E1[embed<br/>multilingual-e5]
        E1 --> V[(Chroma<br/>vector store)]
        C --> B[(BM25<br/>keyword index)]
    end
    subgraph Answer["Answer (per question)"]
        Q[question<br/>EN / TR] --> E2[embed query]
        E2 --> V
        Q --> B
        V --> F[reciprocal rank<br/>fusion]
        B --> F
        F --> R[cross-encoder<br/>rerank, optional]
        R --> G[Claude<br/>one document block per passage,<br/>citations on]
        G --> A[answer + quoted sources<br/>CLI / Streamlit]
    end
```

| Module | Role |
|---|---|
| [`loaders.py`](src/bureaucracy_rag/loaders.py) | PDF and HTML to clean text; fixes soft hyphens and line-break hyphenation common in German PDFs |
| [`chunking.py`](src/bureaucracy_rag/chunking.py) | Paragraph- and sentence-aware chunks with overlap and stable IDs (re-ingesting doesn't duplicate) |
| [`embeddings.py`](src/bureaucracy_rag/embeddings.py) | `multilingual-e5` with its `query:` / `passage:` prefixes; a hashing embedder for tests |
| [`bm25.py`](src/bureaucracy_rag/bm25.py) | Okapi BM25, written out in ~50 lines |
| [`retrieval.py`](src/bureaucracy_rag/retrieval.py) | Dense, BM25 and hybrid (RRF) retrieval, optional reranking |
| [`generate.py`](src/bureaucracy_rag/generate.py) | Claude call with citations; maps each citation back to its source and page |
| [`evaluation.py`](src/bureaucracy_rag/evaluation.py) | Passage-level hit@k and MRR, per language |

## Design decisions

**Multilingual embeddings instead of translating the question.** Translating first adds
a model call, latency and a place for errors (German legal terms translate badly).
`multilingual-e5` maps the languages into one space, so retrieval works across
languages directly; the eval reports English and Turkish separately to check it.

**Hybrid search.** Vector search understands paraphrases; keyword search nails exact
terms like *Wohnungsgeberbestätigung* or *€50,700*, but can't match across languages.
Reciprocal rank fusion combines the two using ranks only, so there are no score scales
to tune. Whether it helps is measured in the table above, not assumed.

**API-level citations instead of prompted `[1]` markers.** Each passage goes to Claude
as its own `document` block with citations enabled. The response carries the exact
quoted text and which passage it came from, so a citation can't point at something the
source doesn't say. A prompted "cite your sources" gives no such guarantee.

**Passage-level evaluation.** With only a handful of source files, "the right file is in
the top 6" is nearly always true. Each eval question instead lists an evidence phrase
(e.g. "14 days") and a hit only counts if a retrieved passage contains it. Questions whose
evidence isn't in the indexed corpus are reported and skipped rather than silently failing.

**Cost control.** One answer costs about $0.04. The hosted demo caches answers (repeat
questions are free), limits questions per visitor and per day, and the API key has a spend
cap on the provider side.

**Small, swappable parts.** Embedder, vector store, reranker and LLM client are passed in,
so tests run in under a second with a hashing embedder, an in-memory store and a fake
client, and CI needs no network or API key.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[full,dev]"

cp .env.example .env      # then paste your Anthropic API key into .env

python scripts/download_sources.py         # fetch the official pages into data/raw/
bureaucracy-rag ingest                     # chunk, embed and index them
bureaucracy-rag ask "How long do I have to register my address after moving?"
python -m streamlit run app/streamlit_app.py   # web demo
```

Notes:
- **API key:** create one at [platform.claude.com](https://platform.claude.com/settings/keys).
  The API is billed separately from a Claude.ai subscription, so the account needs a few
  dollars of credit. Keep the key in `.env` (ignored by git), never in code or commits.
- **Use `python -m streamlit`**, not plain `streamlit`: if you also have Anaconda, plain
  `streamlit` can start Anaconda's copy, which can't see this project's packages.
- The first `ingest` downloads the embedding model (~470 MB) once. Torch's
  "Redirects are currently not supported in MacOs" warning is harmless.
- A source that fails to download is skipped; the rest still get indexed.

Add your own PDFs (for example a Bürgeramt leaflet) to `data/raw/` and list them in
`data/sources.yaml` to give them a title and link.

## Evaluation

```bash
python eval/experiments.py          # compare retrieval setups, update the Results table (free)
python eval/run_eval.py             # score the configured pipeline (free)
python eval/run_eval.py --answers   # also answer every question and check citations (~$1.40)
```

The question set ([`eval/questions.jsonl`](eval/questions.jsonl)) has 34 questions,
21 in English and 13 in Turkish, covering the Blue Card, the Skilled Immigration Act,
address registration and tax IDs.

## Tests

```bash
pytest -q        # no network, no API key: hashing embedder, in-memory store, fake client
```

## Configuration

Environment variables (see `.env.example`): `RETRIEVAL_MODE` (`dense`, `bm25` or `hybrid`),
`RERANKER` (a cross-encoder model name, empty for none), `RAG_MODEL` (default
`claude-opus-5-5`), `RAG_EFFORT` (default `medium`), `EMBED_MODEL`, `CHROMA_DIR`, `TOP_K`,
`CHUNK_SIZE`, `CHUNK_OVERLAP`. Hosted demo limits: `MAX_QUESTIONS_PER_SESSION`,
`MAX_QUESTIONS_PER_DAY`. Deployment steps: [docs/DEPLOY.md](docs/DEPLOY.md).

## Roadmap

See [docs/PLAN.md](docs/PLAN.md).

## Data and licence

Code is MIT (see [LICENSE](LICENSE)). Source documents belong to their publishers and are
not committed; the download script fetches them from the official URLs.
