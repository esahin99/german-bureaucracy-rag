# German Bureaucracy Assistant (RAG)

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

## Why this project

Newcomers to Germany lose hours on documents written in dense German. This project
shows the pieces of a production-style retrieval-augmented generation (RAG) system:

- **Ingestion** of PDFs and web pages from official sources (Make it in Germany, BAMF, City of Munich, Federal Central Tax Office)
- **Multilingual retrieval**: `multilingual-e5` embeddings put English, Turkish and German in one vector space, so a Turkish question finds a German passage
- **Vector database**: Chroma, persisted on disk
- **Grounded answers with verifiable citations** using Claude's built-in citations, so quotes are real passages, not model-written markers
- **Evaluation**: a bilingual question set with retrieval hit@k / MRR and citation correctness
- **Engineering hygiene**: typed modules, unit tests that run without any API key, ruff, GitHub Actions CI

## Architecture

```
data/sources.yaml ──► scripts/download_sources.py ──► data/raw/*.pdf|html
                                                          │
                                         loaders.py  (PDF / HTML → clean text, per page)
                                                          │
                                         chunking.py (paragraph-aware, overlapping)
                                                          │
                                         embeddings.py (multilingual-e5, "passage:")
                                                          │
                                         store.py  ──► Chroma (.chroma/)
                                                          ▲
question ─► embeddings ("query:") ─► top-k chunks ────────┘
                                          │
                       generate.py: one `document` block per chunk, citations on
                                          │
                                  Claude ─► answer + [n] citations ─► CLI / Streamlit
```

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
python eval/run_eval.py             # retrieval only: hit@k, MRR, per language (no API cost)
python eval/run_eval.py --answers   # also generate answers and check their citations
```

| Metric | What it measures | Result |
|---|---|---|
| hit@6 | a chunk from the right source is in the top 6 | _run and fill in_ |
| MRR | how high the first right chunk ranks | _run and fill in_ |
| hit@6 (tr) | same, Turkish questions only | _run and fill in_ |
| cited_correct | answer cites at least one right source | _run and fill in_ |

## Tests

```bash
pytest -q        # no network, no API key: uses a hashing embedder and a fake client
```

## Configuration

Environment variables (see `.env.example`): `RAG_MODEL` (default `claude-opus-5-5`),
`RAG_EFFORT` (default `medium`), `EMBED_MODEL`, `CHROMA_DIR`, `TOP_K`, `CHUNK_SIZE`,
`CHUNK_OVERLAP`.

## Roadmap

See [docs/PLAN.md](docs/PLAN.md).

## Data and licence

Code is MIT (see [LICENSE](LICENSE)). Source documents belong to their publishers and are not committed; the
download script fetches them from the official URLs.
