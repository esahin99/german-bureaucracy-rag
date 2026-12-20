# Project plan

Goal: a portfolio project that shows a German ML hiring manager you can build, measure
and ship a RAG system. Time box: about 4 weeks at part-time pace, so the other two
portfolio projects (MLOps on AWS, AI agent) still fit in the 3-month window.

## Milestones

### Week 1: working baseline (scaffold is done)
- [x] Ingest → chunk → embed → Chroma → retrieve → Claude answer with citations
- [x] CLI, Streamlit demo, unit tests, CI
- [ ] Run `download_sources.py`, check every source downloads and parses cleanly
- [ ] Add 3-5 more official PDFs (BAMF, Finanzamt / ELSTER guides, a Bürgeramt leaflet)
- [ ] First eval run; put the numbers in the README

### Week 2: make retrieval measurably better
Change one thing at a time and record hit@k / MRR before and after in the README.
- [ ] Grow the eval set to ~40 questions (half Turkish), written from the documents
- [ ] Hybrid search: BM25 + dense, merged with reciprocal rank fusion
- [ ] Reranking with a multilingual cross-encoder (e.g. `BAAI/bge-reranker-v2-m3`)
- [ ] Tune chunk size and overlap
- [ ] Metadata filter by topic (visa / anmeldung / tax)

### Week 3: answer quality and evaluation
- [ ] LLM-as-judge for faithfulness and answer relevance on the eval set
- [ ] "I don't know" behaviour: questions the documents can't answer should say so
- [ ] Track cost and latency per question

### Week 4: ship it
- [ ] Dockerfile; deploy the Streamlit app (Hugging Face Spaces, or AWS App Runner
      for AWS exam practice)
- [ ] 2-minute demo video or GIF at the top of the README
- [ ] README results table and a short "what I learned" section
- [ ] Make the repo public and pin it on your GitHub profile

## Talking points for interviews
- Why multilingual embeddings instead of translating the question first
- How you measured each retrieval change (the eval table)
- Why API-level citations are more trustworthy than prompt-level "[1]" markers
- Where it fails (scanned PDFs, tables, outdated pages) and what you'd do next
