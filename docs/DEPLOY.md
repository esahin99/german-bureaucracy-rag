# Deploying the demo on Streamlit Community Cloud

Free hosting that deploys straight from this GitHub repo. The hosted app needs **no API
key** and costs nothing to run:

- The example questions show saved answers from `data/demo_answers.json`.
- Visitors who want to ask their own question paste their own Anthropic API key in the
  sidebar. It stays in their browser session and is never stored or logged.
- The app never uses a server-side `ANTHROPIC_API_KEY`, even if one is set.

## 1. Generate the saved answers (once, on your machine)

With the index built locally (see the README's Quick start) and your key in `.env`:

```bash
python scripts/generate_demo_answers.py   # 12 questions, about $0.50 in total
git add data/demo_answers.json
git commit -m "Add saved demo answers"
git push
```

Run it again whenever the sources or the prompt change. `--missing` only answers the
questions that aren't saved yet. The questions themselves are in
`src/bureaucracy_rag/demo.py` (`DEMO_QUESTIONS`).

## 2. Deploy

1. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, and click
   **Create app** → **Deploy a public app from GitHub**.
2. Repository `esahin99/german-bureaucracy-rag`, branch `main`, main file
   `app/streamlit_app.py`. Under **Advanced settings**, choose Python 3.12. No secrets
   are needed. If an older deployment has `ANTHROPIC_API_KEY` in its secrets, delete it.
3. Click **Deploy**.

Live: https://esahin99-german-bureaucracy-rag-appstreamlit-app-ku4rhj.streamlit.app/

The search index is only built when a visitor with a key asks their first own question
(the app downloads the official sources and indexes them, about a minute). Example
questions don't need it.

If the app crashes with an out-of-memory error, add `RERANKER = "none"` to the secrets:
the demo then runs without the reranker model (about 0.5 GB less memory).

Streamlit Cloud installs from `requirements.txt` (CPU-only PyTorch, to stay within the
free tier's limits). Apps sleep after a few days without visitors and wake on the next visit.
