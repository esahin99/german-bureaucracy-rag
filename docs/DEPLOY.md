# Deploying the demo on Streamlit Community Cloud

Free hosting that deploys straight from this GitHub repo. On first start the app
downloads the official sources and builds its index (about a minute).

1. **Cap your API spend.** At [platform.claude.com](https://platform.claude.com) →
   Settings → Limits, set a monthly spend limit (e.g. $5). Consider a separate API key
   just for the demo so you can revoke it on its own.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, and click
   **Create app** → **Deploy a public app from GitHub**.
3. Repository `esahin99/german-bureaucracy-rag`, branch `main`, main file
   `app/streamlit_app.py`. Under **Advanced settings**, choose Python 3.12 and paste into
   **Secrets**:

   ```toml
   ANTHROPIC_API_KEY = "sk-ant-..."
   MAX_QUESTIONS_PER_SESSION = "5"
   MAX_QUESTIONS_PER_DAY = "100"
   ```

4. Click **Deploy**. Copy the app URL into the README's demo section.

Live: https://esahin99-german-bureaucracy-rag-appstreamlit-app-ku4rhj.streamlit.app/

If the app crashes with an out-of-memory error, add `RERANKER = "none"` to the secrets:
the demo then runs without the reranker model (about 0.5 GB less memory).

Streamlit Cloud installs from `requirements.txt` (CPU-only PyTorch, to stay within the
free tier's limits). Apps sleep after a few days without visitors and wake on the next visit.
