# RAG Chatbot API

FastAPI backend for a retrieval-augmented generation chatbot. Upload documents, then chat with them. Built to sit behind a Lovable.dev frontend.

## Endpoints

- `GET /health` — liveness check
- `POST /ingest` — upload files (`multipart/form-data`, field name `files`, supports multiple)
- `POST /chat` — `{ "message": "..." }` → `{ "reply": "..." }`

## Local setup

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in your real keys
export $(cat .env | xargs)
uvicorn main:app --reload
```

## Deploying to Railway

1. Push this repo to GitHub.
2. In Railway, create a new project → "Deploy from GitHub repo" → select this repo.
3. Under **Variables**, add:
   - `GROQ_API_KEY`
   - `HF_TOKEN` (optional, only for gated HF models)
4. Railway auto-detects the `Procfile` and runs `uvicorn main:app --host 0.0.0.0 --port $PORT`.
5. Once deployed, Railway gives you a public URL — use that as the backend URL in your Lovable frontend.

## Notes

- Chroma persistence (`./chroma_db`) and chatbot state are in-memory/local-disk — fine for a solo demo, but will reset on redeploy and won't handle concurrent users. For production, move to a hosted vector DB and stateless session handling.
- Lock down CORS in `main.py` (`allow_origins`) to your actual Lovable domain once you have it.
