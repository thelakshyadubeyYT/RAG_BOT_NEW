# Simple RAG API

A minimal, real RAG (Retrieval Augmented Generation) API deployable on Render.
No hardcoding. Switch LLM providers via environment variable.

## Endpoints

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| GET | `/health` | None | Server status + provider info |
| POST | `/query` | Bearer | Ask a question, get RAG answer |
| POST | `/reload-docs` | Bearer | Reload docs without restarting |
| GET | `/docs` | None | Swagger UI (auto-generated) |

## Request / Response

### POST `/query`

**Headers:**
```
Authorization: Bearer your_secret_token
Content-Type: application/json
```

**Request:**
```json
{
  "question": "What exercises are good for beginners?"
}
```

**Response:**
```json
{
  "answer": "For beginners, a full body 3x per week program is the best...",
  "sources": [
    "gym_basics.txt (chunk 3)",
    "workouts.txt (chunk 1)",
    "workouts.txt (chunk 7)"
  ],
  "provider_used": "groq",
  "chunks_retrieved": 3
}
```

## Switch LLM Provider (Render)

Change `LLM_PROVIDER` in Render dashboard → **Save Changes** → service restarts automatically.

| Value | Uses |
|-------|------|
| `groq` | Groq API (default, fast & free) |
| `nvidia` | NVIDIA NIM API |
| `azure` | Azure OpenAI |

## Environment Variables

| Variable | Required For | Description |
|----------|-------------|-------------|
| `BEARER_TOKEN` | All | Your secret API token |
| `LLM_PROVIDER` | All | `groq` / `nvidia` / `azure` |
| `GROQ_API_KEY` | groq | Groq API key |
| `GROQ_MODEL` | groq | Default: `llama3-8b-8192` |
| `NVIDIA_API_KEY` | nvidia | NVIDIA NIM API key |
| `NVIDIA_MODEL` | nvidia | Default: `meta/llama-3.1-8b-instruct` |
| `AZURE_OPENAI_API_KEY` | azure | Azure OpenAI key |
| `AZURE_OPENAI_ENDPOINT` | azure | Azure endpoint URL |
| `AZURE_DEPLOYMENT_NAME` | azure | Default: `gpt-4o-mini` |
| `AZURE_API_VERSION` | azure | Default: `2024-02-01` |

## Local Setup

```bash
pip install -r requirements.txt
cp .env.example .env      # fill in your values
python main.py
```

Open http://localhost:8000/docs for Swagger UI.

## Deploy to Render

1. Push this repo to GitHub
2. Create **New Web Service** on [render.com](https://render.com)
3. Connect your GitHub repo
4. **Build Command:** `pip install -r requirements.txt`
5. **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`
6. Add env vars in Render dashboard (mark API keys as Secret)
7. Deploy → get your public URL

## Add Your Own Documents

Drop any `.txt` file into the `docs/` folder and redeploy (or call `POST /reload-docs`).
