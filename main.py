import os
import json
import numpy as np
from pathlib import Path
from typing import List

import faiss
import uvicorn
from fastapi import FastAPI, HTTPException, Security, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from openai import AzureOpenAI, OpenAI
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="Simple RAG API", version="1.0.0")
security = HTTPBearer()

# Embedding model — loaded once (model already cached from build step, so fast)
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# In-memory state
chunks: List[str] = []
chunk_sources: List[str] = []
faiss_index = None


# ---------------------------------------------------------------------------
# Load pre-built index from disk (built by build_index.py at deploy time)
# ---------------------------------------------------------------------------
def load_index():
    global chunks, chunk_sources, faiss_index

    idx_path = Path("index/faiss.index")
    meta_path = Path("index/chunks.json")

    if not idx_path.exists() or not meta_path.exists():
        print("[RAG] WARNING: No pre-built index found. Run build_index.py first.")
        return

    faiss_index = faiss.read_index(str(idx_path))
    with open(meta_path, encoding="utf-8") as f:
        data = json.load(f)

    chunks = data["chunks"]
    chunk_sources = data["sources"]
    print(f"[RAG] Loaded {len(chunks)} chunks from pre-built index.")


@app.on_event("startup")
def on_startup():
    load_index()


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------
def verify_token(credentials: HTTPAuthorizationCredentials = Security(security)):
    expected = os.getenv("BEARER_TOKEN", "")
    if not expected:
        raise HTTPException(status_code=500, detail="BEARER_TOKEN not set on server.")
    if credentials.credentials != expected:
        raise HTTPException(status_code=401, detail="Invalid bearer token.")
    return credentials.credentials


# ---------------------------------------------------------------------------
# LLM — reads LLM_PROVIDER on every call so you can change it in Render
# ---------------------------------------------------------------------------
def call_llm(prompt: str) -> str:
    provider = os.getenv("LLM_PROVIDER", "groq").lower().strip()

    if provider == "groq":
        client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        resp = client.chat.completions.create(
            model=os.getenv("GROQ_MODEL", "llama3-8b-8192"),
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
        )
        return resp.choices[0].message.content

    elif provider == "nvidia":
        client = OpenAI(
            base_url="https://integrate.api.nvidia.com/v1",
            api_key=os.getenv("NVIDIA_API_KEY"),
        )
        resp = client.chat.completions.create(
            model=os.getenv("NVIDIA_MODEL", "meta/llama-3.1-8b-instruct"),
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
        )
        return resp.choices[0].message.content

    elif provider == "azure":
        client = AzureOpenAI(
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            api_version=os.getenv("AZURE_API_VERSION", "2024-02-01"),
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT", ""),
        )
        resp = client.chat.completions.create(
            model=os.getenv("AZURE_DEPLOYMENT_NAME", "gpt-4o-mini"),
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
        )
        return resp.choices[0].message.content

    else:
        raise HTTPException(
            status_code=500,
            detail=f"Unknown LLM_PROVIDER '{provider}'. Use: groq | nvidia | azure",
        )


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class QueryRequest(BaseModel):
    question: str

class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    provider_used: str
    chunks_retrieved: int


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    return {
        "status": "ok",
        "chunks_loaded": len(chunks),
        "provider": os.getenv("LLM_PROVIDER", "groq"),
    }


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest, _token: str = Depends(verify_token)):
    """
    Ask a question. Returns an answer grounded in the docs.

    **Auth:** `Authorization: Bearer <your_token>`
    """
    if faiss_index is None or not chunks:
        raise HTTPException(status_code=503, detail="Index not loaded. Check build logs.")

    # Embed question
    q_emb = embedder.encode([req.question], convert_to_numpy=True)
    q_emb = q_emb / np.linalg.norm(q_emb, axis=1, keepdims=True)

    # Retrieve top-3 chunks
    k = min(3, len(chunks))
    _, indices = faiss_index.search(q_emb.astype(np.float32), k)

    retrieved_chunks = [chunks[i] for i in indices[0]]
    retrieved_sources = [chunk_sources[i] for i in indices[0]]

    context = "\n\n".join(retrieved_chunks)
    prompt = f"""You are a helpful assistant. Answer using ONLY the context below.
If the answer is not in the context, say "I don't have information about that."

Context:
{context}

Question: {req.question}

Answer:"""

    answer = call_llm(prompt)
    provider = os.getenv("LLM_PROVIDER", "groq")

    return QueryResponse(
        answer=answer,
        sources=retrieved_sources,
        provider_used=provider,
        chunks_retrieved=k,
    )


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", 8000)))
