"""
Run once at build time to create the FAISS index from docs/.
Saves index/faiss.index and index/chunks.json for fast startup.
"""
import json
import numpy as np
from pathlib import Path
import faiss
from sentence_transformers import SentenceTransformer

embedder = SentenceTransformer("all-MiniLM-L6-v2")

docs_dir = Path("docs")
all_chunks, all_sources = [], []

for txt_file in sorted(docs_dir.glob("*.txt")):
    text = txt_file.read_text(encoding="utf-8")
    paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 20]
    for i, para in enumerate(paragraphs):
        all_chunks.append(para)
        all_sources.append(f"{txt_file.name} (chunk {i + 1})")

print(f"Indexing {len(all_chunks)} chunks from {len(list(docs_dir.glob('*.txt')))} files...")

embeddings = embedder.encode(all_chunks, convert_to_numpy=True, show_progress_bar=True)
embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

dim = embeddings.shape[1]
idx = faiss.IndexFlatIP(dim)
idx.add(embeddings.astype(np.float32))

Path("index").mkdir(exist_ok=True)
faiss.write_index(idx, "index/faiss.index")
with open("index/chunks.json", "w", encoding="utf-8") as f:
    json.dump({"chunks": all_chunks, "sources": all_sources}, f)

print(f"Done. Saved {len(all_chunks)} chunks to index/")
