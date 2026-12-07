from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions

from llm_client import call_llm

POLICIES_DIR = Path("data/policies")
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
FALLBACK_ANSWER = "I don't have enough information to answer that."


def chunk_text(text, size=400, overlap=60):
    if not text:
        return []
    step = size - overlap
    if step <= 0:
        raise ValueError("size must be greater than overlap")
    chunks = []
    start = 0
    while start + overlap < len(text):
        chunks.append(text[start : start + size])
        start += step
    if not chunks:
        chunks.append(text[:size])
    return chunks


def get_embedding_function(model_name=DEFAULT_EMBEDDING_MODEL):
    return embedding_functions.SentenceTransformerEmbeddingFunction(model_name=model_name)


def build_policy_collection(
    policies_dir=POLICIES_DIR,
    size=400,
    overlap=60,
    collection_name=None,
    embedding_fn=None,
):
    client = chromadb.Client()
    name = collection_name or f"tataplay_policies_{size}_{overlap}"
    try:
        client.delete_collection(name=name)
    except Exception:
        pass

    ef = embedding_fn or get_embedding_function()
    collection = client.create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=ef,
    )

    ids, docs, metas = [], [], []
    chunk_counts = {}
    for path in sorted(policies_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8").strip()
        chunks = chunk_text(text, size=size, overlap=overlap)
        chunk_counts[path.name] = len(chunks)
        for idx, chunk in enumerate(chunks):
            ids.append(f"{path.name}::chunk_{idx}")
            docs.append(chunk)
            metas.append({"source": path.name, "chunk": idx})

    collection.add(ids=ids, documents=docs, metadatas=metas)
    return collection, chunk_counts


def retrieve(collection, query, k=3):
    res = collection.query(
        query_texts=[query],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    results = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        results.append({
            "source": meta["source"],
            "chunk": int(meta["chunk"]),
            "similarity": float(1.0 - dist),
            "text": doc,
        })
    return results


def answer(question, collection, threshold, k=3, grounded=True):
    hits = retrieve(collection, question, k=k)
    top_sim = hits[0]["similarity"] if hits else -1.0
    if grounded and top_sim < threshold:
        return FALLBACK_ANSWER, [], hits

    ctx_block = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
    user_msg = f"CONTEXT:\n{ctx_block}\nQUESTION:\n{question}"
    if grounded:
        system_msg = (
            "POLICY ASSISTANT. Answer the subscriber's question accurately using only the context below. "
            "If the context does not contain enough information, respond that you do not have enough information."
        )
    else:
        system_msg = "POLICY ASSISTANT. Answer the question."

    reply = call_llm([
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ])
    sources = list(dict.fromkeys(h["source"] for h in hits))
    return reply, sources, hits
