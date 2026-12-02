import json
import math
import os
import re
import urllib.request
from collections import Counter
from typing import Dict, List, Tuple


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "what",
    "which", "with",
}

DEFAULT_SAMPLE_DOCS = {
    "mcp_overview.md": (
        "Model Context Protocol (MCP) is an open protocol that standardizes how AI "
        "applications connect to external tools, APIs, and local data sources over JSON-RPC 2.0."
    ),
    "rag_architecture.md": (
        "Retrieval-Augmented Generation (RAG) indexes documents into chunks, retrieves the "
        "most relevant passages for a user query using similarity scoring, and grounds LLM "
        "answers in those retrieved sources."
    ),
}


def tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if t not in STOPWORDS]


def chunk_text(text: str, chunk_size: int = 450, overlap: int = 80) -> List[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]
    chunks = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        chunks.append(cleaned[start:end].strip())
        if end == len(cleaned):
            break
        start = max(0, end - overlap)
    return chunks


class LocalTFIDFIndex:
    """Zero-dependency local document chunker and TF-IDF cosine retriever."""

    def __init__(self, docs_dir: str = "docs"):
        self.docs_dir = docs_dir
        self.chunks: List[Dict[str, str]] = []
        self.tf_vectors: List[Dict[str, float]] = []
        self.idf: Dict[str, float] = {}
        self.load_documents()

    def load_documents(self) -> None:
        raw_docs: List[Tuple[str, str]] = []
        if os.path.isdir(self.docs_dir):
            for fname in sorted(os.listdir(self.docs_dir)):
                if fname.lower().endswith((".md", ".txt")):
                    fpath = os.path.join(self.docs_dir, fname)
                    if os.path.isfile(fpath):
                        with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                            raw_docs.append((fname, f.read()))

        if not raw_docs:
            raw_docs = list(DEFAULT_SAMPLE_DOCS.items())

        self.chunks = []
        for source, content in raw_docs:
            for idx, ch in enumerate(chunk_text(content), start=1):
                self.chunks.append({"source": source, "chunk_id": str(idx), "text": ch})

        doc_freq: Counter = Counter()
        tokenized_chunks = []
        for ch in self.chunks:
            toks = tokenize(ch["text"])
            tokenized_chunks.append(toks)
            doc_freq.update(set(toks))

        total = max(len(self.chunks), 1)
        self.idf = {
            term: math.log((total + 1) / (df + 1)) + 1.0
            for term, df in doc_freq.items()
        }

        self.tf_vectors = []
        for toks in tokenized_chunks:
            counts = Counter(toks)
            length = max(len(toks), 1)
            vec = {term: (cnt / length) * self.idf.get(term, 1.0) for term, cnt in counts.items()}
            self.tf_vectors.append(vec)

    def search(self, query: str, top_k: int = 3) -> List[Dict[str, object]]:
        q_toks = tokenize(query)
        if not q_toks or not self.chunks:
            return []

        q_counts = Counter(q_toks)
        q_len = max(len(q_toks), 1)
        q_vec = {term: (cnt / q_len) * self.idf.get(term, 1.0) for term, cnt in q_counts.items()}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        scored = []
        for idx, d_vec in enumerate(self.tf_vectors):
            dot = sum(q_vec[t] * d_vec.get(t, 0.0) for t in q_vec)
            d_norm = math.sqrt(sum(v * v for v in d_vec.values())) or 1.0
            score = dot / (q_norm * d_norm)
            if score > 0:
                scored.append({
                    "score": round(score, 4),
                    "source": self.chunks[idx]["source"],
                    "text": self.chunks[idx]["text"],
                })

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]


def synthesize_with_llm(query: str, contexts: List[Dict[str, object]]) -> str:
    """Optionally call Groq/OpenAI compatible chat API if API key env var is set."""
    api_key = os.environ.get("GROQ_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return ""

    base_url = (
        "https://api.groq.com/openai/v1/chat/completions"
        if os.environ.get("GROQ_API_KEY")
        else "https://api.openai.com/v1/chat/completions"
    )
    model = os.environ.get("RAG_MODEL") or (
        "llama-3.3-70b-versatile" if os.environ.get("GROQ_API_KEY") else "gpt-4o-mini"
    )

    context_block = "\n\n".join(f"[{c['source']}] {c['text']}" for c in contexts)
    payload = json.dumps({
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "Answer the user question concisely using only the provided context.",
            },
            {
                "role": "user",
                "content": f"Context:\n{context_block}\n\nQuestion: {query}",
            },
        ],
        "temperature": 0.2,
    }).encode("utf-8")

    req = urllib.request.Request(
        base_url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key.strip()}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data["choices"][0]["message"]["content"].strip()


def query_rag(query: str, docs_dir: str = "docs", top_k: int = 3) -> Dict[str, object]:
    index = LocalTFIDFIndex(docs_dir=docs_dir)
    matches = index.search(query, top_k=top_k)

    if not matches:
        return {
            "query": query,
            "answer": "No matching passages found in local documents.",
            "sources": [],
        }

    llm_answer = ""
    try:
        llm_answer = synthesize_with_llm(query, matches)
    except Exception:
        llm_answer = ""

    answer = llm_answer or " ".join(str(m["text"]) for m in matches)
    return {
        "query": query,
        "answer": answer,
        "sources": matches,
    }
