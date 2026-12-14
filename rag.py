"""Project 4: Corporate HR, Compensation & Benefits Policy Assistant (RAG).

Pipeline: PDF -> page text -> overlapping chunks -> embeddings -> persistent ChromaDB
-> retrieve top-k chunks -> grounded answer (LLM if API key set, else extractive) -> sources.
"""
import json
import os
import re
import sys
import urllib.request

import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv
from pypdf import PdfReader

load_dotenv()

PDF_PATH = os.getenv("PDF_PATH", "data/handbook.pdf")
DB_DIR = os.getenv("CHROMA_DIR", "chroma_db")
COLLECTION = "hr_handbook"
CHUNK_SIZE = 600      # characters
CHUNK_OVERLAP = 120   # characters
TOP_K = 4
NOT_FOUND = "[not found]"

STOPWORDS = set("""a an the is are was were be been of for to in on at by with and or what which
who whom how many much this that these those do does did any all from as it its their there
within after before must into per about under over your you our we they them than then
employee employees novapay""".split())

_embed_fn = embedding_functions.DefaultEmbeddingFunction()  # all-MiniLM-L6-v2 (local ONNX)


# ---------------- 1. PDF ingestion ----------------
def load_pdf(path=PDF_PATH):
    pages = []
    for i, page in enumerate(PdfReader(path).pages, start=1):
        text = page.extract_text() or ""
        # drop repeated header/footer lines
        lines = [l for l in text.splitlines()
                 if not l.startswith("NovaPay Global Human Resources, Compensation & Benefits Manual - Official")
                 and "Confidential Assessment Corpus" not in l
                 and not l.startswith("Document Page") and not set(l.strip()) <= {"="}]
        pages.append((i, re.sub(r"\s+", " ", " ".join(lines)).strip()))
    return pages


# ---------------- 2. Chunking ----------------
def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):  # end on a word boundary
            sp = text.rfind(" ", start, end)
            if sp > start + size // 2:
                end = sp
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


# ---------------- 3+4. Embeddings + ChromaDB (persistent) ----------------
def get_collection():
    client = chromadb.PersistentClient(path=DB_DIR)
    col = client.get_or_create_collection(COLLECTION, embedding_function=_embed_fn,
                                          metadata={"hnsw:space": "cosine"})
    if col.count() == 0:  # build once; afterwards it is reloaded from disk
        ids, docs, metas = [], [], []
        for page, text in load_pdf():
            for j, ch in enumerate(chunk_text(text)):
                ids.append(f"p{page}_c{j}")
                docs.append(ch)
                metas.append({"page": page, "chunk": j})
        col.add(ids=ids, documents=docs, metadatas=metas)
        print(f"[ingest] stored {len(ids)} chunks in {DB_DIR}", file=sys.stderr)
    return col


def retrieve(question, k=TOP_K):
    res = get_collection().query(query_texts=[question], n_results=k)
    return [{"id": i, "text": d, "page": m["page"], "distance": dist}
            for i, d, m, dist in zip(res["ids"][0], res["documents"][0],
                                     res["metadatas"][0], res["distances"][0])]


# ---------------- 5+6. Grounded generation ----------------
def _terms(s):
    return {w for w in re.findall(r"[a-z0-9]+", s.lower().replace("-", " "))
            if w not in STOPWORDS and len(w) > 1}


def _llm_answer(question, hits):
    """Optional: OpenAI-compatible chat API, configured only through env vars."""
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        return None
    ctx = "\n\n".join(f"[{h['id']} | page {h['page']}]\n{h['text']}" for h in hits)
    prompt = ("Answer ONLY from the context below. If the context does not contain the answer, "
              f"reply exactly {NOT_FOUND}. Be concise.\n\nContext:\n{ctx}\n\nQuestion: {question}")
    body = json.dumps({"model": os.getenv("LLM_MODEL", "gpt-4o-mini"), "temperature": 0,
                       "messages": [{"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1") + "/chat/completions",
                                 data=body, headers={"Authorization": f"Bearer {key}",
                                                     "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)["choices"][0]["message"]["content"].strip()


def _extractive_answer(question, hits):
    """No-LLM mode: return the best-matching sentences from retrieved chunks only."""
    q = _terms(question)
    scored = []
    for h in hits:
        for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z])", h["text"]):
            if "Compliance Note" in sent or "must verify the numerical" in sent:
                continue
            overlap = len(q & _terms(sent)) / max(len(q), 1)  # score incl. section title
            sent = re.sub(r"^.*?SECTION [\d.]+: [A-Z0-9&,()' -]+? (?=[A-Z][a-z])", "", sent)
            scored.append((overlap, sent.strip(), h))
    scored.sort(key=lambda x: -x[0])
    if not scored or scored[0][0] < 0.35:  # weak lexical support -> not in the PDF
        return NOT_FOUND, []
    best_hit = scored[0][2]
    sents = [s for sc, s, h in scored if h["id"] == best_hit["id"] and sc >= 0.2][:3]
    # keep original order
    sents.sort(key=best_hit["text"].find)
    return " ".join(sents), [best_hit]


def answer(question: str) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}"""
    hits = retrieve(question)
    hits = [h for h in hits if h["distance"] < 0.75] or []
    if not hits:
        return {"answer": NOT_FOUND, "sources": []}
    text, used = _extractive_answer(question, hits)
    if text == NOT_FOUND:
        return {"answer": NOT_FOUND, "sources": []}
    llm = _llm_answer(question, used)
    if llm is not None:
        text = llm
        if text.strip() == NOT_FOUND:
            return {"answer": NOT_FOUND, "sources": []}
    return {"answer": text, "sources": [f"page {h['page']} ({h['id']})" for h in used]}


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(json.dumps(answer(" ".join(sys.argv[1:])), indent=2))
