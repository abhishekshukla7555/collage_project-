"""RAG: document -> chunks -> TF-IDF index -> top-k retrieval (sources ke saath).

TF-IDF keyword + phrase matching par chalta hai. Isme koi bhari model download nahi
hota, to kam RAM wale laptop pe bhi chalta hai. Baad mein embeddings se upgrade ho sakta hai.
"""
import io
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

import config
import db

_index_cache = {"signature": None, "index": None}


# ---------------- ingestion ----------------
def extract_pages(filename: str, data: bytes):
    """File se [(page_number, text), ...] nikalo. PDF aur TXT/MD supported."""
    name = filename.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return [(i + 1, (p.extract_text() or "")) for i, p in enumerate(reader.pages)]
    if name.endswith((".txt", ".md")):
        return [(1, data.decode("utf-8", errors="ignore"))]
    raise ValueError("Sirf PDF, TXT ya MD file upload karo.")


def chunk_text(text: str, size: int = 700, overlap: int = 120):
    """Text ko overlapping chunks mein todta hai (words ki boundary pe)."""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = max(text.rfind("\n", start, end), text.rfind(" ", start, end))
            if cut > start + size // 2:
                end = cut
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def ingest(filename: str, data: bytes, user_id=None, private=False) -> int:
    """File ko knowledge base mein daalo. Kitne chunks bane wo return karta hai.

    private=True: personal document (sirf user_id ko dikhega, college chatbot me nahi aayega)."""
    pages = extract_pages(filename, data)
    all_chunks = []
    for page, text in pages:
        for piece in chunk_text(text):
            all_chunks.append((page, piece))
    if not all_chunks:
        raise ValueError("File mein koi text nahi mila (scanned PDF ho sakta hai).")
    db.add_document(filename, all_chunks, user_id, private=private)
    return len(all_chunks)


# ---------------- retrieval ----------------
class _Index:
    def __init__(self, chunks):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), sublinear_tf=True
        )
        self.matrix = self.vectorizer.fit_transform([c["text"] for c in chunks])

    def search(self, query, k, min_score):
        q = self.vectorizer.transform([query])
        scores = linear_kernel(q, self.matrix).ravel()
        order = scores.argsort()[::-1][:k]
        results = []
        for i in order:
            if scores[i] < min_score:
                continue
            c = self.chunks[i]
            results.append(
                {
                    "text": c["text"],
                    "source": c["filename"],
                    "page": c["page"],
                    "score": round(float(scores[i]), 3),
                }
            )
        return results


def _get_index():
    sig = db.chunks_signature()
    if _index_cache["signature"] != sig:
        chunks = db.all_chunks()
        _index_cache["index"] = _Index(chunks) if chunks else None
        _index_cache["signature"] = sig
    return _index_cache["index"]


def search(query: str, k: int = None, min_score: float = None):
    """Query ke sabse relevant chunks (text, source, page, score) return karta hai."""
    index = _get_index()
    if index is None or not query.strip():
        return []
    return index.search(
        query,
        k or config.RAG_TOP_K,
        config.RAG_MIN_SCORE if min_score is None else min_score,
    )


def personal_context(user_id: int, query: str, doc_id=None):
    """User ke apne documents se context nikalo.

    Chhota document -> poora bhejte hain (summary / "isme kya hai" jaise sawalon ke liye).
    Bada document  -> query ke top chunks (match na mile to document ki shuruaat).
    Return: {"has_docs", "full", "results"}"""
    chunks = db.all_chunks(user_id=user_id, doc_id=doc_id)
    if not chunks:
        return {"has_docs": False, "full": False, "results": []}

    def as_result(c, score=None):
        return {"text": c["text"], "source": c["filename"], "page": c["page"], "score": score}

    if sum(len(c["text"]) for c in chunks) <= config.DOC_FULL_CONTEXT_CHARS:
        return {"has_docs": True, "full": True, "results": [as_result(c) for c in chunks]}

    found = _Index(chunks).search(query, config.DOC_TOP_K, 0.01) if query.strip() else []
    if not found:  # keyword match nahi mila: document ki shuruaat do
        found = [as_result(c) for c in chunks[: config.DOC_TOP_K]]
    return {"has_docs": True, "full": False, "results": found}


def seed_sample_data():
    """Pehli baar app chalne pe sample college info knowledge base mein daalo."""
    if db.list_documents():
        return
    path = config.DATA_DIR / "sample_college_info.txt"
    if path.exists():
        ingest(path.name, path.read_bytes(), None)
