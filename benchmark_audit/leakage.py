"""Leakage check: exact + n-gram overlap ONLY.

An item is flagged as leaked if its normalised text exactly matches a
training-corpus document, or if its word n-gram set overlaps a corpus
document's n-gram set strongly (Jaccard >= threshold).

Scope limit, stated plainly: this does NOT detect paraphrases. A rewritten
item that shares few word sequences with the corpus will not be flagged,
and this module never claims otherwise.
"""
import re

NGRAM_N = 5
NGRAM_THRESHOLD = 0.50


def normalize(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def ngrams(text, n=NGRAM_N):
    tokens = normalize(text).split()
    if len(tokens) < n:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def jaccard(a, b):
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def check_leakage(items, corpus, n=NGRAM_N, threshold=NGRAM_THRESHOLD):
    """items / corpus: lists of dicts with 'id' and 'text' (items may use
    'prompt' instead of 'text'). Returns one result per item."""
    docs = []
    for doc in corpus:
        text = doc.get("text", "")
        docs.append((doc["id"], normalize(text), ngrams(text, n)))
    results = []
    for item in items:
        text = item.get("text", item.get("prompt", ""))
        norm = normalize(text)
        grams = ngrams(text, n)
        best_id, best_score, method = None, 0.0, None
        for doc_id, doc_norm, doc_grams in docs:
            if norm == doc_norm:
                best_id, best_score, method = doc_id, 1.0, "exact"
                break
            score = jaccard(grams, doc_grams)
            if score > best_score:
                best_id, best_score, method = doc_id, score, "ngram"
        leaked = method == "exact" or (method == "ngram" and best_score >= threshold)
        results.append(
            {
                "item_id": item["id"],
                "leaked": leaked,
                "method": method if leaked else None,
                "max_overlap": round(best_score, 6),
                "matched_doc": best_id if leaked else None,
            }
        )
    return results
