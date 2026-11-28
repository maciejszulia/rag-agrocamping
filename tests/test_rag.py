#!/usr/bin/env python3
"""Self-check for the RAG core. Run: python3 -I tests/test_rag.py"""
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from rag.chunk import chunks
from rag.embed import TfIdf
from rag.store import Store

# 1. chunking: 400-char windows, 80-char overlap
parts = chunks("abcdefghij" * 100, size=400, overlap=80)  # 1000 chars
assert [len(p) for p in parts] == [400, 400, 360], [len(p) for p in parts]
assert parts[1][:80] == parts[0][-80:], "overlap missing"
assert chunks("") == []
assert chunks("krótki tekst") == ["krótki tekst"]

# 2. L2 normalisation of query vectors
tfidf = TfIdf().fit(["recepcja kempingu", "domki i cennik", "pole namiotowe"])
vec = tfidf.transform("recepcja kempingu")
assert abs(np.linalg.norm(vec) - 1.0) < 1e-6, np.linalg.norm(vec)

# 3. SQLite round trip (write, then read back in insertion order)
with tempfile.TemporaryDirectory() as tmp:
    store = Store(Path(tmp) / "test.sqlite")
    docs = [
        ("faq.md", "Recepcja kempingu jest otwarta od 8:00 do 22:00."),
        ("cennik.md", "Domek dwuosobowy kosztuje 250 zł za dobę."),
    ]
    # Same flow as rag.api: fit on the chunk texts read back from the store.
    tfidf = TfIdf().fit(text for _, text in docs)
    store.add(docs, [tfidf.transform(text) for _, text in docs])
    assert store.texts() == docs, store.texts()
    # re-ingest replaces chunks instead of duplicating them
    store.add(docs, [tfidf.transform(text) for _, text in docs])
    assert len(store.texts()) == 2

    # 4. search returns the right chunk for a known query
    hits = store.search(tfidf.transform("ile kosztuje domek"), k=2)
    assert hits[0][2] == "cennik.md", hits
    assert hits[0][0] > hits[1][0], hits

    # exact wording hits its own chunk with cosine ~= 1.0 (proves vector read-back)
    exact = store.search(tfidf.transform("Domek dwuosobowy kosztuje 250 zł za dobę."), k=1)
    assert exact[0][2] == "cennik.md"
    assert abs(exact[0][0] - 1.0) < 1e-6, exact[0][0]
    store.close()

print("OK: chunking, L2 norm, SQLite round trip, search")
