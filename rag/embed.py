"""TF-IDF vectors with numpy only (no ML model, no network)."""
import re

import numpy as np

_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)


class TfIdf:
    """Build a token vocabulary from documents, then map text to an L2-normalised vector."""

    def __init__(self):
        self.vocab = {}          # token -> column index
        self.idf = np.zeros(0)

    def fit(self, docs):
        df = {}
        n = 0
        for doc in docs:
            n += 1
            for token in set(_TOKEN.findall(doc.lower())):
                df[token] = df.get(token, 0) + 1
        tokens = sorted(df)
        self.vocab = {t: i for i, t in enumerate(tokens)}
        # Smoothed IDF; keeps every known token above zero.
        self.idf = np.array([np.log((1 + n) / (1 + df[t])) + 1.0 for t in tokens])
        return self

    def transform(self, text):
        vec = np.zeros(len(self.vocab))
        for token in _TOKEN.findall(text.lower()):
            i = self.vocab.get(token)
            if i is not None:
                vec[i] += self.idf[i]
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec
