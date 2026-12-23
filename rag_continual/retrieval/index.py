"""Ba cách tìm đúng mapping trong KB khi truy vấn chỉ là phần code phía trước lời gọi.

doc    nhúng thẻ KB bằng MiniLM, so với đoạn code (cách RAG thông thường)
knn    so đoạn code với các đoạn đứng trước lời gọi đã biết (O/U ngoài tập test), bỏ phiếu theo mapping
draft  cho model viết nháp, tra tên API trong nháp vào KB (không cần độ tương đồng)
"""
from pathlib import Path

import numpy as np

from common import mappings
from evaluation.score import calls_in_completion

_SNAP = Path.home() / ".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots"
# Dùng bản đã có trong máy; máy khác (Kaggle) thì tải từ Hugging Face.
MINILM = str(next(_SNAP.iterdir())) if _SNAP.is_dir() else "sentence-transformers/all-MiniLM-L6-v2"
NEAR_DUP = 0.9


def tail(code, n=1200):
    return code[-n:]


class DocIndex:
    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(MINILM, device="cpu")
        self.ids = list(mappings())
        text = []
        for i in self.ids:
            s = mappings()[i]["seed"]
            text.append(f"{s['deprecated_api']} is deprecated, use {s['replacement_api']}")
        self.emb = self.model.encode(text, normalize_embeddings=True)

    def rank(self, rows):
        q = self.model.encode([tail(r["prefix"]) for r in rows], normalize_embeddings=True, batch_size=32)
        out = []
        for r, s in zip(rows, q @ self.emb.T):
            out.append([self.ids[j] for j in np.argsort(-s) if mappings()[self.ids[j]]["library"] == r["lib"]])
        return out


class KnnIndex:
    def __init__(self, examples, k=15):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.examples, self.k = examples, k
        self.vec = TfidfVectorizer(token_pattern=r"[A-Za-z_]\w+", sublinear_tf=True, ngram_range=(1, 2), min_df=2)
        self.x = self.vec.fit_transform([tail(e["prefix"]) for e in examples])
        self.lib = np.array([e["lib"] for e in examples])

    def rank(self, rows):
        sims = (self.vec.transform([tail(r["prefix"]) for r in rows]) @ self.x.T).toarray()
        out = []
        for r, s in zip(rows, sims):
            s = np.where((self.lib == r["lib"]) & (s < NEAR_DUP), s, -1)
            votes = {}
            for j in np.argsort(-s)[: self.k]:
                if s[j] > 0:
                    m = self.examples[j]["mapping_id"]
                    votes[m] = votes.get(m, 0) + s[j]
            rest = [i for i, m in mappings().items() if m["library"] == r["lib"] and i not in votes]
            out.append(sorted(votes, key=votes.get, reverse=True) + rest)
        return out


def draft_lookup(gen, row):
    """Các mapping có API cũ hoặc mới xuất hiện trong bản nháp, theo thứ tự xuất hiện."""
    names = {}
    for i, m in mappings().items():
        if m["library"] == row["lib"]:
            for side in ("deprecated_api", "replacement_api"):
                names.setdefault(m["seed"][side], []).append(i)
    found = []
    for api, _ in calls_in_completion(row, gen, list(names)):
        found += [i for i in names[api] if i not in found]
    return found
