"""Retrieval kebijakan dengan BM25 (keyword search).

Sengaja sederhana dan tanpa dependensi berat. Untuk production: hybrid search
(BM25 + vector, mis. pgvector atau Azure AI Search) dan reranker.
"""
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

STOP = set("yang dan di ke dari untuk dengan atau pada ini itu apa berapa bagaimana kapan saya bisa boleh ya".split())
SYN = {"telat": "keterlambatan denda", "nunggak": "tunggak", "cicilan": "angsuran",
       "lunas": "pelunasan", "keringanan": "restrukturisasi", "otp": "otp pin password"}


def _tokens(text: str, expand: bool = False) -> list[str]:
    words = [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]
    if expand:
        words += [s for w in words for s in SYN.get(w, "").split()]
    return words


class PolicyIndex:
    def __init__(self, path: Path):
        self.chunks: list[tuple[str, str]] = []
        section = "Umum"
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("## "):
                section = line[3:]
            elif line and not line.startswith("#"):
                self.chunks.append((section, line))
        self.bm25 = BM25Okapi([_tokens(f"{s} {t}") for s, t in self.chunks])

    def search(self, query: str, k: int = 3) -> list[tuple[str, str]]:
        scores = self.bm25.get_scores(_tokens(query, expand=True))
        best = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [self.chunks[i] for i in best if scores[i] > 0]
