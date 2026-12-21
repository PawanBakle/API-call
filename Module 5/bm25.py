import math
from collections import Counter

class SimpleBM25:
    def __init__(self, k1=1.2, b=0.75):
        self.k1 = k1
        self.b = b
        self.chunks: list[str] = []
        self.doc_freqs: list[Counter] = []   # per-chunk term counts
        self.doc_lens: list[int] = []        # per-chunk token count
        self.avg_dl = 0
        self.N = 0                            # total chunks
        self.df: Counter = Counter()          # how many chunks contain each term

    def _tokenize(self, text: str) -> list[str]:
        return text.lower().split()

    def index(self, chunks: list[str]):
        self.chunks = chunks
        self.N = len(chunks)
        for chunk in chunks:
            tokens = self._tokenize(chunk)
            self.doc_freqs.append(Counter(tokens))
            self.doc_lens.append(len(tokens))
            for term in set(tokens):
                self.df[term] += 1
        self.avg_dl = sum(self.doc_lens) / self.N if self.N else 0

    def _idf(self, term: str) -> float:
        n = self.df.get(term, 0)
        return math.log(1 + (self.N - n + 0.5) / (n + 0.5))

    def search(self, query: str, k: int = 3) -> list[tuple[str, float]]:
        query_terms = self._tokenize(query)
        scores = [0.0] * self.N

        for term in query_terms:
            idf = self._idf(term)
            for i in range(self.N):
                tf = self.doc_freqs[i].get(term, 0)
                if tf == 0:
                    continue
                dl = self.doc_lens[i]
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * dl / self.avg_dl)
                scores[i] += idf * numerator / denominator

        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        return [(f"chunk_{i}", s) for i, s in ranked[:k] if s > 0]   