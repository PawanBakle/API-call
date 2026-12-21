import numpy as np
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class VectorRecord:
    id: str
    vector: np.ndarray
    text: str
    metadata: dict = field(default_factory=dict)

class SimpleVectorDB:
    def __init__(self):
        self.records: list[VectorRecord] = []

    def insert(self, chunk_id: str, embedding: list[float], text: str, metadata: dict = None):
        self.records.append(VectorRecord(
            id=chunk_id,
            vector=np.array(embedding, dtype=np.float32),
            text=text,
            metadata=metadata or {}
        ))

    def search(self, query_embedding: list[float], k: int = 3) -> list[tuple[str, float, str]]:
        q = np.array(query_embedding, dtype=np.float32)
        q_norm = np.linalg.norm(q)
        if q_norm == 0:
            return []

        scored = []
        for rec in self.records:
            rec_norm = np.linalg.norm(rec.vector)
            if rec_norm == 0:
                continue
            # cosine similarity = dot / (|a| * |b|)
            sim = np.dot(q, rec.vector) / (q_norm * rec_norm)
            scored.append((rec.id, sim, rec.text))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]   