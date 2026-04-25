from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

@dataclass
class SklearnIndex:
    embeddings: np.ndarray
    ids: List[str]


def build_index(embeddings: np.ndarray, ids: List[str]) -> SklearnIndex:
    return SklearnIndex(embeddings=embeddings, ids=ids)


def search(index: SklearnIndex, q: np.ndarray, k: int) -> Tuple[List[float], List[int]]:
    sims = cosine_similarity(q, index.embeddings)[0]
    k = min(k, len(sims))
    idxs = np.argsort(-sims)[:k]
    scores = sims[idxs]
    return scores.tolist(), idxs.tolist()
