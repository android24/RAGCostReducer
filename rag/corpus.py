from dataclasses import dataclass
from typing import Dict, List

@dataclass
class Chunk:
    chunk_id: str
    text: str
    meta: Dict

class InMemoryCorpus:
    def __init__(self, chunks: List[Chunk]):
        self.chunks = chunks

    def get_by_indices(self, indices: List[int]) -> List[Chunk]:
        return [self.chunks[i] for i in indices]
