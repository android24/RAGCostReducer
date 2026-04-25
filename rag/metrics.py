import time
from dataclasses import dataclass, field
from typing import Any, Dict

class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.elapsed = time.perf_counter() - self.t0

@dataclass
class RAGMetrics:
    t_embed: float = 0.0
    t_retrieve: float = 0.0
    t_build_context: float = 0.0
    t_generate: float = 0.0

    k_used: int = 0
    early_exit_reason: str = ''
    top1_score: float = 0.0
    score_margin: float = 0.0

    prompt_tokens: int = 0
    evidence_tokens: int = 0
    output_tokens: int = 0

    extra: Dict[str, Any] = field(default_factory=dict)

    def total_latency(self) -> float:
        return self.t_embed + self.t_retrieve + self.t_build_context + self.t_generate

    def to_dict(self) -> Dict[str, Any]:
        return {
            't_embed': self.t_embed,
            't_retrieve': self.t_retrieve,
            't_build_context': self.t_build_context,
            't_generate': self.t_generate,
            'total_latency': self.total_latency(),
            'k_used': self.k_used,
            'early_exit_reason': self.early_exit_reason,
            'top1_score': self.top1_score,
            'score_margin': self.score_margin,
            'prompt_tokens': self.prompt_tokens,
            'evidence_tokens': self.evidence_tokens,
            'output_tokens': self.output_tokens,
            'extra': self.extra,
        }
