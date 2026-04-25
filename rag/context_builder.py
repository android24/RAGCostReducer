import re
from typing import List, Tuple
import numpy as np

from .config import ContextBudgetConfig, RetrievalConfig
from .embedder import Embedder
from .retriever import Retrieved
from .metrics import Timer

_SENT_SPLIT = re.compile(r'(?<=[.!?])\s+')


def split_sentences(text: str) -> List[str]:
    parts = _SENT_SPLIT.split(text.strip())
    return [p.strip() for p in parts if len(p.strip()) >= 15]


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


class SimpleTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False):
        return re.findall(r"\w+|[^\w\s]", text)


class TokenBudgetContextBuilder:
    """
    Build clean context under a token budget.
    Differences from old version:
    - returns plain context text without [1], [2], (cid)
    - keeps a separate debug context if needed
    """
    def __init__(self, cfg: ContextBudgetConfig, r_cfg: RetrievalConfig, embedder: Embedder, tokenizer=None):
        self.cfg = cfg
        self.r_cfg = r_cfg
        self.embedder = embedder
        self.tokenizer = tokenizer or SimpleTokenizer()

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def lexical_overlap(self, query: str, sent: str) -> float:
        q = set(re.findall(r"[a-zA-Z0-9]+", query.lower()))
        s = set(re.findall(r"[a-zA-Z0-9]+", sent.lower()))
        return 0.0 if not q else len(q & s) / max(1, len(q))

    def build(self, query: str, retrieved: List[Retrieved], metrics) -> Tuple[str, int]:
        with Timer() as t:
            candidates = []
            for r in retrieved:
                for sent in split_sentences(r.chunk.text):
                    candidates.append((sent, r.score, r.chunk.chunk_id))

            candidates = candidates[:300]

            if not candidates:
                metrics.t_build_context += t.elapsed
                metrics.evidence_tokens = 0
                metrics.extra["debug_context"] = ""
                return "", 0

            q_emb = self.embedder.encode([query])[0]
            sents = [x[0] for x in candidates]
            sent_embs = self.embedder.encode(sents)

            scored = []
            for (sent, r_score, cid), emb in zip(candidates, sent_embs):
                sem = cosine_sim(q_emb, emb)
                lex = self.lexical_overlap(query, sent)
                score = (0.7 * sem + 0.3 * lex) * (1.0 + 0.5 * r_score)
                scored.append((sent, score, emb, cid))

            scored.sort(key=lambda x: x[1], reverse=True)

            selected_sentences = []
            selected_embs = []
            debug_lines = []
            used_tokens = 0

            for sent, base_score, emb, cid in scored:
                if len(selected_sentences) >= self.cfg.max_sentences:
                    break

                sent_tokens = self.count_tokens(sent)
                if used_tokens + sent_tokens > self.cfg.evidence_budget_tokens:
                    continue

                redundant = False
                for e2 in selected_embs[-20:]:
                    if cosine_sim(emb, e2) >= self.cfg.redundancy_cosine_threshold:
                        redundant = True
                        break
                if redundant:
                    continue

                max_sim = max((cosine_sim(emb, e2) for e2 in selected_embs[-20:]), default=0.0)
                mmr_score = self.r_cfg.diversity_lambda * base_score - (1 - self.r_cfg.diversity_lambda) * max_sim
                if mmr_score < 0:
                    continue

                selected_sentences.append(sent)
                selected_embs.append(emb)
                debug_lines.append(f"({cid}) {sent}")
                used_tokens += sent_tokens

            # 给模型的 context：纯文本，不带编号
            clean_context = "\n".join(selected_sentences)

            # 给调试用的 context：保留 cid，但不喂给模型
            debug_context = "\n".join(debug_lines)

        metrics.t_build_context += t.elapsed
        metrics.evidence_tokens = used_tokens
        metrics.extra["debug_context"] = debug_context
        return clean_context, used_tokens
