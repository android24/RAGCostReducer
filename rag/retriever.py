import math
from dataclasses import dataclass
from typing import List, Tuple

from .config import RetrievalConfig
from .corpus import Chunk, InMemoryCorpus
from .embedder import Embedder
from .index import SklearnIndex, search
from .metrics import Timer


def softmax(x: List[float]) -> List[float]:
    m = max(x)
    ex = [math.exp(v - m) for v in x]
    s = sum(ex)
    return [v / s for v in ex]


def entropy(p: List[float]) -> float:
    eps = 1e-12
    return -sum(v * math.log(v + eps) for v in p)


@dataclass
class Retrieved:
    chunk: Chunk
    score: float


class EarlyExitRetriever:
    def __init__(self, cfg: RetrievalConfig, embedder: Embedder, index: SklearnIndex, corpus: InMemoryCorpus):
        self.cfg = cfg
        self.embedder = embedder
        self.index = index
        self.corpus = corpus

    def retrieve(self, query: str, metrics) -> Tuple[List[Retrieved], str]:
        with Timer() as t:
            q_emb = self.embedder.encode([query])
        metrics.t_embed += t.elapsed

        retrieved: List[Retrieved] = []
        last_best = None
        early_reason = ''
        k_so_far = 0
        did_fallback = False
        low_confidence = False

        while k_so_far < self.cfg.max_k:
            k_next = min(self.cfg.max_k, k_so_far + self.cfg.batch_size)
            with Timer() as t:
                scores, idxs = search(self.index, q_emb, k_next)
            metrics.t_retrieve += t.elapsed

            new_scores = scores[k_so_far:k_next]
            new_idxs = idxs[k_so_far:k_next]
            chunks = self.corpus.get_by_indices(new_idxs)
            for c, s in zip(chunks, new_scores):
                retrieved.append(Retrieved(chunk=c, score=float(s)))

            k_so_far = k_next
            if not retrieved:
                break

            top1 = retrieved[0].score
            top2 = retrieved[1].score if len(retrieved) > 1 else 0.0
            margin = top1 - top2
            metrics.top1_score = top1
            metrics.score_margin = margin

            gain = 0.0 if last_best is None else max(0.0, top1 - last_best)
            last_best = top1

            probs = softmax([r.score for r in retrieved[:min(8, len(retrieved))]])
            H = entropy(probs)

            # 先判断是否 low confidence
            low_confidence = (
                top1 < self.cfg.low_conf_top1_threshold
                or margin < self.cfg.low_conf_margin_threshold
            )

            if k_so_far >= self.cfg.min_k:

                if (
                    self.cfg.enable_fallback
                    and self.cfg.fallback_to_baseline_on_low_confidence
                    and low_confidence
                ):
                    # ❗ fallback: 禁止 early exit
                    if k_so_far < self.cfg.fallback_min_k:
                        did_fallback = True
                        continue
                    else:
                        # fallback 已满足最低要求，允许继续正常判断
                        pass

                # 正常 early-exit
                if top1 >= self.cfg.top1_score_stop and margin >= self.cfg.score_margin_stop:
                     # 如果置信度高，直接停
                    early_reason = 'confident_top1_and_margin'
                    break

                if (
                    k_so_far >= self.cfg.min_k + self.cfg.batch_size
                    and gain <= self.cfg.gain_stop
                    and H <= 1.0
                    and top1 >= 0.55
                ):
                    # 如果这里本来想停，但 query 低置信度，则触发 fallback
                    if (
                        self.cfg.enable_fallback
                        and self.cfg.fallback_to_baseline_on_low_confidence
                        and low_confidence
                    ):
                        did_fallback = True
                        # 扩展到 fallback_min_k
                        if k_so_far < self.cfg.fallback_min_k:
                            continue
                        # 如果已经达到 fallback_min_k，再继续由循环决定是否到 max_k
                    else:
                        early_reason = "low_marginal_gain_low_entropy"
                        break

            # fallback: 如果低置信度且还没达到 fallback_min_k，就继续
            if (
                self.cfg.enable_fallback
                and self.cfg.fallback_to_baseline_on_low_confidence
                and low_confidence
                and k_so_far < self.cfg.fallback_min_k
            ):
                did_fallback = True
                continue        

        metrics.k_used = len(retrieved)
        metrics.early_exit_reason = early_reason or 'max_k_reached'
        metrics.extra["did_fallback"] = did_fallback
        metrics.extra["low_confidence"] = low_confidence
                
        return retrieved, metrics.early_exit_reason
