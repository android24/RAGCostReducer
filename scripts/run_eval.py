import argparse
import json
import os
import pickle
import re
from statistics import mean
from collections import Counter

from tqdm import tqdm

from rag.config import RAGConfig, RetrievalConfig, ContextBudgetConfig
from rag.context_builder import TokenBudgetContextBuilder, SimpleTokenizer
from rag.embedder import Embedder
from rag.generator import MockGenerator, HFSeq2SeqGenerator
from rag.pipeline import RAGPipeline
from rag.retriever import EarlyExitRetriever
from rag.eval_utils import exact_match_score, f1_score

def normalize(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^\w\s]", " ", s)
    s = " ".join(s.split())
    return s

def precision_recall(pred: str, gold: str):
    pred_tokens = normalize(pred).split()
    gold_tokens = normalize(gold).split()

    if not pred_tokens and not gold_tokens:
        return 1.0, 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0, 0.0

    pred_counter = Counter(pred_tokens)
    gold_counter = Counter(gold_tokens)
    common = sum(min(pred_counter[t], gold_counter[t]) for t in pred_counter)

    if common == 0:
        return 0.0, 0.0

    precision = common / len(pred_tokens)
    recall = common / len(gold_tokens)
    return precision, recall

def f1_score(pred: str, gold: str):
    p, r = precision_recall(pred, gold)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)

def exact_match(pred: str, gold: str) -> int:
    return int(normalize(pred) == normalize(gold))


def load_eval(path: str):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def make_mode(mode: str):
    if mode == "baseline":
        # 固定检索更多chunk，作为召回上界参考
        return RetrievalConfig(
            max_k=8,
            batch_size=8,
            min_k=8,
            score_margin_stop=999,
            top1_score_stop=999,
            gain_stop=-1
        ), ContextBudgetConfig(
            evidence_budget_tokens=600
        )

    if mode == "token_budget_only":
        # 不提前停，但限制context token
        return RetrievalConfig(
            max_k=8,
            batch_size=8,
            min_k=8,
            score_margin_stop=999,
            top1_score_stop=999,
            gain_stop=-1
        ), ContextBudgetConfig(
            evidence_budget_tokens=220
        )

    if mode == "early_exit_only":
        # 保守 early-exit：至少看4个chunk
        return RetrievalConfig(
            max_k=8,
            batch_size=2,
            min_k=4,
            score_margin_stop=0.18,
            top1_score_stop=0.62,
            gain_stop=0.001
        ), ContextBudgetConfig(
            evidence_budget_tokens=600
        )

    if mode == "full_system":
        # 保守 early-exit + token budget
        return RetrievalConfig(
            max_k=8,
            batch_size=2,
            min_k=4,
            score_margin_stop=0.18,
            top1_score_stop=0.62,
            gain_stop=0.001
        ), ContextBudgetConfig(
            evidence_budget_tokens=220
        )

    raise ValueError(f"Unknown mode: {mode}")

def compute_evidence_metrics(gold_chunk_ids, retrieved_chunk_ids):
    gold_set = set(gold_chunk_ids or [])
    retrieved_set = set(retrieved_chunk_ids or [])

    if not gold_set:
        return 0, 0.0

    overlap = gold_set & retrieved_set
    evidence_hit = int(len(overlap) > 0)
    evidence_recall = len(overlap) / len(gold_set)
    return evidence_hit, evidence_recall

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--index-dir', required=True)
    parser.add_argument('--eval', required=True)
    parser.add_argument('--generator', choices=['mock', 'hf'], default='mock')
    parser.add_argument('--hf-model', default='google/flan-t5-small')
    parser.add_argument('--embed-model', default='sentence-transformers/all-MiniLM-L6-v2')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--mode', choices=['baseline', 'token_budget_only', 'early_exit_only', 'full_system'], default='full_system')
    parser.add_argument('--output', default='results.jsonl')
    parser.add_argument("--override-max-k", type=int, default=None)
    parser.add_argument("--override-min-k", type=int, default=None)
    parser.add_argument("--override-budget", type=int, default=None)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--enable-fallback", type=int, default=None)
    parser.add_argument("--fallback-min-k", type=int, default=None)
    parser.add_argument("--low-conf-top1-threshold", type=float, default=None)
    parser.add_argument("--low-conf-margin-threshold", type=float, default=None)
    args = parser.parse_args()

    with open(os.path.join(args.index_dir, 'corpus.pkl'), 'rb') as f:
        corpus = pickle.load(f)
    with open(os.path.join(args.index_dir, 'index.pkl'), 'rb') as f:
        index = pickle.load(f)

    cfg = RAGConfig()
    cfg.retrieval, cfg.budget = make_mode(args.mode)
    cfg.llm.hf_model_name = args.hf_model

    if args.override_max_k is not None:
        cfg.retrieval.max_k = args.override_max_k
    if args.override_min_k is not None:
        cfg.retrieval.min_k = args.override_min_k
    if args.override_budget is not None:
        cfg.budget.evidence_budget_tokens = args.override_budget
    if args.enable_fallback is not None:
        cfg.retrieval.enable_fallback = bool(args.enable_fallback)

    if args.fallback_min_k is not None:
        cfg.retrieval.fallback_min_k = args.fallback_min_k

    if args.low_conf_top1_threshold is not None:
        cfg.retrieval.low_conf_top1_threshold = args.low_conf_top1_threshold

    if args.low_conf_margin_threshold is not None:
        cfg.retrieval.low_conf_margin_threshold = args.low_conf_margin_threshold

    embedder = Embedder(model_name=args.embed_model, device=args.device)
    tokenizer = SimpleTokenizer()

    if args.generator == 'mock':
        generator = MockGenerator(tokenizer=tokenizer)
    else:
        generator = HFSeq2SeqGenerator(model_name=args.hf_model, device=args.device)
        tokenizer = generator.tokenizer

    retriever = EarlyExitRetriever(cfg.retrieval, embedder, index, corpus)
    context_builder = TokenBudgetContextBuilder(cfg.budget, cfg.retrieval, embedder, tokenizer=tokenizer)
    pipeline = RAGPipeline(cfg, retriever, context_builder, generator)

    eval_set = load_eval(args.eval)
    if args.max_examples is not None:
        eval_set = eval_set[:args.max_examples]
    rows = []
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)

    for ex in tqdm(eval_set):
        result = pipeline.run(ex['q'])

        # ---- QA metrics ----
        em = exact_match(result.answer, ex['answer'])
        f1 = f1_score(result.answer, ex['answer'])
        precision, recall = precision_recall(result.answer, ex['answer'])

        # ---- evidence metrics ----
        gold_chunk_ids = ex.get("gold_chunk_ids", [])
        retrieved_chunk_ids = result.retrieved_chunk_ids

        evidence_hit, evidence_recall = compute_evidence_metrics(
            gold_chunk_ids,
            retrieved_chunk_ids
        )

        # ---- row ----
        row = {
            "id": ex.get("id"),
            "question": ex["q"],
            "gold_answer": ex["answer"],
            "prediction": result.answer,
            "exact_match": em,
            "f1": f1,
            "precision": precision,
            "recall": recall,
            "supporting_titles": ex.get("supporting_titles", []),
            "gold_chunk_ids": gold_chunk_ids,
            "retrieved_chunk_ids": retrieved_chunk_ids,
            "evidence_hit": evidence_hit,
            "evidence_recall": evidence_recall,
            "used_context": result.used_context,
            "metrics": result.metrics.to_dict(),
        }

        rows.append(row)

    with open(args.output, 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')

    avg_em = mean(r['exact_match'] for r in rows)
    avg_f1 = mean(r['f1'] for r in rows)
    avg_latency = mean(r['metrics']['total_latency'] for r in rows)
    avg_prompt_tokens = mean(r['metrics']['prompt_tokens'] for r in rows)
    avg_k = mean(r['metrics']['k_used'] for r in rows)
    avg_evidence_recall = mean(r['evidence_recall'] for r in rows)
    evidence_hit_rate = mean(r['evidence_hit'] for r in rows)

    # 你可以按项目目标改阈值
    SLO_MAX_LATENCY = 0.60
    SLO_MAX_PROMPT_TOKENS = 300
    SLO_MIN_EM = 0.25

    meets_latency_slo = avg_latency <= SLO_MAX_LATENCY
    meets_token_slo = avg_prompt_tokens <= SLO_MAX_PROMPT_TOKENS
    meets_quality_slo = avg_em >= SLO_MIN_EM

    fallback_count = sum(
        1 for r in rows
        if r["metrics"].get("extra", {}).get("did_fallback", False)
    )
    fallback_rate = fallback_count / len(rows) if rows else 0.0

    summary = {
        "mode": args.mode,
        "generator": args.generator,
        "hf_model": args.hf_model,
        "em": avg_em,
        "avg_latency": avg_latency,
        "avg_prompt_tokens": avg_prompt_tokens,
        "avg_k_used": avg_k,
        "meets_latency_slo": meets_latency_slo,
        "meets_token_slo": meets_token_slo,
        "meets_quality_slo": meets_quality_slo
    }
    summary["fallback_count"] = fallback_count
    summary["fallback_rate"] = fallback_rate

    summary_path = args.output.replace(".jsonl", "_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f'Mode: {args.mode}')
    print(f'Generator: {args.generator}')
    print(f'Examples: {len(rows)}')
    print(f'EM: {avg_em:.4f}')
    print(f'F1: {avg_f1:.4f}')
    print(f'Evidence hit rate: {evidence_hit_rate:.4f}')
    print(f'Avg evidence recall: {avg_evidence_recall:.4f}')
    print(f'Avg latency (s): {avg_latency:.4f}')
    print(f'Avg prompt tokens: {avg_prompt_tokens:.2f}')
    print(f'Avg k used: {avg_k:.2f}')
    print(f"SLO latency <= {SLO_MAX_LATENCY}: {meets_latency_slo}")
    print(f"SLO prompt tokens <= {SLO_MAX_PROMPT_TOKENS}: {meets_token_slo}")
    print(f"SLO EM >= {SLO_MIN_EM}: {meets_quality_slo}")
    print(f"Fallback count: {fallback_count}")
    print(f"Fallback rate: {fallback_rate:.4f}")
    print(f'Results written to: {args.output}')


if __name__ == '__main__':
    main()
