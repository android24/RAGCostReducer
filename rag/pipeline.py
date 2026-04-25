from dataclasses import dataclass
from .metrics import RAGMetrics

@dataclass
class RAGResult:
    answer: str
    metrics: RAGMetrics
    used_context: str
    retrieved_chunk_ids: list[str]

class RAGPipeline:
    def __init__(self, cfg, retriever, context_builder, generator):
        self.cfg = cfg
        self.retriever = retriever
        self.context_builder = context_builder
        self.generator = generator

    def build_prompt(self, query: str, context: str) -> str:
        """
        Prompt designed for small HF models like flan-t5-small/base.
        Key points:
        - plain context
        - ask for short answer only
        - explicitly constrain yes/no behavior
        """
        if not context.strip():
            return (
                "Answer the question with a short phrase.\n"
                "If there is not enough information, answer: unknown.\n\n"
                f"Question: {query}\n"
                "Answer:"
            )

        return (
            "Read the context and answer the question.\n"
            "Give a short answer phrase copied from the context whenever possible.\n"
            "Do not explain.\n"
            "If there is not enough information in the context, answer: unknown.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n"
            "Answer:"
        )
        
    def postprocess_answer(self, text: str) -> str:
        """
        Light cleanup for seq2seq outputs.
        """
        if not text:
            return "unknown"

        ans = text.strip()

        # 只取第一行
        ans = ans.split("\n")[0].strip()

        # 去掉常见前缀
        prefixes = [
            "answer:",
            "short answer:",
            "the answer is",
            "context:",
            "question:",
        ]
        lower = ans.lower()
        for p in prefixes:
            if lower.startswith(p):
                ans = ans[len(p):].strip(" :")
                lower = ans.lower()

        # 去掉末尾多余标点
        ans = ans.strip().strip(".").strip()

        # 防止模型输出太长
        words = ans.split()
        if len(words) > 10:
            ans = " ".join(words[:10])

        if not ans:
            return "unknown"

        return ans

    def run(self, query: str):
        metrics = RAGMetrics()

        retrieved, _ = self.retriever.retrieve(query, metrics)
        context, _ = self.context_builder.build(query, retrieved, metrics)
        prompt = self.build_prompt(query, context)

        raw_answer = self.generator.generate(
            prompt=prompt,
            max_new_tokens=self.cfg.llm.max_new_tokens,
            temperature=self.cfg.llm.temperature,
            metrics=metrics,
        )

        answer = self.postprocess_answer(raw_answer)
        metrics.extra["query"] = query

        retrieved_chunk_ids = [r.chunk.chunk_id for r in retrieved]

        return RAGResult(
            answer=answer,
            metrics=metrics,
            used_context=context if context is not None else "",
            retrieved_chunk_ids=retrieved_chunk_ids,
        )