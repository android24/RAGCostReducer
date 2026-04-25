from dataclasses import dataclass, field

@dataclass
class RetrievalConfig:
    max_k: int = 8
    batch_size: int = 2
    min_k: int = 4                  # 至少看4个chunk再考虑停

    score_margin_stop: float = 0.18 # 门槛提高，只有非常 confident 才停
    top1_score_stop: float = 0.62   # 门槛提高
    gain_stop: float = 0.001        # 更严格，不能太容易判定“增益小”
    diversity_lambda: float = 0.7

    # 新增：fallback 配置
    enable_fallback: bool = True
    fallback_to_baseline_on_low_confidence: bool = True
    low_conf_top1_threshold: float = 0.50
    low_conf_margin_threshold: float = 0.10
    fallback_min_k: int = 6   # 如果不确定，至少扩到这个K

@dataclass
class ContextBudgetConfig:
    total_prompt_budget_tokens: int = 768
    evidence_budget_tokens: int = 320
    max_sentences: int = 12
    redundancy_cosine_threshold: float = 0.92

@dataclass
class LLMConfig:
    max_new_tokens: int = 80
    temperature: float = 0.0
    hf_model_name: str = "google/flan-t5-small"

@dataclass
class RAGConfig:
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    budget: ContextBudgetConfig = field(default_factory=ContextBudgetConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)