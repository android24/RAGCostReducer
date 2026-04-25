Efficient RAG with Early Exit and Token Budget

HotpotQA Experiments with FLAN-T5

📌 Overview
This project implements and evaluates an efficient Retrieval-Augmented Generation (RAG) pipeline on HotpotQA.
We focus on reducing inference cost while maintaining answer quality.

We introduce two efficiency techniques:
·Early-Exit Retrieval → stop retrieval early if confident
·Token-Budget Context Compression → reduce prompt length

We evaluate:
·Answer quality (EM / F1)
·Efficiency (latency / tokens)
·Error distribution
·Evidence recall

🧠 Pipeline Architecture
Question
   ↓
Retriever (FAISS / dense)
   ↓
[Early Exit?]
   ↓
Retrieved Chunks
   ↓
[Sentence Split + Scoring]
   ↓
[Token Budget Selection]
   ↓
Prompt Construction
   ↓
FLAN-T5 (small / base)
   ↓
Answer

⚙️ System Variants
We implement four configurations:
| System            | Description                           |
| ----------------- | ------------------------------------- |
| baseline          | Fixed top-k retrieval, no compression |
| early_exit_only   | Adaptive retrieval stopping           |
| token_budget_only | Sentence-level compression            |
| full_system       | Early exit + token budget             |

📂 Project Structure
rag_cost_reducer/
├── README.md
├── requirements.txt
├── data/
│   ├── hotpot_dev_small/
│   │   ├── hotpot_corpus.jsonl
│   │   └── hotpot_eval.json
│   └── hotpot_dev_distractor_v1.json
│       
├── artifacts/
│   ├── hotpot_index/
│   ├── base/
│   ├── small/
│   └── hotpot_results_hf.json
│ 
├── rag/
│   ├── __init__.py
│   ├── config.py
│   ├── corpus.py
│   ├── embedder.py
│   ├── index.py
│   ├── retriever.py
│   ├── context_builder.py
│   ├── generator.py
│   ├── pipeline.py
│   └── metrics.py
│ 
└── scripts/
│   ├── prepare_hotpotqa.py
│   ├── build_index.py
│   ├── run_eval.py
│── ├── compare_rag_results.py
│── ├── error_analysis_hotpot.py
│── ├── evidence_recall_hotpot.py


🚀 Usage
1. Run Baseline
python -m scripts.run_eval \      
  --index-dir artifacts/hotpot_index \         
  --eval data/hotpot_dev_small/hotpot_eval.json \       
  --generator hf \                                          
  --hf-model google/flan-t5-base \              
  --mode baseline \           
  --output artifacts/baseline_hf.jsonl \      
  --max-examples 100
2. Run Early Exit
python -m scripts.run_eval \      
  --index-dir artifacts/hotpot_index \         
  --eval data/hotpot_dev_small/hotpot_eval.json \       
  --generator hf \                                          
  --hf-model google/flan-t5-base \              
  --mode early_exit_only \    
  --output artifacts/early_exit_only_hf.jsonl \  
  --max-examples 100
3. Run Token Budget
python -m scripts.run_eval \      
  --index-dir artifacts/hotpot_index \         
  --eval data/hotpot_dev_small/hotpot_eval.json \       
  --generator hf \                                          
  --hf-model google/flan-t5-base \              
  --mode token_budget_only \  
  --output artifacts/token_budget_only_hf.jsonl \
  --max-examples 100
4. Run Full System
python -m scripts.run_eval \      
  --index-dir artifacts/hotpot_index \         
  --eval data/hotpot_dev_small/hotpot_eval.json \       
  --generator hf \                                          
  --hf-model google/flan-t5-base \              
  --mode full_system \        
  --output artifacts/full_system_hf.jsonl \   
  --max-examples 100
5. Run With Full System With Fallback
python -m scripts.run_eval \          
  --index-dir artifacts/hotpot_index \
  --eval data/hotpot_dev_small/hotpot_eval.json \
  --generator hf \
  --hf-model google/flan-t5-base \
  --device cpu \
  --mode full_system \
  --enable-fallback 1 \
  --fallback-min-k 6 \
  --low-conf-top1-threshold 0.50 \
  --low-conf-margin-threshold 0.10 \
  --output artifacts/full_system_with_fallback.jsonl \
  --max-examples 100
6.Systematically run different configurations
python -m scripts.run_sweep \         
  --index-dir artifacts/hotpot_index \
  --eval data/hotpot_dev_small/hotpot_eval.json \
  --generator hf \
  --hf-model google/flan-t5-base \
  --device cpu \
  --out-dir artifacts/sweep_base \
  --max-examples 100
7.Painting Pareto
python -m scripts.plot_pareto \       
  --summary-dir artifacts/sweep_base \

🔍 Core Components
1. Retrieval
def retrieve(query, k=8):
    return faiss_index.search(query, k)
2. Early Exit
def early_exit(scores, threshold=0.85):
    if scores[0] > threshold:
        return True
    return False
📌 Logic:
·Stop retrieving if top score is high enough
·Reduces latency and avg k
3. Sentence-Level Compression
def split_sentences(text):
    return text.split(".")
4. Token Budget Selection
def select_sentences(sentences, scores, max_tokens):
    selected = []
    total = 0
    for s, sc in sorted(zip(sentences, scores), key=lambda x: -x[1]):
        t = len(tokenizer.encode(s))
        if total + t > max_tokens:
            break
        selected.append(s)
        total += t
    return selected
📌 Effect:
·Remove low-value context
·Reduce prompt tokens (~30%)
5. Generation
def generate_answer(model, question, context):
    input_text = f"question: {question} context: {context}"
    return model.generate(input_text)

📊 Evaluation
1. EM / F1
def compute_em(pred, gold):
    return int(pred == gold)

def compute_f1(pred, gold):
    # token overlap
2. Efficiency Metrics
Tracked per example:
·latency
·prompt_tokens
·retrieved_k

⚠️ Error Analysis
Categories
| Type                            | Meaning                         |
| ------------------------------- | ------------------------------- |
| retrieval_failure               | answer not in retrieved context |
| partial_answer                  | incomplete answer               |
| ambiguity_or_wrong_entity       | wrong entity                    |
| reasoning_or_extraction_failure | reasoning error                 |
| unknown_output                  | model fails                     |
| yesno_reasoning_error           | yes/no incorrect                |

Code
def categorize_error(pred, gold, context):
    if gold not in context:
        return "retrieval_failure"
    elif pred != gold:
        return "partial_answer"

📈 Evidence Recall
Definition
Evidence Recall = answer ∈ retrieved context ?
Code
def evidence_recall(context, answer):
    return int(answer.lower() in context.lower())
By Answer Type
·yes/no
·entity / short phrase
·long phrase
·number

📊 Experimental Results
Table 1 — Main Results (flan-t5-base)
| System       | EM        | Latency   | Tokens  |
| ------------ | --------- | --------- | ------- |
| baseline     | 0.260     | 0.719     | 431     |
| early_exit   | 0.240     | 0.684     | 420     |
| token_budget | **0.290** | **0.580** | 286     |
| full_system  | 0.270     | 0.595     | **286** |

Key Findings
·Token budget improves BOTH:
   ·accuracy
   ·efficiency
·Early exit reduces latency but hurts retrieval
·Full system = best tradeoff

⚠️ Error Analysis Insights
·Main failure = retrieval failure
·Early exit → increases retrieval failure
·Token budget → increases partial answers
·Full system → balanced

📊 Evidence Recall Insights
| System       | Recall |
| ------------ | ------ |
| baseline     | 0.59   |
| early_exit   | 0.57   |
| token_budget | 0.54   |
| full_system  | 0.52   |
Observations
·Efficiency ↓ → Recall ↓
·Long answers hardest (≈0.17)
·Entity answers easiest (≈0.7)
·Base > Small in robustness (not recall)

🧠 Key Conclusions
1.Retrieval is the main bottleneck
2.Token compression improves signal quality
3.Early exit risks missing evidence
4.Larger models tolerate compression better

🔧 Future Work
·Better retriever (multi-hop aware)
·Learned sentence selection
·Query decomposition
·Hybrid retrieval (BM25 + dense)

📌 Reproducibility
·Dataset: HotpotQA subset
·Models:
   ·google/flan-t5-small
   ·google/flan-t5-base
·Seed: fixed
·Max samples: 100

🏁 Final Takeaway
Efficient RAG is not just about reducing tokens —
it's about preserving useful evidence while removing noise.
